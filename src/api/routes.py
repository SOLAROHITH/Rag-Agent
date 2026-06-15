"""
FastAPI route handlers.

Endpoints:
  POST /chat          — full RAG pipeline, returns ChatResponse
  POST /chat/stream   — SSE streaming response
  POST /ingest        — upload + ingest document
  GET  /health        — health check
  GET  /metrics       — in-memory metrics
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from src.agents.answer_agent import AnswerAgent
from src.agents.guardrail_agent import GuardrailAgent
from src.agents.reranker_agent import RerankerAgent
from src.agents.retrieval_agent import RetrievalAgent
from src.api.dependencies import (
    get_compiled_graph,
    get_ingestion_agent,
    get_metrics_collector,
    get_vector_store,
)
from src.guardrails.validators import GuardrailValidator
from src.observability.metrics import MetricsCollector
from src.observability.tracing import create_trace
from src.schemas.documents import ChatRequest
from src.schemas.response import (
    ChatResponse,
    CitationModel,
    ErrorResponse,
    HealthResponse,
    IngestResponse,
    StreamChunk,
)
from src.utils.config import get_config
from src.utils.helpers import Timer, generate_trace_id
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

_UPLOADS_DIR = Path("uploads")
_UPLOADS_DIR.mkdir(exist_ok=True)

# ── Chat ──────────────────────────────────────────────────────────────────────


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(
    request: ChatRequest,
    graph=Depends(get_compiled_graph),
    metrics: MetricsCollector = Depends(get_metrics_collector),
) -> ChatResponse:
    """
    Run the full RAG pipeline for a user query.

    Flow: router → retrieve → rerank → answer → guardrail
    """
    metrics.record_request()

    trace_id = generate_trace_id()
    create_trace(
        name="chat-request",
        session_id=request.session_id,
        input_data={"query": request.query},
        trace_id=trace_id,
    )

    # Input guardrail check
    validator = GuardrailValidator()
    input_report = await validator.check_input(request.query)
    if not input_report.passed:
        return ChatResponse(
            query=request.query,
            response=validator.blocked_message,
            guardrail_passed=False,
            trace_id=trace_id,
        )

    initial_state = {
        "query": request.query,
        "session_id": request.session_id or "",
        "trace_id": trace_id,
        "collection_name": request.collection_name,
        "error": None,
        "retry_count": 0,
    }

    with Timer() as timer:
        try:
            final_state = await graph.ainvoke(initial_state)
        except Exception as e:
            logger.error(f"Graph execution failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    citations = [
        CitationModel(source=c.split(", Page ")[0], page=c.split(", Page ")[1] if ", Page " in c else None)
        for c in final_state.get("citations", [])
    ]

    return ChatResponse(
        query=request.query,
        response=final_state.get("final_response", "No response generated."),
        citations=citations,
        query_type=final_state.get("query_type", "factual"),
        trace_id=trace_id,
        guardrail_passed=final_state.get("guardrail_passed", True),
        latency_ms=timer.elapsed_ms,
    )


@router.post("/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """
    Streaming SSE endpoint for real-time token delivery.
    Bypasses the full graph and streams directly from the answer agent.
    """
    trace_id = generate_trace_id()

    async def event_generator():
        # Input guardrail check
        validator = GuardrailValidator()
        input_report = await validator.check_input(request.query)
        if not input_report.passed:
            yield f"data: {json.dumps({'type': 'token', 'content': validator.blocked_message})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        # Run retrieval + reranking
        retrieval = RetrievalAgent()
        reranker = RerankerAgent()

        state: dict[str, Any] = {
            "query": request.query,
            "collection_name": request.collection_name,
            "trace_id": trace_id,
        }

        state = await retrieval.run(state)
        state = await reranker.run(state)

        # Stream answer tokens
        answer_agent = AnswerAgent()
        full_response = ""

        async for token in answer_agent.stream(state):
            full_response += token
            chunk = StreamChunk(type="token", content=token)
            yield f"data: {chunk.model_dump_json()}\n\n"

        # Send citations
        citations = state.get("citations", [])
        if citations:
            chunk = StreamChunk(type="citation", content="", metadata={"citations": citations})
            yield f"data: {chunk.model_dump_json()}\n\n"

        # Done signal
        done_chunk = StreamChunk(type="done", metadata={"trace_id": trace_id})
        yield f"data: {done_chunk.model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Ingest ────────────────────────────────────────────────────────────────────


@router.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    collection_name: str = Form(default="rag_documents"),
    agent=Depends(get_ingestion_agent),
) -> IngestResponse:
    """
    Upload and ingest a document into the vector store.

    Supported: PDF, DOCX, TXT, Markdown
    Processing runs as a background task.
    """
    cfg = get_config()
    allowed_exts = cfg.uploads.get("allowed_extensions", ["pdf", "docx", "txt", "md"])
    max_size_mb = cfg.uploads.get("max_file_size_mb", 50)

    # Validate extension
    suffix = Path(file.filename or "").suffix.lstrip(".").lower()
    if suffix not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{suffix}'. Allowed: {allowed_exts}",
        )

    # Save uploaded file
    upload_path = _UPLOADS_DIR / file.filename
    with open(upload_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Validate size
    size_mb = upload_path.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail=f"File exceeds {max_size_mb}MB limit")

    # Schedule background ingestion
    background_tasks.add_task(
        agent.ingest_background,
        file_path=upload_path,
        collection_name=collection_name,
    )

    logger.info(f"Ingestion scheduled: {file.filename} → {collection_name}")
    return IngestResponse(
        status="processing",
        message=f"'{file.filename}' is being ingested into '{collection_name}'",
        collection_name=collection_name,
    )


# ── Health & Metrics ──────────────────────────────────────────────────────────


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health(
    store=Depends(get_vector_store),
) -> HealthResponse:
    """Health check endpoint — verifies Qdrant connectivity."""
    qdrant_ok = await store.health_check()
    status = "ok" if qdrant_ok else "degraded"
    return HealthResponse(
        status=status,
        services={
            "qdrant": "ok" if qdrant_ok else "unreachable",
            "api": "ok",
        },
    )


@router.get("/metrics", tags=["System"])
async def metrics(
    collector: MetricsCollector = Depends(get_metrics_collector),
) -> dict:
    """In-memory performance metrics for all agents."""
    return collector.get_summary()
