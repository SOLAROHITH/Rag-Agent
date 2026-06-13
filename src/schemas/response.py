"""
Pydantic response models for FastAPI endpoints.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"] = "ok"
    version: str = "0.1.0"
    services: dict[str, str] = Field(default_factory=dict)


class CitationModel(BaseModel):
    source: str
    page: str | None = None
    score: float | None = None


class ChatResponse(BaseModel):
    query: str
    response: str
    citations: list[CitationModel] = Field(default_factory=list)
    query_type: str = "factual"
    trace_id: str | None = None
    guardrail_passed: bool = True
    latency_ms: float | None = None


class StreamChunk(BaseModel):
    """Server-Sent Event chunk for streaming responses."""
    type: Literal["token", "citation", "done", "error"]
    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    status: Literal["success", "processing", "error"]
    message: str
    document_id: str | None = None
    chunks_created: int | None = None
    collection_name: str | None = None


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    trace_id: str | None = None
