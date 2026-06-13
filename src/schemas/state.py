"""
LangGraph shared state definition.
Every agent reads from and writes to this TypedDict.
"""
from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    # ── Input ──────────────────────────────────────────────────
    query: str                         # Raw user query
    session_id: str                    # Conversation/session ID
    trace_id: str                      # Langfuse trace ID
    collection_name: str               # Qdrant collection to search

    # ── Routing ────────────────────────────────────────────────
    query_type: str                    # "factual" | "conversational" | "tool_call"
    routing_confidence: float          # Confidence score from router

    # ── Retrieval ──────────────────────────────────────────────
    retrieved_docs: list[dict[str, Any]]   # Raw docs from vector + BM25 search
    retrieval_scores: list[float]           # Corresponding similarity scores

    # ── Reranking ──────────────────────────────────────────────
    reranked_docs: list[dict[str, Any]]    # Top-K after Cohere reranking
    rerank_scores: list[float]             # Reranker relevance scores

    # ── Answer Generation ──────────────────────────────────────
    context: str                           # Formatted context string
    citations: list[str]                   # Source citations
    response: str                          # Raw LLM response

    # ── Guardrails ─────────────────────────────────────────────
    guardrail_passed: bool                 # Did all checks pass?
    guardrail_results: dict[str, Any]      # Per-check results
    final_response: str                    # Sanitized/approved response

    # ── Error Handling ─────────────────────────────────────────
    error: str | None                      # Error message if pipeline failed
    retry_count: int                       # Number of retries attempted
