"""
LangGraph conditional edge functions — determine graph branch transitions.
"""
from __future__ import annotations

from src.schemas.state import GraphState
from src.utils.logger import get_logger

logger = get_logger(__name__)


def route_after_router(state: GraphState) -> str:
    """
    After the router node, decide which retrieval branch to follow.

    Returns:
        "retrieve" for factual queries (most common)
        "tool"     for tool_call queries
        "answer"   for conversational queries (skip retrieval)
    """
    query_type = state.get("query_type", "factual")

    if query_type == "conversational":
        logger.info("Edge: conversational → skipping to answer")
        return "answer"
    elif query_type == "tool_call":
        logger.info("Edge: tool_call → tool agent")
        return "tool"
    else:
        logger.info("Edge: factual → retrieval")
        return "retrieve"


def route_after_guardrail(state: GraphState) -> str:
    """
    After the guardrail node, determine if we should end or handle error.

    Returns:
        "end"   if guardrail passed or error was handled
        "end"   (always ends for MVP — no retry loop)
    """
    # For MVP: always end after guardrail (response is either approved or blocked msg)
    # Post-MVP: add "retry" branch for regeneration on hallucination
    return "end"


def should_skip_rerank(state: GraphState) -> str:
    """
    After retrieval, decide whether to rerank.
    Skip reranking if no documents were retrieved.
    """
    retrieved = state.get("retrieved_docs", [])
    if not retrieved:
        logger.info("Edge: no docs retrieved → skipping rerank")
        return "answer"
    return "rerank"
