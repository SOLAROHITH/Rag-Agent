"""
FastAPI dependency injection providers.
"""
from __future__ import annotations

from functools import lru_cache

from src.agents.ingestion_agent import IngestionAgent
from src.graph.graph import get_graph
from src.observability.langfuse import get_langfuse_client
from src.observability.metrics import get_metrics, MetricsCollector
from src.retrieval.vector_store import QdrantStore


def get_compiled_graph():
    """Dependency: compiled LangGraph workflow."""
    return get_graph()


@lru_cache(maxsize=1)
def get_ingestion_agent() -> IngestionAgent:
    """Dependency: ingestion agent singleton."""
    return IngestionAgent()


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantStore:
    """Dependency: Qdrant vector store singleton."""
    return QdrantStore()


def get_metrics_collector() -> MetricsCollector:
    """Dependency: in-memory metrics collector."""
    return get_metrics()


def get_langfuse():
    """Dependency: Langfuse client (may be None if not configured)."""
    return get_langfuse_client()
