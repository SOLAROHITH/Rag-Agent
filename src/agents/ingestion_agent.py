"""
Ingestion Agent — wraps IngestionPipeline for async background ingestion.
Can be used as a background task from FastAPI endpoints.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from src.ingestion.pipeline import IngestionPipeline
from src.observability.tracing import async_trace_span
from src.utils.helpers import generate_trace_id
from src.utils.logger import get_logger

logger = get_logger(__name__)


class IngestionAgent:
    """
    Ingestion Agent — manages async document ingestion.

    Supports:
    - Single file ingestion
    - Batch file ingestion
    - Background task execution (fire-and-forget)

    Usage:
        agent = IngestionAgent()
        result = await agent.ingest(file_path, collection_name)
    """

    def __init__(self) -> None:
        self._pipeline = IngestionPipeline()

    async def ingest(
        self,
        file_path: str | Path,
        collection_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Ingest a single document with full tracing.

        Args:
            file_path: Path to the document file
            collection_name: Target Qdrant collection
            metadata: Additional metadata to attach

        Returns:
            Ingestion result dict
        """
        trace_id = generate_trace_id()
        path = Path(file_path)

        async with async_trace_span(
            "ingestion-agent",
            trace_id=trace_id,
            input_data={"file": path.name, "collection": collection_name},
        ) as span:
            try:
                result = await self._pipeline.ingest(
                    file_path=path,
                    collection_name=collection_name,
                    extra_metadata=metadata or {},
                )
                span["output"] = result
                logger.info(f"Ingestion agent: {path.name} → {result.get('chunks_created')} chunks")
                return result

            except Exception as e:
                logger.error(f"Ingestion agent failed for {path.name}: {e}")
                return {
                    "source": path.name,
                    "status": "error",
                    "error": str(e),
                }

    async def ingest_background(
        self,
        file_path: str | Path,
        collection_name: str | None = None,
    ) -> None:
        """
        Fire-and-forget ingestion for FastAPI background tasks.
        Logs result but does not return it.
        """
        result = await self.ingest(file_path, collection_name)
        if result.get("status") == "error":
            logger.error(f"Background ingestion failed: {result}")
        else:
            logger.info(
                f"Background ingestion complete: {result.get('source')} "
                f"({result.get('chunks_created')} chunks)"
            )
