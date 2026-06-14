"""
Ingestion pipeline — orchestrates Load → Clean → Chunk → Enrich → Embed → Upsert.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from src.ingestion.loaders import DocumentLoader
from src.ingestion.metadata import MetadataEnricher
from src.ingestion.preprocess import TextPreprocessor
from src.retrieval.chunking import RecursiveChunker
from src.retrieval.embeddings import EmbeddingProvider
from src.retrieval.vector_store import QdrantStore
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class IngestionPipeline:
    """
    End-to-end async document ingestion pipeline.

    Flow:
        File → Loader → Preprocessor → Chunker → MetadataEnricher
             → EmbeddingProvider → QdrantStore

    Usage:
        pipeline = IngestionPipeline()
        result = await pipeline.ingest(
            file_path="document.pdf",
            collection_name="rag_documents"
        )
    """

    def __init__(self) -> None:
        self._loader = DocumentLoader()
        self._preprocessor = TextPreprocessor()
        self._chunker = RecursiveChunker()
        self._enricher = MetadataEnricher()
        self._embedder = EmbeddingProvider()
        self._store = QdrantStore()

    async def ingest(
        self,
        file_path: str | Path,
        collection_name: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Ingest a single document file into the vector store.

        Args:
            file_path: Path to the document file
            collection_name: Qdrant collection (defaults to config)
            extra_metadata: Additional metadata to attach to all chunks

        Returns:
            dict with ingestion stats: {doc_id, chunks_created, collection_name}
        """
        cfg = get_config()
        collection_name = collection_name or cfg.qdrant_collection
        extra_metadata = extra_metadata or {}
        path = Path(file_path)

        logger.info(f"Starting ingestion: {path.name} → {collection_name}")

        # ── Step 1: Load ──────────────────────────────────────────────────────
        raw_text, file_metadata = self._loader.load(path)
        merged_metadata = {**file_metadata, **extra_metadata}
        doc_id = merged_metadata.get("doc_id", "unknown")

        if not raw_text.strip():
            raise ValueError(f"Document '{path.name}' contains no extractable text")

        # ── Step 2: Preprocess ────────────────────────────────────────────────
        clean = self._preprocessor.process(raw_text)

        # ── Step 3: Enrich metadata ───────────────────────────────────────────
        enriched_meta = self._enricher.enrich(merged_metadata, clean)

        # ── Step 4: Chunk ─────────────────────────────────────────────────────
        documents = self._chunker.chunk(clean, metadata=enriched_meta)

        if not documents:
            raise ValueError(f"No chunks produced from '{path.name}'")

        # ── Step 5: Embed ─────────────────────────────────────────────────────
        texts = [doc.content for doc in documents]
        logger.info(f"Embedding {len(texts)} chunks...")
        embeddings = await self._embedder.embed_documents(texts)

        # ── Step 6: Upsert to Qdrant ──────────────────────────────────────────
        doc_dicts = [doc.as_dict for doc in documents]
        upserted = await self._store.upsert_documents(
            documents=doc_dicts,
            embeddings=embeddings,
            collection_name=collection_name,
        )

        result = {
            "doc_id": doc_id,
            "source": path.name,
            "chunks_created": upserted,
            "collection_name": collection_name,
            "status": "success",
        }

        logger.info(
            f"Ingestion complete: {path.name} → {upserted} chunks in '{collection_name}'"
        )
        return result

    async def ingest_batch(
        self,
        file_paths: list[str | Path],
        collection_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Ingest multiple files concurrently."""
        tasks = [
            self.ingest(p, collection_name=collection_name) for p in file_paths
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        processed = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Failed to ingest {file_paths[i]}: {result}")
                processed.append({
                    "source": str(file_paths[i]),
                    "status": "error",
                    "error": str(result),
                })
            else:
                processed.append(result)

        return processed
