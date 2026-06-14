"""
Qdrant vector store — updated for qdrant-client v1.18+ API.

API changes vs older versions:
  - `search()`     → REMOVED, use `query_points()`
  - `query_points()` returns QueryResponse; results in `.points` list
  - `scroll()`     → still available, returns (list[Record], Optional[offset])
"""
from __future__ import annotations

from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class QdrantStore:
    """
    Async Qdrant vector store — compatible with qdrant-client >= 1.9.

    Usage:
        store = QdrantStore()
        await store.upsert_documents(docs, embeddings, collection_name)
        results = await store.semantic_search(query_vector, collection_name)
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._client = AsyncQdrantClient(
            url=cfg.qdrant_url,
            api_key=cfg.qdrant_api_key or None,
            check_compatibility=False,  # Suppress version-check warning
        )
        self._cfg = cfg
        # Always read from config (may change between openai/local)
        self._vector_size = cfg.embeddings.get("dimensions", 768)

    # ── Collection management ─────────────────────────────────────────────────

    async def ensure_collection(self, collection_name: str) -> None:
        """Create collection if it doesn't exist."""
        try:
            exists = await self._client.collection_exists(collection_name)
            if not exists:
                await self._client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=self._vector_size,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(
                    f"Created Qdrant collection: '{collection_name}' "
                    f"(dims={self._vector_size}, distance=Cosine)"
                )
            else:
                logger.info(f"Using existing collection: '{collection_name}'")
        except Exception as e:
            logger.error(f"Error ensuring collection '{collection_name}': {e}")
            raise

    # ── Write ─────────────────────────────────────────────────────────────────

    async def upsert_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
        collection_name: str,
    ) -> int:
        """
        Upsert documents with their embeddings into Qdrant.
        Returns the number of points upserted.
        """
        await self.ensure_collection(collection_name)

        points = [
            PointStruct(
                id=doc["id"],
                vector=embedding,
                payload={
                    "content": doc["content"],
                    **doc.get("metadata", {}),
                },
            )
            for doc, embedding in zip(documents, embeddings)
        ]

        chunk_size = 100
        total = 0
        for i in range(0, len(points), chunk_size):
            batch = points[i : i + chunk_size]
            await self._client.upsert(collection_name=collection_name, points=batch)
            total += len(batch)
            logger.info(f"Upserted {total}/{len(points)} points → '{collection_name}'")

        return total

    # ── Read ──────────────────────────────────────────────────────────────────

    async def semantic_search(
        self,
        query_vector: list[float],
        collection_name: str,
        top_k: int = 20,
        score_threshold: float = 0.0,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Dense vector similarity search using query_points (qdrant-client >= 1.9).
        Returns list of {id, content, score, metadata} dicts.
        """
        # Check collection exists before querying
        try:
            exists = await self._client.collection_exists(collection_name)
        except Exception:
            exists = False

        if not exists:
            logger.warning(
                f"Collection '{collection_name}' does not exist yet. "
                "Ingest documents first."
            )
            return []

        # Build optional metadata filter
        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            if conditions:
                qdrant_filter = Filter(must=conditions)

        # query_points replaces the removed `search` method in v1.9+
        response = await self._client.query_points(
            collection_name=collection_name,
            query=query_vector,          # Raw vector list
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,
        )

        # response.points → list[ScoredPoint]
        return [
            {
                "id": str(hit.id),
                "content": hit.payload.get("content", ""),
                "score": hit.score,
                "metadata": {
                    k: v for k, v in hit.payload.items() if k != "content"
                },
            }
            for hit in response.points
        ]

    async def get_all_documents(
        self, collection_name: str, limit: int = 10_000
    ) -> list[dict[str, Any]]:
        """Scroll all documents for BM25 index building."""
        try:
            exists = await self._client.collection_exists(collection_name)
        except Exception:
            exists = False

        if not exists:
            logger.warning(f"Collection '{collection_name}' not found — returning empty corpus.")
            return []

        all_docs: list[dict[str, Any]] = []
        offset = None

        while True:
            results, next_offset = await self._client.scroll(
                collection_name=collection_name,
                limit=min(limit, 256),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in results:
                all_docs.append(
                    {
                        "id": str(point.id),
                        "content": point.payload.get("content", ""),
                        "metadata": {
                            k: v for k, v in point.payload.items() if k != "content"
                        },
                    }
                )
            if next_offset is None or len(all_docs) >= limit:
                break
            offset = next_offset

        logger.info(f"Scrolled {len(all_docs)} documents from '{collection_name}'")
        return all_docs

    # ── Utility ───────────────────────────────────────────────────────────────

    async def health_check(self) -> bool:
        """Ping Qdrant and return True if reachable."""
        try:
            await self._client.get_collections()
            return True
        except Exception:
            return False

    async def delete_collection(self, collection_name: str) -> bool:
        """Delete a collection — used when switching embedding dimensions."""
        try:
            await self._client.delete_collection(collection_name=collection_name)
            logger.info(f"Deleted collection: '{collection_name}'")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_name}': {e}")
            return False

    async def count_documents(self, collection_name: str) -> int:
        """Return the number of vectors in a collection."""
        try:
            info = await self._client.get_collection(collection_name)
            return info.points_count or 0
        except Exception:
            return 0
