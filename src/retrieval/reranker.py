"""
Cohere Reranker — cross-encoder reranking of retrieved documents.
"""
from __future__ import annotations

from typing import Any

from src.utils.config import get_config
from src.utils.helpers import with_retry
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CohereReranker:
    """
    Reranks a list of retrieved documents using Cohere Rerank v3.5.

    Usage:
        reranker = CohereReranker()
        top_docs = await reranker.rerank(query, documents, top_n=5)
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._api_key = cfg.cohere_api_key
        self._model = cfg.reranker.get("model", "rerank-v3.5")
        self._top_n = cfg.reranker.get("top_n", 5)
        self._fallback = cfg.reranker.get("fallback_on_missing_key", True)
        self._client = None  # Lazy-initialized

    @property
    def _is_available(self) -> bool:
        return bool(self._api_key and self._api_key.strip())

    def _get_client(self):
        if self._client is None:
            import cohere
            self._client = cohere.AsyncClientV2(api_key=self._api_key)
        return self._client

    @with_retry(max_attempts=3)
    async def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Rerank documents by relevance to query.

        Args:
            query: The user query
            documents: List of {content, metadata, score} dicts
            top_n: Number of top results to return (defaults to config)

        Returns:
            Reranked documents with updated scores, most relevant first.
        """
        if not documents:
            return []

        top_n = top_n or self._top_n

        # Skip Cohere if no API key is configured
        if not self._is_available:
            logger.warning("No COHERE_API_KEY — using top-scored docs without reranking")
            return documents[:top_n]

        doc_texts = [doc.get("content", "") for doc in documents]

        try:
            client = self._get_client()
            response = await client.rerank(
                model=self._model,
                query=query,
                documents=doc_texts,
                top_n=min(top_n, len(documents)),
            )

            reranked = []
            for result in response.results:
                original_doc = documents[result.index]
                reranked.append({
                    **original_doc,
                    "score": result.relevance_score,
                    "rerank_score": result.relevance_score,
                    "original_score": original_doc.get("score", 0.0),
                })

            logger.info(
                f"Reranked {len(documents)} → {len(reranked)} docs "
                f"(top score: {reranked[0]['score']:.3f})"
            )
            return reranked

        except Exception as e:
            logger.error(f"Cohere rerank failed: {e}. Returning original order.")
            # Graceful fallback: return top_n in original order
            return documents[:top_n]
