"""
Hybrid search engine combining Qdrant dense vector search + BM25 sparse search.
Results are merged using Reciprocal Rank Fusion (RRF).
"""
from __future__ import annotations

from typing import Any

from rank_bm25 import BM25Okapi

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# RRF constant (standard is 60)
_RRF_K = 60


def _reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    dense_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[dict[str, Any]]:
    """
    Merge two ranked lists using Reciprocal Rank Fusion.

    RRF score = dense_weight * (1 / (k + rank_dense))
              + bm25_weight  * (1 / (k + rank_bm25))
    """
    # Build score maps keyed by document ID
    scores: dict[str, float] = {}
    docs_by_id: dict[str, dict[str, Any]] = {}

    for rank, doc in enumerate(dense_results, 1):
        doc_id = doc.get("id", str(rank))
        scores[doc_id] = scores.get(doc_id, 0.0) + dense_weight / (_RRF_K + rank)
        docs_by_id[doc_id] = doc

    for rank, doc in enumerate(bm25_results, 1):
        doc_id = doc.get("id", str(rank))
        scores[doc_id] = scores.get(doc_id, 0.0) + bm25_weight / (_RRF_K + rank)
        if doc_id not in docs_by_id:
            docs_by_id[doc_id] = doc

    # Sort by merged score descending
    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    merged = []
    for doc_id in sorted_ids:
        doc = docs_by_id[doc_id].copy()
        doc["hybrid_score"] = scores[doc_id]
        doc["score"] = scores[doc_id]
        merged.append(doc)

    return merged


class HybridSearchEngine:
    """
    Combines Qdrant dense search with BM25 sparse search via RRF.

    The BM25 index is built on-the-fly from a provided corpus.
    For production, consider persisting the BM25 index.

    Usage:
        engine = HybridSearchEngine()
        engine.build_bm25_index(corpus_docs)
        results = await engine.search(query_vector, query_text, top_k=20)
    """

    def __init__(self) -> None:
        cfg = get_config()
        retrieval_cfg = cfg.retrieval

        self._bm25_weight = retrieval_cfg.get("bm25_weight", 0.3)
        self._dense_weight = retrieval_cfg.get("dense_weight", 0.7)
        self._hybrid_enabled = retrieval_cfg.get("hybrid_search", True)
        self._bm25: BM25Okapi | None = None
        self._corpus_docs: list[dict[str, Any]] = []

    def build_bm25_index(self, documents: list[dict[str, Any]]) -> None:
        """
        Build a BM25 index from a list of documents.
        Call this after loading documents from Qdrant.
        """
        if not documents:
            logger.warning("No documents to build BM25 index from")
            return

        self._corpus_docs = documents
        tokenized_corpus = [
            doc.get("content", "").lower().split() for doc in documents
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"Built BM25 index with {len(documents)} documents")

    def bm25_search(self, query: str, top_k: int = 20) -> list[dict[str, Any]]:
        """
        Run BM25 keyword search over the in-memory corpus.
        Returns top_k documents sorted by BM25 score.
        """
        if not self._bm25 or not self._corpus_docs:
            logger.warning("BM25 index not built — skipping sparse search")
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # Pair documents with scores and sort
        scored = [
            {**self._corpus_docs[i], "bm25_score": float(scores[i]), "score": float(scores[i])}
            for i in range(len(self._corpus_docs))
        ]
        scored.sort(key=lambda x: x["bm25_score"], reverse=True)

        return scored[:top_k]

    def merge_results(
        self,
        dense_results: list[dict[str, Any]],
        bm25_results: list[dict[str, Any]],
        top_k: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Merge dense + BM25 results using RRF and return top_k.
        Falls back to dense-only if hybrid is disabled or BM25 unavailable.
        """
        if not self._hybrid_enabled or not bm25_results:
            logger.info("Using dense-only results (hybrid disabled or BM25 unavailable)")
            return dense_results[:top_k]

        merged = _reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            dense_weight=self._dense_weight,
            bm25_weight=self._bm25_weight,
        )
        logger.info(f"Hybrid RRF merged {len(dense_results)} dense + {len(bm25_results)} BM25 → {len(merged)} total")
        return merged[:top_k]
