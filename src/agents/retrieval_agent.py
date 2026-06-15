"""
Retrieval Agent — performs hybrid dense+BM25 search against Qdrant.
Node in the LangGraph workflow.
"""
from __future__ import annotations

from typing import Any

from src.observability.metrics import get_metrics
from src.observability.tracing import async_trace_span
from src.retrieval.embeddings import EmbeddingProvider
from src.retrieval.hybrid_search import HybridSearchEngine
from src.retrieval.vector_store import QdrantStore
from src.schemas.state import GraphState
from src.utils.config import get_config
from src.utils.helpers import Timer
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RetrievalAgent:
    """
    Retrieval Agent — hybrid semantic + BM25 search.

    Input state fields:  query, collection_name, trace_id
    Output state fields: retrieved_docs, retrieval_scores

    Flow:
        1. Embed query (OpenAI text-embedding-3-large)
        2. Dense vector search (Qdrant cosine similarity)
        3. Build BM25 index from corpus
        4. BM25 keyword search
        5. Merge via Reciprocal Rank Fusion
        6. Return top_k docs
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._embedder = EmbeddingProvider()
        self._store = QdrantStore()
        self._hybrid = HybridSearchEngine()
        self._top_k = cfg.retrieval.get("top_k", 20)
        self._score_threshold = cfg.retrieval.get("score_threshold", 0.0)
        self._metrics = get_metrics()

    async def run(self, state: GraphState) -> GraphState:
        """LangGraph node entry point."""
        query = state.get("query", "")
        collection = state.get("collection_name", get_config().qdrant_collection)
        trace_id = state.get("trace_id")

        with Timer() as timer:
            async with async_trace_span(
                "retrieval-agent",
                trace_id=trace_id,
                input_data={"query": query, "collection": collection},
            ) as span:
                try:
                    # Step 1: Embed query
                    query_vector = await self._embedder.embed_query(query)

                    # Step 2: Dense vector search
                    dense_results = await self._store.semantic_search(
                        query_vector=query_vector,
                        collection_name=collection,
                        top_k=self._top_k,
                        score_threshold=self._score_threshold,
                    )

                    # Step 3: Build BM25 index from full corpus (scroll)
                    corpus = await self._store.get_all_documents(collection)
                    self._hybrid.build_bm25_index(corpus)

                    # Step 4: BM25 search
                    bm25_results = self._hybrid.bm25_search(query, top_k=self._top_k)

                    # Step 5: Merge via RRF
                    merged = self._hybrid.merge_results(dense_results, bm25_results, self._top_k)

                    span["output"] = {
                        "dense_count": len(dense_results),
                        "bm25_count": len(bm25_results),
                        "merged_count": len(merged),
                    }

                    logger.info(f"Retrieval: {len(merged)} docs for query='{query[:60]}'")

                    self._metrics.record_agent_call("retrieval", timer.elapsed_ms)
                    return {
                        **state,
                        "retrieved_docs": merged,
                        "retrieval_scores": [d.get("score", 0.0) for d in merged],
                    }

                except Exception as e:
                    logger.error(f"Retrieval agent failed: {e}")
                    self._metrics.record_agent_call("retrieval", timer.elapsed_ms, error=True)
                    return {**state, "retrieved_docs": [], "retrieval_scores": [], "error": str(e)}
