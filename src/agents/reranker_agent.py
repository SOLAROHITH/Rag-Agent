"""
Reranker Agent — reranks retrieved documents using Cohere.
Node in the LangGraph workflow.
"""
from __future__ import annotations

from src.observability.metrics import get_metrics
from src.observability.tracing import async_trace_span
from src.retrieval.reranker import CohereReranker
from src.schemas.state import GraphState
from src.utils.config import get_config
from src.utils.helpers import Timer
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RerankerAgent:
    """
    Reranker Agent — takes top-20 retrieved docs, returns top-5 via Cohere.

    Input state fields:  query, retrieved_docs, trace_id
    Output state fields: reranked_docs, rerank_scores
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._reranker = CohereReranker()
        self._top_n = cfg.reranker.get("top_n", 5)
        self._metrics = get_metrics()

    async def run(self, state: GraphState) -> GraphState:
        """LangGraph node entry point."""
        query = state.get("query", "")
        retrieved_docs = state.get("retrieved_docs", [])
        trace_id = state.get("trace_id")

        if not retrieved_docs:
            logger.warning("Reranker: no docs to rerank — skipping")
            return {**state, "reranked_docs": [], "rerank_scores": []}

        with Timer() as timer:
            async with async_trace_span(
                "reranker-agent",
                trace_id=trace_id,
                input_data={"query": query, "num_docs": len(retrieved_docs)},
            ) as span:
                try:
                    reranked = await self._reranker.rerank(
                        query=query,
                        documents=retrieved_docs,
                        top_n=self._top_n,
                    )

                    span["output"] = {
                        "input_docs": len(retrieved_docs),
                        "output_docs": len(reranked),
                        "top_score": reranked[0]["score"] if reranked else 0,
                    }

                    logger.info(f"Reranker: {len(retrieved_docs)} → {len(reranked)} docs")
                    self._metrics.record_agent_call("reranker", timer.elapsed_ms)

                    return {
                        **state,
                        "reranked_docs": reranked,
                        "rerank_scores": [d.get("score", 0.0) for d in reranked],
                    }

                except Exception as e:
                    logger.error(f"Reranker agent failed: {e}. Using retrieved_docs[:5].")
                    self._metrics.record_agent_call("reranker", timer.elapsed_ms, error=True)
                    fallback = retrieved_docs[: self._top_n]
                    return {
                        **state,
                        "reranked_docs": fallback,
                        "rerank_scores": [d.get("score", 0.0) for d in fallback],
                    }
