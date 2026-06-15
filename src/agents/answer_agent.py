"""
Answer Agent — generates grounded responses using LLM with context from reranked docs.
Node in the LangGraph workflow.
"""
from __future__ import annotations

from src.llms.provider import LLMProvider
from src.mcp.client import MCPClient
from src.observability.metrics import get_metrics
from src.observability.tracing import async_trace_span
from src.schemas.state import GraphState
from src.utils.config import get_config
from src.utils.helpers import Timer, build_citations_list, build_context_string, truncate_text
from src.utils.logger import get_logger

logger = get_logger(__name__)

_CONVERSATIONAL_RESPONSE = (
    "Hello! I'm a RAG-powered assistant. Ask me anything about the documents "
    "in my knowledge base, and I'll provide grounded, cited answers."
)


class AnswerAgent:
    """
    Answer Agent — builds context from reranked docs, fetches prompt from MCP,
    calls LLM, extracts citations.

    Input state fields:  query, reranked_docs, query_type, trace_id
    Output state fields: context, citations, response
    """

    def __init__(self) -> None:
        self._llm = LLMProvider()
        self._mcp = MCPClient()
        self._metrics = get_metrics()

    async def run(self, state: GraphState) -> GraphState:
        """LangGraph node entry point."""
        query = state.get("query", "")
        reranked_docs = state.get("reranked_docs", [])
        query_type = state.get("query_type", "factual")
        trace_id = state.get("trace_id")

        # Short-circuit for conversational queries
        if query_type == "conversational":
            return {
                **state,
                "context": "",
                "citations": [],
                "response": _CONVERSATIONAL_RESPONSE,
            }

        with Timer() as timer:
            async with async_trace_span(
                "answer-agent",
                trace_id=trace_id,
                input_data={"query": query, "num_context_docs": len(reranked_docs)},
            ) as span:
                try:
                    # Build context and citations
                    context = build_context_string(reranked_docs)
                    context = truncate_text(context, max_chars=6000)
                    citations = build_citations_list(reranked_docs)
                    citations_text = "\n".join(f"- {c}" for c in citations)

                    # Fetch prompt from MCP prompt registry
                    prompt_data = await self._mcp.get_prompt(
                        "answer_agent_v1",
                        variables={
                            "query": query,
                            "context": context,
                            "citations": citations_text,
                        },
                    )
                    messages = prompt_data.get("messages", [])

                    # Generate response
                    response = await self._llm.complete(messages=messages)

                    span["output"] = {
                        "response_length": len(response),
                        "citations_count": len(citations),
                    }

                    logger.info(f"Answer agent: generated {len(response)} char response")
                    self._metrics.record_agent_call("answer", timer.elapsed_ms)

                    return {
                        **state,
                        "context": context,
                        "citations": citations,
                        "response": response,
                    }

                except Exception as e:
                    logger.error(f"Answer agent failed: {e}")
                    self._metrics.record_agent_call("answer", timer.elapsed_ms, error=True)
                    return {
                        **state,
                        "context": "",
                        "citations": [],
                        "response": "I encountered an error generating a response. Please try again.",
                        "error": str(e),
                    }

    async def stream(self, state: GraphState):
        """Stream tokens from the LLM for SSE endpoints."""
        query = state.get("query", "")
        reranked_docs = state.get("reranked_docs", [])
        query_type = state.get("query_type", "factual")

        if query_type == "conversational":
            yield _CONVERSATIONAL_RESPONSE
            return

        context = build_context_string(reranked_docs)
        context = truncate_text(context, max_chars=6000)
        citations = build_citations_list(reranked_docs)

        prompt_data = await self._mcp.get_prompt(
            "answer_agent_v1",
            variables={
                "query": query,
                "context": context,
                "citations": "\n".join(f"- {c}" for c in citations),
            },
        )
        messages = prompt_data.get("messages", [])

        async for token in self._llm.stream(messages=messages):
            yield token
