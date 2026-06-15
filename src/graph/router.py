"""
Query Router — classifies user queries to determine graph execution path.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.llms.provider import LLMProvider
from src.llms.structured_output import StructuredOutputParser
from src.mcp.client import MCPClient
from src.observability.tracing import async_trace_span
from src.schemas.state import GraphState
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RouterOutput(BaseModel):
    query_type: str = Field(
        description="One of: factual, conversational, tool_call"
    )
    confidence: float = Field(ge=0.0, le=1.0)


class QueryRouter:
    """
    Classifies queries into routing categories using a fast, cheap LLM call.

    Categories:
    - factual: Requires document retrieval (default)
    - conversational: Greetings, meta questions, small talk
    - tool_call: Requests needing external tools (routed to ToolAgent)

    Input state fields:  query, trace_id
    Output state fields: query_type, routing_confidence
    """

    def __init__(self) -> None:
        self._parser = StructuredOutputParser()
        self._mcp = MCPClient()
        # Use fast/cheap model for routing
        cfg = get_config()
        router_model = cfg.router.get("model", "gpt-4.1-mini")
        from src.llms.provider import LLMProvider
        self._parser._llm = LLMProvider(model_override=router_model)

    async def run(self, state: GraphState) -> GraphState:
        """LangGraph node entry point."""
        query = state.get("query", "")
        trace_id = state.get("trace_id")

        async with async_trace_span(
            "query-router",
            trace_id=trace_id,
            input_data={"query": query},
        ) as span:
            try:
                prompt_data = await self._mcp.get_prompt(
                    "router_v1",
                    variables={"query": query},
                )
                messages = prompt_data.get("messages", [])

                result = await self._parser.parse(
                    messages=messages,
                    output_model=RouterOutput,
                    temperature=0.0,
                )

                # Validate query_type
                valid_types = {"factual", "conversational", "tool_call"}
                query_type = result.query_type if result.query_type in valid_types else "factual"

                span["output"] = {"query_type": query_type, "confidence": result.confidence}
                logger.info(f"Router: '{query[:50]}' → {query_type} (conf={result.confidence:.2f})")

                return {
                    **state,
                    "query_type": query_type,
                    "routing_confidence": result.confidence,
                }

            except Exception as e:
                logger.error(f"Router failed: {e}. Defaulting to 'factual'.")
                return {**state, "query_type": "factual", "routing_confidence": 0.5}
