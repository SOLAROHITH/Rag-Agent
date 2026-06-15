"""
Tool Agent — general-purpose agent for calling MCP tools during graph execution.
Supports dynamic tool dispatch based on query type or explicit tool requests.
"""
from __future__ import annotations

from typing import Any

from src.mcp.client import MCPClient
from src.observability.tracing import async_trace_span
from src.schemas.state import GraphState
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ToolAgent:
    """
    Tool Agent — dispatches MCP tool calls during graph execution.

    Currently handles:
    - Prompt fetching (get_prompt)
    - Config access (get_config)
    - Knowledge lookups

    Can be extended with any MCP-registered tool.

    Usage:
        agent = ToolAgent()
        result = await agent.call_tool("get_prompt", {"name": "answer_agent_v1"})
    """

    def __init__(self) -> None:
        self._mcp = MCPClient()

    async def run(self, state: GraphState) -> GraphState:
        """
        LangGraph node entry point for tool_call query type.
        Currently passes through to retrieval for MVP.
        """
        # For MVP: tool_call queries still go through retrieval
        # Post-MVP: dispatch to external APIs, calculators, etc.
        logger.info("ToolAgent: tool_call query → routing to retrieval")
        return {**state, "query_type": "factual"}

    async def call_tool(self, tool_name: str, args: dict[str, Any] | None = None) -> Any:
        """
        Directly call an MCP tool.

        Args:
            tool_name: Name of the MCP tool to call
            args: Tool arguments

        Returns:
            Tool result
        """
        async with async_trace_span(
            f"tool-{tool_name}",
            input_data={"tool": tool_name, "args": args or {}},
        ) as span:
            try:
                result = await self._mcp.call_tool(tool_name, args or {})
                span["output"] = {"result_type": type(result).__name__}
                return result
            except Exception as e:
                logger.error(f"Tool call '{tool_name}' failed: {e}")
                raise

    async def get_available_tools(self) -> list[str]:
        """List tools available from the MCP server."""
        try:
            result = await self._mcp.call_tool("list_prompts", {})
            return [p.get("name", "") for p in result] if isinstance(result, list) else []
        except Exception:
            return ["get_prompt", "list_prompts", "get_config", "reload_prompts"]
