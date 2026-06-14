"""
MCP HTTP client — async client for calling MCP server tools.
Falls back to direct tool dispatch when MCP server is unavailable.
"""
from __future__ import annotations

from typing import Any

import httpx

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MCPClient:
    """
    Async MCP tool client.

    Tries to call the remote MCP server first.
    Falls back to in-process tool dispatch if the server is unreachable.

    Usage:
        client = MCPClient()
        result = await client.call_tool("get_prompt", {"name": "answer_agent_v1"})
        prompts = await client.call_tool("list_prompts", {})
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._base_url = cfg.mcp_base_url
        self._timeout = httpx.Timeout(10.0)

    async def call_tool(self, tool_name: str, args: dict[str, Any] | None = None) -> Any:
        """
        Call an MCP tool by name with optional arguments.

        Tries HTTP first, falls back to local dispatch.
        """
        args = args or {}

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/tools/{tool_name}",
                    json=args,
                )
                response.raise_for_status()
                return response.json()

        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPStatusError) as e:
            logger.warning(f"MCP server unavailable ({e}), falling back to local dispatch")
            return await self._local_dispatch(tool_name, args)

    async def get_prompt(
        self, name: str, variables: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Convenience method to get a prompt by name."""
        return await self.call_tool("get_prompt", {"name": name, "variables": variables or {}})

    async def list_prompts(self) -> list[dict[str, str]]:
        """List all available prompts."""
        return await self.call_tool("list_prompts", {})

    async def get_config_value(self, key: str) -> Any:
        """Get a configuration value."""
        return await self.call_tool("get_config", {"key": key})

    async def _local_dispatch(self, tool_name: str, args: dict[str, Any]) -> Any:
        """In-process fallback when MCP server is not running."""
        from src.mcp.tools import dispatch_tool
        return await dispatch_tool(tool_name, args)

    async def health_check(self) -> bool:
        """Check if the MCP server is reachable."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
                response = await client.get(f"{self._base_url}/health")
                return response.status_code == 200
        except Exception:
            return False
