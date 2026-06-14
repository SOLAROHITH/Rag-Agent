"""
Standalone MCP HTTP server.
Exposes prompt registry + config tools as REST endpoints.
Run directly: python -m src.mcp.server
"""
from __future__ import annotations

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any

from src.mcp.tools import TOOL_REGISTRY, dispatch_tool
from src.utils.config import get_config
from src.utils.logger import get_logger, setup_root_logger

setup_root_logger()
logger = get_logger(__name__)

app = FastAPI(
    title="RAG Platform MCP Server",
    description="Model Context Protocol tool server for the RAG Agent Platform",
    version="0.1.0",
)


class ToolCallRequest(BaseModel):
    args: dict[str, Any] = {}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "mcp-server"}


@app.get("/tools")
async def list_tools() -> dict[str, list[str]]:
    """List all available tools."""
    return {"tools": list(TOOL_REGISTRY.keys())}


@app.post("/tools/{tool_name}")
async def call_tool(tool_name: str, request: ToolCallRequest) -> Any:
    """Call a tool by name with arguments."""
    try:
        result = await dispatch_tool(tool_name, request.args)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Tool '{tool_name}' failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/prompts")
async def list_prompts() -> Any:
    """List all available prompts."""
    return await dispatch_tool("list_prompts", {})


@app.get("/prompts/{name}")
async def get_prompt(name: str) -> Any:
    """Get a prompt by name."""
    try:
        return await dispatch_tool("get_prompt", {"name": name})
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


if __name__ == "__main__":
    cfg = get_config()
    uvicorn.run(
        "src.mcp.server:app",
        host="0.0.0.0",
        port=8001,
        reload=False,
    )
