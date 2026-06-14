"""
MCP Tool definitions — search, config, and prompt tools exposed via MCP protocol.
"""
from __future__ import annotations

from typing import Any

from src.mcp.prompt_registry import PromptRegistry
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_registry = PromptRegistry()


# ── Tool implementations ──────────────────────────────────────────────────────

async def tool_get_prompt(name: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    MCP Tool: Retrieve a rendered prompt from the registry.

    Args:
        name: Prompt key (e.g., "answer_agent_v1")
        variables: Optional template variables

    Returns:
        {messages: [...], version: "...", description: "..."}
    """
    prompt_meta = _registry.get_prompt(name)
    messages = _registry.get_prompt_messages(name, variables)
    return {
        "messages": messages,
        "version": prompt_meta.get("version", "unknown"),
        "description": prompt_meta.get("description", ""),
    }


async def tool_list_prompts() -> list[dict[str, str]]:
    """
    MCP Tool: List all available prompts.

    Returns:
        List of {name, version, description}
    """
    return _registry.list_prompts()


async def tool_get_config(key: str) -> Any:
    """
    MCP Tool: Get a configuration value by dot-notation key.

    Args:
        key: Config key (e.g., "retrieval.top_k", "llm.model")

    Returns:
        Config value
    """
    cfg = get_config()
    parts = key.split(".")

    # Map top-level keys to config attributes
    attr_map = {
        "retrieval": cfg.retrieval,
        "llm": cfg.llm,
        "embeddings": cfg.embeddings,
        "reranker": cfg.reranker,
        "chunking": cfg.chunking,
        "app": cfg.app,
    }

    if len(parts) == 1:
        return attr_map.get(parts[0])
    elif len(parts) == 2:
        section = attr_map.get(parts[0], {})
        return section.get(parts[1]) if isinstance(section, dict) else None

    return None


async def tool_reload_prompts() -> dict[str, str]:
    """
    MCP Tool: Reload prompts from disk (hot reload without restart).

    Returns:
        {status: "ok", message: "..."}
    """
    _registry.reload()
    return {"status": "ok", "message": f"Reloaded {len(_registry.list_prompts())} prompts"}


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOL_REGISTRY: dict[str, Any] = {
    "get_prompt": tool_get_prompt,
    "list_prompts": tool_list_prompts,
    "get_config": tool_get_config,
    "reload_prompts": tool_reload_prompts,
}


async def dispatch_tool(tool_name: str, args: dict[str, Any]) -> Any:
    """Dispatch a tool call by name with args."""
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: '{tool_name}'. Available: {list(TOOL_REGISTRY.keys())}")

    handler = TOOL_REGISTRY[tool_name]
    return await handler(**args)
