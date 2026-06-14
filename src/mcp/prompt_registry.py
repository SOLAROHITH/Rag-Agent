"""
MCP Prompt Registry — serves versioned prompts from prompts.toml via MCP protocol.
"""
from __future__ import annotations

from typing import Any

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PromptRegistry:
    """
    Centralized prompt registry backed by configs/prompts.toml.

    Provides versioned prompt retrieval for all agents.
    The MCP server exposes this registry as a tool.

    Usage:
        registry = PromptRegistry()
        prompt = registry.get_prompt("answer_agent_v1")
        all_prompts = registry.list_prompts()
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._prompts: dict[str, Any] = cfg.prompts

    def get_prompt(self, name: str) -> dict[str, Any]:
        """
        Retrieve a prompt template by name.

        Args:
            name: Prompt key (e.g., "answer_agent_v1")

        Returns:
            Dict with keys: version, description, system, user

        Raises:
            KeyError: if prompt not found
        """
        if name not in self._prompts:
            available = list(self._prompts.keys())
            raise KeyError(f"Prompt '{name}' not found. Available: {available}")

        prompt = self._prompts[name]
        logger.info(f"Serving prompt: {name} (v{prompt.get('version', '?')})")
        return prompt

    def get_prompt_messages(
        self, name: str, variables: dict[str, Any] | None = None
    ) -> list[dict[str, str]]:
        """
        Get rendered chat messages for a prompt template.

        Args:
            name: Prompt key
            variables: Template variables to substitute

        Returns:
            List of {role, content} message dicts
        """
        import re

        variables = variables or {}
        prompt = self.get_prompt(name)
        messages = []

        def render(template: str) -> str:
            def replace(match: re.Match) -> str:
                key = match.group(1)
                return str(variables.get(key, match.group(0)))
            return re.sub(r"\{(\w+)\}", replace, template)

        if system := prompt.get("system"):
            messages.append({"role": "system", "content": render(system)})
        if user := prompt.get("user"):
            messages.append({"role": "user", "content": render(user)})

        return messages

    def list_prompts(self) -> list[dict[str, str]]:
        """List all available prompts with metadata."""
        return [
            {
                "name": key,
                "version": data.get("version", "unknown"),
                "description": data.get("description", ""),
            }
            for key, data in self._prompts.items()
        ]

    def reload(self) -> None:
        """Reload prompts from TOML (clears the config cache)."""
        from src.utils.config import get_config
        get_config.cache_clear()  # type: ignore
        cfg = get_config()
        self._prompts = cfg.prompts
        logger.info(f"Reloaded {len(self._prompts)} prompts from config")
