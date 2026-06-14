"""
Prompt builder — loads templates from prompts.toml and renders with variables.
"""
from __future__ import annotations

import re
from typing import Any

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PromptBuilder:
    """
    Builds chat messages from versioned prompt templates in prompts.toml.

    Template syntax uses {variable_name} placeholders.

    Usage:
        builder = PromptBuilder()
        messages = builder.build(
            prompt_key="answer_agent_v1",
            variables={"query": "...", "context": "...", "citations": "..."}
        )
        # Returns: [{"role": "system", ...}, {"role": "user", ...}]
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._prompts = cfg.prompts

    def build(
        self,
        prompt_key: str,
        variables: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        """
        Build chat messages from a named prompt template.

        Args:
            prompt_key: Key in prompts.toml (e.g., "answer_agent_v1")
            variables: Dict of variables to substitute in the template

        Returns:
            List of chat message dicts [{"role": "system/user", "content": "..."}]
        """
        variables = variables or {}
        template = self._prompts.get(prompt_key)

        if not template:
            raise KeyError(f"Prompt '{prompt_key}' not found in prompts.toml")

        messages = []

        if system_template := template.get("system"):
            system_content = self._render(system_template, variables)
            messages.append({"role": "system", "content": system_content})

        if user_template := template.get("user"):
            user_content = self._render(user_template, variables)
            messages.append({"role": "user", "content": user_content})

        return messages

    def get_system_prompt(self, prompt_key: str, variables: dict[str, Any] | None = None) -> str:
        """Get only the system prompt content."""
        messages = self.build(prompt_key, variables)
        for msg in messages:
            if msg["role"] == "system":
                return msg["content"]
        return ""

    def list_available(self) -> list[dict[str, str]]:
        """List all available prompts with their version and description."""
        return [
            {
                "key": key,
                "version": data.get("version", "unknown"),
                "description": data.get("description", ""),
            }
            for key, data in self._prompts.items()
        ]

    @staticmethod
    def _render(template: str, variables: dict[str, Any]) -> str:
        """Simple {variable} substitution."""
        def replace(match: re.Match) -> str:
            key = match.group(1)
            value = variables.get(key)
            if value is None:
                return match.group(0)  # Leave unresolved placeholders as-is
            return str(value)

        return re.sub(r"\{(\w+)\}", replace, template)
