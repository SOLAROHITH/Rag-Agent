"""
LLM provider — supports OpenAI (cloud) and Ollama (local).
Provider is selected via configs/models.toml [llm] provider field.
"""
from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from openai import AsyncOpenAI

from src.utils.config import get_config
from src.utils.helpers import with_retry
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LLMProvider:
    """
    Async LLM wrapper supporting OpenAI and Ollama backends.

    Ollama exposes an OpenAI-compatible API at http://localhost:11434/v1
    so we reuse the same AsyncOpenAI client — just with a different base_url.

    Config (models.toml):
        [llm]
        provider = "ollama"          # or "openai"
        model = "qwen3.6:latest"
        ollama_base_url = "http://localhost:11434/v1"

    Usage:
        llm = LLMProvider()
        response = await llm.complete(messages=[...])
        async for token in llm.stream(messages=[...]): ...
    """

    def __init__(self, model_override: str | None = None) -> None:
        cfg = get_config()
        llm_cfg = cfg.llm
        self._provider = llm_cfg.get("provider", "openai")
        self._model = model_override or llm_cfg.get("model", "gpt-4.1")
        self._temperature = llm_cfg.get("temperature", 0.1)
        self._max_tokens = llm_cfg.get("max_tokens", 2048)
        self._client: AsyncOpenAI | None = None  # Lazy-initialized
        self._cfg = cfg

    @property
    def client(self) -> AsyncOpenAI:
        """Lazy-initialize client based on provider."""
        if self._client is None:
            if self._provider == "ollama":
                base_url = self._cfg.llm.get("ollama_base_url", "http://localhost:11434/v1")
                self._client = AsyncOpenAI(
                    api_key="ollama",   # Ollama ignores the key but client requires non-empty
                    base_url=base_url,
                )
                logger.info(f"LLM: Ollama @ {base_url} model={self._model}")
            else:
                self._client = AsyncOpenAI(api_key=self._cfg.openai_api_key)
                logger.info(f"LLM: OpenAI model={self._model}")
        return self._client

    @with_retry(max_attempts=3, min_wait=1.0, max_wait=15.0)
    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, str] | None = None,
    ) -> str:
        """Non-streaming completion. Returns the response text."""
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self._temperature,
            "max_tokens": max_tokens or self._max_tokens,
        }

        # Ollama doesn't support response_format for all models — skip if local
        if response_format and self._provider != "ollama":
            kwargs["response_format"] = response_format

        response = await self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""

        usage = response.usage
        if usage:
            logger.info(
                f"LLM complete — model={self._model}, "
                f"in={usage.prompt_tokens} out={usage.completion_tokens} tokens"
            )
        return content

    async def stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """Streaming completion — yields text tokens as they arrive."""
        response = await self.client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature if temperature is not None else self._temperature,
            max_tokens=max_tokens or self._max_tokens,
            stream=True,
        )

        async for chunk in response:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield delta.content

    def for_routing(self) -> "LLMProvider":
        """Return a configured LLM instance for routing (same provider, router model)."""
        cfg = get_config()
        router_model = cfg.router.get("model", self._model)
        return LLMProvider(model_override=router_model)
