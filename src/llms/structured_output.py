"""
Structured output parser using OpenAI JSON mode.
Ensures type-safe agent outputs via Pydantic models.
"""
from __future__ import annotations

import json
from typing import Any, TypeVar, Type

from pydantic import BaseModel

from src.llms.provider import LLMProvider
from src.utils.config import get_config
from src.utils.helpers import extract_json_from_text
from src.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class StructuredOutputParser:
    """
    Parses LLM outputs into structured Pydantic models.

    Uses OpenAI's JSON response format when available,
    with regex-based JSON extraction as fallback.

    Usage:
        parser = StructuredOutputParser()
        result = await parser.parse(
            messages=[...],
            output_model=MyPydanticModel,
        )
    """

    def __init__(self) -> None:
        self._llm = LLMProvider()

    async def parse(
        self,
        messages: list[dict[str, str]],
        output_model: Type[T],
        temperature: float = 0.0,
    ) -> T:
        """
        Call LLM with JSON mode and parse into output_model.

        Args:
            messages: Chat messages list
            output_model: Pydantic model class to parse into
            temperature: LLM temperature (0.0 for deterministic JSON)

        Returns:
            Instance of output_model

        Raises:
            ValueError: if response cannot be parsed into output_model
        """
        cfg = get_config()
        is_ollama = cfg.llm.get("provider", "openai") == "ollama"

        raw = await self._llm.complete(
            messages=messages,
            temperature=temperature,
            # Skip JSON mode for Ollama — extract from text instead
            response_format=None if is_ollama else {"type": "json_object"},
        )

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: try to extract JSON from text
            try:
                json_str = extract_json_from_text(raw)
                data = json.loads(json_str)
            except (ValueError, json.JSONDecodeError) as e:
                logger.error(f"Failed to parse JSON from LLM response: {raw[:200]}")
                raise ValueError(f"LLM did not return valid JSON: {e}") from e

        try:
            return output_model.model_validate(data)
        except Exception as e:
            logger.error(f"Failed to validate {output_model.__name__}: {data}")
            raise ValueError(f"Response doesn't match {output_model.__name__}: {e}") from e

    async def parse_raw_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Parse LLM response as raw dict without Pydantic validation."""
        raw = await self._llm.complete(
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            json_str = extract_json_from_text(raw)
            return json.loads(json_str)
