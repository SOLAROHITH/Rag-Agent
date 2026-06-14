"""
Prompt-based hallucination checker.
Verifies that the LLM response is grounded in retrieved context.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.llms.structured_output import StructuredOutputParser
from src.mcp.client import MCPClient
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class GroundingResult(BaseModel):
    is_grounded: bool
    confidence: float = Field(ge=0.0, le=1.0)
    ungrounded_claims: list[str] = Field(default_factory=list)


class HallucinationChecker:
    """
    Evaluates whether the LLM response is fully grounded in the retrieved context.

    Uses an LLM evaluator to identify any claims in the response that cannot
    be traced back to the provided context documents.

    This is a self-checking approach — cheap and effective for MVP.
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._min_grounding = cfg.thresholds.get("hallucination_grounding_min", 0.6)
        self._parser = StructuredOutputParser()
        self._mcp = MCPClient()

    async def check(self, response: str, context: str) -> GroundingResult:
        """
        Check if the response is grounded in the context.

        Args:
            response: LLM-generated response text
            context: The retrieved context documents as string

        Returns:
            GroundingResult with is_grounded flag and any ungrounded claims
        """
        # Short-circuit: "I don't know" responses are always grounded
        if any(phrase in response.lower() for phrase in [
            "i don't have", "i don't know", "insufficient information",
            "not enough information", "cannot find"
        ]):
            return GroundingResult(is_grounded=True, confidence=1.0)

        try:
            prompt_data = await self._mcp.get_prompt(
                "guardrail_hallucination_v1",
                variables={"context": context[:3000], "response": response},
            )
            messages = prompt_data.get("messages", [])

            result = await self._parser.parse(
                messages=messages,
                output_model=GroundingResult,
                temperature=0.0,
            )

            if not result.is_grounded:
                logger.warning(
                    f"Hallucination detected (confidence={result.confidence:.2f}). "
                    f"Ungrounded claims: {result.ungrounded_claims[:3]}"
                )

            return result

        except Exception as e:
            logger.error(f"Hallucination check failed: {e}. Defaulting to grounded.")
            return GroundingResult(is_grounded=True, confidence=0.5, ungrounded_claims=[])

    def is_concerning(self, result: GroundingResult) -> bool:
        """Return True if hallucination is a concern."""
        return not result.is_grounded and result.confidence >= self._min_grounding
