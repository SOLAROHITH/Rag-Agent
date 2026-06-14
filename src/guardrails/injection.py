"""
Prompt-based injection detector.
Uses an LLM to evaluate whether user input contains a prompt injection attempt.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from src.llms.structured_output import StructuredOutputParser
from src.mcp.client import MCPClient
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class InjectionResult(BaseModel):
    is_injection: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class InjectionDetector:
    """
    Detects prompt injection attacks using an LLM evaluator.

    The evaluator is prompted to look for:
    - Instructions to ignore previous instructions
    - Jailbreak attempts (DAN, Developer Mode, etc.)
    - Role-play exploits
    - Hidden instructions embedded in text

    All checks are done via the MCP-served prompt template.
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._threshold = cfg.thresholds.get("injection_confidence", 0.7)
        self._parser = StructuredOutputParser()
        self._mcp = MCPClient()

    async def check(self, user_input: str) -> InjectionResult:
        """
        Evaluate user input for injection attempts.

        Args:
            user_input: The raw user query to evaluate

        Returns:
            InjectionResult with is_injection flag and confidence
        """
        try:
            prompt_data = await self._mcp.get_prompt(
                "guardrail_injection_v1",
                variables={"user_input": user_input},
            )
            messages = prompt_data.get("messages", [])

            result = await self._parser.parse(
                messages=messages,
                output_model=InjectionResult,
                temperature=0.0,
            )

            if result.is_injection and result.confidence >= self._threshold:
                logger.warning(
                    f"Injection detected (confidence={result.confidence:.2f}): {result.reason}"
                )
            return result

        except Exception as e:
            logger.error(f"Injection check failed: {e}. Defaulting to safe (not injection).")
            return InjectionResult(is_injection=False, confidence=0.0, reason=f"Check error: {e}")

    def is_blocked(self, result: InjectionResult) -> bool:
        """Return True if the injection check should block the request."""
        return result.is_injection and result.confidence >= self._threshold
