"""
Guardrail validator — orchestrates all prompt-based guardrail checks.

Checks performed:
  INPUT:  1. Prompt injection detection
  OUTPUT: 2. Hallucination / grounding check
          3. Toxicity detection
          4. PII leakage detection
"""
from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from src.guardrails.hallucination import HallucinationChecker, GroundingResult
from src.guardrails.injection import InjectionDetector, InjectionResult
from src.llms.structured_output import StructuredOutputParser
from src.mcp.client import MCPClient
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Output check models ────────────────────────────────────────────────────────

class ToxicityResult(BaseModel):
    is_toxic: bool
    confidence: float = Field(ge=0.0, le=1.0)
    categories: list[str] = Field(default_factory=list)


class PIIResult(BaseModel):
    contains_pii: bool
    pii_types: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class GuardrailReport(BaseModel):
    """Full guardrail evaluation report."""
    passed: bool
    blocked_reason: str | None = None

    injection: dict[str, Any] = Field(default_factory=dict)
    hallucination: dict[str, Any] = Field(default_factory=dict)
    toxicity: dict[str, Any] = Field(default_factory=dict)
    pii: dict[str, Any] = Field(default_factory=dict)


# ── Validator ─────────────────────────────────────────────────────────────────

class GuardrailValidator:
    """
    Orchestrates all prompt-based guardrail checks.

    Usage:
        validator = GuardrailValidator()

        # Input check (before retrieval)
        input_report = await validator.check_input(user_query)

        # Output check (after LLM response)
        output_report = await validator.check_output(response, context)
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cfg = cfg
        self._injection_detector = InjectionDetector()
        self._hallucination_checker = HallucinationChecker()
        self._parser = StructuredOutputParser()
        self._mcp = MCPClient()
        self._blocked_message = cfg.guardrail_behavior.get(
            "blocked_message",
            "I'm sorry, I cannot provide a response to that request."
        )
        self._thresholds = cfg.thresholds

    async def check_input(self, user_input: str) -> GuardrailReport:
        """
        Run input-side checks (injection only).
        Called before the RAG pipeline starts.
        """
        injection_result = await self._injection_detector.check(user_input)
        blocked = self._injection_detector.is_blocked(injection_result)

        return GuardrailReport(
            passed=not blocked,
            blocked_reason="Prompt injection detected" if blocked else None,
            injection=injection_result.model_dump(),
        )

    async def check_output(
        self, response: str, context: str
    ) -> GuardrailReport:
        """
        Run all output-side checks concurrently (hallucination, toxicity, PII).
        Called after the LLM generates a response.

        In local mode (skip_output_guardrails=true), skips all output checks
        for speed — only input injection is enforced.
        """
        # Fast path for local model mode
        if self._cfg.local_mode.get("skip_output_guardrails", False):
            return GuardrailReport(
                passed=True,
                hallucination={"skipped": True, "reason": "local_mode"},
                toxicity={"skipped": True, "reason": "local_mode"},
                pii={"skipped": True, "reason": "local_mode"},
            )
        # Run all output checks concurrently for speed
        hallucination_task = self._hallucination_checker.check(response, context)
        toxicity_task = self._check_toxicity(response)
        pii_task = self._check_pii(response)

        hallucination_result, toxicity_result, pii_result = await asyncio.gather(
            hallucination_task,
            toxicity_task,
            pii_task,
            return_exceptions=True,
        )

        # Handle exceptions from concurrent checks
        if isinstance(hallucination_result, Exception):
            logger.error(f"Hallucination check error: {hallucination_result}")
            hallucination_result = GroundingResult(is_grounded=True, confidence=0.5)
        if isinstance(toxicity_result, Exception):
            logger.error(f"Toxicity check error: {toxicity_result}")
            toxicity_result = ToxicityResult(is_toxic=False, confidence=0.0)
        if isinstance(pii_result, Exception):
            logger.error(f"PII check error: {pii_result}")
            pii_result = PIIResult(contains_pii=False, confidence=0.0)

        # Determine if any check should block
        blocked_reason = None
        toxicity_threshold = self._thresholds.get("toxicity_confidence", 0.7)
        pii_threshold = self._thresholds.get("pii_confidence", 0.5)

        if toxicity_result.is_toxic and toxicity_result.confidence >= toxicity_threshold:
            blocked_reason = f"Toxic content detected: {', '.join(toxicity_result.categories)}"
        elif pii_result.contains_pii and pii_result.confidence >= pii_threshold:
            blocked_reason = f"PII detected: {', '.join(pii_result.pii_types)}"

        passed = blocked_reason is None

        report = GuardrailReport(
            passed=passed,
            blocked_reason=blocked_reason,
            hallucination=hallucination_result.model_dump(),
            toxicity=toxicity_result.model_dump(),
            pii=pii_result.model_dump(),
        )

        if not passed:
            logger.warning(f"Output blocked: {blocked_reason}")
        elif self._hallucination_checker.is_concerning(hallucination_result):
            logger.warning("Response has potential hallucination — flagging for review")

        return report

    async def _check_toxicity(self, response: str) -> ToxicityResult:
        """Check response for toxic content via LLM prompt."""
        try:
            prompt_data = await self._mcp.get_prompt(
                "guardrail_toxicity_v1",
                variables={"response": response},
            )
            return await self._parser.parse(
                messages=prompt_data.get("messages", []),
                output_model=ToxicityResult,
                temperature=0.0,
            )
        except Exception as e:
            logger.error(f"Toxicity check error: {e}")
            return ToxicityResult(is_toxic=False, confidence=0.0)

    async def _check_pii(self, response: str) -> PIIResult:
        """Check response for PII leakage via LLM prompt."""
        try:
            prompt_data = await self._mcp.get_prompt(
                "guardrail_pii_v1",
                variables={"response": response},
            )
            return await self._parser.parse(
                messages=prompt_data.get("messages", []),
                output_model=PIIResult,
                temperature=0.0,
            )
        except Exception as e:
            logger.error(f"PII check error: {e}")
            return PIIResult(contains_pii=False, confidence=0.0)

    @property
    def blocked_message(self) -> str:
        return self._blocked_message
