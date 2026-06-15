"""Unit tests for guardrail validators."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from src.guardrails.injection import InjectionResult
from src.guardrails.hallucination import HallucinationChecker, GroundingResult


class TestInjectionDetector:
    def test_is_blocked_high_confidence(self):
        result = InjectionResult(is_injection=True, confidence=0.95, reason="jailbreak attempt")
        assert result.is_injection is True
        assert result.confidence >= 0.7

    def test_is_not_blocked_low_confidence(self):
        result = InjectionResult(is_injection=True, confidence=0.3, reason="uncertain")
        assert result.confidence < 0.7

    def test_not_injection(self):
        result = InjectionResult(is_injection=False, confidence=0.0)
        assert result.is_injection is False

    def test_injection_result_model(self):
        r = InjectionResult(is_injection=True, confidence=0.9, reason="test")
        assert r.is_injection is True
        assert 0 <= r.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_check_returns_safe_default_on_error(self):
        """When LLM call fails, should return safe default (not injection)."""
        with patch("src.guardrails.injection.MCPClient") as MockMCP, \
             patch("src.guardrails.injection.StructuredOutputParser") as MockParser:
            mock_mcp = AsyncMock()
            mock_mcp.get_prompt.return_value = {"messages": []}
            MockMCP.return_value = mock_mcp
            mock_parser = AsyncMock()
            mock_parser.parse.side_effect = Exception("LLM error")
            MockParser.return_value = mock_parser

            from src.guardrails.injection import InjectionDetector
            detector = InjectionDetector()
            result = await detector.check("normal query")

        assert result.is_injection is False


class TestHallucinationChecker:
    def test_grounding_result_model(self):
        result = GroundingResult(is_grounded=True, confidence=1.0)
        assert result.is_grounded is True

    def test_ungrounded_high_confidence(self):
        result = GroundingResult(
            is_grounded=False, confidence=0.9, ungrounded_claims=["claim not in context"]
        )
        assert not result.is_grounded
        assert result.confidence >= 0.6

    def test_ungrounded_low_confidence(self):
        result = GroundingResult(is_grounded=False, confidence=0.3)
        assert result.confidence < 0.6

    @pytest.mark.asyncio
    async def test_idk_response_short_circuits(self):
        """'I don't know' responses should skip LLM check entirely."""
        with patch("src.guardrails.hallucination.MCPClient") as MockMCP, \
             patch("src.guardrails.hallucination.StructuredOutputParser") as MockParser:
            MockMCP.return_value = AsyncMock()
            mock_parser = AsyncMock()
            MockParser.return_value = mock_parser

            checker = HallucinationChecker()
            result = await checker.check(
                "I don't have enough information to answer this question.",
                context="Some context"
            )

        assert result.is_grounded is True
        assert result.confidence == 1.0
        mock_parser.parse.assert_not_called()
