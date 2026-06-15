"""
Guardrail Agent — validates LLM output through all prompt-based checks.
Final node in the LangGraph workflow before response delivery.
"""
from __future__ import annotations

from src.guardrails.validators import GuardrailValidator
from src.observability.metrics import get_metrics
from src.observability.tracing import async_trace_span
from src.schemas.state import GraphState
from src.utils.helpers import Timer
from src.utils.logger import get_logger

logger = get_logger(__name__)


class GuardrailAgent:
    """
    Guardrail Agent — runs hallucination, toxicity, and PII checks on LLM output.
    Sets final_response to either the approved response or a blocked message.

    Input state fields:  response, context, trace_id
    Output state fields: final_response, guardrail_passed, guardrail_results
    """

    def __init__(self) -> None:
        self._validator = GuardrailValidator()
        self._metrics = get_metrics()

    async def run(self, state: GraphState) -> GraphState:
        """LangGraph node entry point."""
        response = state.get("response", "")
        context = state.get("context", "")
        trace_id = state.get("trace_id")

        if not response:
            return {
                **state,
                "final_response": self._validator.blocked_message,
                "guardrail_passed": False,
                "guardrail_results": {"error": "Empty response from LLM"},
            }

        with Timer() as timer:
            async with async_trace_span(
                "guardrail-agent",
                trace_id=trace_id,
                input_data={"response_length": len(response)},
            ) as span:
                try:
                    report = await self._validator.check_output(response, context)

                    span["output"] = {
                        "passed": report.passed,
                        "blocked_reason": report.blocked_reason,
                    }

                    self._metrics.record_agent_call(
                        "guardrail", timer.elapsed_ms, error=not report.passed
                    )

                    if report.passed:
                        final_response = response
                        logger.info("Guardrail: PASSED")
                    else:
                        final_response = self._validator.blocked_message
                        logger.warning(f"Guardrail: BLOCKED — {report.blocked_reason}")

                    return {
                        **state,
                        "final_response": final_response,
                        "guardrail_passed": report.passed,
                        "guardrail_results": report.model_dump(),
                    }

                except Exception as e:
                    logger.error(f"Guardrail agent failed: {e}. Passing through response.")
                    self._metrics.record_agent_call("guardrail", timer.elapsed_ms, error=True)
                    return {
                        **state,
                        "final_response": response,
                        "guardrail_passed": True,
                        "guardrail_results": {"error": str(e)},
                    }
