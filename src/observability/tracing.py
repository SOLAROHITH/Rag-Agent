"""
Tracing decorators and context managers for Langfuse observability.
Every agent wraps its execution in a trace span.
"""
from __future__ import annotations

import functools
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncGenerator, Generator, TypeVar

from src.observability.langfuse import get_langfuse_client
from src.utils.logger import get_logger

logger = get_logger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


# ── Sync context manager ──────────────────────────────────────────────────────

@contextmanager
def trace_span(
    name: str,
    trace_id: str | None = None,
    input_data: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Generator[dict[str, Any], None, None]:
    """
    Context manager that wraps a code block in a Langfuse span.

    Usage:
        with trace_span("retrieval-agent", trace_id=tid, input_data={"query": q}) as span:
            result = do_work()
            span["output"] = result
    """
    lf = get_langfuse_client()
    span_ctx: dict[str, Any] = {"output": None, "error": None}
    start = time.perf_counter()

    generation = None
    if lf and trace_id:
        try:
            generation = lf.generation(
                trace_id=trace_id,
                name=name,
                input=input_data or {},
                metadata=metadata or {},
            )
        except Exception as e:
            logger.debug(f"Langfuse span init failed: {e}")

    try:
        yield span_ctx
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(f"[TRACE] {name} completed in {elapsed_ms:.1f}ms")

        if generation:
            try:
                generation.end(output=span_ctx.get("output"), metadata={"latency_ms": elapsed_ms})
            except Exception:
                pass

    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        span_ctx["error"] = str(exc)
        logger.error(f"[TRACE] {name} failed after {elapsed_ms:.1f}ms: {exc}")

        if generation:
            try:
                generation.end(
                    output={"error": str(exc)},
                    level="ERROR",
                    status_message=str(exc),
                )
            except Exception:
                pass
        raise


# ── Async context manager ─────────────────────────────────────────────────────

@asynccontextmanager
async def async_trace_span(
    name: str,
    trace_id: str | None = None,
    input_data: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Async version of trace_span."""
    lf = get_langfuse_client()
    span_ctx: dict[str, Any] = {"output": None, "error": None}
    start = time.perf_counter()

    generation = None
    if lf and trace_id:
        try:
            generation = lf.generation(
                trace_id=trace_id,
                name=name,
                input=input_data or {},
                metadata=metadata or {},
            )
        except Exception as e:
            logger.debug(f"Langfuse async span init failed: {e}")

    try:
        yield span_ctx
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(f"[TRACE] {name} completed in {elapsed_ms:.1f}ms")

        if generation:
            try:
                generation.end(output=span_ctx.get("output"), metadata={"latency_ms": elapsed_ms})
            except Exception:
                pass

    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        span_ctx["error"] = str(exc)
        logger.error(f"[TRACE] {name} failed after {elapsed_ms:.1f}ms: {exc}")

        if generation:
            try:
                generation.end(output={"error": str(exc)}, level="ERROR", status_message=str(exc))
            except Exception:
                pass
        raise


# ── Trace root (for creating a new Langfuse trace) ────────────────────────────

def create_trace(
    name: str,
    user_id: str | None = None,
    session_id: str | None = None,
    input_data: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> str | None:
    """
    Creates a root Langfuse trace and returns the trace_id.
    Returns None if Langfuse is not configured.
    """
    lf = get_langfuse_client()
    if not lf:
        return trace_id  # Return passed-in ID or None

    try:
        trace = lf.trace(
            id=trace_id,
            name=name,
            user_id=user_id,
            session_id=session_id,
            input=input_data or {},
        )
        return trace.id
    except Exception as e:
        logger.debug(f"Failed to create Langfuse trace: {e}")
        return trace_id
