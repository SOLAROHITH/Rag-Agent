"""
Shared utility helpers: text cleaning, retry logic, token estimation, async helpers.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from functools import wraps
from typing import Any, TypeVar

from tenacity import retry, stop_after_attempt, wait_exponential

F = TypeVar("F", bound=Callable[..., Any])


# ── Text Utilities ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Remove excessive whitespace and normalize line endings."""
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def truncate_text(text: str, max_chars: int = 4000) -> str:
    """Truncate text to max_chars, preserving word boundaries."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    return truncated[:last_space] + "..." if last_space > 0 else truncated + "..."


def estimate_tokens(text: str) -> int:
    """Rough token count estimate: ~4 chars per token for English text."""
    return max(1, len(text) // 4)


def extract_json_from_text(text: str) -> str:
    """Extract the first JSON object from a text string."""
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        return match.group(0)
    raise ValueError(f"No JSON object found in: {text[:200]}")


def build_context_string(docs: list[dict[str, Any]]) -> str:
    """Format retrieved documents into a context string for prompts."""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("metadata", {}).get("source", "unknown")
        page = doc.get("metadata", {}).get("page", "")
        page_str = f", Page {page}" if page else ""
        parts.append(f"[{i}] Source: {source}{page_str}\n{doc.get('content', '')}")
    return "\n\n---\n\n".join(parts)


def build_citations_list(docs: list[dict[str, Any]]) -> list[str]:
    """Extract citation strings from retrieved documents."""
    citations = []
    seen = set()
    for doc in docs:
        meta = doc.get("metadata", {})
        source = meta.get("source", "unknown")
        page = meta.get("page", "")
        citation = f"{source}, Page {page}" if page else source
        if citation not in seen:
            citations.append(citation)
            seen.add(citation)
    return citations


# ── ID / Hash Utilities ───────────────────────────────────────────────────────

def generate_trace_id() -> str:
    return str(uuid.uuid4())


def hash_content(content: str) -> str:
    """SHA-256 hash for deduplication."""
    return hashlib.sha256(content.encode()).hexdigest()


# ── Retry Decorator ───────────────────────────────────────────────────────────

def with_retry(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 10.0,
) -> Callable[[F], F]:
    """Decorator for retrying functions on transient failures."""
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
        reraise=True,
    )


# ── Async Utilities ───────────────────────────────────────────────────────────

async def run_in_executor(func: Callable[..., Any], *args: Any) -> Any:
    """Run a sync function in the default thread pool executor."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, func, *args)


async def async_chunks(
    items: list[Any], chunk_size: int
) -> AsyncGenerator[list[Any], None]:
    """Yield successive chunks from a list asynchronously."""
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]
        await asyncio.sleep(0)  # Yield control to event loop


# ── Timing ───────────────────────────────────────────────────────────────────

class Timer:
    """Simple context manager for measuring execution time."""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
