"""
Structured logger using Python's standard logging.
Outputs JSON-formatted lines in production, human-readable in development.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class _JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        log_obj: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        if hasattr(record, "extra"):
            log_obj.update(record.extra)
        return json.dumps(log_obj)


class _HumanFormatter(logging.Formatter):
    COLORS = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[35m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        ts = datetime.now().strftime("%H:%M:%S")
        return f"{color}[{ts}] {record.levelname:<8}{self.RESET} {record.name}: {record.getMessage()}"


def _get_formatter(env: str) -> logging.Formatter:
    if env == "production":
        return _JsonFormatter()
    return _HumanFormatter()


def get_logger(name: str, level: str = "INFO", env: str = "development") -> logging.Logger:
    """
    Returns a configured logger.

    Usage:
        from src.utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Agent started", extra={"agent": "retrieval", "query": query})
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # Already configured

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_get_formatter(env))
    logger.addHandler(handler)
    logger.propagate = False

    return logger


def setup_root_logger(level: str = "INFO", env: str = "development") -> None:
    """Call once at application startup to configure the root logger."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_get_formatter(env))
        root.addHandler(handler)
