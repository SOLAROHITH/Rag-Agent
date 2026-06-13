"""
Langfuse client singleton for observability.
"""
from __future__ import annotations

from functools import lru_cache

from langfuse import Langfuse

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_langfuse_client() -> Langfuse | None:
    """
    Returns a Langfuse client singleton.
    Returns None if keys are not configured (graceful degradation).
    """
    cfg = get_config()

    if not cfg.langfuse_public_key or not cfg.langfuse_secret_key:
        logger.warning("Langfuse keys not configured — tracing disabled")
        return None

    try:
        client = Langfuse(
            public_key=cfg.langfuse_public_key,
            secret_key=cfg.langfuse_secret_key,
            host=cfg.langfuse_host,
        )
        logger.info("Langfuse client initialized", )
        return client
    except Exception as e:
        logger.error(f"Failed to initialize Langfuse: {e}")
        return None
