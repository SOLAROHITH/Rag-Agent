"""
Unified config loader — merges TOML files + environment variables into typed Pydantic models.
All other modules should import config from here.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import tomli
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── helpers ──────────────────────────────────────────────────────────────────

def _load_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomli.load(f)


def _get_configs_dir() -> Path:
    """Resolve the configs/ directory relative to the project root."""
    # Walk up from this file until we find pyproject.toml
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent / "configs"
    return Path("configs")


# ── Pydantic settings ─────────────────────────────────────────────────────────

class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="allow")

    # ── From .env ──
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    cohere_api_key: str = Field(default="", alias="COHERE_API_KEY")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", alias="LANGFUSE_HOST")
    mcp_server_host: str = Field(default="localhost", alias="MCP_SERVER_HOST")
    mcp_server_port: int = Field(default=8001, alias="MCP_SERVER_PORT")

    # ── From TOML (populated after init) ──
    app: dict[str, Any] = Field(default_factory=dict)
    server: dict[str, Any] = Field(default_factory=dict)
    uploads: dict[str, Any] = Field(default_factory=dict)
    llm: dict[str, Any] = Field(default_factory=dict)
    embeddings: dict[str, Any] = Field(default_factory=dict)
    reranker: dict[str, Any] = Field(default_factory=dict)
    router: dict[str, Any] = Field(default_factory=dict)
    local_mode: dict[str, Any] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    chunking: dict[str, Any] = Field(default_factory=dict)
    qdrant: dict[str, Any] = Field(default_factory=dict)
    prompts: dict[str, Any] = Field(default_factory=dict)
    thresholds: dict[str, Any] = Field(default_factory=dict)
    guardrail_behavior: dict[str, Any] = Field(default_factory=dict)

    # ── Convenience properties ──
    @property
    def mcp_base_url(self) -> str:
        return f"http://{self.mcp_server_host}:{self.mcp_server_port}"

    @property
    def qdrant_collection(self) -> str:
        return self.qdrant.get("collection_name", "rag_documents")


def _build_config() -> AppConfig:
    configs_dir = _get_configs_dir()

    app_toml = _load_toml(configs_dir / "app.toml")
    models_toml = _load_toml(configs_dir / "models.toml")
    retrieval_toml = _load_toml(configs_dir / "retrieval.toml")
    prompts_toml = _load_toml(configs_dir / "prompts.toml")
    guardrails_toml = _load_toml(configs_dir / "guardrails.toml")

    cfg = AppConfig()

    # Merge TOML data into config fields
    cfg.app = app_toml.get("app", {})
    cfg.server = app_toml.get("server", {})
    cfg.uploads = app_toml.get("uploads", {})

    cfg.llm = models_toml.get("llm", {})
    cfg.embeddings = models_toml.get("embeddings", {})
    cfg.reranker = models_toml.get("reranker", {})
    cfg.router = models_toml.get("router", {})
    cfg.local_mode = models_toml.get("local_mode", {})

    cfg.retrieval = retrieval_toml.get("retrieval", {})
    cfg.chunking = retrieval_toml.get("chunking", {})
    cfg.qdrant = retrieval_toml.get("qdrant", {})

    cfg.prompts = prompts_toml.get("prompts", {})

    cfg.thresholds = guardrails_toml.get("thresholds", {})
    cfg.guardrail_behavior = guardrails_toml.get("behavior", {})

    return cfg


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Singleton config accessor. Safe to call from anywhere."""
    return _build_config()
