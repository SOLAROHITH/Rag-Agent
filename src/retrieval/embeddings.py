"""
Embedding provider — supports OpenAI (cloud) and local sentence-transformers.
Provider is selected via configs/models.toml [embeddings] provider field.
"""
from __future__ import annotations

import asyncio
from typing import Any

from src.utils.config import get_config
from src.utils.helpers import async_chunks, with_retry
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Local (sentence-transformers) ─────────────────────────────────────────────

class _LocalEmbedder:
    """
    Local embedding using sentence-transformers.
    Model is downloaded once and cached in ~/.cache/huggingface/
    """

    def __init__(self, model_name: str, batch_size: int) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = None  # Lazy-loaded

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for local embeddings. "
                    "Run: uv pip install --python .venv\\Scripts\\python.exe sentence-transformers"
                )
            logger.info(f"Loading local embedding model: {self._model_name}")
            self._model = SentenceTransformer(self._model_name)
            logger.info(f"Local embedding model ready ({self._model_name})")
        return self._model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Run embedding in a thread pool to avoid blocking the event loop."""
        def _sync_embed(batch: list[str]) -> list[list[float]]:
            model = self._load_model()
            vecs = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            return vecs.tolist()

        all_embeddings: list[list[float]] = []
        loop = asyncio.get_event_loop()

        batch_num = 0
        async for batch in async_chunks(texts, self._batch_size):
            batch_num += 1
            logger.info(f"Local embedding batch {batch_num} ({len(batch)} texts)")
            embeddings = await loop.run_in_executor(None, _sync_embed, batch)
            all_embeddings.extend(embeddings)

        return all_embeddings

    @property
    def dimensions(self) -> int:
        model = self._load_model()
        return model.get_sentence_embedding_dimension()


# ── OpenAI embedder ───────────────────────────────────────────────────────────

class _OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, dimensions: int, batch_size: int) -> None:
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    @with_retry(max_attempts=3)
    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        cleaned = [t.replace("\n", " ").strip() or " " for t in texts]
        response = await self._client.embeddings.create(
            model=self._model,
            input=cleaned,
            dimensions=self._dimensions,
        )
        return [item.embedding for item in response.data]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        all_embeddings: list[list[float]] = []
        batch_num = 0
        async for batch in async_chunks(texts, self._batch_size):
            batch_num += 1
            logger.info(f"OpenAI embedding batch {batch_num} ({len(batch)} texts)")
            embeddings = await self._embed_batch(batch)
            all_embeddings.extend(embeddings)
        return all_embeddings

    @property
    def dimensions(self) -> int:
        return self._dimensions


# ── Public interface ──────────────────────────────────────────────────────────

class EmbeddingProvider:
    """
    Unified embedding provider. Selects backend from models.toml:
      provider = "local"   → sentence-transformers (BAAI/bge-base-en-v1.5)
      provider = "openai"  → OpenAI text-embedding-3-large

    Usage:
        provider = EmbeddingProvider()
        vectors = await provider.embed_documents(["text1", "text2"])
        query_vec = await provider.embed_query("my query")
    """

    def __init__(self) -> None:
        cfg = get_config()
        emb_cfg = cfg.embeddings
        provider = emb_cfg.get("provider", "local")

        if provider == "local":
            self._backend = _LocalEmbedder(
                model_name=emb_cfg.get("model", "BAAI/bge-base-en-v1.5"),
                batch_size=emb_cfg.get("batch_size", 32),
            )
            logger.info(f"Embedding provider: local ({emb_cfg.get('model')})")
        else:
            self._backend = _OpenAIEmbedder(
                api_key=cfg.openai_api_key,
                model=emb_cfg.get("model", "text-embedding-3-large"),
                dimensions=emb_cfg.get("dimensions", 3072),
                batch_size=emb_cfg.get("batch_size", 100),
            )
            logger.info(f"Embedding provider: OpenAI ({emb_cfg.get('model')})")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple documents."""
        if not texts:
            return []
        return await self._backend.embed(texts)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        results = await self._backend.embed([query])
        return results[0]

    @property
    def dimensions(self) -> int:
        return self._backend.dimensions
