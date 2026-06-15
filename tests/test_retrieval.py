"""Tests for retrieval layer: chunking, embedding, hybrid search."""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.retrieval.chunking import RecursiveChunker
from src.retrieval.hybrid_search import HybridSearchEngine, _reciprocal_rank_fusion


# ── Chunking Tests ────────────────────────────────────────────────────────────

class TestRecursiveChunker:
    def test_basic_chunking(self):
        chunker = RecursiveChunker()
        text = "Hello world. " * 100
        chunks = chunker.chunk(text, metadata={"source": "test.txt"})
        assert len(chunks) > 0
        assert all(c.content for c in chunks)

    def test_metadata_attached(self):
        chunker = RecursiveChunker()
        chunks = chunker.chunk("Some text here.", metadata={"source": "doc.pdf"})
        assert chunks[0].metadata.source == "doc.pdf"

    def test_empty_text_returns_empty(self):
        chunker = RecursiveChunker()
        chunks = chunker.chunk("   \n  ")
        assert chunks == []

    def test_chunk_indices(self):
        chunker = RecursiveChunker()
        text = "paragraph one. " * 200
        chunks = chunker.chunk(text, metadata={"source": "test.txt"})
        for i, chunk in enumerate(chunks):
            assert chunk.metadata.chunk_index == i
            assert chunk.metadata.total_chunks == len(chunks)


# ── Hybrid Search Tests ───────────────────────────────────────────────────────

class TestRRF:
    def test_rrf_basic_merge(self):
        dense = [
            {"id": "a", "content": "doc a", "score": 0.9},
            {"id": "b", "content": "doc b", "score": 0.8},
        ]
        bm25 = [
            {"id": "b", "content": "doc b", "score": 5.0},
            {"id": "c", "content": "doc c", "score": 3.0},
        ]
        merged = _reciprocal_rank_fusion(dense, bm25)
        # b should rank high (appears in both)
        ids = [d["id"] for d in merged]
        assert "b" in ids[:2]

    def test_rrf_single_list(self):
        dense = [{"id": "x", "content": "text", "score": 0.9}]
        merged = _reciprocal_rank_fusion(dense, [])
        assert len(merged) == 1
        assert merged[0]["id"] == "x"

    def test_rrf_scores_exist(self):
        dense = [{"id": "a", "content": "text", "score": 0.9}]
        bm25 = [{"id": "a", "content": "text", "score": 2.0}]
        merged = _reciprocal_rank_fusion(dense, bm25)
        assert "hybrid_score" in merged[0]
        assert merged[0]["hybrid_score"] > 0


class TestHybridSearchEngine:
    def test_bm25_index_build(self):
        engine = HybridSearchEngine()
        docs = [
            {"id": "1", "content": "LangGraph is a framework for building agents"},
            {"id": "2", "content": "Qdrant is a vector database for similarity search"},
            {"id": "3", "content": "FastAPI is a modern Python web framework"},
        ]
        engine.build_bm25_index(docs)
        results = engine.bm25_search("vector database similarity", top_k=3)
        assert len(results) > 0
        # Qdrant doc should rank first
        assert results[0]["id"] == "2"

    def test_bm25_empty_index(self):
        engine = HybridSearchEngine()
        results = engine.bm25_search("test query")
        assert results == []

    def test_merge_dense_only_when_no_bm25(self):
        engine = HybridSearchEngine()
        dense = [{"id": "1", "content": "text", "score": 0.9}]
        merged = engine.merge_results(dense, [], top_k=5)
        assert len(merged) == 1
