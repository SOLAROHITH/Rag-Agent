"""
Document and ingestion Pydantic models.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    source: str                          # Original filename
    doc_id: str                          # Unique document ID
    chunk_index: int = 0                 # Index of chunk within document
    total_chunks: int = 1                # Total chunks in document
    page: int | None = None              # Page number (PDFs)
    section: str | None = None           # Section heading if detected
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    file_type: str = "unknown"           # pdf | docx | txt | md
    word_count: int = 0
    char_count: int = 0


class Document(BaseModel):
    """A chunked document with content and metadata."""
    id: str                              # Unique chunk ID (used as Qdrant point ID)
    content: str
    metadata: DocumentMetadata

    @property
    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata.model_dump(),
        }


class IngestRequest(BaseModel):
    """Request body for /ingest endpoint (file is uploaded separately)."""
    collection_name: str = "rag_documents"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    """Internal search request passed to retrieval layer."""
    query: str
    collection_name: str = "rag_documents"
    top_k: int = 20
    filters: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    """Request body for /chat endpoint."""
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    collection_name: str = "rag_documents"
    stream: bool = False
