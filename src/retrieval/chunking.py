"""
Document chunking using LangChain's RecursiveCharacterTextSplitter.
Config-driven chunk size and overlap from retrieval.toml.
"""
from __future__ import annotations

import hashlib
import uuid
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.schemas.documents import Document, DocumentMetadata
from src.utils.config import get_config
from src.utils.helpers import clean_text, estimate_tokens
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RecursiveChunker:
    """
    Splits documents into overlapping chunks using recursive character splitting.

    Usage:
        chunker = RecursiveChunker()
        chunks = chunker.chunk(text, metadata={"source": "doc.pdf"})
    """

    def __init__(self) -> None:
        cfg = get_config()
        chunking_cfg = cfg.chunking

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunking_cfg.get("chunk_size", 800),
            chunk_overlap=chunking_cfg.get("chunk_overlap", 150),
            separators=chunking_cfg.get("separators", ["\n\n", "\n", ". ", " ", ""]),
            length_function=len,
        )

    def chunk(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """
        Split text into Document chunks.

        Args:
            text: Raw document text
            metadata: Base metadata to attach to all chunks

        Returns:
            List of Document objects with enriched metadata
        """
        metadata = metadata or {}
        cleaned = clean_text(text)

        if not cleaned:
            return []

        raw_chunks = self._splitter.split_text(cleaned)
        doc_id = metadata.get("doc_id", str(uuid.uuid4()))
        total = len(raw_chunks)

        documents = []
        for i, chunk_text in enumerate(raw_chunks):
            chunk_id = hashlib.md5(f"{doc_id}_{i}_{chunk_text[:50]}".encode()).hexdigest()

            doc_metadata = DocumentMetadata(
                source=metadata.get("source", "unknown"),
                doc_id=doc_id,
                chunk_index=i,
                total_chunks=total,
                page=metadata.get("page"),
                section=metadata.get("section"),
                created_at=metadata.get("created_at", ""),
                file_type=metadata.get("file_type", "unknown"),
                word_count=len(chunk_text.split()),
                char_count=len(chunk_text),
            )

            documents.append(Document(id=chunk_id, content=chunk_text, metadata=doc_metadata))

        logger.info(f"Chunked '{metadata.get('source', '?')}' into {total} chunks")
        return documents
