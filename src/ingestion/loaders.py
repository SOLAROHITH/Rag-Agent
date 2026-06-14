"""
Document loaders for PDF, DOCX, TXT, and Markdown files.
Each loader returns raw text + file-level metadata.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """
    Loads raw text from supported file types.

    Supported formats: .pdf, .docx, .txt, .md

    Usage:
        loader = DocumentLoader()
        text, metadata = loader.load("/path/to/file.pdf")
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

    def load(self, file_path: str | Path) -> tuple[str, dict[str, Any]]:
        """
        Load a document file and return (text, metadata).

        Returns:
            tuple of (raw_text: str, metadata: dict)

        Raises:
            ValueError: for unsupported file types
            FileNotFoundError: if file doesn't exist
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )

        base_metadata = {
            "source": path.name,
            "file_type": ext.lstrip("."),
            "file_path": str(path.resolve()),
            "doc_id": str(uuid.uuid4()),
            "file_size_bytes": path.stat().st_size,
        }

        loaders = {
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".txt": self._load_text,
            ".md": self._load_text,
        }

        text, extra_metadata = loaders[ext](path)
        return text, {**base_metadata, **extra_metadata}

    def _load_pdf(self, path: Path) -> tuple[str, dict[str, Any]]:
        """Load PDF using pypdf."""
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages_text = []
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages_text.append(page_text)

            full_text = "\n\n".join(pages_text)
            metadata: dict[str, Any] = {"total_pages": len(reader.pages)}

            # Extract PDF metadata if available
            if reader.metadata:
                if reader.metadata.title:
                    metadata["title"] = reader.metadata.title
                if reader.metadata.author:
                    metadata["author"] = reader.metadata.author

            logger.info(f"Loaded PDF: {path.name} ({len(reader.pages)} pages)")
            return full_text, metadata

        except ImportError:
            raise ImportError("pypdf is required for PDF loading. Run: uv add pypdf")

    def _load_docx(self, path: Path) -> tuple[str, dict[str, Any]]:
        """Load DOCX using python-docx."""
        try:
            from docx import Document

            doc = Document(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            full_text = "\n\n".join(paragraphs)

            # Extract headings for section detection
            headings = [
                p.text for p in doc.paragraphs
                if p.style.name.startswith("Heading")
            ]

            logger.info(f"Loaded DOCX: {path.name} ({len(paragraphs)} paragraphs)")
            return full_text, {"headings": headings[:10]}

        except ImportError:
            raise ImportError("python-docx is required. Run: uv add python-docx")

    def _load_text(self, path: Path) -> tuple[str, dict[str, Any]]:
        """Load plain text or Markdown files."""
        text = path.read_text(encoding="utf-8", errors="replace")
        line_count = len(text.splitlines())
        logger.info(f"Loaded text: {path.name} ({line_count} lines)")
        return text, {"line_count": line_count}
