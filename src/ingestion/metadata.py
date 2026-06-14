"""
Metadata enrichment — adds structured metadata to document chunks.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any


class MetadataEnricher:
    """
    Enriches raw file metadata with derived fields and normalizes it
    for consistent storage in Qdrant.
    """

    # Common Markdown/document heading patterns
    _HEADING_PATTERN = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)

    def enrich(
        self,
        base_metadata: dict[str, Any],
        text: str,
    ) -> dict[str, Any]:
        """
        Enrich metadata dictionary with derived fields.

        Args:
            base_metadata: Metadata from the loader (source, doc_id, etc.)
            text: The document text (used for section detection)

        Returns:
            Enriched metadata dict
        """
        enriched = dict(base_metadata)

        # Ensure required fields exist
        enriched.setdefault("source", "unknown")
        enriched.setdefault("doc_id", "")
        enriched.setdefault("file_type", "unknown")

        # Timestamp
        enriched["ingested_at"] = datetime.now(timezone.utc).isoformat()

        # Detect first heading as section name (if not already set)
        if "section" not in enriched:
            heading_match = self._HEADING_PATTERN.search(text)
            if heading_match:
                enriched["section"] = heading_match.group(1).strip()[:100]

        # Word/char counts
        enriched["word_count"] = len(text.split())
        enriched["char_count"] = len(text)

        # Language hint (basic heuristic)
        enriched["language"] = "en"

        return enriched
