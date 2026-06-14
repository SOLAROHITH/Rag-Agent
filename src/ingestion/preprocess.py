"""
Text preprocessing: cleaning, normalization, and noise removal.
"""
from __future__ import annotations

import re


class TextPreprocessor:
    """
    Cleans raw extracted text from documents.

    Handles:
    - Excessive whitespace and line breaks
    - Page headers/footers (heuristic patterns)
    - Special characters and encoding artifacts
    - Very short or empty lines
    """

    # Common page number patterns
    _PAGE_NUM_PATTERNS = [
        re.compile(r"^\s*\d+\s*$", re.MULTILINE),           # Standalone number
        re.compile(r"^\s*Page\s+\d+\s*$", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*-\s*\d+\s*-\s*$", re.MULTILINE),  # - 1 -
    ]

    # PDF extraction artifacts
    _ARTIFACTS = [
        re.compile(r"\(cid:\d+\)"),      # Character ID references
        re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"),  # Control chars
        re.compile(r"\.{4,}"),            # Long runs of dots (TOC leaders)
    ]

    def process(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to raw text.
        """
        text = self._remove_artifacts(text)
        text = self._remove_page_numbers(text)
        text = self._normalize_whitespace(text)
        text = self._remove_short_lines(text, min_chars=3)
        return text.strip()

    def _remove_artifacts(self, text: str) -> str:
        for pattern in self._ARTIFACTS:
            text = pattern.sub(" ", text)
        return text

    def _remove_page_numbers(self, text: str) -> str:
        for pattern in self._PAGE_NUM_PATTERNS:
            text = pattern.sub("", text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        # Normalize line endings
        text = re.sub(r"\r\n|\r", "\n", text)
        # Remove trailing spaces per line
        text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
        # Collapse multiple blank lines to max two
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Collapse multiple spaces
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text

    def _remove_short_lines(self, text: str, min_chars: int = 3) -> str:
        lines = text.split("\n")
        filtered = [
            line for line in lines
            if len(line.strip()) >= min_chars or line.strip() == ""
        ]
        return "\n".join(filtered)
