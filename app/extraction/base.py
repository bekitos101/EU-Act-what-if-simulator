"""Extractor protocol and factory.

An extractor turns a free-text description of an AI system into an
:class:`~app.core.models.ExtractionResult` (feature values with confidence and evidence,
clarifying questions, usage). It never classifies: the rules engine decides.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

from app.core.models import ExtractionResult


@runtime_checkable
class Extractor(Protocol):
    def extract(self, description: str, k: int | None = None) -> ExtractionResult:
        """Extract features from ``description``; ``k`` overrides the number of samples."""
        ...


def get_extractor(kind: str | None = None, **kwargs) -> Extractor:
    """Build the extractor selected by ``kind`` or the ``EXTRACTOR`` env var (``llm``|``mock``)."""
    kind = (kind or os.environ.get("EXTRACTOR", "llm")).strip().lower()
    if kind == "mock":
        from app.extraction.mock_extractor import MockExtractor

        return MockExtractor(**kwargs)
    if kind == "llm":
        from app.extraction.llm_extractor import LLMExtractor

        return LLMExtractor(**kwargs)
    raise ValueError(f"unknown EXTRACTOR {kind!r} (expected 'llm' or 'mock')")
