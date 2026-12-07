"""Load and look up provisions from ``data/processed/provisions.json`` (Phase 1 output).

The file is read once per process and cached. Provisions are returned as plain dicts with
the keys ``id, article, label, title, text, amended_by, amended_partially, eurlex_url``.
Treat them as read-only.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

PROVISIONS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "provisions.json"

Provision = dict[str, Any]


@lru_cache(maxsize=1)
def _index() -> dict[str, Provision]:
    data = json.loads(PROVISIONS_PATH.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data}


def all() -> list[Provision]:  # noqa: A001 - name requested by the module contract
    """All provisions in document order."""
    return list(_index().values())


def get(provision_id: str) -> Provision:
    """Return the provision with this id; raises KeyError if it does not exist."""
    try:
        return _index()[provision_id]
    except KeyError:
        raise KeyError(f"unknown provision id: {provision_id!r}") from None


def exists(provision_id: str) -> bool:
    return provision_id in _index()


def is_exact_substring(provision_id: str, quote: str) -> bool:
    """True if ``quote`` is a non-empty exact substring of the provision's text.

    No normalisation is applied to the quote: provision texts are already
    whitespace-normalised (single spaces, no newlines, curly quotes kept as in the PDF).
    Unknown provision ids return False.
    """
    if not quote or not exists(provision_id):
        return False
    return quote in _index()[provision_id]["text"]


def clear_cache() -> None:
    """Force a re-read of provisions.json (e.g. after re-running preprocessing)."""
    _index.cache_clear()
