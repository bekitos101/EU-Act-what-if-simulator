"""Phase 1 gate: validate data/processed/provisions.json (and act_clean.txt).

Usage: python scripts/validate_provisions.py   (exit code 0 = gate passed)
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVISIONS = ROOT / "data" / "processed" / "provisions.json"
ACT_CLEAN = ROOT / "data" / "processed" / "act_clean.txt"
AMENDING_ACT = "2026/1744"

FORBIDDEN_CHARS = ("▼", "►", "◄", "­")
FOOTER_RE = re.compile(r"02024R1689 — EN — \d{2}\.\d{2}\.\d{4} — \d{3}\.\d{3} — \d+")
REQUIRED_KEYS = ("id", "article", "label", "title", "text", "amended_by", "eurlex_url")


def _points(prefix: str, letters: str) -> list[str]:
    return [f"{prefix}.{c}" for c in letters]


ANNEX3_POINTS = {"1": "abc", "2": "", "3": "abcd", "4": "ab", "5": "abcd", "6": "abcde",
                 "7": "abcd", "8": "ab"}  # fmt: skip

EXPECTED_IDS: list[str] = [
    # Art. 3 definitions used by the simulator (point numbers as in the PDF)
    "art3.1", "art3.3", "art3.4", "art3.39", "art3.40", "art3.41", "art3.42", "art3.44",
    "art3.52", "art3.60",
    # Art. 5
    "art5", "art5.1", *_points("art5.1", "abcdefgh"), "art5.1.ba", "art5.1.bb",
    "art5.1.c.i", "art5.1.c.ii", "art5.1.h.i", "art5.1.h.ii", "art5.1.h.iii", "art5.1.s2",
    "art5.1a", "art5.1a.a", "art5.1a.a.i", "art5.1a.a.ii", "art5.1a.b", "art5.1b",
    # Art. 6
    "art6", "art6.1a", "art6.2", "art6.3", *_points("art6.3", "abcd"), "art6.3.s1", "art6.3.s2",
    "art6.3.s3", "art6.4",
    # Art. 50
    "art50", *[f"art50.{n}" for n in range(1, 8)], "art50.4.s1", "art50.4.s2",
    # Art. 111(4), Art. 113
    "art111.4", "art113", *_points("art113", "abcd"), "art113.c.i", "art113.c.ii",
    # Annex III
    "annex3",
    *[f"annex3.{n}" for n in ANNEX3_POINTS],
    *[f"annex3.{n}.{c}" for n, letters in ANNEX3_POINTS.items() for c in letters],
]  # fmt: skip

# Verified against the ▼M1 blocks in the PDF.
EXPECTED_AMENDED = [
    "art5.1.ba", "art5.1.bb", "art5.1a", "art5.1a.a", "art5.1a.a.i", "art5.1a.a.ii",
    "art5.1a.b", "art5.1b", "art6.1a", "art6.1b", "art6.1c", "art50.7", "art111.2",
    "art111.4", "art113.a", "art113.c", "art113.c.i", "art113.c.ii", "art113.d", "art3.14",
]  # fmt: skip
# Original (▼B) text that must NOT be flagged.
EXPECTED_ORIGINAL = [
    *_points("art5.1", "abcdefgh"), "art5.1.s2", "art6.2", "art6.3", "art6.3.s3", "art6.4",
    *[f"art50.{n}" for n in range(1, 7)], "art113.b", "art111.1", "art111.3",
    "annex3", "art3.1", "art3.39", "art3.60",
]  # fmt: skip
# Provisions that mix ▼B and ▼M1 text (amended_by set, amended_partially true).
EXPECTED_PARTIAL = ["art5", "art5.1", "art5.1.s1", "art6", "art50", "art111", "art113"]

SPOT_CHECKS = {
    "art6.3": "narrow procedural task",
    "annex3.5.b": "detecting financial fraud",
    "art50.4": "deep fake",
    "art6.3.s3": "shall always be considered to be high-risk where the AI system performs "
    "profiling of natural persons",
    "art5.1.f": "except where the use of the AI system is intended to be put in place or into "
    "the market for medical or safety reasons",
    "art5.1a.a.ii": "reasonably foreseeable misuse",
    "art113.a": "which shall apply from 2 December 2026",
    "art113.c.i": "2 December 2027 as regards AI systems classified as high-risk pursuant to "
    "Article 6(2) and Annex III",
    "art111.4": "comply with Article 50(2) by 2 December 2026",
    "annex3.1.a": "This shall not include AI systems intended to be used for biometric "
    "verification",
    "annex3.8.b": "from an administrative or logistical point of view",
    "art3.60": "‘deep fake’ means AI-generated or manipulated image, audio or video content",
}


def load(path: Path = PROVISIONS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def parent_id(pid: str) -> str | None:
    parts = pid.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else None


def validate(provisions: list[dict], act_clean: str | None = None) -> list[str]:
    """Return a list of human-readable errors (empty = gate passed)."""
    errors: list[str] = []
    by_id: dict[str, dict] = {}
    for p in provisions:
        missing = [k for k in REQUIRED_KEYS if k not in p]
        if missing:
            errors.append(f"{p.get('id')}: missing keys {missing}")
        if p["id"] in by_id:
            errors.append(f"duplicate id {p['id']}")
        by_id[p["id"]] = p

    for pid in EXPECTED_IDS:
        if pid not in by_id:
            errors.append(f"missing expected id {pid}")

    for p in provisions:
        text = p["text"]
        if not text.strip():
            errors.append(f"{p['id']}: empty text")
        for ch in FORBIDDEN_CHARS:
            if ch in text:
                errors.append(f"{p['id']}: contains forbidden character {ch!r}")
        if FOOTER_RE.search(text):
            errors.append(f"{p['id']}: contains the running footer")
        if "\n" in text or "  " in text or text != text.strip():
            errors.append(f"{p['id']}: text is not whitespace-normalised")
        if p["amended_by"] not in (None, AMENDING_ACT):
            errors.append(f"{p['id']}: unexpected amended_by {p['amended_by']!r}")
        # structural consistency: a child's text is contained in its parent's text
        par = parent_id(p["id"])
        if par and par in by_id and text not in by_id[par]["text"]:
            errors.append(f"{p['id']}: text not contained in parent {par}")

    for pid in EXPECTED_AMENDED:
        if pid in by_id and by_id[pid]["amended_by"] != AMENDING_ACT:
            errors.append(f"{pid}: expected amended_by={AMENDING_ACT}")
    for pid in EXPECTED_ORIGINAL:
        if pid in by_id and by_id[pid]["amended_by"] is not None:
            errors.append(f"{pid}: expected amended_by=None (original text)")
    for pid in EXPECTED_PARTIAL:
        if pid in by_id and not (
            by_id[pid]["amended_by"] == AMENDING_ACT and by_id[pid].get("amended_partially")
        ):
            errors.append(f"{pid}: expected partially amended")

    for pid, needle in SPOT_CHECKS.items():
        if pid in by_id and needle not in by_id[pid]["text"]:
            errors.append(f"{pid}: spot check failed, missing {needle!r}")

    if act_clean is not None:
        for ch in FORBIDDEN_CHARS:
            if ch in act_clean:
                errors.append(f"act_clean.txt contains forbidden character {ch!r}")
        if FOOTER_RE.search(act_clean):
            errors.append("act_clean.txt contains the running footer")
        flat = re.sub(r"\s+", " ", act_clean)
        for p in provisions:
            if p["text"] not in flat:  # every text appears verbatim in the cleaned act
                errors.append(f"{p['id']}: text not found in act_clean.txt")
    return errors


def count_table(provisions: list[dict]) -> str:
    counts: Counter[str] = Counter()
    amended: Counter[str] = Counter()
    for p in provisions:
        key = "Annex III" if p["article"] == "Annex III" else f"Art. {p['article']}"
        counts[key] += 1
        if p["amended_by"]:
            amended[key] += 1
    rows = ["| Article / Annex | Provisions | amended_by 2026/1744 |", "|---|---:|---:|"]
    for key in counts:
        rows.append(f"| {key} | {counts[key]} | {amended[key]} |")
    rows.append(f"| **Total** | **{sum(counts.values())}** | **{sum(amended.values())}** |")
    return "\n".join(rows)


def main() -> int:
    provisions = load()
    act_clean = ACT_CLEAN.read_text(encoding="utf-8") if ACT_CLEAN.exists() else None
    errors = validate(provisions, act_clean)
    print(count_table(provisions))
    print()
    if errors:
        print(f"GATE FAILED: {len(errors)} error(s)")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(
        f"GATE PASSED: {len(provisions)} provisions, {len(EXPECTED_IDS)} expected ids present, "
        f"{len(EXPECTED_AMENDED)} amendment checks, {len(SPOT_CHECKS)} spot checks"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
