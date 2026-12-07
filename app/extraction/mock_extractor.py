"""Fixture-based extractor for tests, the API (``EXTRACTOR=mock``) and offline evaluation.

Fixture format: ``data/recordings/extractions/<model>.json`` maps each fixture id to an
:class:`~app.core.models.ExtractionResult` dump plus optional metadata (a directory of
``<fixture_id>.json`` files is read the same way)::

    {
      "scenario_id": "S03",                      # optional
      "description": "A call-centre ...",        # optional; enables description lookup
      "features": {"values": {                   # required; FeatureVector dump
        "emotion_recognition": {"value": "yes", "confidence": 1.0, "evidence": "detect"},
        "ctx_workplace": "yes"                   # raw values are accepted too
      }},
      "clarifying_questions": [{"feature": "...", "question": "...", "impact": 2}],  # optional
      "samples": 3,                              # optional
      "usage": {"model": "gpt-4.1-mini", ...}    # optional
    }

``features`` may also be a flat ``{name: value}`` map. Fixture ids: ``<scenario id>`` for the
base description and ``<scenario id>_variant`` for the variant. If ``clarifying_questions`` is
absent and a rule base is available, the questions are computed.

Description -> fixture lookup (whitespace-normalised exact match), in order: the description is
itself a fixture id; a fixture's ``description`` field; ``data/scenarios/scenarios.yaml``
(``description`` -> ``<id>``, ``variant.description`` -> ``<id>_variant``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.core.engine import PROJECT_ROOT, RuleSet, default_feature_schema, default_ruleset
from app.core.models import ExtractionResult, FeatureSchema
from app.extraction.clarify import clarifying_questions

#: recorded extractions, one file per model; mock mode replays the OpenAI ones
RECORDINGS_DIR = PROJECT_ROOT / "data" / "recordings" / "extractions"
FIXTURES_DIR = RECORDINGS_DIR / "gpt-4.1-mini.json"
SCENARIOS_PATH = PROJECT_ROOT / "data" / "scenarios" / "scenarios.yaml"
VARIANT_SUFFIX = "_variant"


class UnknownDescriptionError(LookupError):
    """No fixture is recorded for this description."""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def fixture_dump(result: ExtractionResult, scenario_id: str, description: str) -> dict[str, Any]:
    """Build the fixture JSON for a (live) extraction result."""
    data = {"scenario_id": scenario_id, "description": description}
    data.update(result.model_dump(mode="json"))
    return data


def load_recordings(path: str | Path) -> dict[str, dict[str, Any]]:
    """Fixture id -> raw fixture, from one JSON file ``{id: fixture}`` or a directory of
    ``<id>.json`` files. A missing path gives ``{}``."""
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if path.is_dir():
        return {p.stem: json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(path.glob("*.json"))}
    return {}


def parse_fixture(data: dict[str, Any]) -> ExtractionResult:
    """Raw fixture -> ExtractionResult."""
    feats = data.get("features", {})
    if not (isinstance(feats.get("values"), dict) and len(feats) == 1):
        feats = {"values": feats}
    return ExtractionResult.model_validate({**data, "features": feats})


class MockExtractor:
    def __init__(
        self,
        fixtures_dir: str | Path | None = None,
        scenarios_path: str | Path | None = None,
        schema: FeatureSchema | None = None,
        rules: RuleSet | None = None,
        clarify_threshold: float | None = None,
    ):
        self.fixtures_dir = Path(fixtures_dir or FIXTURES_DIR)
        self.scenarios_path = Path(scenarios_path or SCENARIOS_PATH)
        self._schema = schema
        self._rules = rules
        self.clarify_threshold = clarify_threshold
        self._index: dict[str, str] | None = None
        self._records: dict[str, dict[str, Any]] | None = None

    # ------------------------------------------------------------------ lookup

    def records(self) -> dict[str, dict[str, Any]]:
        if self._records is None:
            self._records = load_recordings(self.fixtures_dir)
        return self._records

    def fixture_ids(self) -> list[str]:
        return sorted(self.records())

    def index(self) -> dict[str, str]:
        """Normalised description -> fixture id."""
        if self._index is not None:
            return self._index
        index: dict[str, str] = {}
        if self.scenarios_path.exists():
            import yaml

            data = yaml.safe_load(self.scenarios_path.read_text(encoding="utf-8")) or []
            if isinstance(data, dict):
                data = data.get("scenarios", [])
            for sc in data:
                if sc.get("description"):
                    index[_norm(sc["description"])] = str(sc["id"])
                variant = sc.get("variant") or {}
                if variant.get("description"):
                    index[_norm(variant["description"])] = f"{sc['id']}{VARIANT_SUFFIX}"
        for fid, data in self.records().items():
            if data.get("description"):
                index[_norm(data["description"])] = fid
        self._index = index
        return index

    def resolve(self, description: str) -> str:
        key = _norm(description)
        if key in self.records():
            return key
        fid = self.index().get(key)
        if fid is None or fid not in self.records():
            raise UnknownDescriptionError(
                "no recorded extraction for this description (mock extractor); "
                f"available fixtures: {', '.join(self.fixture_ids()) or 'none'}"
            )
        return fid

    # ------------------------------------------------------------------ extraction

    def _rules_or_none(self) -> RuleSet | None:
        if self._rules is None:
            try:
                self._rules = default_ruleset()
            except FileNotFoundError:
                return None
        return self._rules

    def load(self, fixture_id: str) -> ExtractionResult:
        data = self.records()[fixture_id]
        result = parse_fixture(data)
        if "clarifying_questions" not in data:
            rules = self._rules_or_none()
            schema = self._schema
            if schema is None and rules is not None:
                try:
                    schema = default_feature_schema()
                except FileNotFoundError:
                    schema = None
            if rules is not None and schema is not None:
                result.clarifying_questions = clarifying_questions(
                    result.features, rules, schema, threshold=self.clarify_threshold
                )
        result.usage = {**result.usage, "mock": True, "fixture": fixture_id}
        return result

    def extract(self, description: str, k: int | None = None) -> ExtractionResult:
        return self.load(self.resolve(description))
