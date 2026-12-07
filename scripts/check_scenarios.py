"""Phase 9: check data/scenarios/scenarios.yaml (format, engine agreement, coverage).

Usage: python scripts/check_scenarios.py   (exit code 0 = all checks passed)

For every scenario and its variant:
- the required keys are present, ``gold_features`` are valid against ``features.json``;
- the engine on ``gold_features`` gives exactly ``expected_outcomes`` (status applies),
  ``expected_possible`` (status possible) and ``expected_headline``;
- ``expected_change`` matches ``diff.compare`` (added / removed / headline).

Coverage (spec Phase 9), counted over expected outcomes of bases and variants:
- every Art. 5(1) point except (bb) and (e): (a), (b), (ba), (c), (d), (f), (g), (h);
- at least 6 Annex III areas (points 1-8);
- all four Art. 50 paragraphs;
- the Art. 6(3) derogation (R-6-3 applies somewhere);
- the profiling override (R-6-3 ``excepted`` somewhere: derogation test met, profiling = yes).
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.diff import compare  # noqa: E402
from app.core.engine import (  # noqa: E402
    RuleSet,
    assess,
    default_feature_schema,
    load_rules,
)
from app.core.models import Assessment, FeatureSchema, FeatureVector  # noqa: E402

SCENARIOS = ROOT / "data" / "scenarios" / "scenarios.yaml"
AS_OF = date(2028, 1, 1)  # every rule in force; statuses do not depend on the date

SCENARIO_KEYS = ("id", "title", "description", "gold_features", "expected_outcomes",
                 "expected_possible", "confidence_label", "variant")
VARIANT_KEYS = ("change", "description", "gold_features", "expected_outcomes",
                "expected_change")
LABELS = ("clear", "debatable")

ART5_REQUIRED = ["R-5-1-a", "R-5-1-b", "R-5-1-ba", "R-5-1-c", "R-5-1-d", "R-5-1-f",
                 "R-5-1-g", "R-5-1-h"]
ART50_PARAGRAPHS = {"50(1)": "R-50-1", "50(2)": "R-50-2", "50(3)": "R-50-3",
                    "50(4)": "R-50-4-"}
MIN_ANNEX_AREAS = 6
DEROGATION_RULE = "R-6-3"


# --------------------------------------------------------------------------- loading


def _norm_value(v: Any) -> Any:
    """YAML 1.1 reads bare yes/no as booleans; map them back to the tristate strings."""
    if v is True:
        return "yes"
    if v is False:
        return "no"
    if v is None:
        return "unknown"
    if isinstance(v, list):
        return [str(x) for x in v]
    return str(v)


def normalise(gold: dict[str, Any] | None) -> dict[str, Any]:
    return {k: _norm_value(v) for k, v in (gold or {}).items()}


def load_scenarios(path: Path = SCENARIOS) -> list[dict[str, Any]]:
    """Scenarios with normalised ``gold_features`` (base and variant)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for sc in data:
        sc["gold_features"] = normalise(sc.get("gold_features"))
        var = sc.get("variant") or {}
        if var:
            var["gold_features"] = normalise(var.get("gold_features"))
            var.setdefault("expected_possible", [])
            var.setdefault("confidence_label", sc.get("confidence_label"))
    return data


def cases(scenarios: list[dict[str, Any]]):
    """Yield ``(case_id, case_dict, scenario)`` for every base and variant."""
    for sc in scenarios:
        yield sc["id"], sc, sc
        if sc.get("variant"):
            yield f"{sc['id']}v", sc["variant"], sc


# --------------------------------------------------------------------------- checks


def run(gold: dict[str, Any], rs: RuleSet) -> Assessment:
    return assess(FeatureVector.of(gold), as_of=AS_OF, rules=rs)


def statuses(a: Assessment, status: str) -> set[str]:
    return {o.rule_id for o in a.outcomes if o.status == status}


def headline_text(before: Assessment, after: Assessment) -> str:
    if before.headline_tier == after.headline_tier:
        return "unchanged"
    return f"{before.headline_tier} -> {after.headline_tier}"


def check_case(case_id: str, case: dict, rs: RuleSet, schema: FeatureSchema) -> list[str]:
    problems = []
    fv = FeatureVector.of(case["gold_features"])
    problems += [f"{case_id}: {p}" for p in fv.problems(schema)]
    if problems:
        return problems
    a = run(case["gold_features"], rs)
    got_applies, got_possible = statuses(a, "applies"), statuses(a, "possible")
    exp_applies = set(case.get("expected_outcomes") or [])
    exp_possible = set(case.get("expected_possible") or [])
    if got_applies != exp_applies:
        problems.append(
            f"{case_id}: applies {sorted(got_applies)} != expected {sorted(exp_applies)}"
        )
    if got_possible != exp_possible:
        problems.append(
            f"{case_id}: possible {sorted(got_possible)} != expected {sorted(exp_possible)}"
        )
    if "expected_headline" in case and a.headline_tier != case["expected_headline"]:
        problems.append(
            f"{case_id}: headline {a.headline_tier} != expected {case['expected_headline']}"
        )
    for rid in exp_applies | exp_possible:
        if rid not in rs.by_id:
            problems.append(f"{case_id}: unknown rule id {rid}")
    return problems


def check_change(sc: dict, rs: RuleSet) -> list[str]:
    var = sc["variant"]
    exp = var.get("expected_change") or {}
    fb = FeatureVector.of(sc["gold_features"])
    fa = FeatureVector.of(var["gold_features"])
    before, after = run(sc["gold_features"], rs), run(var["gold_features"], rs)
    cmp = compare(before, after, fb, fa)
    problems = []
    for key, got in (("added", cmp.added), ("removed", cmp.removed)):
        if set(exp.get(key) or []) != set(got):
            problems.append(
                f"{sc['id']} expected_change.{key}: {sorted(exp.get(key) or [])} != {sorted(got)}"
            )
    got_head = headline_text(before, after)
    if exp.get("headline") != got_head:
        problems.append(
            f"{sc['id']} expected_change.headline: {exp.get('headline')!r} != {got_head!r}"
        )
    return problems


def coverage(scenarios: list[dict[str, Any]], rs: RuleSet) -> tuple[dict[str, Any], list[str]]:
    applied: set[str] = set()
    excepted: set[str] = set()
    for _cid, case, _sc in cases(scenarios):
        applied |= set(case.get("expected_outcomes") or [])
        excepted |= statuses(run(case["gold_features"], rs), "excepted")
    areas = sorted({r.split("-")[2][0] for r in applied if r.startswith("R-A3-")})
    art50 = {p: any(r.startswith(prefix) for r in applied)
             for p, prefix in ART50_PARAGRAPHS.items()}
    info = {
        "art5_points": sorted(r for r in applied if r.startswith("R-5-")),
        "annex_iii_areas": areas,
        "art50_paragraphs": art50,
        "art6_3_derogation": DEROGATION_RULE in applied,
        "profiling_override": DEROGATION_RULE in excepted,
        "optional_5_1_e": "R-5-1-e" in applied,
        "art50_4_second_subparagraph": "R-50-4-2" in applied,
    }
    problems = [f"coverage: Art. 5 point {r} not covered" for r in ART5_REQUIRED
                if r not in applied]
    if len(areas) < MIN_ANNEX_AREAS:
        problems.append(f"coverage: only {len(areas)} Annex III areas covered {areas}")
    problems += [f"coverage: Art. {p} not covered" for p, ok in art50.items() if not ok]
    if not info["art6_3_derogation"]:
        problems.append("coverage: Art. 6(3) derogation not covered")
    if not info["profiling_override"]:
        problems.append("coverage: Art. 6(3) profiling override not covered")
    return info, problems


def check(path: Path = SCENARIOS) -> tuple[list[str], dict[str, Any]]:
    rs = RuleSet(load_rules())
    schema = default_feature_schema()
    scenarios = load_scenarios(path)
    problems: list[str] = []
    ids = [sc.get("id") for sc in scenarios]
    if len(ids) != len(set(ids)):
        problems.append("duplicate scenario ids")
    for sc in scenarios:
        missing = [k for k in SCENARIO_KEYS if k not in sc]
        if missing:
            problems.append(f"{sc.get('id')}: missing keys {missing}")
            continue
        var_missing = [k for k in VARIANT_KEYS if k not in sc["variant"]]
        if var_missing:
            problems.append(f"{sc['id']} variant: missing keys {var_missing}")
            continue
        for cid, case in ((sc["id"], sc), (f"{sc['id']}v", sc["variant"])):
            if case.get("confidence_label") not in LABELS:
                problems.append(f"{cid}: confidence_label must be one of {LABELS}")
        problems += check_case(sc["id"], sc, rs, schema)
        problems += check_case(f"{sc['id']}v", sc["variant"], rs, schema)
        if not any(p.startswith((f"{sc['id']}:", f"{sc['id']}v:")) for p in problems):
            problems += check_change(sc, rs)
    info, cov_problems = coverage(scenarios, rs)
    info["scenarios"] = len(scenarios)
    info["debatable"] = [cid for cid, case, _ in cases(scenarios)
                         if case.get("confidence_label") == "debatable"]
    return problems + cov_problems, info


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    problems, info = check()
    print(f"scenarios: {info['scenarios']} (+ {info['scenarios']} variants)")
    print(f"Art. 5 points covered: {info['art5_points']}")
    print(f"Annex III areas covered: {info['annex_iii_areas']}")
    print(f"Art. 50 paragraphs: {info['art50_paragraphs']}")
    print(f"Art. 6(3) derogation: {info['art6_3_derogation']}, "
          f"profiling override: {info['profiling_override']}")
    print(f"optional Art. 5(1)(e): {info['optional_5_1_e']}, "
          f"Art. 50(4) second subparagraph: {info['art50_4_second_subparagraph']}")
    print(f"debatable cases: {info['debatable']}")
    if problems:
        print(f"\nFAILED: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nAll scenario checks PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
