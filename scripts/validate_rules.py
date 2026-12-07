"""Phase 2/3 gate: validate data/rules.json against provisions.json and features.json.

Usage: python scripts/validate_rules.py   (exit code 0 = gate passed)

Checks
------
1. rules.json parses into the engine's Rule model; rule ids unique; exactly one
   ``high_risk_derogation`` rule whose exception cites ``art6.3.s3``.
2. Every ``provision_ids`` entry (rules and exceptions) and ``applies_from_source`` exists.
3. Every rule ``quote`` and every exception ``quote`` is a non-empty exact substring of the
   text of at least one of its own ``provision_ids`` (no normalisation).
4. ``applies_from`` matches the expected date for the provision family (Art. 113) and the
   date, written as in the Act ("2 December 2026"), appears in the source provision's text.
5. Coverage: every in-scope point (Art. 5(1) points + paragraphs 1a/1b, Art. 6(2)-(4),
   Annex III leaves, Art. 50(1)-(4), Art. 111(4)) is cited by at least one rule or exception.
6. Features (if ``features.json`` exists): ``engine.check_rules`` is clean; every feature is
   referenced by a rule or marked ``ui_only``; tristate features have no default other than
   unknown; every feature has question, definition, group and a positive and negative
   example. Without ``features.json`` the referenced feature names are printed as the
   Phase 3 checklist.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.engine import RuleSet, check_rules  # noqa: E402
from app.core.models import FeatureSchema, Rule  # noqa: E402

RULES = ROOT / "data" / "rules.json"
FEATURES = ROOT / "data" / "features.json"
PROVISIONS = ROOT / "data" / "processed" / "provisions.json"

_MONTHS = (
    "January February March April May June July August September October November December"
).split()

#: Provisions that are deliberately NOT turned into rules, with the reason.
NOT_RULES = {
    "art50.5": "modality of the information duty of 50(1)-(4) (timing, accessibility), "
    "not a separate trigger",
    "art50.6": "relationship to Chapter III and other law, no obligation of its own",
    "art50.7": "Commission codes of practice / implementing acts; no obligation on "
    "providers or deployers",
}


def in_scope_points(provisions: dict[str, dict]) -> list[str]:
    """Provision ids that must be cited by at least one rule or exception."""
    ids = list(provisions)
    annex_leaves = [
        i for i in ids
        if i.startswith("annex3.") and not any(j.startswith(i + ".") for j in ids)
    ]
    return [
        "art5.1.a", "art5.1.b", "art5.1.ba", "art5.1.bb", "art5.1.c", "art5.1.c.i",
        "art5.1.c.ii", "art5.1.d", "art5.1.e", "art5.1.f", "art5.1.g", "art5.1.h",
        "art5.1.h.i", "art5.1.h.ii", "art5.1.h.iii", "art5.1a.a.i", "art5.1a.a.ii",
        "art5.1a.b", "art5.1b",
        "art6.2", "art6.3.s1", "art6.3.s2", "art6.3.a", "art6.3.b", "art6.3.c", "art6.3.d",
        "art6.3.s3", "art6.4",
        *annex_leaves,
        "art50.1", "art50.2", "art50.3", "art50.4.s1", "art50.4.s2",
        "art111.4",
    ]  # fmt: skip


def expected_date(rule: Rule) -> tuple[date, str]:
    """Expected (applies_from, applies_from_source) for a rule, from Art. 113."""
    first = rule.provision_ids[0]
    article = first.split(".")[0]
    if first in ("art5.1.ba", "art5.1.bb") or first.startswith(("art5.1a", "art5.1b")):
        return date(2026, 12, 2), "art113.a"  # Art. 113(a): (ba), (bb), 1a, 1b
    if article == "art5":
        return date(2025, 2, 2), "art113.a"  # Chapter II
    if article in ("annex3", "art6"):
        return date(2027, 12, 2), "art113.c.i"  # Chapter III s.1-3, Art. 6(2) + Annex III
    if article == "art50":
        return date(2026, 8, 2), "art113.s2"  # general date of application
    raise ValueError(f"{rule.id}: no expected date for {first}")


def act_date(d: date) -> str:
    return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"


def load_provisions() -> dict[str, dict]:
    data = json.loads(PROVISIONS.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data}


def load_raw_rules(path: Path = RULES) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["rules"] if isinstance(data, dict) else data


def validate(
    rules_path: Path = RULES, features_path: Path | None = FEATURES
) -> tuple[list[str], dict]:
    """Return ``(problems, info)``; the gate passes when ``problems`` is empty."""
    problems: list[str] = []
    info: dict = {}
    provs = load_provisions()
    raw = load_raw_rules(rules_path)
    try:
        rs = RuleSet(raw)
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        return [f"rules.json does not load: {exc}"], info
    rules = rs.rules
    info["rules"] = len(rules)

    # 1. derogation rule
    derog = [r for r in rules if r.tier == "high_risk_derogation"]
    if len(derog) != 1:
        problems.append(f"expected exactly one high_risk_derogation rule, found {len(derog)}")
    else:
        excs = derog[0].exceptions
        if not any("art6.3.s3" in e.provision_ids for e in excs):
            problems.append(f"{derog[0].id}: profiling override must cite art6.3.s3")

    cited: set[str] = set()
    for r in rules:
        # 2. ids exist
        for pid in r.provision_ids:
            if pid not in provs:
                problems.append(f"{r.id}: unknown provision id {pid!r}")
        if r.applies_from_source not in provs:
            problems.append(f"{r.id}: unknown applies_from_source {r.applies_from_source!r}")
        cited |= set(r.provision_ids)
        # 3. quotes
        if not r.quote or not any(r.quote in provs.get(p, {}).get("text", "")
                                  for p in r.provision_ids):
            problems.append(f"{r.id}: quote is not an exact substring of {r.provision_ids}")
        for i, e in enumerate(r.exceptions):
            if not e.provision_ids:
                problems.append(f"{r.id} exception {i}: no provision_ids")
            for pid in e.provision_ids:
                if pid not in provs:
                    problems.append(f"{r.id} exception {i}: unknown provision id {pid!r}")
            cited |= set(e.provision_ids)
            if not e.quote or not any(e.quote in provs.get(p, {}).get("text", "")
                                      for p in e.provision_ids):
                problems.append(
                    f"{r.id} exception {i}: quote is not an exact substring of {e.provision_ids}"
                )
        # 4. dates
        try:
            exp_date, exp_src = expected_date(r)
        except ValueError as exc:
            problems.append(str(exc))
        else:
            if r.applies_from != exp_date or r.applies_from_source != exp_src:
                problems.append(
                    f"{r.id}: applies_from {r.applies_from} / {r.applies_from_source}, "
                    f"expected {exp_date} / {exp_src}"
                )
        src_text = provs.get(r.applies_from_source, {}).get("text", "")
        if act_date(r.applies_from) not in src_text:
            problems.append(
                f"{r.id}: date '{act_date(r.applies_from)}' not found in "
                f"{r.applies_from_source} text"
            )

    # 5. coverage
    scope = in_scope_points(provs)
    uncovered = [p for p in scope if p not in cited]
    info["in_scope_points"] = len(scope)
    info["uncovered"] = uncovered
    for p in uncovered:
        problems.append(f"coverage: in-scope provision {p} is not cited by any rule")
    for pid in NOT_RULES:
        if pid not in provs:
            problems.append(f"documented non-rule provision {pid} missing from provisions.json")

    # 6. features
    referenced = sorted(set().union(*(r.features() for r in rules)))
    info["referenced_features"] = referenced
    if features_path is None or not Path(features_path).exists():
        info["features_checked"] = False
        return problems, info
    info["features_checked"] = True
    schema = FeatureSchema.model_validate(
        json.loads(Path(features_path).read_text(encoding="utf-8"))
    )
    info["features"] = len(schema.features)
    problems += [f"check_rules: {p}" for p in check_rules(rs, schema)]
    for f in schema.features:
        if f.name not in referenced and not f.ui_only:
            problems.append(f"feature {f.name}: not referenced by any rule and not ui_only")
        for attr in ("question", "definition", "group"):
            if not getattr(f, attr):
                problems.append(f"feature {f.name}: missing {attr}")
        extra = f.model_extra or {}
        examples = extra.get("examples") or {}
        if not examples.get("positive") or not examples.get("negative"):
            problems.append(f"feature {f.name}: needs a positive and a negative example")
        if extra.get("default", "unknown") != "unknown":
            problems.append(f"feature {f.name}: default must be 'unknown'")
        if f.type != "tristate":
            vdefs = extra.get("value_definitions") or {}
            missing = [v for v in f.values if v not in vdefs]
            if missing:
                problems.append(f"feature {f.name}: no value_definitions for {missing}")
        for pid in extra.get("source_provisions", []):
            if pid not in provs:
                problems.append(f"feature {f.name}: unknown source provision {pid!r}")
    return problems, info


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    problems, info = validate()
    print(f"rules: {info.get('rules', '?')}")
    rules = load_raw_rules()
    tiers: dict[str, int] = {}
    for r in rules:
        tiers[r["tier"]] = tiers.get(r["tier"], 0) + 1
    print("per tier: " + ", ".join(f"{k}={v}" for k, v in sorted(tiers.items())))
    print(f"in-scope points: {info.get('in_scope_points')}, uncovered: {info.get('uncovered')}")
    print("not modelled as rules (documented): " + ", ".join(NOT_RULES))
    if info.get("features_checked"):
        print(f"features: {info['features']}, referenced by rules: "
              f"{len(info['referenced_features'])}")
    else:
        print("features.json missing: Phase 3 checklist (features referenced by rules):")
        for name in info.get("referenced_features", []):
            print(f"  - [ ] {name}")
    if problems:
        print(f"\nFAILED: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nGate PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
