"""Deterministic rules engine (Phase 5).

``assess(features, as_of=None, rules=None, feature_schema=None) -> Assessment``

Tri-state (Kleene) logic, encoded internally as integers ``no=0 < unknown=1 < yes=2`` so that
AND = min, OR = max, NOT = 2 - x. The condition language is documented in
:mod:`app.core.models`.

Rule status
-----------
``eff = conditions AND NOT (exception_1 OR exception_2 OR ...)``

* ``applies``        eff = yes
* ``possible``       eff = unknown (some unknown feature on the path)
* ``excepted``       eff = no because conditions = yes and an exception = yes
* ``not_applicable`` eff = no otherwise

Annex III and Art. 6(3) (data-driven contract)
---------------------------------------------
* Annex III rules: ``tier = "high_risk"`` and at least one ``provision_ids`` entry starting with
  ``annex3`` (or explicitly ``"subject_to_art6_3": true``; ``false`` opts out).
* The rule base contains AT MOST ONE rule with ``tier = "high_risk_derogation"``: the
  Art. 6(3) derogation rule. Its ``conditions`` = the derogation test (one of 6(3)(a)-(d) AND
  not materially influencing decisions); its ``exceptions`` = the profiling override
  (``{"if": "performs_profiling", ...}``). It is never evaluated on its own:

  - ``d = derogation conditions AND NOT derogation exceptions``
  - for each Annex III rule with own result ``a`` (its own conditions/exceptions):
    ``high_risk = a AND NOT d``; status applies / possible as usual; if ``a = yes`` and
    ``d = yes`` the Annex III outcome is ``excepted`` (derogated); otherwise not_applicable.
  - derogation outcome: ``m = OR of all Annex III a``; ``eff = m AND d``; applies / possible
    as usual; ``excepted`` if ``m = yes``, derogation conditions = yes and the profiling
    exception = yes (the override kicked in); otherwise not_applicable.

  So unknowns on the derogation path give ``possible``; profiling = yes always keeps the
  Annex III outcome high-risk.

Headline: highest tier among ``applies`` outcomes (prohibited > high_risk >
high_risk_derogation > transparency), else ``minimal``. Outcome dates (``in_force_on_as_of``)
are informational and do not affect the headline.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.models import (
    TIER_ORDER,
    UNKNOWN,
    Assessment,
    Condition,
    ConditionError,
    FeatureSchema,
    FeatureVector,
    Outcome,
    RawValue,
    Rule,
    Status,
    TraceItem,
    TracePart,
    Tri,
    iter_atoms,
    parse_atom,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RULES_PATH = PROJECT_ROOT / "data" / "rules.json"
FEATURES_PATH = PROJECT_ROOT / "data" / "features.json"

YES, UNK, NO = 2, 1, 0
INT_TO_TRI: tuple[Tri, Tri, Tri] = ("no", "unknown", "yes")
TRI_TO_INT = {"no": NO, "unknown": UNK, "yes": YES}

Values = Mapping[str, RawValue]
Compiled = Callable[[Values], int]

MINIMAL_SUMMARY = "No obligations under Art. 5, Annex III or Art. 50 identified."


# --------------------------------------------------------------------------- evaluation


def eval_atom(atom: str, values: Values) -> int:
    feature, expected = parse_atom(atom)
    return _atom_value(atom, feature, expected, values.get(feature, UNKNOWN))


def _atom_value(atom: str, feature: str, expected: str | None, v: RawValue) -> int:
    if v == UNKNOWN:
        return UNK
    if expected is None:
        if v == "yes":
            return YES
        if v == "no":
            return NO
        raise ConditionError(
            f"bare atom {atom!r} used on non-tristate value {v!r}; write '{feature}=<value>'"
        )
    if isinstance(v, list):
        return YES if expected in v else NO
    return YES if v == expected else NO


def compile_condition(cond: Condition) -> Compiled:
    """Turn a condition into a fast ``values -> 0/1/2`` function."""
    if isinstance(cond, str):
        feature, expected = parse_atom(cond)

        def atom(values: Values) -> int:
            return _atom_value(cond, feature, expected, values.get(feature, UNKNOWN))

        return atom
    (op, arg), = cond.items()
    if op == "not":
        inner = compile_condition(arg)
        return lambda values: YES - inner(values)
    parts = [compile_condition(c) for c in arg]
    if op == "all":

        def all_(values: Values) -> int:
            r = YES
            for p in parts:
                x = p(values)
                if x == NO:
                    return NO
                if x < r:
                    r = x
            return r

        return all_
    if op == "any":

        def any_(values: Values) -> int:
            r = NO
            for p in parts:
                x = p(values)
                if x == YES:
                    return YES
                if x > r:
                    r = x
            return r

        return any_
    raise ConditionError(f"unknown operator {op!r}")


def evaluate(cond: Condition, features: FeatureVector | Values) -> Tri:
    """Evaluate a condition to ``yes`` / ``no`` / ``unknown``."""
    values = features.raw() if isinstance(features, FeatureVector) else features
    return INT_TO_TRI[compile_condition(cond)(values)]


def _plain_status(c: int, e: int) -> Status:
    eff = min(c, YES - e)
    if eff == YES:
        return "applies"
    if eff == UNK:
        return "possible"
    return "excepted" if c == YES and e == YES else "not_applicable"


# --------------------------------------------------------------------------- rule set


class _CompiledRule:
    __slots__ = ("rule", "cond", "excs")

    def __init__(self, rule: Rule):
        self.rule = rule
        self.cond = compile_condition(rule.conditions)
        self.excs = [compile_condition(e.if_) for e in rule.exceptions]

    def raw(self, values: Values) -> tuple[int, int]:
        c = self.cond(values)
        e = NO
        for f in self.excs:
            x = f(values)
            if x > e:
                e = x
                if e == YES:
                    break
        return c, e


class RuleSet:
    """Validated, compiled rules. Build once and reuse (``assess`` accepts it directly)."""

    def __init__(self, rules: Iterable[Rule | dict[str, Any]]):
        self.rules: list[Rule] = [
            r if isinstance(r, Rule) else Rule.model_validate(r) for r in rules
        ]
        ids = [r.id for r in self.rules]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate rule ids: {sorted(dup)}")
        derog = [r for r in self.rules if r.tier == "high_risk_derogation"]
        if len(derog) > 1:
            raise ValueError(
                "at most one rule may have tier 'high_risk_derogation' (the Art. 6(3) rule), "
                f"found {[r.id for r in derog]}"
            )
        self.derogation: Rule | None = derog[0] if derog else None
        self.annex_ids: list[str] = [r.id for r in self.rules if r.is_annex_iii]
        self.by_id: dict[str, Rule] = {r.id: r for r in self.rules}
        self._compiled = {r.id: _CompiledRule(r) for r in self.rules}

    def __len__(self) -> int:
        return len(self.rules)

    def eval_ids(self, rule_ids: Iterable[str]) -> set[str]:
        """Rule ids whose statuses must be computed to know the status of ``rule_ids``."""
        need = set(rule_ids)
        if self.derogation is None:
            return need
        if self.derogation.id in need or need & set(self.annex_ids):
            need |= set(self.annex_ids) | {self.derogation.id}
        return need

    def raw(self, rule_id: str, values: Values) -> tuple[int, int]:
        """``(conditions, exceptions)`` of one rule, ignoring the Art. 6(3) interplay."""
        return self._compiled[rule_id].raw(values)

    def derogation_raw(self, values: Values) -> tuple[int, int, int] | None:
        """``(conditions, exceptions, effective)`` of the derogation rule, or None."""
        if self.derogation is None:
            return None
        c, e = self.raw(self.derogation.id, values)
        return c, e, min(c, YES - e)

    def statuses(self, values: Values, only: Iterable[str] | None = None) -> dict[str, Status]:
        """Fast path: status per rule id (all rules, or those needed for ``only``)."""
        ids = [r.id for r in self.rules] if only is None else list(self.eval_ids(only))
        out: dict[str, Status] = {}
        raws = {rid: self.raw(rid, values) for rid in ids}
        d = self.derogation_raw(values) if self.derogation and self.derogation.id in raws else None
        annex = set(self.annex_ids)
        m = NO
        for rid, (c, e) in raws.items():
            if d is not None and rid == self.derogation.id:  # type: ignore[union-attr]
                continue
            if d is None or rid not in annex:
                out[rid] = _plain_status(c, e)
                continue
            a = min(c, YES - e)
            m = max(m, a)
            if a == NO:
                out[rid] = _plain_status(c, e)
                continue
            hr = min(a, YES - d[2])
            if hr == YES:
                out[rid] = "applies"
            elif hr == UNK:
                out[rid] = "possible"
            else:
                out[rid] = "excepted" if a == YES else "not_applicable"
        if d is not None:
            dc, de, deff = d
            eff = min(m, deff)
            if eff == YES:
                st: Status = "applies"
            elif eff == UNK:
                st = "possible"
            else:
                st = "excepted" if (m == YES and dc == YES and de == YES) else "not_applicable"
            out[self.derogation.id] = st  # type: ignore[union-attr]
        return out


# --------------------------------------------------------------------------- loading


def load_rules(path: str | Path | None = None) -> list[Rule]:
    """Load ``rules.json`` (a list, or ``{"rules": [...]}``)."""
    data = json.loads(Path(path or RULES_PATH).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data["rules"]
    return [Rule.model_validate(r) for r in data]


def load_feature_schema(path: str | Path | None = None) -> FeatureSchema:
    data = json.loads(Path(path or FEATURES_PATH).read_text(encoding="utf-8"))
    return FeatureSchema.model_validate(data)


@lru_cache(maxsize=1)
def default_ruleset() -> RuleSet:
    if not RULES_PATH.exists():
        raise FileNotFoundError(f"rule base not found: {RULES_PATH}")
    return RuleSet(load_rules())


@lru_cache(maxsize=1)
def default_feature_schema() -> FeatureSchema:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"feature schema not found: {FEATURES_PATH}")
    return load_feature_schema()


def as_ruleset(rules: RuleSet | Iterable[Rule | dict[str, Any]] | None) -> RuleSet:
    if rules is None:
        return default_ruleset()
    return rules if isinstance(rules, RuleSet) else RuleSet(rules)


def as_feature_vector(features: FeatureVector | Mapping[str, Any]) -> FeatureVector:
    if isinstance(features, FeatureVector):
        return features
    if "values" in features and isinstance(features["values"], dict):
        return FeatureVector.model_validate(features)
    return FeatureVector.of(dict(features))


# --------------------------------------------------------------------------- assess


def _trace(
    cond: Condition, part: TracePart, rule_id: str, fv: FeatureVector, values: Values
) -> list[TraceItem]:
    items, seen = [], set()
    for atom in iter_atoms(cond):
        if atom in seen:
            continue
        seen.add(atom)
        feature, _ = parse_atom(atom)
        src = fv.values.get(feature)
        items.append(
            TraceItem(
                rule_id=rule_id,
                part=part,
                atom=atom,
                feature=feature,
                value=values.get(feature, UNKNOWN),
                result=INT_TO_TRI[eval_atom(atom, values)],
                confidence=src.confidence if src else None,
                evidence=src.evidence if src else None,
            )
        )
    return items


def _rule_trace(
    rule: Rule, fv: FeatureVector, values: Values, cond_part: TracePart, exc_part: TracePart
) -> list[TraceItem]:
    items = _trace(rule.conditions, cond_part, rule.id, fv, values)
    for exc in rule.exceptions:
        items += _trace(exc.if_, exc_part, rule.id, fv, values)
    return items


def headline(outcomes: Iterable[Outcome]) -> tuple[str, str | None]:
    """``(headline_tier, max_possible_tier)``."""
    outcomes = list(outcomes)
    applies = [TIER_ORDER.index(o.tier) for o in outcomes if o.status == "applies"]
    head = TIER_ORDER[min(applies)] if applies else "minimal"
    possible = [TIER_ORDER.index(o.tier) for o in outcomes if o.status == "possible"]
    best = min(possible) if possible else None
    max_possible = TIER_ORDER[best] if best is not None and best < TIER_ORDER.index(head) else None
    return head, max_possible


def _summary(head: str, max_possible: str | None) -> str:
    if head == "minimal" and max_possible is None:
        return MINIMAL_SUMMARY
    parts = []
    if head == "minimal":
        parts.append("No obligation under Art. 5, Annex III or Art. 50 definitely applies.")
    else:
        parts.append(f"Highest applicable tier: {head}.")
    if max_possible:
        parts.append(f"Depending on unknown facts, the tier could be {max_possible}.")
    return " ".join(parts)


def assess(
    features: FeatureVector | Mapping[str, Any],
    as_of: date | None = None,
    rules: RuleSet | Iterable[Rule | dict[str, Any]] | None = None,
    feature_schema: FeatureSchema | None = None,
) -> Assessment:
    """Evaluate every rule against ``features``.

    ``rules=None`` uses ``data/rules.json`` (cached); ``feature_schema`` (if given, or the
    default ``data/features.json`` when using default rules and it exists) is used to validate
    the feature vector. Every rule yields an outcome, whatever its status.
    """
    fv = as_feature_vector(features)
    if rules is None and feature_schema is None and FEATURES_PATH.exists():
        feature_schema = default_feature_schema()
    rs = as_ruleset(rules)
    if feature_schema is not None:
        fv.validate_against(feature_schema)
    as_of = as_of or date.today()
    values = fv.raw()
    statuses = rs.statuses(values)

    derog = rs.derogation
    annex = set(rs.annex_ids)
    matched_annex = []  # Annex III rules whose own result is yes or unknown
    for rid in rs.annex_ids:
        c, e = rs.raw(rid, values)
        if min(c, YES - e) > NO:
            matched_annex.append(rid)
    derog_trace = (
        _rule_trace(derog, fv, values, "art6_3_condition", "art6_3_exception") if derog else []
    )

    outcomes = []
    for rule in rs.rules:
        related: list[str] = []
        if derog is not None and rule.id == derog.id:
            trace = list(derog_trace)
            for rid in matched_annex:
                trace += _trace(rs.by_id[rid].conditions, "annex_iii", rid, fv, values)
            related = list(matched_annex)
        else:
            trace = _rule_trace(rule, fv, values, "condition", "exception")
            if derog is not None and rule.id in annex and rule.id in matched_annex:
                trace += derog_trace
                related = [derog.id]
        triggered = [
            exc for exc in rule.exceptions if compile_condition(exc.if_)(values) == YES
        ]
        outcomes.append(
            Outcome(
                rule_id=rule.id,
                tier=rule.tier,
                status=statuses[rule.id],
                addressee=rule.addressee,
                provision_ids=list(rule.provision_ids),
                label=rule.display_label,
                quote=rule.quote,
                plain_language=rule.plain_language,
                applies_from=rule.applies_from,
                applies_from_source=rule.applies_from_source,
                in_force_on_as_of=as_of >= rule.applies_from,
                trace=trace,
                triggered_exceptions=triggered,
                related_rule_ids=related,
                related_provision_ids=list(
                    dict.fromkeys(p for rid in related for p in rs.by_id[rid].provision_ids)
                ),
            )
        )
    head, max_possible = headline(outcomes)
    return Assessment(
        outcomes=outcomes,
        headline_tier=head,
        max_possible_tier=max_possible,
        as_of=as_of,
        summary=_summary(head, max_possible),
    )


# --------------------------------------------------------------------------- rule checks


def check_rules(
    rules: RuleSet | Iterable[Rule | dict[str, Any]], schema: FeatureSchema
) -> list[str]:
    """Problems with rules (and feature ``requires``) against a feature schema.

    Checks: every referenced feature exists; bare atoms only on tristate features;
    ``feature=value`` values are allowed values (``yes``/``no`` for tristate).
    """
    rs = as_ruleset(rules)
    problems: list[str] = []

    def check(cond: Condition, where: str) -> None:
        for atom in iter_atoms(cond):
            feature, value = parse_atom(atom)
            fdef = schema.get(feature)
            if fdef is None:
                problems.append(f"{where}: unknown feature {feature!r}")
            elif value is None and fdef.type != "tristate":
                problems.append(f"{where}: bare atom {atom!r} on {fdef.type} feature")
            elif value is not None:
                allowed = ["yes", "no"] if fdef.type == "tristate" else fdef.values
                if value not in allowed:
                    problems.append(f"{where}: {atom!r} value not in {allowed}")

    for rule in rs.rules:
        check(rule.conditions, f"{rule.id} conditions")
        for i, exc in enumerate(rule.exceptions):
            check(exc.if_, f"{rule.id} exception {i}")
    for fdef in schema.features:
        if fdef.requires is not None:
            check(fdef.requires, f"feature {fdef.name} requires")
    return problems
