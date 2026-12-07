"""Counterfactual search (Phase 6): minimal feature edits that reach a target.

``search(features, target, max_edits=3, ...) -> list[Counterfactual]``

Targets (:class:`~app.core.models.CounterfactualTarget`):

* ``escape_tier`` T: let E = rules of tier T that currently ``apply`` (if none: those that are
  ``possible``). Reached when every rule in E is ``not_applicable``/``excepted`` and no other
  rule of tier T becomes ``applies`` or newly ``possible``. Nothing in E -> ``[]``.
* ``enter_tier`` T: reached when some rule of tier T ``applies``. Already applies -> ``[]``.
* ``flip_rule`` R: applies -> not_applicable/excepted; not_applicable/excepted -> applies;
  possible -> any definite status.

Edit space: features with ``editable_in_whatif = true`` that are referenced by the rules that
decide the target (plus features in their ``requires``, transitively). One edit is: set a
tristate to the other of yes/no; set an enum to another allowed value; add or remove one code
of a multi_enum (only codes the relevant rules mention). Features whose value is ``unknown``
are only edited when ``resolve_unknowns=True``. After all edits, every edited feature's
``requires`` condition must evaluate to ``yes``.

Breadth-first by edit count: all valid edit sets of the smallest size that reach the target,
ranked by fewest side effects (other rules whose status changed), capped at ``max_results``.
Because smaller sizes were exhausted first, no strict subset of a result reaches the target.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from itertools import combinations
from typing import Any

from app.core.engine import (
    YES,
    RuleSet,
    as_feature_vector,
    as_ruleset,
    assess,
    compile_condition,
    default_feature_schema,
)
from app.core.models import (
    UNKNOWN,
    Condition,
    Counterfactual,
    CounterfactualTarget,
    FeatureSchema,
    FeatureVector,
    RawValue,
    Rule,
    Status,
    iter_atoms,
    parse_atom,
)

Unit = tuple[str, str, Any]  # (feature, "set" | "add" | "remove", value)
INACTIVE = ("not_applicable", "excepted")


# --------------------------------------------------------------------------- targets


def target_rules(rs: RuleSet, target: CounterfactualTarget) -> list[str]:
    """Rules the target is about (their changes are not side effects)."""
    if target.kind == "flip_rule":
        if target.rule_id not in rs.by_id:
            raise ValueError(f"unknown rule id {target.rule_id!r}")
        return [target.rule_id]
    return [r.id for r in rs.rules if r.tier == target.tier]


def _escape_set(target_ids: list[str], before: Mapping[str, Status]) -> list[str]:
    applies = [r for r in target_ids if before[r] == "applies"]
    return applies or [r for r in target_ids if before[r] == "possible"]


def _reached(
    target: CounterfactualTarget,
    target_ids: list[str],
    before: Mapping[str, Status],
    after: Mapping[str, Status],
) -> bool:
    if target.kind == "enter_tier":
        return any(after[r] == "applies" for r in target_ids)
    if target.kind == "flip_rule":
        b, a = before[target.rule_id], after[target.rule_id]  # type: ignore[index]
        if b == "applies":
            return a in INACTIVE
        if b in INACTIVE:
            return a == "applies"
        return a != "possible"
    escape = set(_escape_set(target_ids, before))
    for r in target_ids:
        if r in escape:
            if after[r] not in INACTIVE:
                return False
        elif after[r] == "applies" or (after[r] == "possible" and before[r] != "possible"):
            return False
    return True


def _trivial(target: CounterfactualTarget, target_ids: list[str], before: Mapping[str, Status]):
    """True if there is nothing to search for."""
    if target.kind == "escape_tier":
        return not _escape_set(target_ids, before)
    if target.kind == "enter_tier":
        return any(before[r] == "applies" for r in target_ids)
    return False


# --------------------------------------------------------------------------- edit units


def _relevant(rs: RuleSet, eval_ids: Iterable[str], schema: FeatureSchema):
    """Relevant feature names and the multi_enum codes mentioned for each."""
    conds: list[Condition] = []
    for rid in eval_ids:
        rule: Rule = rs.by_id[rid]
        conds.append(rule.conditions)
        conds += [e.if_ for e in rule.exceptions]
    features: set[str] = set()
    codes: dict[str, set[str]] = {}
    pending = list(conds)
    while pending:
        cond = pending.pop()
        for atom in iter_atoms(cond):
            f, v = parse_atom(atom)
            if v is not None:
                codes.setdefault(f, set()).add(v)
            if f not in features:
                features.add(f)
                fdef = schema.get(f)
                if fdef is not None and fdef.requires is not None:
                    pending.append(fdef.requires)
    return features, codes


def edit_units(
    values: Mapping[str, RawValue],
    schema: FeatureSchema,
    features: set[str],
    codes: Mapping[str, set[str]],
    resolve_unknowns: bool = False,
) -> list[Unit]:
    units: list[Unit] = []
    for fdef in schema.features:  # schema order keeps results deterministic
        name = fdef.name
        if name not in features or not fdef.editable_in_whatif:
            continue
        cur = values.get(name, UNKNOWN)
        if cur == UNKNOWN and not resolve_unknowns:
            continue
        if fdef.type == "tristate":
            units += [(name, "set", v) for v in ("yes", "no") if v != cur]
        elif fdef.type == "enum":
            units += [(name, "set", v) for v in fdef.values if v != cur]
        else:
            base = [] if cur == UNKNOWN else list(cur)
            if cur == UNKNOWN:
                units.append((name, "set", []))
            for code in fdef.values:
                if code in codes.get(name, ()):
                    units.append((name, "remove" if code in base else "add", code))
    return units


def _apply(values: Mapping[str, RawValue], units: tuple[Unit, ...]) -> dict[str, RawValue] | None:
    """Apply a combination of units; ``None`` if they conflict."""
    new = dict(values)
    kinds: dict[str, str] = {}
    for feature, op, arg in units:
        prev = kinds.get(feature)
        if prev is not None and (prev == "set" or op == "set"):
            return None  # one 'set' per feature, never mixed with add/remove
        kinds[feature] = op
        if op == "set":
            new[feature] = arg
        else:
            cur = new.get(feature, UNKNOWN)
            cur = [] if cur == UNKNOWN else list(cur)
            new[feature] = sorted(cur + [arg]) if op == "add" else [c for c in cur if c != arg]
    return new


# --------------------------------------------------------------------------- summary


def _fmt(value: RawValue) -> str:
    if isinstance(value, list):
        return ", ".join(value) if value else "none"
    return value


def summarize(
    edits: Mapping[str, RawValue],
    target: CounterfactualTarget,
    rs: RuleSet,
    before: Mapping[str, Status],
    after: Mapping[str, Status],
    target_ids: list[str],
    schema: FeatureSchema,
    side_effects: list[str],
) -> str:
    conds = []
    for feature, value in edits.items():
        fdef = schema.get(feature)
        q = fdef.question if fdef is not None and fdef.question else feature
        conds.append(f'"{q}" → {_fmt(value)}')
    effects = []
    for rid in target_ids:
        b, a = before[rid], after[rid]
        if a == b:
            continue
        rule = rs.by_id[rid]
        text = (rule.plain_language or rule.id).rstrip(". ")
        if a == "applies":
            verb = "would apply"
        elif a == "possible":
            verb = "might apply"
        elif b == "possible":
            verb = "would not apply"
        else:
            verb = "would no longer apply"
        effects.append(f"{text} {verb} ({rule.display_label})")
    out = f"If {' and '.join(conds)}, then {'; '.join(effects) or 'the target is reached'}."
    if side_effects:
        out += " Other changes: " + ", ".join(
            f"{rid} {before[rid]} → {after[rid]}" for rid in side_effects
        ) + "."
    return out


# --------------------------------------------------------------------------- search


def search(
    features: FeatureVector | Mapping[str, Any],
    target: CounterfactualTarget | Mapping[str, Any],
    max_edits: int = 3,
    *,
    rules: RuleSet | Iterable[Rule | dict[str, Any]] | None = None,
    feature_schema: FeatureSchema | None = None,
    resolve_unknowns: bool = False,
    as_of: date | None = None,
    max_results: int = 5,
) -> list[Counterfactual]:
    fv = as_feature_vector(features)
    if not isinstance(target, CounterfactualTarget):
        target = CounterfactualTarget.model_validate(target)
    rs = as_ruleset(rules)
    schema = feature_schema if feature_schema is not None else default_feature_schema()
    values = fv.raw()

    target_ids = target_rules(rs, target)
    eval_ids = rs.eval_ids(target_ids)
    before_t = rs.statuses(values, only=target_ids)
    if _trivial(target, target_ids, before_t):
        return []

    feats, codes = _relevant(rs, eval_ids, schema)
    units = edit_units(values, schema, feats, codes, resolve_unknowns)
    requires = {
        f.name: compile_condition(f.requires) for f in schema.features if f.requires is not None
    }

    found: list[dict[str, RawValue]] = []
    for size in range(1, max_edits + 1):
        for combo in combinations(units, size):
            new = _apply(values, combo)
            if new is None:
                continue
            edited = {u[0] for u in combo}
            if any(f in requires and requires[f](new) != YES for f in edited):
                continue
            if _reached(target, target_ids, before_t, rs.statuses(new, only=target_ids)):
                found.append({f: new[f] for f in sorted(edited)})
        if found:
            break

    before_all = rs.statuses(values)
    ranked = []
    for i, edits in enumerate(found):
        after_all = rs.statuses({**values, **edits})
        side = [
            r.id for r in rs.rules
            if r.id not in target_ids and before_all[r.id] != after_all[r.id]
        ]
        ranked.append((len(side), i, edits, side, after_all))
    ranked.sort(key=lambda t: (t[0], t[1]))

    out = []
    for _n, _i, edits, side, after_all in ranked[:max_results]:
        new_fv = fv.with_values(edits)
        out.append(
            Counterfactual(
                edits=edits,
                target=target,
                assessment=assess(new_fv, as_of=as_of, rules=rs),
                side_effects=side,
                summary=summarize(
                    edits, target, rs, before_all, after_all, target_ids, schema, side
                ),
            )
        )
    return out
