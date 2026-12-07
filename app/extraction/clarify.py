"""Clarifying questions (Phase 4, step 4).

A feature is a candidate if its value is ``unknown`` or its confidence is below ``threshold``,
it is referenced by at least one rule, and its ``requires`` condition is not ``no``.
Its impact is the number of rules whose status would change, compared with the current
values, for at least one alternative value of the feature:

* tristate: ``yes`` and ``no``
* enum: every listed value
* multi_enum: ``[]`` and each single code (if unknown), or the current list with each code
  toggled (if known)

Candidates with impact > 0 are returned, highest impact first (ties in schema order).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

from app.core.engine import RuleSet, as_feature_vector, as_ruleset, evaluate
from app.core.models import (
    UNKNOWN,
    ClarifyingQuestion,
    FeatureDef,
    FeatureSchema,
    FeatureVector,
    RawValue,
    Rule,
)

DEFAULT_THRESHOLD = 0.6


def default_threshold() -> float:
    return float(os.environ.get("CLARIFY_THRESHOLD", DEFAULT_THRESHOLD))


def alternatives(fdef: FeatureDef, current: RawValue) -> list[RawValue]:
    """Values to try for ``fdef`` (current value excluded)."""
    if fdef.type == "tristate":
        options: list[RawValue] = ["yes", "no"]
    elif fdef.type == "enum":
        options = list(fdef.values)
    elif current == UNKNOWN or not isinstance(current, list):
        options = [[]] + [[v] for v in fdef.values]
    else:
        options = [sorted(set(current) ^ {v}) for v in fdef.values]
    return [o for o in options if o != current]


def impact(
    rs: RuleSet, values: dict[str, RawValue], fdef: FeatureDef, base: dict[str, str] | None = None
) -> int:
    """Number of rules whose status changes for at least one alternative value of ``fdef``."""
    base = base if base is not None else rs.statuses(values)
    changed: set[str] = set()
    for alt in alternatives(fdef, values.get(fdef.name, UNKNOWN)):
        statuses = rs.statuses({**values, fdef.name: alt})
        changed |= {rid for rid, st in statuses.items() if base.get(rid) != st}
    return len(changed)


def clarifying_questions(
    features: FeatureVector | dict[str, Any],
    rules: RuleSet | Iterable[Rule | dict[str, Any]],
    schema: FeatureSchema,
    threshold: float | None = None,
    limit: int | None = None,
) -> list[ClarifyingQuestion]:
    """Questions for uncertain features that could change an outcome, ranked by impact."""
    threshold = default_threshold() if threshold is None else threshold
    fv = as_feature_vector(features)
    rs = as_ruleset(rules)
    values = fv.raw()
    referenced: set[str] = set()
    for rule in rs.rules:
        referenced |= rule.features()
    base = rs.statuses(values)
    ranked: list[tuple[int, int, ClarifyingQuestion]] = []
    for pos, fdef in enumerate(schema.features):
        if fdef.name not in referenced:
            continue
        fval = fv.values.get(fdef.name)
        uncertain = fval is None or fval.value == UNKNOWN or fval.confidence < threshold
        if not uncertain:
            continue
        if fdef.requires is not None and evaluate(fdef.requires, values) == "no":
            continue
        n = impact(rs, values, fdef, base)
        if n > 0:
            q = ClarifyingQuestion(feature=fdef.name, question=fdef.question or fdef.name, impact=n)
            ranked.append((-n, pos, q))
    ranked.sort(key=lambda t: (t[0], t[1]))
    out = [q for _, _, q in ranked]
    return out[:limit] if limit is not None else out
