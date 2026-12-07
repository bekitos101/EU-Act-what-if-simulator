"""Before/after comparison of two assessments (Phase 6).

* ``added``   rules whose status became ``applies``/``possible`` (was ``not_applicable``/
  ``excepted`` or absent).
* ``removed`` rules whose status was ``applies``/``possible`` and no longer is.
* ``status_changed`` every other status difference (e.g. applies -> possible,
  not_applicable -> excepted).
* ``causes[rule_id]`` = changed features that appear in that rule's trace (before or after).
"""

from __future__ import annotations

from app.core.models import (
    Assessment,
    Comparison,
    FeatureChange,
    FeatureVector,
    HeadlineChange,
    StatusChange,
)

ACTIVE = ("applies", "possible")


def changed_features(fb: FeatureVector, fa: FeatureVector) -> list[FeatureChange]:
    out = []
    for name in sorted(set(fb.values) | set(fa.values)):
        b, a = fb.get(name), fa.get(name)
        if b != a:
            out.append(FeatureChange(feature=name, before=b, after=a))
    return out


def compare(
    before: Assessment, after: Assessment, fb: FeatureVector, fa: FeatureVector
) -> Comparison:
    changes = changed_features(fb, fa)
    changed_names = [c.feature for c in changes]
    ob, oa = before.by_rule(), after.by_rule()

    added, removed, status_changed = [], [], []
    for rid in list(ob) + [r for r in oa if r not in ob]:
        sb = ob[rid].status if rid in ob else "not_applicable"
        sa = oa[rid].status if rid in oa else "not_applicable"
        if sb == sa:
            continue
        if sa in ACTIVE and sb not in ACTIVE:
            added.append(rid)
        elif sb in ACTIVE and sa not in ACTIVE:
            removed.append(rid)
        else:
            status_changed.append(StatusChange(rule_id=rid, before=sb, after=sa))

    causes: dict[str, list[str]] = {}
    for rid in added + removed + [s.rule_id for s in status_changed]:
        feats: set[str] = set()
        for o in (ob.get(rid), oa.get(rid)):
            if o is not None:
                feats |= o.trace_features()
        causes[rid] = [f for f in changed_names if f in feats]

    headline_change = None
    if before.headline_tier != after.headline_tier:
        headline_change = HeadlineChange(before=before.headline_tier, after=after.headline_tier)

    return Comparison(
        before=before,
        after=after,
        changed_features=changes,
        added=added,
        removed=removed,
        status_changed=status_changed,
        headline_change=headline_change,
        causes=causes,
    )

