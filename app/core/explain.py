"""Template explanations built from engine traces (Phase 7).

Each explanation has: header (label, tier, status), the rule's plain-language sentence, the
verbatim quote from ``rules.json``, a "because" list (feature -> value -> evidence), the
applies-from date and an EUR-Lex link.

``polish(explanation, outcome, llm=None)`` is an optional rewording hook (off by default: no
``llm`` callable means the template is returned). The callable receives the template text and
returns new text. The result is discarded in favour of the template if it cites any
provision ("Article N(...)", "Art. N(...)", "Annex III point ...") that is not one of the
outcome's ``provision_ids`` (or an ancestor of one, e.g. "Article 5" for ``art5.1.f``), its
``applies_from_source``, its ``related_provision_ids`` (Art. 6(3) for an Annex III outcome
whose derogation was consulted, and vice versa) or a triggered exception's provision ids.
Verbatim quotes (rule quote, triggered exception quotes) are removed before the check, since
the legal text itself may mention other provisions.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping

from pydantic import BaseModel, Field

from app.core.models import (
    UNKNOWN,
    Assessment,
    FeatureSchema,
    Outcome,
    Provision,
    RawValue,
    provision_label,
)

EURLEX_URL = "https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng"

TIER_LABELS = {
    "prohibited": "Prohibited practice",
    "high_risk": "High-risk",
    "high_risk_derogation": "Annex III derogation (document the assessment and register)",
    "transparency": "Transparency obligation",
}
STATUS_LABELS = {
    "applies": "applies",
    "possible": "possibly applies",
    "not_applicable": "does not apply",
    "excepted": "exception applies",
}
_MONTHS = (
    "January February March April May June July August September October November December"
).split()


class BecauseItem(BaseModel):
    feature: str
    question: str
    value: str
    result: str
    part: str
    evidence: str | None = None


class Explanation(BaseModel):
    rule_id: str
    header: str
    plain_language: str
    status_sentence: str
    quote: str
    because: list[BecauseItem] = Field(default_factory=list)
    unknown_features: list[str] = Field(default_factory=list)
    applies_from_text: str
    eurlex_url: str
    text: str


def format_date(d) -> str:
    return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"


def _fmt_value(v: RawValue) -> str:
    if isinstance(v, list):
        return ", ".join(v) if v else "none"
    return v


def _status_sentence(o: Outcome) -> str:
    if o.status == "applies":
        return "Based on the facts given, this applies."
    if o.status == "possible":
        return "This may apply; it depends on facts that are still unknown (see below)."
    if o.status == "excepted":
        if o.tier == "high_risk" and o.related_rule_ids and not o.triggered_exceptions:
            return (
                "The use case matches, but the derogation for systems that do not pose a "
                f"significant risk applies instead (see {o.related_rule_ids[0]})."
            )
        return "The conditions are met, but an exception applies."
    return "Based on the facts given, this does not apply."


def explain_outcome(
    outcome: Outcome,
    schema: FeatureSchema | None = None,
    provisions: Mapping[str, Provision] | None = None,
) -> Explanation:
    header = f"{outcome.label} - {TIER_LABELS[outcome.tier]} - {STATUS_LABELS[outcome.status]}"
    because, unknown, seen = [], [], set()
    for t in outcome.trace:
        if t.feature in seen:
            continue
        seen.add(t.feature)
        fdef = schema.get(t.feature) if schema is not None else None
        question = fdef.question if fdef is not None and fdef.question else t.feature
        if t.value == UNKNOWN:
            unknown.append(t.feature)
        because.append(
            BecauseItem(
                feature=t.feature,
                question=question,
                value=_fmt_value(t.value),
                result=t.result,
                part=t.part,
                evidence=t.evidence,
            )
        )
    prov = (provisions or {}).get(outcome.provision_ids[0])
    url = prov.eurlex_url if prov is not None and prov.eurlex_url else EURLEX_URL
    applies_from_text = (
        f"Applies from {format_date(outcome.applies_from)} "
        f"({provision_label(outcome.applies_from_source)})"
        + ("." if outcome.in_force_on_as_of else "; not yet applicable on the assessment date.")
    )
    status_sentence = _status_sentence(outcome)

    lines = [header, outcome.plain_language, status_sentence, f'Legal text: "{outcome.quote}"']
    for exc in outcome.triggered_exceptions:
        if exc.quote:
            lines.append(f'Exception: "{exc.quote}"')
    known = [b for b in because if b.value != UNKNOWN]
    if known:
        lines.append("Because:")
        for b in known:
            ev = f' (evidence: "{b.evidence}")' if b.evidence else ""
            lines.append(f"- {b.question}: {b.value}{ev}")
    if unknown:
        lines.append("Still unknown: " + ", ".join(unknown))
    lines += [applies_from_text, f"Source: {url}"]

    return Explanation(
        rule_id=outcome.rule_id,
        header=header,
        plain_language=outcome.plain_language,
        status_sentence=status_sentence,
        quote=outcome.quote,
        because=because,
        unknown_features=unknown,
        applies_from_text=applies_from_text,
        eurlex_url=url,
        text="\n".join(line for line in lines if line),
    )


def explain_assessment(
    assessment: Assessment,
    schema: FeatureSchema | None = None,
    provisions: Mapping[str, Provision] | None = None,
    statuses: Iterable[str] = ("applies", "possible", "excepted"),
) -> list[Explanation]:
    wanted = set(statuses)
    return [
        explain_outcome(o, schema, provisions) for o in assessment.outcomes if o.status in wanted
    ]


# --------------------------------------------------------------------------- citation check

_ARTICLE_RE = re.compile(
    r"\bArt(?:icles?|s?\.)\s*(\d+[a-z]?)((?:\s*\([0-9a-z]+\))*)"
    r"(?:,\s*point\s*((?:\s*\([0-9a-z]+\))+))?"
)
_ANNEX_RE = re.compile(
    r"\bAnnex\s+([IVX]+)\b(?:,?\s*(?:point|section|no\.)\s*(\d+)((?:\s*\([0-9a-z]+\))*))?",
    re.IGNORECASE,
)
_PAREN_RE = re.compile(r"\(([0-9a-z]+)\)")
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9}


def find_references(text: str) -> list[str]:
    """Provision ids cited in free text, e.g. "Article 5(1)(f)" -> ``art5.1.f``,
    "Annex III point 4(a)" -> ``annex3.4.a``."""
    refs = []
    for m in _ARTICLE_RE.finditer(text):
        points = _PAREN_RE.findall((m.group(2) or "") + (m.group(3) or ""))
        refs.append(".".join([f"art{m.group(1)}", *points]))
    for m in _ANNEX_RE.finditer(text):
        num = _ROMAN.get(m.group(1).upper(), m.group(1))
        parts = [f"annex{num}"]
        if m.group(2):
            parts.append(m.group(2))
            parts += _PAREN_RE.findall(m.group(3) or "")
        refs.append(".".join(parts))
    return refs


def allowed_references(outcome: Outcome) -> set[str]:
    allowed = set(outcome.provision_ids) | set(outcome.related_provision_ids)
    allowed.add(outcome.applies_from_source)
    for exc in outcome.triggered_exceptions:
        allowed |= set(exc.provision_ids)
    return allowed


def _is_allowed(ref: str, allowed: set[str]) -> bool:
    return any(ref == a or a.startswith(ref + ".") for a in allowed)


def citations_ok(text: str, outcome: Outcome) -> bool:
    """True if every provision cited in ``text`` (outside verbatim quotes) is allowed."""
    for q in [outcome.quote] + [e.quote for e in outcome.triggered_exceptions]:
        if q:
            text = text.replace(q, " ")
    allowed = allowed_references(outcome)
    return all(_is_allowed(r, allowed) for r in find_references(text))


def polish(
    explanation: Explanation,
    outcome: Outcome,
    llm: Callable[[str], str] | None = None,
) -> str:
    """Optionally reword ``explanation.text`` with ``llm``; fall back to the template on any
    error, empty output, or a citation outside the outcome's provisions."""
    if llm is None:
        return explanation.text
    try:
        out = llm(explanation.text)
    except Exception:
        return explanation.text
    if not isinstance(out, str) or not out.strip() or not citations_ok(out, outcome):
        return explanation.text
    return out
