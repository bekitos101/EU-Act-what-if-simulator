"""Deterministic answer composers for the chat (Phase 8b).

No language model writes legal content here. Every answer is built from:

* the engine's :class:`~app.core.models.Assessment` (statuses, traces, verbatim rule quotes,
  ``applies_from`` + source, addressee, ``plain_language`` from ``rules.json``);
* the provision texts of ``data/processed/provisions.json`` (quoted verbatim: a quote is always
  the full text, or a prefix of it ending at a clause boundary, so it stays an exact substring);
* the counterfactual search (minimal fact changes).

Every composer returns an :class:`Answer` with the markdown, the provision ids it cites and
the verbatim quotes it contains; :func:`citation_problems` checks that every provision the text
mentions (outside quotes and the fixed scope notes) is cited and exists.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from app.chat.state import Suggestion
from app.core import counterfactual
from app.core.engine import RuleSet
from app.core.explain import EURLEX_URL, TIER_LABELS, find_references, format_date
from app.core.models import (
    UNKNOWN,
    Assessment,
    CounterfactualTarget,
    FeatureSchema,
    FeatureVector,
    Outcome,
    Provision,
    RawValue,
    provision_label,
)

DISCLAIMER = (
    "Educational tool, not legal advice. The consolidated text used here is a documentation "
    "tool without legal effect; only the texts published in the Official Journal of the "
    "European Union are authentic."
)
#: fixed scope notes: they name provisions OUTSIDE the modelled text on purpose, so the
#: citation check skips them (documented in DECISIONS.md, Phase 8b)
SCOPE_NOTE_HIGH_RISK = (
    "The detailed requirements for high-risk systems (Articles 8 to 27: risk management, data "
    "governance, technical documentation, human oversight, conformity assessment and so on) "
    "are outside this tool's scope: it only tells you whether the system is classified as "
    "high-risk and from when."
)
SCOPE_NOTE_DECLINE = (
    "That is outside what this tool models. It covers only the prohibited practices "
    "(Article 5), the high-risk use cases of Annex III with the Article 6(3) derogation, the "
    "transparency obligations of Article 50 and when these apply (Article 111(4), Article 113). "
    "It does not cover the detailed high-risk requirements (Articles 8 to 27), general-purpose "
    "AI models (Chapter V), product legislation under Annex I, penalties, liability, or other "
    "laws such as data protection or copyright."
)
CAPABILITIES = (
    "I can assess an AI system against the EU AI Act's **prohibited practices** (Article 5), "
    "the **high-risk use cases** of Annex III (with the derogation in Article 6(3) and 6(4)), "
    "and the **transparency obligations** of Article 50, including when each applies "
    "(Article 111(4), Article 113).\n\n"
    "Describe your system in a few sentences. Then you can ask *why* a result applies, *when* "
    "it applies, *who* has to comply and *what to do*; correct facts (\"actually, it is only "
    "used for ...\"); explore changes (\"what if we sold it to retail stores?\"); ask *how to "
    "avoid* a result; or ask what a provision says (\"what does Article 50 require?\")."
)
CAPABILITY_CITATIONS = ["art5", "annex3", "art6.3", "art6.4", "art50", "art111.4", "art113"]
EXEMPT_TEXTS = (SCOPE_NOTE_HIGH_RISK, SCOPE_NOTE_DECLINE)
IN_SCOPE_ARTICLES = {"3", "5", "6", "50", "111", "113"}

TIER_NAME = {
    "prohibited": "prohibited",
    "high_risk": "high-risk",
    "high_risk_derogation": "covered by the Annex III derogation (document and register)",
    "transparency": "subject to transparency obligations",
    "minimal": "without obligations identified under Article 5, Annex III or Article 50",
}
ADDRESSEE = {
    "provider": "the **provider** (who develops the system or has it developed and places it "
                "on the market or puts it into service under its own name)",
    "deployer": "the **deployer** (who uses the system under its own authority)",
    "provider_and_deployer": "**providers and deployers** (placing on the market, putting "
                             "into service and use are all covered)",
}
TIER_ORDER = ("prohibited", "high_risk", "high_risk_derogation", "transparency")
TIER_WORDS = [
    ("high_risk_derogation", r"\b(derogation|exempt(ion)?\s+from\s+high|document\s+and\s+"
                             r"register|registration)"),
    ("prohibited", r"\b(prohibit\w*|ban\w*|forbidden|illegal|not\s+allowed)"),
    ("high_risk", r"\bhigh[- ]?risk"),
    ("transparency", r"\b(transparen\w*|disclos\w*|label\w*|watermark\w*|inform\s+people|"
                     r"tell\s+people|mark(ed|ing)?)\b"),
]


@dataclass
class Answer:
    markdown: str
    citations: list[str] = field(default_factory=list)
    quotes: list[str] = field(default_factory=list)
    suggestions: list[Suggestion] = field(default_factory=list)

    def add(self, other: Answer) -> None:
        self.markdown += other.markdown
        self.citations += other.citations
        self.quotes += other.quotes
        self.suggestions += other.suggestions


def tier_in(message: str) -> str | None:
    for tier, pattern in TIER_WORDS:
        if re.search(pattern, message, re.I):
            return tier
    return None


def short(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


def fmt_value(v: RawValue) -> str:
    if isinstance(v, list):
        return ", ".join(v) if v else "none"
    return v


def quote_md(text: str) -> str:
    return "> " + text.replace("\n", " ") + "\n"


def dedupe(items: Iterable[str]) -> list[str]:
    seen: dict[str, None] = {}
    for i in items:
        seen.setdefault(i, None)
    return list(seen)


# =========================================================================== citation check


def _strip(text: str, removals: Iterable[str]) -> str:
    for r in sorted({r for r in removals if r}, key=len, reverse=True):
        text = text.replace(r, " ")
    return text


def _covered(ref: str, citations: Iterable[str]) -> bool:
    return any(ref == c or c.startswith(ref + ".") for c in citations)


def citation_problems(
    text: str,
    citations: Iterable[str],
    provisions: Mapping[str, Provision],
    quotes: Iterable[str] = (),
) -> list[str]:
    """Problems with the provisions a reply mentions: every reference outside verbatim quotes
    and the fixed scope notes must be a cited provision or an ancestor of one, and every
    citation must exist in provisions.json (same reference parser as explain.py)."""
    citations = list(citations)
    problems = [f"citation {c!r} does not exist" for c in citations if c not in provisions]
    body = _strip(text, list(quotes) + list(EXEMPT_TEXTS))
    for ref in find_references(body):
        if not _covered(ref, citations):
            problems.append(f"mentions {ref!r} without citing it")
    return problems


def complete_citations(
    text: str, citations: Iterable[str], provisions: Mapping[str, Provision],
    quotes: Iterable[str] = (),
) -> list[str]:
    """Citations plus every existing provision the text mentions (outside quotes / notes)."""
    out = list(citations)
    body = _strip(text, list(quotes) + list(EXEMPT_TEXTS))
    for ref in find_references(body):
        if ref in provisions and not _covered(ref, out):
            out.append(ref)
    return dedupe(out)


# =========================================================================== provisions


def link(pid: str, provisions: Mapping[str, Provision]) -> str:
    prov = provisions.get(pid)
    label = prov.label if prov is not None else provision_label(pid)
    url = prov.eurlex_url if prov is not None and prov.eurlex_url else EURLEX_URL
    return f"[{label}]({url})"


def quotable(text: str, max_chars: int = 1500) -> str:
    """The full text, or (if longer) its longest prefix ending at a sentence / clause end that
    fits; always an exact substring. A trailing ``;``/``; and``/``; or`` is dropped."""
    if len(text) > max_chars:
        cut = text[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("; "))
        text = cut[: end + 1] if end > 0 else cut.rsplit(" ", 1)[0]
    for tail in ("; and", "; or", ";", ","):
        if text.endswith(tail):
            return text[: -len(tail)]
    return text


class ProvisionIndex:
    """Article-reference parsing and BM25 keyword retrieval over the in-scope provisions."""

    SYNONYMS = {
        "deepfake": "deep fake", "deepfakes": "deep fake", "chatbot": "interact directly",
        "chatbots": "interact directly", "bot": "interact directly", "face": "facial",
        "faces": "facial", "hiring": "recruitment selection", "recruiting": "recruitment",
        "cv": "recruitment applications", "cvs": "recruitment applications",
        "credit": "creditworthiness credit score", "police": "law enforcement",
        "ban": "prohibited", "banned": "prohibited", "bans": "prohibited",
        "watermark": "marked machine-readable", "label": "marked disclose",
        "labelling": "marked disclose", "emotions": "emotion", "school": "education",
        "schools": "education", "students": "education", "exam": "education tests",
        "elections": "election voting", "voting": "election voting", "insurance": "insurance",
        "dates": "apply from", "date": "apply from", "when": "apply from",
    }
    STOP = set(
        "the a an of to in on for and or is are be by with what which does do that this it as "
        "at from under ai act article art annex point paragraph about tell me say says mean "
        "means require requires required how can i we my our there any shall".split()
    )

    def __init__(self, provisions: Mapping[str, Provision], rules: RuleSet | None = None):
        self.provisions = provisions
        self.rules = rules
        ids = list(provisions)
        self.leaves = [p for p in ids if not any(q.startswith(p + ".") for q in ids)]
        self.docs = {pid: self._tokens(self._doc(provisions[pid])) for pid in self.leaves}
        self.df: Counter = Counter()
        for toks in self.docs.values():
            self.df.update(set(toks))
        self.avgdl = sum(len(t) for t in self.docs.values()) / max(1, len(self.docs))

    @staticmethod
    def _doc(p: Provision) -> str:
        return f"{p.label} {p.title} {p.text}"

    @classmethod
    def _stem(cls, w: str) -> str:
        for suf in ("ing", "ies", "es", "s", "ed"):
            if len(w) > 4 and w.endswith(suf):
                return w[: -len(suf)]
        return w

    @classmethod
    def _tokens(cls, text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return [cls._stem(w) for w in words if w not in cls.STOP and len(w) > 1]

    def _query_tokens(self, query: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", query.lower())
        expanded = []
        for w in words:
            expanded.append(w)
            if w in self.SYNONYMS:
                expanded += self.SYNONYMS[w].split()
        return [self._stem(w) for w in expanded if w not in self.STOP and len(w) > 1]

    def search(self, query: str, top: int = 2) -> list[tuple[str, float]]:
        q = self._query_tokens(query)
        if not q:
            return []
        n = len(self.docs)
        scores = []
        for pid, toks in self.docs.items():
            tf = Counter(toks)
            s = 0.0
            for t in set(q):
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                f = tf[t]
                s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(toks) / self.avgdl))
            if s > 0:
                scores.append((pid, s))
        scores.sort(key=lambda t: -t[1])
        if not scores:
            return []
        best = scores[0][1]
        return [(p, s) for p, s in scores[:top] if s >= 0.7 * best]

    # ------------------------------------------------------------------ references

    REF_RE = re.compile(
        r"\b(?:art(?:icle)?s?\.?)\s*(\d+[a-z]?)\s*((?:\(\s*[0-9a-z]+\s*\)\s*)*)"
        r"(?:,?\s*(?:first|second|third|fourth)\s+subparagraph)?"
        r"(?:,?\s*point\s*((?:\(\s*[0-9a-z]+\s*\)\s*)+|[a-z]{1,2}\b))?",
        re.I,
    )
    ANNEX_RE = re.compile(
        r"\bannex\s+(iii|3|i|ii|iv|v|vi|vii|viii|ix|x|xi|xii|xiii)\b"
        r"(?:,?\s*(?:point|no\.?|section)?\s*(\d+)\s*((?:\(\s*[a-z]\s*\))|[a-z]\b)?)?",
        re.I,
    )

    def parse_refs(self, text: str) -> list[tuple[str, bool]]:
        """``[(provision id or article label, in_scope)]`` for the references in ``text``.
        Ids are resolved to the nearest existing provision (``art5.1.z`` -> ``art5.1``)."""
        out: list[tuple[str, bool]] = []
        for m in self.REF_RE.finditer(text):
            art = m.group(1).lower()
            parts = re.findall(r"\(\s*([0-9a-z]+)\s*\)", m.group(2) or "")
            point = m.group(3) or ""
            parts += re.findall(r"\(\s*([0-9a-z]+)\s*\)", point) or (
                [point.strip().lower()] if point.strip() else []
            )
            if art not in IN_SCOPE_ARTICLES:
                out.append((f"Article {art}", False))
                continue
            out.append((self.nearest(".".join([f"art{art}", *[p.lower() for p in parts]])), True))
        for m in self.ANNEX_RE.finditer(text):
            num = m.group(1).lower()
            if num not in ("iii", "3"):
                out.append((f"Annex {num.upper()}", False))
                continue
            parts = ["annex3"]
            if m.group(2):
                parts.append(m.group(2))
                sub = (m.group(3) or "").strip("() ").lower()
                if sub:
                    parts.append(sub)
            out.append((self.nearest(".".join(parts)), True))
        return out

    def nearest(self, pid: str) -> str:
        parts = pid.split(".")
        while parts:
            cand = ".".join(parts)
            if cand in self.provisions:
                return cand
            parts.pop()
        return pid


# =========================================================================== assessment text


def _question(schema: FeatureSchema | None, feature: str) -> str:
    fdef = schema.get(feature) if schema is not None else None
    return fdef.question if fdef is not None and fdef.question else feature


def because_lines(o: Outcome, schema: FeatureSchema | None, limit: int = 8) -> list[str]:
    lines, seen = [], set()
    for t in o.trace:
        if t.feature in seen or t.value == UNKNOWN:
            continue
        seen.add(t.feature)
        ev = f' ("{t.evidence}")' if t.evidence else ""
        lines.append(f"- {_question(schema, t.feature)} **{fmt_value(t.value)}**{ev}")
    return lines[:limit]


def unknown_features(o: Outcome) -> list[str]:
    return dedupe(t.feature for t in o.trace if t.value == UNKNOWN)


STATUS_TEXT = {
    "applies": "applies",
    "possible": "may apply (depends on facts that are still unknown)",
    "excepted": "conditions met, but an exception applies",
    "not_applicable": "does not apply",
}


def outcome_answer(
    o: Outcome, schema: FeatureSchema | None, provisions: Mapping[str, Provision],
    *, because: bool = True, quote: bool = True,
) -> Answer:
    md = f"**{o.label}** ({TIER_LABELS[o.tier]}): {STATUS_TEXT[o.status]}.\n\n"
    md += f"{o.plain_language}\n\n"
    if because:
        lines = because_lines(o, schema)
        if lines:
            md += "Because:\n" + "\n".join(lines) + "\n\n"
        unknown = unknown_features(o)
        if o.status == "possible" and unknown:
            md += "Still unknown: " + "; ".join(_question(schema, f) for f in unknown[:4]) + "\n\n"
    quotes: list[str] = []
    if quote:
        md += f"Legal text ({link(o.provision_ids[0], provisions)}):\n\n" + quote_md(o.quote)
        quotes.append(o.quote)
        for exc in o.triggered_exceptions:
            if exc.quote:
                md += "\nException:\n\n" + quote_md(exc.quote)
                quotes.append(exc.quote)
        md += "\n"
    cites = [o.provision_ids[0]]
    for exc in o.triggered_exceptions:
        cites += exc.provision_ids[:1]
    return Answer(md, cites, quotes)


def by_tier(a: Assessment, status: str) -> list[Outcome]:
    return sorted(
        (o for o in a.outcomes if o.status == status), key=lambda o: TIER_ORDER.index(o.tier)
    )


def assessment_summary(a: Assessment, headline_word: str = "Result") -> Answer:
    """Short summary for the chat bubble (the UI renders the full outcome cards below it)."""
    applies, possible = by_tier(a, "applies"), by_tier(a, "possible")
    md = f"**{headline_word}: {TIER_NAME[a.headline_tier]}.**"
    cites: list[str] = []
    if applies:
        md += " What applies:\n\n" + "\n".join(
            f"- **{o.label}**: {o.plain_language}" for o in applies
        ) + "\n"
        cites += [o.provision_ids[0] for o in applies]
    else:
        md += " No rule in the modelled scope applies on the facts given.\n"
        cites += ["art5", "annex3", "art50"]
    if possible:
        names = ", ".join(o.label for o in possible[:4]) + (" ..." if len(possible) > 4 else "")
        md += (f"\n{len(possible)} more rule(s) may apply depending on facts that are still "
               f"unknown ({names}).\n")
        cites += [o.provision_ids[0] for o in possible[:4]]
    return Answer(md, cites)


# =========================================================================== result questions


def _selected(
    a: Assessment, message: str, index: ProvisionIndex | None
) -> tuple[list[Outcome], str]:
    """Outcomes a result question is about, and a note on how they were chosen."""
    refs = [r for r, ok in index.parse_refs(message) if ok] if index is not None else []
    if refs:
        hits = [o for o in a.outcomes if o.status != "not_applicable"
                and any(p == r or p.startswith(r + ".") for p in o.provision_ids for r in refs)]
        if hits:
            return hits, ""
    tier = tier_in(message)
    if tier is not None:
        hits = [o for o in a.outcomes if o.tier == tier and o.status in ("applies", "excepted")]
        if hits:
            return sorted(hits, key=lambda o: o.status != "applies"), ""
        poss = [o for o in a.outcomes if o.tier == tier and o.status == "possible"]
        note = (f"On the current facts the system is not {TIER_NAME[tier]}."
                + (" These rules may still apply, depending on unknown facts:" if poss else ""))
        return poss, note
    applies = by_tier(a, "applies")
    if applies:
        top = [o for o in applies if o.tier == applies[0].tier]
        return top + [o for o in applies if o not in top], ""
    return by_tier(a, "possible")[:3] + by_tier(a, "excepted")[:3], ""


def answer_why(a: Assessment, message: str, schema, provisions, index) -> Answer:
    outs, note = _selected(a, message, index)
    ans = Answer("")
    if note:
        ans.markdown += note + "\n\n"
    if not outs:
        ans.add(assessment_summary(a))
        return ans
    if not note and a.headline_tier == "minimal":
        ans.markdown += ("Nothing applies for certain on the current facts. Here is what could "
                         "still apply, or was ruled out by an exception:\n\n")
    for o in outs[:4]:
        ans.add(outcome_answer(o, schema, provisions))
    if len(outs) > 4:
        ans.markdown += f"_(+{len(outs) - 4} more; see the cards above.)_\n"
    return ans


def _source_clause(o: Outcome, provisions) -> str | None:
    prov = provisions.get(o.applies_from_source)
    return quotable(prov.text, 400) if prov is not None else None


def answer_when(a: Assessment, message: str, schema, provisions, index) -> Answer:
    outs, note = _selected(a, message, index)
    ans = Answer((note + "\n\n") if note else "")
    if not outs:
        ans.markdown += ("No rule applies on the current facts, so there is no application date "
                         "to report.\n")
        return ans
    as_of = format_date(a.as_of)
    groups: dict[tuple, list[Outcome]] = {}
    for o in outs:
        groups.setdefault((o.applies_from, o.applies_from_source), []).append(o)
    for (d, src), group in sorted(groups.items()):
        names = ", ".join(f"**{o.label}**" for o in group)
        state = "already applies" if d <= a.as_of else "does not apply yet"
        ans.markdown += (f"{names}: applies from **{format_date(d)}** "
                         f"({link(src, provisions)}); on {as_of} it {state}.\n\n")
        clause = _source_clause(group[0], provisions)
        if clause:
            ans.markdown += quote_md(clause) + "\n"
            ans.quotes.append(clause)
        ans.citations += [o.provision_ids[0] for o in group] + [src]
    if any("art111.4" in o.provision_ids for o in outs):
        prov = provisions.get("art111.4")
        if prov is not None:
            ans.markdown += ("For systems already on the market before 2 August 2026 there is a "
                             f"transitional date ({link('art111.4', provisions)}):\n\n"
                             + quote_md(prov.text) + "\n")
            ans.quotes.append(prov.text)
            ans.citations.append("art111.4")
    return ans


def answer_who(a: Assessment, message: str, schema, provisions, index, features) -> Answer:
    outs, note = _selected(a, message, index)
    ans = Answer((note + "\n\n") if note else "")
    if not outs:
        ans.markdown += "No rule applies on the current facts, so nobody has an obligation here.\n"
        return ans
    for o in outs[:6]:
        ans.markdown += f"- **{o.label}**: addressed to {ADDRESSEE[o.addressee]}.\n"
        ans.citations.append(o.provision_ids[0])
    role = features.get("role") if features is not None else UNKNOWN
    role_text = {"provider": "the provider", "deployer": "the deployer",
                 "both": "both provider and deployer (you built it and use it yourselves)"}
    ans.markdown += ("\nYou described your organisation as "
                     f"**{role_text.get(role, 'unknown (not stated yet)')}**.\n\n"
                     "Definitions:\n\n")
    for pid in ("art3.3", "art3.4"):
        prov = provisions.get(pid)
        if prov is not None:
            ans.markdown += f"{link(pid, provisions)}:\n\n" + quote_md(prov.text) + "\n"
            ans.quotes.append(prov.text)
            ans.citations.append(pid)
    return ans


def answer_todo(a: Assessment, message: str, schema, provisions, index) -> Answer:
    outs, note = _selected(a, message, index)
    outs = [o for o in outs if o.status == "applies"] or outs
    ans = Answer((note + "\n\n") if note else "")
    if not outs:
        ans.markdown += ("No obligation under Article 5, Annex III or Article 50 is identified on "
                         "the current facts.\n")
        ans.citations += ["art5", "annex3", "art50"]
        return ans
    for o in outs[:5]:
        when = format_date(o.applies_from)
        who = {"provider": "provider", "deployer": "deployer",
               "provider_and_deployer": "providers and deployers"}[o.addressee]
        ans.markdown += f"**{o.label}** (for the {who}, from {when}): {o.plain_language}\n\n"
        ans.citations.append(o.provision_ids[0])
        if o.status != "applies":
            ans.markdown += f"_Status: {STATUS_TEXT[o.status]}._\n\n"
        if o.tier == "prohibited":
            ans.markdown += ("A prohibited practice cannot be fixed by paperwork: the practice "
                             "described in the legal text is banned.\n\n")
            ans.markdown += quote_md(o.quote) + "\n"
            ans.quotes.append(o.quote)
        elif o.tier == "high_risk":
            ans.markdown += SCOPE_NOTE_HIGH_RISK + "\n\n"
        elif o.tier == "high_risk_derogation":
            prov = provisions.get("art6.4")
            if prov is not None:
                ans.markdown += (
                    "The system is not treated as high-risk, but the provider must document "
                    f"the assessment and register it ({link('art6.4', provisions)}):\n\n"
                    + quote_md(prov.text) + "\n"
                )
                ans.quotes.append(prov.text)
                ans.citations.append("art6.4")
        else:
            ans.markdown += quote_md(o.quote) + "\n"
            ans.quotes.append(o.quote)
    return ans


def answer_result_question(
    subtype: str, a: Assessment, message: str, schema, provisions, index,
    features: FeatureVector | None = None,
) -> Answer:
    if subtype == "when":
        return answer_when(a, message, schema, provisions, index)
    if subtype == "who":
        return answer_who(a, message, schema, provisions, index, features)
    if subtype == "todo":
        return answer_todo(a, message, schema, provisions, index)
    if subtype == "why":
        return answer_why(a, message, schema, provisions, index)
    ans = assessment_summary(a)
    ans.markdown += ("\nAsk *why*, *when*, *who has to comply* or *what to do* for details.\n")
    return ans


# =========================================================================== how to change


def how_to_target(a: Assessment, message: str, index: ProvisionIndex | None,
                  rules: RuleSet) -> CounterfactualTarget | None:
    refs = [r for r, ok in index.parse_refs(message) if ok] if index is not None else []
    for r in refs:
        for rule in rules.rules:
            if any(p == r or p.startswith(r + ".") for p in rule.provision_ids[:1]):
                return CounterfactualTarget(kind="flip_rule", rule_id=rule.id)
    tier = tier_in(message)
    enter = bool(re.search(r"\b(become|make\s+it|turn\s+into|be\s+classified|qualify|"
                           r"would\s+make|enter)\b", message, re.I))
    avoid = bool(re.search(r"\b(avoid|escape|no\s+longer|not\s+be|stop|get\s+out|leave|"
                           r"reduce|lose|drop|remove|out\s+of)\b", message, re.I))
    applying = {o.tier for o in a.outcomes if o.status == "applies"}
    if tier is None:
        tier = a.headline_tier if a.headline_tier != "minimal" else None
        if tier is None:
            return CounterfactualTarget(kind="enter_tier", tier="high_risk") if enter else None
    if tier == "minimal":
        return None
    if enter and not avoid:
        return CounterfactualTarget(kind="enter_tier", tier=tier)
    if tier in applying or avoid:
        return CounterfactualTarget(kind="escape_tier", tier=tier)
    return CounterfactualTarget(kind="enter_tier", tier=tier)


def _target_text(t: CounterfactualTarget, rules: RuleSet) -> str:
    if t.kind == "flip_rule":
        return f"change the result of **{rules.by_id[t.rule_id].display_label}**"
    if t.kind == "escape_tier":
        return f"no longer be **{TIER_NAME[t.tier]}**"
    return f"become **{TIER_NAME[t.tier]}**"


def answer_how_to(
    a: Assessment, features: FeatureVector, message: str, rules: RuleSet,
    schema: FeatureSchema, index: ProvisionIndex | None, max_results: int = 4,
) -> Answer:
    target = how_to_target(a, message, index, rules)
    if target is None:
        return Answer(
            "Nothing in the modelled scope applies on the current facts, so there is nothing to "
            "avoid. You can ask e.g. *\"what would make it high-risk?\"*.\n"
        )
    kw = dict(rules=rules, feature_schema=schema, as_of=a.as_of, max_results=max_results)
    cfs = counterfactual.search(features, target, 3, **kw)
    filled = False
    if not cfs:
        cfs = counterfactual.search(features, target, 3, resolve_unknowns=True, **kw)
        filled = bool(cfs)
    goal = _target_text(target, rules)
    if not cfs:
        return Answer(
            f"I found no change of up to three facts that would make the system {goal}. Facts "
            "that define what the system *is* (its core biometric capability, your role) are "
            "not changed by this search.\n"
        )
    md = f"To {goal}, the smallest changes are (click one to try it as a what-if):\n\n"
    cites: list[str] = []
    sugg = []
    for i, cf in enumerate(cfs, 1):
        md += f"{i}. {cf.summary}\n"
        label = "; ".join(f"{_question(schema, f)} → {fmt_value(v)}" for f, v in cf.edits.items())
        sugg.append(Suggestion(label=label, edits=cf.edits, summary=cf.summary,
                               headline_after=cf.assessment.headline_tier,
                               side_effects=cf.side_effects))
        cites += [rules.by_id[r].provision_ids[0] for r in counterfactual.target_rules(
            rules, target) if r in cf.summary or rules.by_id[r].display_label in cf.summary]
    if filled:
        md += ("\nNo change to the facts you already gave was enough, so these also fill in "
               "facts that are still unknown.\n")
    md += ("\nThese are changes to the *facts* the rules depend on, not advice on how to "
           "restructure your product.\n")
    return Answer(md, dedupe(cites), [], sugg)


# =========================================================================== general questions


def decline(extra: str = "") -> Answer:
    return Answer(
        (extra + "\n\n" if extra else "") + SCOPE_NOTE_DECLINE + "\n\n"
        "Please consult the official text or a qualified lawyer for these questions.\n\n"
        f"_{DISCLAIMER}_\n"
    )


def provision_answer(pid: str, provisions, rules: RuleSet | None, max_rules: int = 8) -> Answer:
    prov = provisions[pid]
    ans = Answer(f"**{link(pid, provisions)}**" + (f" ({prov.title})" if prov.title else "")
                 + "\n\n", [pid])
    citing = []
    if rules is not None:
        citing = [r for r in rules.rules if any(p == pid or p.startswith(pid + ".")
                                                for p in r.provision_ids[:1])]
    if citing and len(prov.text) > 1500:
        ans.markdown += "What it requires, rule by rule (operative text quoted verbatim):\n\n"
        for r in citing[:max_rules]:
            ans.markdown += (f"- **{link(r.provision_ids[0], provisions)}**: {r.plain_language}"
                             f"\n\n  > {r.quote}\n\n")
            ans.quotes.append(r.quote)
            ans.citations.append(r.provision_ids[0])
        if len(citing) > max_rules:
            ans.markdown += f"_(+{len(citing) - max_rules} more; ask about a specific point.)_\n\n"
        return ans
    text = quotable(prov.text)
    ans.markdown += quote_md(text)
    ans.quotes.append(text)
    if len(prov.text) > 1500:
        ans.markdown += "\n_(Quoted up to here; the full text is on EUR-Lex.)_\n"
    if citing:
        ans.markdown += "\nIn plain language:\n\n" + "".join(
            f"- {r.plain_language}\n" for r in citing[:max_rules]
        )
    ans.markdown += "\n"
    return ans


def answer_general(
    message: str, provisions, rules: RuleSet | None, index: ProvisionIndex,
    query: str | None = None,
) -> Answer:
    if re.search(r"\b(penalt|fines?\b|sanction|liab|lawsuit|sue\b|gpai|general[- ]purpose\s+ai"
                 r"\s+model|foundation\s+model|chapter\s+v\b|annex\s+i\b|conformity|ce\s+marking|"
                 r"risk\s+management\s+system|data\s+governance|technical\s+documentation|"
                 r"post[- ]market|gdpr|data\s+protection|copyright|legal\s+advice|compliant)",
                 message, re.I):
        return decline()
    refs = index.parse_refs(message)
    if any(not ok for _r, ok in refs) and not any(ok for _r, ok in refs):
        return decline("I can only quote the provisions this tool models, and the one you "
                       "asked about is not among them.")
    pids = dedupe(r for r, ok in refs if ok and r in provisions)
    via_search = False
    if not pids:
        pids = [p for p, _s in index.search(" ".join(filter(None, [message, query])))]
        via_search = True
    if not pids:
        return decline("I could not find a provision in the modelled text that matches your "
                       "question.")
    ans = Answer("")
    if via_search:
        ans.markdown += "The closest provision(s) in the modelled text:\n\n"
    for pid in pids[:3]:
        ans.add(provision_answer(pid, provisions, rules))
    ans.markdown += f"_{DISCLAIMER}_\n"
    return ans


def answer_out_of_scope(
    has_system: bool, mock_unrecorded: bool = False, message: str = ""
) -> Answer:
    md = ""
    if mock_unrecorded:
        md += ("_(Mock mode: no recorded interpretation for this message, so I cannot tell "
               "which facts it changes.)_\n\n")
    if re.match(r"\W*(thanks|thank\s+you|thx|cheers|great|cool|nice|ok)\b", message, re.I):
        md += "You're welcome! "
    elif re.match(r"\W*(hi|hello|hey|good\s+(morning|afternoon|evening))\b", message, re.I):
        md += "Hello! "
    else:
        md += "That is not something I can help with here. "
    md += CAPABILITIES
    return Answer(md + "\n", list(CAPABILITY_CITATIONS))
