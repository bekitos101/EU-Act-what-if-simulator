"""Chat service (Phase 8b): ``handle(state, message, k=None) -> ChatResponse``.

One turn:

1. Re-validate the incoming state against the feature schema and recompute its assessments
   (the client's copy is never trusted).
2. Route the message (:mod:`app.chat.router`): deterministic fast paths for structured input
   (suggestion clicks, yes/no answers), otherwise ONE structured LLM call that returns the
   intent and the changed facts together.
3. Act:

   * ``new_system``: full extraction (the existing extractor) -> engine -> assessment, then the
     top 1-2 clarifying questions.
   * ``correction`` / ``answer``: overwrite only the changed facts -> re-assess -> diff.
   * ``what_if``: the same delta, kept as a hypothetical (before/after); the current facts stay;
     :meth:`ChatService.adopt` makes it current.
   * ``result_question`` / ``how_to_change`` / ``general_question`` / ``out_of_scope``:
     deterministic composers (:mod:`app.chat.answers`); no LLM legal reasoning.

4. Citations: every provision mentioned in the reply is listed in ``citations`` and exists in
   provisions.json (checked; problems are logged and reported in ``timings``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

from app.chat import answers
from app.chat.answers import Answer, fmt_value
from app.chat.router import LLMRoute, LLMRouter, Route, fast_route
from app.chat.state import ChatResponse, ChatState, FeatureSnapshot, Hypothetical
from app.core import diff, engine, explain
from app.core.models import (
    UNKNOWN,
    Assessment,
    Comparison,
    FeatureChange,
    FeatureSchema,
    FeatureValue,
    FeatureVector,
    Provision,
    RawValue,
)
from app.extraction.base import Extractor
from app.extraction.clarify import clarifying_questions
from app.extraction.llm_extractor import LLMError
from app.extraction.prompts import clip_evidence

logger = logging.getLogger(__name__)

MAX_QUESTIONS = 2


class ChatError(ValueError):
    """Bad chat input (invalid state, no active what-if, ...): the API answers 422."""


def complete(fv: FeatureVector, schema: FeatureSchema) -> FeatureVector:
    """Every schema feature, in schema order (missing = unknown)."""
    values = dict(fv.values)
    for name in schema.names:
        values.setdefault(name, FeatureValue(value=UNKNOWN))
    return FeatureVector(values={n: values[n] for n in schema.names})


class ChatService:
    def __init__(
        self,
        rules: engine.RuleSet,
        schema: FeatureSchema,
        provisions: Mapping[str, Provision],
        extractor: Extractor | None = None,
        router: LLMRouter | None = None,
        polish: Callable[[str], str] | None = None,
        max_questions: int = MAX_QUESTIONS,
    ):
        self.rules = rules
        self.schema = schema
        self.provisions = dict(provisions)
        self.extractor = extractor
        self.router = router
        #: optional rewording of "why" explanations through explain.polish (off by default)
        self.polish = polish
        self.max_questions = max_questions
        self.index = answers.ProvisionIndex(self.provisions, rules)

    # ------------------------------------------------------------------ helpers

    def assess(self, fv: FeatureVector, as_of: date | None) -> Assessment:
        return engine.assess(fv, as_of=as_of, rules=self.rules, feature_schema=self.schema)

    def refresh(self, state: ChatState | None, as_of: date | None = None) -> ChatState:
        """Validated copy of ``state`` with recomputed assessments."""
        state = (state or ChatState()).model_copy(deep=True)
        if as_of is not None:
            state.as_of = as_of
        if state.features is not None:
            problems = state.features.problems(self.schema)
            if problems:
                raise ChatError("Invalid facts in the chat state: " + "; ".join(problems))
            state.features = complete(state.features, self.schema)
            state.assessment = self.assess(state.features, state.as_of)
        else:
            state.assessment = None
        if state.hypothetical is not None:
            if state.features is None or state.hypothetical.features.problems(self.schema):
                state.hypothetical = None
            else:
                state.hypothetical.assessment = self.assess(
                    state.hypothetical.features, state.as_of
                )
        state.pending_questions = [q for q in state.pending_questions
                                   if self.schema.get(q.feature) is not None]
        return state

    def questions(self, fv: FeatureVector, exclude: set[str] | None = None):
        qs = clarifying_questions(fv, self.rules, self.schema)
        return [q for q in qs if q.feature not in (exclude or set())][: self.max_questions]

    def explanations(self, a: Assessment) -> list[explain.Explanation]:
        return explain.explain_assessment(a, self.schema, self.provisions)

    def _q(self, feature: str) -> str:
        fdef = self.schema.get(feature)
        return fdef.question if fdef is not None and fdef.question else feature

    def _snapshot(self, state: ChatState, kind: str, message: str,
                  changes: list[FeatureChange]) -> None:
        state.history.append(FeatureSnapshot(
            version=len(state.history) + 1, kind=kind, message=message, changes=changes,
            features=state.features,
        ))

    def _questions_md(self, qs) -> str:
        if not qs:
            return ""
        md = "\n**To be more precise, could you tell me:**\n\n"
        for i, q in enumerate(qs, 1):
            md += f"{i}. {q.question}\n"
            fdef = self.schema.get(q.feature)
            if fdef is not None and fdef.type != "tristate":
                vdefs = (fdef.model_extra or {}).get("value_definitions") or {}
                md += "".join(
                    f"   - `{v}`"
                    + (f": {answers.short(str(vdefs[v]), 90)}" if vdefs.get(v) else "") + "\n"
                    for v in fdef.values
                )
        return md + "\n_(Answer with yes / no, or in your own words.)_\n"

    def comparison_md(self, c: Comparison) -> Answer:
        ans = Answer("")
        ob, oa = c.before.by_rule(), c.after.by_rule()
        if c.headline_change:
            ans.markdown += (f"**Result: {answers.TIER_NAME[c.headline_change.before]} → "
                             f"{answers.TIER_NAME[c.headline_change.after]}.**\n\n")
        else:
            ans.markdown += f"**Result unchanged: {answers.TIER_NAME[c.after.headline_tier]}.**\n\n"
        if c.added:
            ans.markdown += "Now applies or may apply:\n\n" + "".join(
                f"- **{oa[r].label}** ({answers.STATUS_TEXT[oa[r].status]}): "
                f"{oa[r].plain_language}\n" for r in c.added
            ) + "\n"
            ans.citations += [oa[r].provision_ids[0] for r in c.added]
        if c.removed:
            ans.markdown += "No longer applies:\n\n" + "".join(
                f"- **{ob[r].label}** (now: {answers.STATUS_TEXT[oa[r].status]})\n"
                for r in c.removed
            ) + "\n"
            ans.citations += [ob[r].provision_ids[0] for r in c.removed]
        if c.status_changed:
            ans.markdown += "Changed status:\n\n" + "".join(
                f"- **{oa[s.rule_id].label}**: {answers.STATUS_TEXT[s.before]} → "
                f"{answers.STATUS_TEXT[s.after]}\n" for s in c.status_changed
            ) + "\n"
            ans.citations += [oa[s.rule_id].provision_ids[0] for s in c.status_changed]
        if not (c.added or c.removed or c.status_changed):
            ans.markdown += "No rule changed its status.\n\n"
        return ans

    def changes_md(self, changes: list[FeatureChange]) -> str:
        return "".join(
            f"- {self._q(c.feature)} {fmt_value(c.before)} → **{fmt_value(c.after)}**\n"
            for c in changes
        )

    # ------------------------------------------------------------------ entry points

    def handle(
        self,
        state: ChatState | None,
        message: str,
        k: int | None = None,
        *,
        answer_to: str | None = None,
        edits: dict[str, RawValue] | None = None,
        as_of: date | None = None,
    ) -> ChatResponse:
        t0 = time.perf_counter()
        message = (message or "").strip()
        if not message and not edits:
            raise ChatError("The message must not be empty.")
        state = self.refresh(state, as_of)
        timings: dict[str, Any] = {}
        if answer_to is not None and self.schema.get(answer_to) is None:
            raise ChatError(f"Unknown fact {answer_to!r} in answer_to.")
        if edits:
            fv = FeatureVector.of(edits)
            problems = fv.problems(self.schema)
            if problems:
                raise ChatError("Invalid edits: " + "; ".join(problems))
            if not state.has_system:
                raise ChatError("There is no system to change yet: describe it first.")
        route = fast_route(state, message, self.schema, edits=edits, answer_to=answer_to)
        llm: LLMRoute | None = None
        if route is None or route.needs_llm:
            if self.router is None:
                raise LLMError("no language model is configured for interpreting messages")
            t1 = time.perf_counter()
            llm = self.router.interpret(state, message, route.focus if route else None)
            timings["router_s"] = round(time.perf_counter() - t1, 3)
            timings["router_usage"] = llm.usage
        intent, route = self._decide(state, message, route, llm)
        resp = self._dispatch(intent, route, llm, state, message, k, edits, timings)
        resp.routed_by = route.routed_by if route.routed_by != "llm" or llm is None else "llm"
        if llm is not None:
            resp.dropped_facts = llm.dropped
            resp.proposed_facts = {f: v for f, (v, _ev) in llm.changed.items()}
        elif route.answers:
            resp.proposed_facts = dict(route.answers)
        return self._finish(resp, timings, t0)

    def start(self, description: str, k: int | None = None,
              as_of: date | None = None) -> ChatResponse:
        """Assess a description as a new system without routing it (evaluation, scripts)."""
        t0, timings = time.perf_counter(), {}
        resp = self._new_system(self.refresh(None, as_of), description.strip(), k, timings)
        resp.routed_by = "start"
        return self._finish(resp, timings, t0)

    def adopt(self, state: ChatState | None, as_of: date | None = None) -> ChatResponse:
        t0 = time.perf_counter()
        state = self.refresh(state, as_of)
        hyp = state.hypothetical
        if hyp is None or state.features is None:
            raise ChatError("There is no active what-if to adopt.")
        fb, ab = state.features, state.assessment
        state.features = complete(hyp.features, self.schema)
        state.assessment = self.assess(state.features, state.as_of)
        changes = diff.changed_features(fb, state.features)
        state.hypothetical = None
        self._snapshot(state, "adopt", hyp.message, changes)
        c = diff.compare(ab, state.assessment, fb, state.features)
        state.pending_questions = self.questions(state.features)
        ans = Answer("Adopted the what-if as the current facts:\n\n" + self.changes_md(changes)
                     + "\n")
        ans.add(self.comparison_md(c))
        ans.markdown += self._questions_md(state.pending_questions)
        resp = ChatResponse(
            reply_markdown=ans.markdown, intent="correction", state=state,
            assessment=state.assessment, explanations=self.explanations(state.assessment),
            comparison=c, clarifying_questions=state.pending_questions,
            citations=ans.citations, routed_by="adopt",
            changed_facts={ch.feature: ch.after for ch in changes},
        )
        resp._quotes = ans.quotes
        return self._finish(resp, {}, t0)

    # ------------------------------------------------------------------ routing decision

    def _decide(self, state: ChatState, message: str, route: Route | None,
                llm: LLMRoute | None) -> tuple[str, Route]:
        if route is not None and not route.needs_llm:
            return route.intent, route
        assert llm is not None
        if route is not None:  # what-if / answer that needed the LLM for the facts
            return route.intent, route
        intent = llm.intent
        if not state.has_system and intent not in ("new_system", "general_question"):
            intent = "out_of_scope"  # nothing to correct, answer or ask about yet
        if intent == "answer" and not llm.changed and llm.query:
            intent = "general_question"  # a question, not a value for the open question
        if intent == "answer" and not state.pending_questions:
            intent = "correction"
        return intent, Route(intent, "llm", subtype=llm.question_kind or "summary")

    # ------------------------------------------------------------------ dispatch

    def _dispatch(self, intent, route, llm, state, message, k, edits, timings) -> ChatResponse:
        if intent == "new_system":
            return self._new_system(state, message, k, timings)
        if intent in ("correction", "answer", "what_if"):
            if edits:
                changed = {f: (v, None) for f, v in edits.items()}
            elif route.answers:
                ev = clip_evidence(message, 15)
                changed = {f: (v, ev) for f, v in route.answers.items()}
            else:
                changed = dict(llm.changed) if llm is not None else {}
            if not changed:
                return self._no_facts(intent, state, llm)
            if intent == "what_if":
                return self._what_if(state, message, changed)
            return self._apply(intent, state, message, changed)
        a = state.assessment
        if intent == "result_question":
            if a is None:
                return self._need_system(state)
            ans = answers.answer_result_question(
                route.subtype or "summary", a, message, self.schema, self.provisions,
                self.index, state.features,
            )
            if self.polish is not None and (route.subtype or "") == "why":
                for o in a.with_status("applies")[:2]:
                    e = explain.explain_outcome(o, self.schema, self.provisions)
                    text = explain.polish(e, o, self.polish)
                    if text != e.text:
                        ans.markdown += f"\nIn other words ({o.label}): {text}\n"
            return self._resp(ans, intent, state)
        if intent == "how_to_change":
            if a is None:
                return self._need_system(state)
            ans = answers.answer_how_to(a, state.features, message, self.rules, self.schema,
                                        self.index)
            r = self._resp(ans, intent, state)
            r.suggestions = ans.suggestions
            return r
        if intent == "general_question":
            ans = answers.answer_general(message, self.provisions, self.rules, self.index,
                                         llm.query if llm is not None else None)
            return self._resp(ans, intent, state)
        ans = answers.answer_out_of_scope(
            state.has_system, bool(llm is not None and llm.mock_unrecorded), message)
        return self._resp(ans, "out_of_scope", state)

    def _resp(self, ans: Answer, intent: str, state: ChatState, **kw) -> ChatResponse:
        resp = ChatResponse(reply_markdown=ans.markdown, intent=intent, state=state,
                            citations=ans.citations, **kw)
        resp._quotes = ans.quotes
        return resp

    def _need_system(self, state: ChatState) -> ChatResponse:
        return self._resp(Answer("Please describe your AI system first: what it does, for whom, "
                                 "and whether you build it, use it, or both.\n"),
                          "result_question", state)

    def _no_facts(self, intent: str, state: ChatState, llm: LLMRoute | None) -> ChatResponse:
        md = ("I could not tell which facts about the system your message changes. Could you "
              "rephrase it (e.g. *\"it is only used on customers, not employees\"*), or edit the "
              "facts in the sidebar?\n")
        if llm is not None and llm.mock_unrecorded:
            md = ("_(Mock mode: no recorded interpretation for this message.)_\n\n" + md)
        return self._resp(Answer(md), intent, state)

    # ------------------------------------------------------------------ actions

    def _new_system(self, state: ChatState, message: str, k, timings) -> ChatResponse:
        if self.extractor is None:
            raise LLMError("no feature extractor is configured")
        replaced = state.has_system
        t1 = time.perf_counter()
        result = self.extractor.extract(message, k=k)
        timings["extract_s"] = round(time.perf_counter() - t1, 3)
        timings["extract_usage"] = {
            key: result.usage.get(key) for key in
            ("model", "k", "cached_calls", "prompt_tokens", "completion_tokens",
             "wall_seconds", "mock", "fixture") if key in result.usage
        }
        problems = result.features.problems(self.schema)
        if problems:
            raise ChatError("Extracted facts do not fit the feature schema: " + "; ".join(problems))
        fv = complete(result.features, self.schema)
        new = ChatState(features=fv, description=message, as_of=state.as_of,
                        turns=state.turns)
        new.assessment = self.assess(fv, new.as_of)
        known = [FeatureChange(feature=n, before=UNKNOWN, after=v.value)
                 for n, v in fv.values.items() if v.value != UNKNOWN]
        self._snapshot(new, "new_system", message, known)
        new.pending_questions = self.questions(fv)
        ans = Answer("")
        if replaced:
            ans.markdown += ("_I treated this as a new system and started a new assessment._"
                             "\n\n")
        ans.markdown += (f"I read {len(known)} facts from your description "
                         f"({result.samples} sample{'s' if result.samples != 1 else ''}); you "
                         "can check and edit them in the sidebar.\n\n")
        ans.add(answers.assessment_summary(new.assessment))
        ans.markdown += self._questions_md(new.pending_questions)
        resp = self._resp(ans, "new_system", new, assessment=new.assessment,
                          explanations=self.explanations(new.assessment),
                          clarifying_questions=new.pending_questions)
        resp.changed_facts = {c.feature: c.after for c in known}
        return resp

    def _new_vector(self, fv: FeatureVector, changed: dict[str, tuple[RawValue, str | None]],
                    default_evidence: str | None) -> FeatureVector:
        values = dict(fv.values)
        for f, (v, ev) in changed.items():
            values[f] = FeatureValue(value=v, confidence=1.0, evidence=ev or default_evidence)
        return FeatureVector(values=values)

    def _apply(self, intent: str, state: ChatState, message: str,
               changed: dict[str, tuple[RawValue, str | None]]) -> ChatResponse:
        fb, ab = state.features, state.assessment
        fa = complete(self._new_vector(fb, changed, None), self.schema)
        changes = diff.changed_features(fb, fa)
        answered = set(changed)
        if not changes:
            state.pending_questions = [q for q in state.pending_questions
                                       if q.feature not in answered]
            return self._resp(Answer("That matches the facts I already have, so nothing "
                                     "changed.\n"), intent, state)
        had_hyp = state.hypothetical is not None
        state.features, state.hypothetical = fa, None
        state.assessment = self.assess(fa, state.as_of)
        self._snapshot(state, intent, message, changes)
        c = diff.compare(ab, state.assessment, fb, fa)
        state.pending_questions = self.questions(fa, exclude=answered)
        head = "Thanks, noted:" if intent == "answer" else "Updated the facts:"
        ans = Answer(f"{head}\n\n{self.changes_md(changes)}\n")
        ans.add(self.comparison_md(c))
        if had_hyp:
            ans.markdown += "_The open what-if was discarded because the facts changed._\n\n"
        ans.markdown += self._questions_md(state.pending_questions)
        resp = self._resp(ans, intent, state, assessment=state.assessment,
                          explanations=self.explanations(state.assessment), comparison=c,
                          clarifying_questions=state.pending_questions)
        resp.changed_facts = {ch.feature: ch.after for ch in changes}
        return resp

    def _what_if(self, state: ChatState, message: str,
                 changed: dict[str, tuple[RawValue, str | None]]) -> ChatResponse:
        fb, ab = state.features, state.assessment
        fa = complete(self._new_vector(fb, changed, "what-if"), self.schema)
        changes = diff.changed_features(fb, fa)
        if not changes:
            return self._resp(Answer("That is already the case in the current facts, so the "
                                     "result would not change.\n"), "what_if", state)
        aa = self.assess(fa, state.as_of)
        c = diff.compare(ab, aa, fb, fa)
        state.hypothetical = Hypothetical(message=message,
                                          edits={ch.feature: ch.after for ch in changes},
                                          features=fa, assessment=aa)
        ans = Answer("**What if** (hypothetical, your current facts stay as they are):\n\n"
                     + self.changes_md(changes) + "\n")
        ans.add(self.comparison_md(c))
        ans.markdown += ("Use **Adopt this change** to make it the current state, or keep "
                         "asking about the original.\n")
        resp = self._resp(ans, "what_if", state, comparison=c,
                          explanations=self.explanations(aa))
        resp.changed_facts = dict(state.hypothetical.edits)
        return resp

    # ------------------------------------------------------------------ finish

    def _finish(self, resp: ChatResponse, timings: dict, t0: float) -> ChatResponse:
        quotes = resp._quotes
        resp.citations = answers.complete_citations(
            resp.reply_markdown, resp.citations, self.provisions, quotes
        )
        problems = answers.citation_problems(
            resp.reply_markdown, resp.citations, self.provisions, quotes
        )
        if problems:
            logger.warning("chat reply citation problems: %s", problems)
            timings["citation_problems"] = problems
        resp.state.turns += 1
        timings["total_s"] = round(time.perf_counter() - t0, 3)
        resp.timings = timings
        resp.disclaimer = answers.DISCLAIMER
        return resp


# --------------------------------------------------------------------------- module API

_DEFAULT: ChatService | None = None


def default_service() -> ChatService:
    """Service on the default rule base, schema, provisions and ``EXTRACTOR``."""
    global _DEFAULT
    if _DEFAULT is None:
        from app.chat.router import mock_router
        from app.core import provisions as provisions_mod
        from app.extraction.base import get_extractor
        from app.extraction.llm_extractor import LLMExtractor

        rules, schema = engine.default_ruleset(), engine.default_feature_schema()
        provs = {p["id"]: Provision.model_validate(p) for p in provisions_mod.all()}
        extractor = get_extractor(schema=schema, rules=rules)
        router = (LLMRouter(extractor, rules) if isinstance(extractor, LLMExtractor)
                  else mock_router(schema, rules))
        _DEFAULT = ChatService(rules, schema, provs, extractor, router)
    return _DEFAULT


def handle(state: ChatState | None, message: str, k: int | None = None, **kw) -> ChatResponse:
    return default_service().handle(state, message, k, **kw)
