"""Message routing for the chat.

Two stages:

1. **Deterministic fast paths** (:func:`fast_route`), no LLM, only for structured input: a
   suggestion click (``edits``) -> ``what_if``; an answer button (``answer_to``) or a short
   yes / no / "don't know" reply to an open clarifying question -> ``answer``.
2. **One structured-output LLM call** (:class:`LLMRouter`) for every other message. It returns
   the intent, the facts the message changes, and for questions the kind of question and a
   search query::

       {"intent": ..., "changed_facts": [{"feature", "value", "evidence"}],
        "question_kind": "why|when|who|todo|summary|none", "tier": ..., "query": "..."}

The LLM never classifies anything legally: it names an intent and fact changes. Proposed facts
are validated against the feature schema (unknown names and invalid values are dropped), and
evidence that is not a substring of the message is dropped (the value is kept).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.chat.state import INTENTS, ChatState
from app.core.engine import PROJECT_ROOT, RuleSet
from app.core.models import UNKNOWN, FeatureDef, FeatureSchema, RawValue, value_problem
from app.extraction.llm_extractor import LLMExtractor, check_evidence
from app.extraction.prompts import clip_evidence

CHAT_FIXTURES_DIR = PROJECT_ROOT / "data" / "recordings" / "chat"
MESSAGE_MARKER = "Message:\n"
NO_FACTS = "Current facts: none known"
#: replies of at most this many words can be fast-path answers to an open question
SHORT_REPLY_WORDS = 12
MOCK_UNRECORDED = "__mock_unrecorded__"
TIERS = ("prohibited", "high_risk", "high_risk_derogation", "transparency", "minimal")
QUESTION_KINDS = ("why", "when", "who", "todo", "summary", "none")


def norm(text: str) -> str:
    return " ".join((text or "").split()).casefold()


# =========================================================================== fast paths

YES_RE = re.compile(r"^\W*(yes|yeah|yep|yup|y|correct|right|true|sure|indeed|of course)\b", re.I)
NO_RE = re.compile(r"^\W*(no|nope|n|not really|false|never|none)\b", re.I)
UNK_RE = re.compile(r"^\W*(i )?(don'?t know|do not know|not sure|unsure|unknown|no idea|"
                    r"can'?t say|cannot say)\b", re.I)
YESNO_TOKEN_RE = re.compile(r"\b(yes|no|yeah|nope|yep)\b", re.I)


@dataclass
class Route:
    intent: str
    routed_by: str
    #: the LLM must still find the changed facts (free-form answer to an answer button)
    needs_llm: bool = False
    #: answer fast path: {feature: value}
    answers: dict[str, RawValue] = field(default_factory=dict)
    #: result_question kind: why | when | who | todo | summary
    subtype: str | None = None
    #: features the LLM should focus on (the open question)
    focus: list[str] = field(default_factory=list)


def parse_short_answer(message: str, fdef: FeatureDef) -> RawValue | None:
    """Value of a short reply to ``fdef``'s question, or None if it is not a plain answer."""
    m = message.strip()
    if UNK_RE.match(m):
        return UNKNOWN
    if fdef.type == "tristate":
        if YES_RE.match(m):
            return "yes"
        if NO_RE.match(m):
            return "no"
        return None
    low = norm(m)
    if fdef.type == "enum":
        hits = [v for v in fdef.values if re.search(rf"\b{re.escape(v.replace('_', ' '))}\b", low)
                or re.search(rf"\b{re.escape(v)}\b", low)]
        if len(hits) == 1:
            return hits[0]
        if NO_RE.match(m) and "none" in fdef.values:
            return "none"
        return None
    # multi_enum: "none"/"no" -> [], else explicit codes
    codes = [v for v in fdef.values if re.search(rf"(?<![\w]){re.escape(v.lower())}(?![\w])", low)]
    if codes:
        return sorted(codes)
    if NO_RE.match(m):
        return []
    return None


def _answer_values(state: ChatState, message: str, schema: FeatureSchema) -> dict[str, RawValue]:
    """Fast-path answers to the open questions: one yes/no per question in order when the
    reply has as many yes/no tokens as there are open questions, else the first question."""
    pending = [q for q in state.pending_questions if schema.get(q.feature) is not None]
    if not pending:
        return {}
    tokens = YESNO_TOKEN_RE.findall(message)
    tristate = [q for q in pending if schema.get(q.feature).type == "tristate"]
    if len(pending) >= 2 and len(tokens) == len(pending) and len(tristate) == len(pending):
        return {
            q.feature: ("yes" if t.lower() in ("yes", "yeah", "yep") else "no")
            for q, t in zip(pending, tokens, strict=True)
        }
    value = parse_short_answer(message, schema.get(pending[0].feature))
    return {} if value is None else {pending[0].feature: value}


def fast_route(
    state: ChatState,
    message: str,
    schema: FeatureSchema,
    *,
    edits: dict[str, RawValue] | None = None,
    answer_to: str | None = None,
) -> Route | None:
    """Deterministic routing of structured input; ``None`` means: ask the language model."""
    if not state.has_system:
        return None
    if edits:
        return Route("what_if", "fast_path:suggestion")
    if answer_to:
        fdef = schema.get(answer_to)
        value = parse_short_answer(message, fdef) if fdef is not None else None
        if value is not None:
            return Route("answer", "fast_path:answer_button", answers={answer_to: value})
        return Route("answer", "llm", needs_llm=True, focus=[answer_to])
    if state.pending_questions and len(message.split()) <= SHORT_REPLY_WORDS:
        answers = _answer_values(state, message, schema)
        if answers:
            return Route("answer", "fast_path:short_answer", answers=answers)
    return None


# =========================================================================== LLM routing

ROUTER_INSTRUCTIONS = """\
You read one message in a chat about the EU AI Act and return JSON. The user turn lists the \
current facts about the user's AI system ("none known" if no system has been described yet).

intent is one of:
- new_system: the message describes an AI system to assess (always when no system is known \
and the message describes one), or the user says it is a different, unrelated system.
- correction: the message changes or adds facts about the SAME system ("actually ...", \
"it also ...", "we only ...", "the same tool is now used for ...", "... instead").
- what_if: a hypothetical change; the system stays as it is ("what if ...", "suppose ...").
- answer: the message gives a value for the open question shown in the user turn. A message \
that asks something (about the result, the system or the AI Act) is never an answer, even \
when a question is open.
- result_question: asks about the current result (why, when it applies, who must comply, \
what to do, or a summary).
- how_to_change: asks how the system could reach or avoid a result.
- general_question: asks about the AI Act in general, not about this system.
- out_of_scope: anything else (greetings, thanks, unrelated topics).

changed_facts (only for correction, what_if, answer; otherwise []): ONLY the facts whose value \
the message changes, usually 1 to 4. Never repeat a fact whose value stays the same. Think \
about what follows from the change: e.g. if the system is now used on job applicants, the \
use-case list changes; if it is no longer used on employees, the workplace fact becomes "no". \
For list facts give the complete new list. evidence: copied word for word from the message, at \
most 10 words, or "".
question_kind (only for result_question, otherwise "none"): why | when | who | todo | summary.
tier: the result tier the question names, or null. query: 2-6 keywords for questions, or "".
Never mention laws, articles or legal conclusions."""


def catalogue_line(fdef: FeatureDef) -> str:
    if fdef.type == "tristate":
        hint = "yes/no"
    else:
        hint = ("one of: " if fdef.type == "enum" else "list of: ") + "|".join(fdef.values)
    line = f"- {fdef.name} [{hint}]: {fdef.question}"
    vdefs = (fdef.model_extra or {}).get("value_definitions") or {}
    if fdef.type == "multi_enum" and vdefs:
        line += "".join(f"\n    {v} = {vdefs[v]}" for v in fdef.values if vdefs.get(v))
    return line


def router_system_prompt(schema: FeatureSchema) -> str:
    """Instructions + the catalogue of all features."""
    return ROUTER_INSTRUCTIONS + "\n\nFacts (name [values]: meaning):\n" + (
        "\n".join(catalogue_line(f) for f in schema.features))


def _fmt(value: RawValue) -> str:
    return "[" + ",".join(value) + "]" if isinstance(value, list) else str(value)


def router_messages(
    state: ChatState, message: str, schema: FeatureSchema, focus: list[str] | None = None,
) -> list[dict]:
    known = []
    if state.features is not None:
        known = [f"{n}={_fmt(fv.value)}" for n, fv in state.features.values.items()
                 if fv.value != UNKNOWN]
    user = ("Current facts: " + "; ".join(known)) if known else NO_FACTS
    user += "\n"
    open_q = [q for q in state.pending_questions if not focus or q.feature in focus]
    if focus and not open_q:
        open_q = [SimpleNamespace(feature=f, question=schema.get(f).question)
                  for f in focus if schema.get(f) is not None]
    if open_q:
        user += "Open question(s): " + " | ".join(
            f"{q.question} (fact: {q.feature})" for q in open_q) + "\n"
    user += MESSAGE_MARKER + message.strip()
    return [{"role": "system", "content": router_system_prompt(schema)},
            {"role": "user", "content": user}]


def router_schema(schema: FeatureSchema) -> dict[str, Any]:
    """Strict JSON schema of the router reply."""
    fact = {
        "type": "object",
        "properties": {
            "feature": {"type": "string", "enum": schema.names},
            "value": {"anyOf": [{"type": "string"},
                                {"type": "array", "items": {"type": "string"}}]},
            "evidence": {"type": "string"},
        },
        "required": ["feature", "value", "evidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(INTENTS)},
            "changed_facts": {"type": "array", "items": fact},
            "question_kind": {"type": "string", "enum": list(QUESTION_KINDS)},
            "tier": {"anyOf": [{"type": "string", "enum": list(TIERS)}, {"type": "null"}]},
            "query": {"type": "string"},
        },
        "required": ["intent", "changed_facts", "question_kind", "tier", "query"],
        "additionalProperties": False,
    }


@dataclass
class LLMRoute:
    intent: str
    changed: dict[str, tuple[RawValue, str | None]]
    dropped: list[str]
    question_kind: str | None = None
    tier: str | None = None
    query: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    mock_unrecorded: bool = False


def _fact_entries(raw: Any) -> list[tuple[Any, Any, Any]]:
    """``(feature, value, evidence)`` from the list form, or the ``{feature: value |
    {value, evidence}}`` form used by hand-written fixtures."""
    if isinstance(raw, list):
        return [(e.get("feature"), e.get("value"), e.get("evidence"))
                for e in raw if isinstance(e, dict)]
    if isinstance(raw, dict):
        return [(n, e.get("value"), e.get("evidence")) if isinstance(e, dict) else (n, e, None)
                for n, e in raw.items() if e is not None]
    return []


def parse_router_output(content: str, message: str, schema: FeatureSchema) -> LLMRoute:
    """Parse and validate one router reply. Unknown intents -> ``out_of_scope``; facts with an
    unknown name or an invalid value are dropped (listed in ``dropped``); evidence that is not a
    substring of the message is removed (value kept)."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    intent = data.get("intent") if data.get("intent") in INTENTS else "out_of_scope"
    changed: dict[str, tuple[RawValue, str | None]] = {}
    dropped: list[str] = []
    for name, value, evidence in _fact_entries(data.get("changed_facts")):
        fdef = schema.get(name) if isinstance(name, str) else None
        if fdef is None:
            dropped.append(f"{name}: not a known fact")
            continue
        if isinstance(value, list):
            value = sorted({str(v) for v in value})
        if not isinstance(value, (str, list)) or value_problem(fdef, value):
            dropped.append(f"{name}: invalid value {json.dumps(value)}")
            continue
        changed[name] = (value, clip_evidence(evidence) if isinstance(evidence, str) else None)
    changed, _n = check_evidence(changed, message)
    topic = data.get("topic") if isinstance(data.get("topic"), dict) else data  # old fixtures
    kind = data.get("question_kind")
    query = topic.get("query") if isinstance(topic.get("query"), str) else None
    return LLMRoute(
        intent=intent, changed=changed, dropped=dropped,
        question_kind=kind if kind in QUESTION_KINDS and kind != "none" else None,
        tier=topic.get("tier") if topic.get("tier") in TIERS else None,
        query=query or None,
        raw=content if isinstance(content, str) else "",
        mock_unrecorded=query == MOCK_UNRECORDED,
    )


class LLMRouter:
    """Routing + delta extraction in ONE structured-output call through an
    :class:`LLMExtractor` (same client, model and cache)."""

    def __init__(self, llm: LLMExtractor, rules: RuleSet | None = None):
        self.llm = llm
        self.schema = llm.schema
        self.rules = rules

    def interpret(self, state: ChatState, message: str, focus: list[str] | None = None) -> LLMRoute:
        messages = router_messages(state, message, self.schema, focus)
        reply = self.llm.chat_json(messages, router_schema(self.schema), name="route")
        route = parse_router_output(reply["content"], message, self.schema)
        route.usage = {key: reply[key] for key in
                       ("prompt_tokens", "completion_tokens", "seconds", "cached")}
        route.usage["model"] = self.llm.model
        return route


# =========================================================================== mock client


class FixtureChatClient:
    """OpenAI-compatible fake client that replays recorded router outputs.

    Fixture files (``data/recordings/chat/*.json``, or one given file) hold one entry or a list
    of entries::

        {"message": "what if we sold it to retail stores?",
         "content": {"intent": "what_if", "changed_facts": [...]},   # or a JSON string
         "source": "hand-written | oracle: gold diff | recorded live"}

    Lookup by the whitespace/case-normalised message. An unrecorded message is read as
    ``new_system`` when no system is known yet (so the scenario descriptions work offline),
    otherwise as ``out_of_scope`` with the query ``__mock_unrecorded__`` (the service says so).
    """

    def __init__(self, fixtures_dir: str | Path | None = None):
        self.fixtures_dir = Path(fixtures_dir or CHAT_FIXTURES_DIR)
        self._index: dict[str, str] | None = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def index(self) -> dict[str, str]:
        if self._index is None:
            self._index = {}
            paths = ([self.fixtures_dir] if self.fixtures_dir.is_file()
                     else sorted(self.fixtures_dir.rglob("*.json")))
            for path in paths:
                data = json.loads(path.read_text(encoding="utf-8"))
                for entry in data if isinstance(data, list) else [data]:
                    if isinstance(entry, dict) and entry.get("message") and "content" in entry:
                        content = entry["content"]
                        if not isinstance(content, str):
                            content = json.dumps(content)
                        self._index[norm(entry["message"])] = content
        return self._index

    def create(self, messages=None, **kw):
        user = (messages or [{}])[-1].get("content", "")
        message = user.split(MESSAGE_MARKER, 1)[-1]
        content = self.index().get(norm(message))
        if content is None:
            content = json.dumps(
                {"intent": "new_system", "changed_facts": []} if user.startswith(NO_FACTS)
                else {"intent": "out_of_scope", "changed_facts": [], "query": MOCK_UNRECORDED})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0))


def mock_router(schema: FeatureSchema, rules: RuleSet | None = None,
                fixtures_dir: str | Path | None = None) -> LLMRouter:
    llm = LLMExtractor(schema=schema, rules=rules, client=FixtureChatClient(fixtures_dir),
                       use_cache=False, model="fixture")
    return LLMRouter(llm, rules)
