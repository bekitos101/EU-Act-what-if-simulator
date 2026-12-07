"""Chat state and response models (Phase 8b).

The API is stateless: the client sends the whole :class:`ChatState` with every message and
gets the new state back. The server never trusts the assessments inside a state it receives:
they are recomputed from the feature vectors (the engine is cheap and deterministic).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, PrivateAttr

from app.core.explain import Explanation
from app.core.models import (
    Assessment,
    ClarifyingQuestion,
    Comparison,
    FeatureChange,
    FeatureVector,
    RawValue,
)

Intent = Literal[
    "new_system",
    "correction",
    "what_if",
    "answer",
    "result_question",
    "how_to_change",
    "general_question",
    "out_of_scope",
]
INTENTS: tuple[str, ...] = get_args(Intent)
#: what a history entry records (the chat intents that change facts, plus UI actions)
ChangeKind = Literal["new_system", "correction", "answer", "adopt", "manual_edit", "manual_start"]


class FeatureSnapshot(BaseModel):
    """One version of the current facts and the message that produced it."""

    version: int
    kind: ChangeKind
    message: str = ""
    changes: list[FeatureChange] = Field(default_factory=list)
    features: FeatureVector


class Hypothetical(BaseModel):
    """An active what-if: the edits relative to the current facts and their assessment.
    The current facts stay unchanged until the user adopts it."""

    message: str
    edits: dict[str, RawValue]
    features: FeatureVector
    assessment: Assessment | None = None


class ChatState(BaseModel):
    features: FeatureVector | None = None
    assessment: Assessment | None = None
    #: the first description (the one that was extracted)
    description: str | None = None
    history: list[FeatureSnapshot] = Field(default_factory=list)
    #: clarifying questions the assistant has asked and that are still open (top 1-2)
    pending_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    hypothetical: Hypothetical | None = None
    turns: int = 0
    as_of: date | None = None

    @property
    def has_system(self) -> bool:
        return self.features is not None


class Suggestion(BaseModel):
    """A minimal change found by the counterfactual search; clicking it runs a what-if."""

    label: str
    edits: dict[str, RawValue]
    summary: str
    headline_after: str
    side_effects: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply_markdown: str
    intent: Intent
    state: ChatState
    assessment: Assessment | None = None
    explanations: list[Explanation] = Field(default_factory=list)
    comparison: Comparison | None = None
    suggestions: list[Suggestion] = Field(default_factory=list)
    clarifying_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    #: every provision id mentioned in ``reply_markdown`` (all exist in provisions.json)
    citations: list[str] = Field(default_factory=list)
    #: how the message was routed: ``fast_path:<rule>`` or ``llm``
    routed_by: str = ""
    #: facts the message changed (correction / answer / what-if), after validation
    changed_facts: dict[str, RawValue] = Field(default_factory=dict)
    #: facts the router proposed for this message (validated), before comparing with the
    #: current facts; used by the multi-turn evaluation
    proposed_facts: dict[str, RawValue] = Field(default_factory=dict)
    #: invalid facts proposed by the language model and dropped
    dropped_facts: list[str] = Field(default_factory=list)
    timings: dict[str, Any] = Field(default_factory=dict)
    disclaimer: str = ""
    #: verbatim quotes in ``reply_markdown`` (skipped by the citation check; not serialised)
    _quotes: list[str] = PrivateAttr(default_factory=list)
