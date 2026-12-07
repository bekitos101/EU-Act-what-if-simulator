"""Pydantic v2 data contracts shared by extractor, engine, API and UI.

Feature values
--------------
Every feature has a type declared in ``features.json``:

* ``tristate``   value is ``"yes"``, ``"no"`` or ``"unknown"``.
* ``enum``       value is one of the feature's ``values`` or ``"unknown"``.
* ``multi_enum`` value is a list of the feature's ``values`` (possibly empty, meaning
  "known: none of them") or the string ``"unknown"``.

A feature missing from a :class:`FeatureVector` is ``"unknown"``; the default is never ``"no"``.

Condition language
------------------
Rule ``conditions``, exception ``if`` clauses and feature ``requires`` all use the same
small language, evaluated with Kleene three-valued logic (yes / no / unknown):

* ``{"all": [c1, c2, ...]}``  AND   (yes if all yes, no if any no, else unknown)
* ``{"any": [c1, c2, ...]}``  OR    (yes if any yes, no if all no, else unknown)
* ``{"not": c}``              NOT   (unknown stays unknown)
* ``"feature"``               bare atom, ONLY for ``tristate`` features: the feature's value.
* ``"feature=value"``         membership atom:

  - ``enum``: yes if the value equals ``value``, no if it is another known value,
    unknown if the feature is unknown.
  - ``multi_enum``: yes if ``value`` is in the list, no if the list is known and does not
    contain it, unknown if the feature is unknown.
  - ``tristate``: ``"f=yes"`` is the same as ``"f"``; ``"f=no"`` is the same as
    ``{"not": "f"}`` (both unknown when ``f`` is unknown).

A dict must have exactly one key; ``all``/``any`` take a non-empty list; ``not`` takes a single
condition. There are no other operators. Using a bare atom on an enum or multi_enum feature is
an error (use ``"feature=value"``).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

Tri = Literal["yes", "no", "unknown"]
Tier = Literal["prohibited", "high_risk", "high_risk_derogation", "transparency"]
HeadlineTier = Literal["prohibited", "high_risk", "high_risk_derogation", "transparency", "minimal"]
Status = Literal["applies", "possible", "not_applicable", "excepted"]
Addressee = Literal["provider", "deployer", "provider_and_deployer"]
FeatureType = Literal["tristate", "enum", "multi_enum"]
TracePart = Literal["condition", "exception", "art6_3_condition", "art6_3_exception", "annex_iii"]

#: Highest first. ``minimal`` means nothing applies.
TIER_ORDER: tuple[str, ...] = (
    "prohibited",
    "high_risk",
    "high_risk_derogation",
    "transparency",
    "minimal",
)
UNKNOWN = "unknown"
TRISTATE_VALUES = ("yes", "no", "unknown")

RawValue = str | list[str]
Condition = str | dict[str, Any]

_FEATURE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_VALUE_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


# --------------------------------------------------------------------------- conditions


class ConditionError(ValueError):
    """Malformed condition, or an atom used on a value of the wrong type."""


def parse_atom(atom: str) -> tuple[str, str | None]:
    """Split ``"feature"`` / ``"feature=value"`` into ``(feature, value_or_None)``."""
    feature, sep, value = atom.partition("=")
    feature, value = feature.strip(), value.strip()
    if not _FEATURE_RE.match(feature):
        raise ConditionError(f"invalid feature name in atom {atom!r}")
    if sep and not _VALUE_RE.match(value):
        raise ConditionError(f"invalid value in atom {atom!r}")
    return feature, (value if sep else None)


def check_condition(cond: Any) -> None:
    """Raise :class:`ConditionError` if ``cond`` is not valid condition syntax."""
    if isinstance(cond, str):
        parse_atom(cond)
        return
    if not isinstance(cond, dict) or len(cond) != 1:
        raise ConditionError(f"condition must be a string or a one-key dict, got {cond!r}")
    (op, arg), = cond.items()
    if op in ("all", "any"):
        if not isinstance(arg, list) or not arg:
            raise ConditionError(f"{op!r} needs a non-empty list, got {arg!r}")
        for sub in arg:
            check_condition(sub)
    elif op == "not":
        if isinstance(arg, list):
            raise ConditionError("'not' takes a single condition, not a list")
        check_condition(arg)
    else:
        raise ConditionError(f"unknown operator {op!r} (allowed: all, any, not)")


def iter_atoms(cond: Condition):
    """Yield every atom string of a condition, left to right (duplicates included)."""
    if isinstance(cond, str):
        yield cond
        return
    (_op, arg), = cond.items()
    for sub in arg if isinstance(arg, list) else [arg]:
        yield from iter_atoms(sub)


def condition_features(cond: Condition | None) -> set[str]:
    """Feature names referenced by a condition."""
    if cond is None:
        return set()
    return {parse_atom(a)[0] for a in iter_atoms(cond)}


# --------------------------------------------------------------------------- labels


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


def _subpara(part: str) -> int | None:
    if re.fullmatch(r"s[1-8]", part):
        return int(part[1:]) - 1
    return None


def provision_label(pid: str) -> str:
    """Human label for a provision id, in the style of ``provisions.json``:
    ``art5.1.f`` -> ``Article 5(1)(f)``, ``art6.3.s3`` -> ``Article 6(3), third subparagraph``,
    ``art113.c.i`` -> ``Article 113, point (c)(i)``, ``annex3.4.a`` -> ``Annex III, point 4(a)``.
    """
    parts = pid.split(".")
    head, rest = parts[0], parts[1:]
    if head == "annex3":
        if not rest:
            return "Annex III"
        return f"Annex III, point {rest[0]}" + "".join(f"({p})" for p in rest[1:])
    if not head.startswith("art"):
        return pid
    label = f"Article {head[3:]}"
    if rest and _subpara(rest[0]) is not None:  # article without numbered paragraphs
        return f"{label}, {_ORDINALS[_subpara(rest[0])]} paragraph"
    if rest and not rest[0][0].isdigit():  # points directly under the article
        return f"{label}, point " + "".join(f"({p})" for p in rest)
    for i, p in enumerate(rest):
        if _subpara(p) is not None:
            return f"{label}, {_ORDINALS[_subpara(p)]} subparagraph" + "".join(
                f"({q})" for q in rest[i + 1 :]
            )
        label += f"({p})"
    return label


# --------------------------------------------------------------------------- features


class FeatureValue(BaseModel):
    value: RawValue = UNKNOWN
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str | None = None

    @field_validator("value")
    @classmethod
    def _normalise(cls, v: RawValue) -> RawValue:
        if isinstance(v, list):
            return sorted(set(v))
        return v


class FeatureDef(BaseModel):
    """One entry of ``features.json``. Extra keys (examples, value definitions...) are kept."""

    model_config = ConfigDict(extra="allow")

    name: str
    type: FeatureType
    question: str = ""
    definition: str = ""
    group: str = ""
    editable_in_whatif: bool = False
    #: allowed values for enum / multi_enum (never ``"unknown"``)
    values: list[str] = Field(default_factory=list)
    #: condition (same language as rules) that must be ``yes`` for this feature to be
    #: meaningful; a plain list of conditions is read as ``{"all": [...]}``.
    requires: Condition | None = None
    ui_only: bool = False

    @field_validator("requires", mode="before")
    @classmethod
    def _requires(cls, v: Any) -> Any:
        if isinstance(v, list):
            if not v:
                return None
            v = v[0] if len(v) == 1 else {"all": v}
        if v is not None:
            check_condition(v)
        return v

    @model_validator(mode="after")
    def _check(self) -> FeatureDef:
        if not _FEATURE_RE.match(self.name):
            raise ValueError(f"invalid feature name {self.name!r}")
        if self.type == "tristate" and self.values:
            raise ValueError(f"{self.name}: tristate features take no 'values'")
        if self.type != "tristate" and not self.values:
            raise ValueError(f"{self.name}: {self.type} features need 'values'")
        if UNKNOWN in self.values:
            raise ValueError(f"{self.name}: 'unknown' is reserved and cannot be a value")
        return self


class FeatureSchema(BaseModel):
    """The whole ``features.json``. Accepts a bare list or ``{"features": [...]}``."""

    model_config = ConfigDict(extra="allow")

    features: list[FeatureDef]
    _by_name: dict[str, FeatureDef] = PrivateAttr(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _wrap(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"features": data}
        return data

    @model_validator(mode="after")
    def _unique(self) -> FeatureSchema:
        names = [f.name for f in self.features]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"duplicate feature names: {sorted(dup)}")
        self._by_name = {f.name: f for f in self.features}
        return self

    def get(self, name: str) -> FeatureDef | None:
        return self._by_name.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]


def value_problem(fdef: FeatureDef, value: RawValue) -> str | None:
    """Return a message if ``value`` is not valid for ``fdef``, else ``None``."""
    if value == UNKNOWN:
        return None
    if fdef.type == "tristate":
        if value not in ("yes", "no"):
            return f"{fdef.name}: expected yes/no/unknown, got {value!r}"
    elif fdef.type == "enum":
        if not isinstance(value, str) or value not in fdef.values:
            return f"{fdef.name}: expected one of {fdef.values} or 'unknown', got {value!r}"
    else:
        if not isinstance(value, list):
            return f"{fdef.name}: expected a list (or 'unknown'), got {value!r}"
        bad = [v for v in value if v not in fdef.values]
        if bad:
            return f"{fdef.name}: invalid values {bad} (allowed: {fdef.values})"
    return None


class FeatureVector(BaseModel):
    """Feature values; missing features are ``unknown``.

    ``values`` entries may be given as full :class:`FeatureValue` objects or as raw values
    (``{"values": {"ctx_workplace": "yes", "annex_iii_use_cases": ["4a"]}}``).
    Schema validation is explicit (:meth:`validate_against`), so this model can be imported
    and built without ``features.json``.
    """

    values: dict[str, FeatureValue] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _wrap_raw(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("values"), dict):
            data = dict(data)
            data["values"] = {
                k: {"value": v} if isinstance(v, (str, list)) else v
                for k, v in data["values"].items()
            }
        return data

    @classmethod
    def of(
        cls, mapping: dict[str, RawValue | FeatureValue] | None = None, **kw: Any
    ) -> FeatureVector:
        """Shortcut: ``FeatureVector.of(ctx_workplace="yes")``."""
        return cls.model_validate({"values": {**(mapping or {}), **kw}})

    def get(self, name: str) -> RawValue:
        fv = self.values.get(name)
        return fv.value if fv is not None else UNKNOWN

    def raw(self) -> dict[str, RawValue]:
        """Plain ``{feature: value}`` dict (what the engine evaluates)."""
        return {k: v.value for k, v in self.values.items()}

    def with_values(
        self, edits: dict[str, RawValue], evidence: str = "what-if edit"
    ) -> FeatureVector:
        """Copy with some values replaced (confidence 1.0)."""
        new = dict(self.values)
        for k, v in edits.items():
            new[k] = FeatureValue(value=v, confidence=1.0, evidence=evidence)
        return FeatureVector(values=new)

    def problems(self, schema: FeatureSchema) -> list[str]:
        out = []
        for name, fv in self.values.items():
            fdef = schema.get(name)
            if fdef is None:
                out.append(f"unknown feature {name!r}")
                continue
            msg = value_problem(fdef, fv.value)
            if msg:
                out.append(msg)
        return out

    def validate_against(self, schema: FeatureSchema) -> FeatureVector:
        """Raise ``ValueError`` listing every invalid name/value; return ``self`` if valid."""
        problems = self.problems(schema)
        if problems:
            raise ValueError("invalid feature vector: " + "; ".join(problems))
        return self


# --------------------------------------------------------------------------- legal data


class Provision(BaseModel):
    id: str
    article: str
    label: str
    title: str = ""
    text: str
    amended_by: str | None = None
    eurlex_url: str = ""


class Exception_(BaseModel):
    """Rule exception. JSON key is ``if``; Python attribute is ``if_``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    if_: Condition = Field(alias="if")
    provision_ids: list[str] = Field(default_factory=list)
    quote: str = ""
    notes: str = ""

    @field_validator("if_")
    @classmethod
    def _cond(cls, v: Condition) -> Condition:
        check_condition(v)
        return v


class Rule(BaseModel):
    """One entry of ``rules.json`` (see module docstring for the condition language)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    tier: Tier
    provision_ids: list[str] = Field(min_length=1)
    quote: str
    addressee: Addressee
    conditions: Condition
    exceptions: list[Exception_] = Field(default_factory=list)
    applies_from: date
    applies_from_source: str
    plain_language: str = ""
    notes: str = ""
    #: optional display label; default derived from ``provision_ids[0]``
    label: str | None = None
    #: Annex III rule subject to the Art. 6(3) derogation. ``None`` = infer: tier
    #: ``high_risk`` and some provision id starts with ``annex3``.
    subject_to_art6_3: bool | None = None

    @field_validator("conditions")
    @classmethod
    def _cond(cls, v: Condition) -> Condition:
        check_condition(v)
        return v

    @property
    def display_label(self) -> str:
        return self.label or provision_label(self.provision_ids[0])

    @property
    def is_annex_iii(self) -> bool:
        if self.subject_to_art6_3 is not None:
            return self.subject_to_art6_3
        return self.tier == "high_risk" and any(p.startswith("annex3") for p in self.provision_ids)

    def features(self) -> set[str]:
        out = condition_features(self.conditions)
        for exc in self.exceptions:
            out |= condition_features(exc.if_)
        return out


# --------------------------------------------------------------------------- engine output


class TraceItem(BaseModel):
    rule_id: str
    part: TracePart
    atom: str
    feature: str
    value: RawValue
    result: Tri
    confidence: float | None = None
    evidence: str | None = None


class Outcome(BaseModel):
    rule_id: str
    tier: Tier
    status: Status
    addressee: Addressee
    provision_ids: list[str]
    label: str
    quote: str
    plain_language: str
    applies_from: date
    applies_from_source: str
    in_force_on_as_of: bool
    trace: list[TraceItem] = Field(default_factory=list)
    #: exceptions whose ``if`` evaluated to yes
    triggered_exceptions: list[Exception_] = Field(default_factory=list)
    #: Annex III outcome: the derogation rule consulted; derogation outcome: the matched
    #: Annex III rules (status applies or possible before derogation)
    related_rule_ids: list[str] = Field(default_factory=list)
    #: provision ids of ``related_rule_ids`` (e.g. Art. 6(3) for an Annex III outcome); not
    #: part of the outcome's citations, but explanations may mention them
    related_provision_ids: list[str] = Field(default_factory=list)

    def trace_features(self) -> set[str]:
        return {t.feature for t in self.trace}


class Assessment(BaseModel):
    outcomes: list[Outcome]
    headline_tier: HeadlineTier
    #: highest tier among ``possible`` outcomes if above the headline, else None
    max_possible_tier: Tier | None = None
    as_of: date
    summary: str = ""

    def by_rule(self) -> dict[str, Outcome]:
        return {o.rule_id: o for o in self.outcomes}

    def status_of(self, rule_id: str) -> Status | None:
        o = self.by_rule().get(rule_id)
        return o.status if o else None

    def with_status(self, *statuses: str) -> list[Outcome]:
        return [o for o in self.outcomes if o.status in statuses]


class FeatureChange(BaseModel):
    feature: str
    before: RawValue
    after: RawValue


class StatusChange(BaseModel):
    rule_id: str
    before: Status
    after: Status


class HeadlineChange(BaseModel):
    before: HeadlineTier
    after: HeadlineTier


class Comparison(BaseModel):
    before: Assessment
    after: Assessment
    changed_features: list[FeatureChange]
    added: list[str]
    removed: list[str]
    status_changed: list[StatusChange]
    headline_change: HeadlineChange | None = None
    causes: dict[str, list[str]] = Field(default_factory=dict)


class CounterfactualTarget(BaseModel):
    """``escape_tier`` / ``enter_tier`` need ``tier``; ``flip_rule`` needs ``rule_id``."""

    kind: Literal["escape_tier", "enter_tier", "flip_rule"]
    tier: Tier | None = None
    rule_id: str | None = None

    @model_validator(mode="after")
    def _check(self) -> CounterfactualTarget:
        if self.kind == "flip_rule" and not self.rule_id:
            raise ValueError("flip_rule target needs rule_id")
        if self.kind != "flip_rule" and not self.tier:
            raise ValueError(f"{self.kind} target needs tier")
        return self


class Counterfactual(BaseModel):
    edits: dict[str, RawValue]
    target: CounterfactualTarget
    assessment: Assessment
    side_effects: list[str] = Field(default_factory=list)
    summary: str


class ClarifyingQuestion(BaseModel):
    feature: str
    question: str
    impact: int = 0


class ExtractionResult(BaseModel):
    features: FeatureVector
    clarifying_questions: list[ClarifyingQuestion] = Field(default_factory=list)
    samples: int = 1
    usage: dict[str, Any] = Field(default_factory=dict)
