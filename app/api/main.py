"""FastAPI backend (Phase 8).

Endpoints
---------
GET  /health                 status, rule/feature/provision counts, provisions version, errors
GET  /features               the feature schema (features.json)
GET  /examples               example descriptions from data/scenarios/scenarios.yaml ([] if none)
GET  /provisions/{id}        one provision (404 if unknown)
POST /extract                {description, k?}            -> features + clarifying questions
POST /assess                 {features, as_of?}           -> assessment + explanations
POST /analyze                {description, k?, as_of?}    -> extract + assess in one call
POST /compare                {features_before, features_after, as_of?} -> Comparison
POST /counterfactuals        {features, target, max_edits?, resolve_unknowns?, as_of?}
                             -> list of Counterfactual
POST /chat                   {state | null, message, k?, answer_to?, edits?, as_of?}
                             -> ChatResponse (stateless: the new state is returned)
POST /chat/adopt             {state, as_of?} -> ChatResponse (adopts the active what-if)

The LLM only extracts features; every classification comes from the rules engine.

Configuration (env)
-------------------
``EXTRACTOR``      ``llm`` (default) | ``mock`` (see :func:`app.extraction.base.get_extractor`)
``RULES_PATH``     rule base (default ``data/rules.json``, loaded once via the engine's cache)
``FEATURES_PATH``  feature schema (default ``data/features.json``)
``SCENARIOS_PATH`` scenarios for ``/examples`` (default ``data/scenarios/scenarios.yaml``)
``CORS_ORIGINS``   comma-separated origins (default Streamlit on localhost:8501)
``CHAT_FIXTURES_PATH`` recorded chat-router outputs for ``EXTRACTOR=mock`` (default
                   ``data/recordings/chat``)

The app starts even if the rule base or feature schema is missing or invalid: ``/health``
reports ``degraded`` with the reason, and the endpoints that need them answer 503. A degraded
state is re-loaded on the next request, so files written after start-up are picked up.
"""

from __future__ import annotations

import os
import threading
from datetime import date
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.chat.router import LLMRouter, mock_router
from app.chat.service import ChatError, ChatService
from app.chat.state import ChatResponse, ChatState
from app.core import counterfactual, diff, engine, explain
from app.core import provisions as provisions_mod
from app.core.models import (
    UNKNOWN,
    Assessment,
    ClarifyingQuestion,
    Comparison,
    Counterfactual,
    CounterfactualTarget,
    FeatureSchema,
    FeatureValue,
    FeatureVector,
    Provision,
    RawValue,
)
from app.extraction.base import Extractor, get_extractor
from app.extraction.clarify import clarifying_questions

PROVISIONS_VERSION = "2026-07-27"
SOURCE = {
    "act": "Regulation (EU) 2024/1689 (AI Act), as amended by Regulation (EU) 2026/1744",
    "version": "27.07.2026 (EUR-Lex consolidated text)",
    "eli": "http://data.europa.eu/eli/reg/2024/1689/oj",
    "eurlex_url": explain.EURLEX_URL,
}
DISCLAIMER = (
    "Educational tool, not legal advice. The consolidated text used here is a documentation "
    "tool without legal effect; only the texts published in the Official Journal of the "
    "European Union are authentic."
)
SCENARIOS_PATH = engine.PROJECT_ROOT / "data" / "scenarios" / "scenarios.yaml"
DEFAULT_CORS = "http://localhost:8501,http://127.0.0.1:8501"


# --------------------------------------------------------------------------- state


class AppState:
    """Rule base, feature schema, provisions and extractor, loaded once."""

    def __init__(
        self,
        rules: engine.RuleSet | None,
        schema: FeatureSchema | None,
        provisions: dict[str, Provision] | None = None,
        extractor: Extractor | None = None,
        extractor_kind: str | None = None,
        scenarios_path: Path | None = None,
        errors: list[str] | None = None,
        chat_router: LLMRouter | None = None,
    ):
        self.rules = rules
        self.schema = schema
        self.provisions = provisions or {}
        self._extractor = extractor
        self.extractor_kind = extractor_kind or (
            type(extractor).__name__ if extractor is not None
            else os.environ.get("EXTRACTOR", "llm").strip().lower()
        )
        self.scenarios_path = Path(scenarios_path or SCENARIOS_PATH)
        self.errors = list(errors or [])
        self._lock = threading.Lock()
        self._chat_router = chat_router
        self._chat: ChatService | None = None

    @property
    def ready(self) -> bool:
        return self.rules is not None and self.schema is not None

    def require(self) -> tuple[engine.RuleSet, FeatureSchema]:
        if not self.ready:
            raise HTTPException(
                503,
                "The rule base or feature schema is not loaded: "
                + ("; ".join(self.errors) or "unknown reason"),
            )
        return self.rules, self.schema  # type: ignore[return-value]

    def extractor(self) -> Extractor:
        rules, schema = self.require()
        with self._lock:
            if self._extractor is None:
                try:
                    self._extractor = get_extractor(
                        self.extractor_kind, schema=schema, rules=rules
                    )
                except Exception as exc:  # bad EXTRACTOR value, missing client library, ...
                    raise HTTPException(
                        503, f"The feature extractor could not be started: {exc}"
                    ) from exc
            return self._extractor

    def chat(self) -> ChatService:
        """Chat service on this state's rule base, schema, provisions and extractor. The router
        shares the LLM extractor's client and cache; with a non-LLM extractor (mock) it replays
        recorded router outputs (``CHAT_FIXTURES_PATH``)."""
        rules, schema = self.require()
        extractor = self.extractor()
        with self._lock:
            if self._chat is None:
                from app.extraction.llm_extractor import LLMExtractor

                router = self._chat_router
                if router is None:
                    router = (
                        LLMRouter(extractor, rules) if isinstance(extractor, LLMExtractor)
                        else mock_router(schema, rules, _env_path("CHAT_FIXTURES_PATH"))
                    )
                self._chat = ChatService(rules, schema, self.provisions, extractor, router)
            return self._chat


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


def load_state() -> AppState:
    """Load everything from disk (env-configurable paths); never raises."""
    errors: list[str] = []
    rules = schema = None
    rules_path, features_path = _env_path("RULES_PATH"), _env_path("FEATURES_PATH")
    try:
        rules = (
            engine.RuleSet(engine.load_rules(rules_path)) if rules_path
            else engine.default_ruleset()
        )
    except Exception as exc:
        errors.append(f"rules: {exc}")
    try:
        schema = (
            engine.load_feature_schema(features_path) if features_path
            else engine.default_feature_schema()
        )
    except Exception as exc:
        errors.append(f"features: {exc}")
    if rules is not None and schema is not None:
        errors += [f"rules vs features: {p}" for p in engine.check_rules(rules, schema)]
    provs: dict[str, Provision] = {}
    try:
        provs = {p["id"]: Provision.model_validate(p) for p in provisions_mod.all()}
    except Exception as exc:
        errors.append(f"provisions: {exc}")
    return AppState(
        rules, schema, provs, scenarios_path=_env_path("SCENARIOS_PATH"), errors=errors
    )


_STATE: AppState | None = None
_STATE_LOCK = threading.Lock()


def get_state() -> AppState:
    """FastAPI dependency. Loaded once; re-tried on each request while not ready."""
    global _STATE
    with _STATE_LOCK:
        if _STATE is None or not _STATE.ready:
            _STATE = load_state()
        return _STATE


State = Annotated[AppState, Depends(get_state)]


# --------------------------------------------------------------------------- bodies


class ExtractRequest(BaseModel):
    description: str = Field(min_length=1, max_length=10_000)
    #: self-consistency samples; default LLM_SAMPLES
    k: int | None = Field(default=None, ge=1, le=10)

    @field_validator("description")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("description must not be blank")
        return v


class AnalyzeRequest(ExtractRequest):
    as_of: date | None = None


class AssessRequest(BaseModel):
    features: FeatureVector
    as_of: date | None = None


class CompareRequest(BaseModel):
    features_before: FeatureVector
    features_after: FeatureVector
    as_of: date | None = None


class CounterfactualRequest(BaseModel):
    features: FeatureVector
    target: CounterfactualTarget
    max_edits: int = Field(default=3, ge=1, le=4)
    resolve_unknowns: bool = False
    max_results: int = Field(default=5, ge=1, le=20)
    as_of: date | None = None


class ChatRequest(BaseModel):
    state: ChatState | None = None
    message: str = Field(default="", max_length=10_000)
    k: int | None = Field(default=None, ge=1, le=10)
    #: the message answers this fact's clarifying question (UI answer buttons)
    answer_to: str | None = None
    #: structured what-if (a clicked suggestion): {feature: value}
    edits: dict[str, RawValue] | None = None
    as_of: date | None = None


class AdoptRequest(BaseModel):
    state: ChatState
    as_of: date | None = None


class ExtractResponse(BaseModel):
    features: FeatureVector
    clarifying_questions: list[ClarifyingQuestion]
    samples: int
    usage: dict[str, Any]
    extractor: str


class AssessResponse(BaseModel):
    assessment: Assessment
    explanations: list[explain.Explanation]


class AnalyzeResponse(BaseModel):
    extraction: ExtractResponse
    assessment: Assessment
    explanations: list[explain.Explanation]


class Example(BaseModel):
    id: str
    title: str = ""
    description: str
    variant_change: str | None = None
    variant_description: str | None = None


# --------------------------------------------------------------------------- helpers


def _validated(fv: FeatureVector, schema: FeatureSchema, what: str = "features") -> FeatureVector:
    problems = fv.problems(schema)
    if problems:
        raise HTTPException(422, f"Invalid {what}: " + "; ".join(problems))
    return fv


def _complete(fv: FeatureVector, schema: FeatureSchema) -> FeatureVector:
    """Add every schema feature missing from ``fv`` as ``unknown`` (so the UI can list all)."""
    values = dict(fv.values)
    for name in schema.names:
        values.setdefault(name, FeatureValue(value=UNKNOWN))
    return FeatureVector(values={n: values[n] for n in schema.names})


def _assess(state: AppState, fv: FeatureVector, as_of: date | None) -> AssessResponse:
    rules, schema = state.require()
    assessment = engine.assess(fv, as_of=as_of, rules=rules, feature_schema=schema)
    return AssessResponse(
        assessment=assessment,
        explanations=explain.explain_assessment(assessment, schema, state.provisions),
    )


LLM_DOWN = (
    "The language model is not reachable or did not answer in time. Check OPENAI_API_KEY and "
    "LLM_MODEL (or LLM_FALLBACK_MODEL) in .env, or fill the features manually."
)


def _extract(state: AppState, req: ExtractRequest) -> ExtractResponse:
    from app.extraction.llm_extractor import LLMError
    from app.extraction.mock_extractor import UnknownDescriptionError

    rules, schema = state.require()
    extractor = state.extractor()
    try:
        result = extractor.extract(req.description, k=req.k)
    except LLMError as exc:
        raise HTTPException(503, f"{LLM_DOWN} ({exc})") from exc
    except UnknownDescriptionError as exc:
        raise HTTPException(422, f"Mock extractor: {exc}") from exc
    fv = _validated(result.features, schema, "extracted features (fixture/schema mismatch)")
    fv = _complete(fv, schema)
    return ExtractResponse(
        features=fv,
        clarifying_questions=clarifying_questions(fv, rules, schema),
        samples=result.samples,
        usage=result.usage,
        extractor=state.extractor_kind,
    )


def load_examples(path: Path) -> list[Example]:
    if not path.exists():
        return []
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if isinstance(data, dict):
        data = data.get("scenarios", [])
    out = []
    for sc in data:
        if not isinstance(sc, dict) or not sc.get("description"):
            continue
        variant = sc.get("variant") or {}
        out.append(
            Example(
                id=str(sc.get("id", "")),
                title=str(sc.get("title", "")),
                description=" ".join(str(sc["description"]).split()),
                variant_change=variant.get("change"),
                variant_description=(
                    " ".join(str(variant["description"]).split())
                    if variant.get("description") else None
                ),
            )
        )
    return out


# --------------------------------------------------------------------------- app

app = FastAPI(
    title="EU AI Act What-If Simulator",
    version="0.1.0",
    description=DISCLAIMER,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_CORS).split(",") if o.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health(state: State) -> dict[str, Any]:
    return {
        "status": "ok" if state.ready and not state.errors else "degraded",
        "rules_count": len(state.rules) if state.rules is not None else 0,
        "features_count": len(state.schema.features) if state.schema is not None else 0,
        "provisions_count": len(state.provisions),
        "provisions_version": PROVISIONS_VERSION,
        "extractor": state.extractor_kind,
        "examples_available": state.scenarios_path.exists(),
        "errors": state.errors,
        "source": SOURCE,
        "disclaimer": DISCLAIMER,
    }


@app.get("/features")
def features(state: State) -> dict[str, Any]:
    _, schema = state.require()
    return schema.model_dump(mode="json")


@app.get("/examples", response_model=list[Example])
def examples(state: State) -> list[Example]:
    try:
        return load_examples(state.scenarios_path)
    except Exception as exc:  # malformed YAML while it is being written
        raise HTTPException(503, f"Examples could not be read: {exc}") from exc


@app.get("/provisions/{provision_id}", response_model=Provision)
def provision(provision_id: str, state: State) -> Provision:
    prov = state.provisions.get(provision_id)
    if prov is None:
        raise HTTPException(404, f"Unknown provision id {provision_id!r}.")
    return prov


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest, state: State) -> ExtractResponse:
    return _extract(state, req)


@app.post("/assess", response_model=AssessResponse)
def assess(req: AssessRequest, state: State) -> AssessResponse:
    _, schema = state.require()
    return _assess(state, _validated(req.features, schema), req.as_of)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest, state: State) -> AnalyzeResponse:
    extraction = _extract(state, req)
    result = _assess(state, extraction.features, req.as_of)
    return AnalyzeResponse(
        extraction=extraction, assessment=result.assessment, explanations=result.explanations
    )


@app.post("/compare", response_model=Comparison)
def compare(req: CompareRequest, state: State) -> Comparison:
    rules, schema = state.require()
    fb = _validated(req.features_before, schema, "features_before")
    fa = _validated(req.features_after, schema, "features_after")
    before = engine.assess(fb, as_of=req.as_of, rules=rules, feature_schema=schema)
    after = engine.assess(fa, as_of=req.as_of, rules=rules, feature_schema=schema)
    return diff.compare(before, after, fb, fa)


@app.post("/counterfactuals", response_model=list[Counterfactual])
def counterfactuals(
    req: CounterfactualRequest, state: State
) -> list[Counterfactual]:
    rules, schema = state.require()
    fv = _validated(req.features, schema)
    if req.target.rule_id is not None and req.target.rule_id not in rules.by_id:
        raise HTTPException(422, f"Unknown rule id {req.target.rule_id!r}.")
    try:
        return counterfactual.search(
            fv,
            req.target,
            max_edits=req.max_edits,
            rules=rules,
            feature_schema=schema,
            resolve_unknowns=req.resolve_unknowns,
            as_of=req.as_of,
            max_results=req.max_results,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc



def _chat_call(state: AppState, fn):
    from app.extraction.llm_extractor import LLMError
    from app.extraction.mock_extractor import UnknownDescriptionError

    try:
        return fn(state.chat())
    except LLMError as exc:
        raise HTTPException(
            503, f"{LLM_DOWN} Manual mode (\"Skip AI\") still works. ({exc})"
        ) from exc
    except UnknownDescriptionError as exc:
        raise HTTPException(422, f"Mock extractor: {exc}") from exc
    except ChatError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:  # invalid feature vectors inside the state
        raise HTTPException(422, str(exc)) from exc


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, state: State) -> ChatResponse:
    if not req.message.strip() and not req.edits:
        raise HTTPException(422, "The message must not be empty.")
    return _chat_call(state, lambda svc: svc.handle(
        req.state, req.message, req.k, answer_to=req.answer_to, edits=req.edits,
        as_of=req.as_of,
    ))


@app.post("/chat/adopt", response_model=ChatResponse)
def chat_adopt(req: AdoptRequest, state: State) -> ChatResponse:
    return _chat_call(state, lambda svc: svc.adopt(req.state, as_of=req.as_of))
