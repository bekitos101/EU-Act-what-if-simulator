"""LLM feature extraction through the OpenAI API, with k-sample majority vote.

Pipeline per :meth:`LLMExtractor.extract`:

1. ``k`` independent calls (in parallel) with the same prompt; each reply is OpenAI structured
   output (strict JSON schema from :func:`app.extraction.prompts.output_schema`).
2. Each reply is validated against the feature schema; invalid values are left unknown, and
   evidence that is not a substring of the description is dropped (the value is kept).
3. Per feature, majority vote over the k samples: ``confidence = votes / k``; ties for first
   place -> ``unknown``. Evidence comes from the first winning sample that has one.
4. Clarifying questions from :mod:`app.extraction.clarify`.

The LLM never classifies anything: the rules engine decides.

Replies are cached on disk (``.cache/llm/<sha256>.json``, keyed by model, temperature, sample
index and messages) so repeated runs (evaluation, demos) cost nothing.

Env: ``OPENAI_API_KEY`` (read by the ``openai`` client), ``LLM_MODEL`` (``gpt-4.1-mini``),
``LLM_TEMPERATURE`` (0.7; empty = the model's default, needed for reasoning models),
``LLM_SAMPLES`` (3), ``LLM_TIMEOUT`` (60 s), ``LLM_BASE_URL`` (optional, any
OpenAI-compatible endpoint), ``LLM_CACHE_DIR``, ``CLARIFY_THRESHOLD``.

Fallback: if ``LLM_FALLBACK_MODEL`` is set (e.g. ``qwen3.5-4b-16k``, see the README), a call
that fails (no key, no network, rate limit, ...) is retried once on that model through an
OpenAI-compatible local server: ``LLM_FALLBACK_BASE_URL`` (default Ollama, ``http://localhost:11434/v1``),
``LLM_FALLBACK_TIMEOUT`` (900 s). Thinking is switched off (``reasoning_effort="none"``).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.core.engine import PROJECT_ROOT, RuleSet, default_feature_schema, default_ruleset
from app.core.models import (
    UNKNOWN,
    ExtractionResult,
    FeatureSchema,
    FeatureValue,
    FeatureVector,
    value_problem,
)
from app.extraction.clarify import clarifying_questions
from app.extraction.prompts import clip_evidence, output_schema, system_prompt, user_prompt

DEFAULT_MODEL = "gpt-4.1-mini"
OLLAMA_URL = "http://localhost:11434/v1"
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "llm"

#: one parsed reply: {feature: (value, evidence)}
Parsed = dict[str, tuple[Any, str | None]]


class LLMError(RuntimeError):
    """The model API could not be reached or returned an error."""


def parse_output(text: str, schema: FeatureSchema) -> tuple[Parsed, list[str]]:
    """Parse one reply. Returns the valid ``{feature: (value, evidence)}`` and error messages.
    A bare value (``"f": "no"``) is accepted as well as ``{"value": ..., "evidence": ...}``."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        return {}, [f"invalid JSON ({exc})"]
    if not isinstance(data, dict):
        return {}, ["the reply must be a JSON object"]
    out: Parsed = {}
    errors: list[str] = []
    for fdef in schema.features:
        entry = data.get(fdef.name)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            entry = {"value": entry}
        value, evidence = entry.get("value"), entry.get("evidence")
        if isinstance(value, list):
            value = sorted({str(v) for v in value})
        problem = value_problem(fdef, value) if isinstance(value, (str, list)) else "no value"
        if problem:
            errors.append(f"{fdef.name}: {problem}")
            continue
        out[fdef.name] = (value, clip_evidence(evidence) if isinstance(evidence, str) else None)
    return out, errors


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def check_evidence(parsed: Parsed, text: str) -> tuple[Parsed, int]:
    """Drop evidence that is not a substring of ``text`` (after whitespace and case
    normalisation); the value is kept. Returns the cleaned entries and the number dropped."""
    haystack = _norm(text)
    out: Parsed = {}
    dropped = 0
    for name, (value, evidence) in parsed.items():
        if evidence is not None:
            quote = evidence[:-4] if evidence.endswith(" ...") else evidence  # clipped quote
            if _norm(quote) not in haystack:
                evidence = None
                dropped += 1
        out[name] = (value, evidence)
    return out, dropped


def _vote_key(value: Any) -> Any:
    return tuple(sorted(set(value))) if isinstance(value, list) else value


def aggregate(samples: list[Parsed], names: list[str]) -> dict[str, FeatureValue]:
    """Majority vote per feature over ``samples`` (missing = unknown); ties -> unknown."""
    k = len(samples)
    out: dict[str, FeatureValue] = {}
    for name in names:
        votes: Counter = Counter()
        first: dict[Any, Any] = {}
        for sample in samples:
            value = sample[name][0] if name in sample else UNKNOWN
            key = _vote_key(value)
            votes[key] += 1
            first.setdefault(key, value)
        ranked = votes.most_common()
        top_key, top_n = ranked[0]
        if len(ranked) > 1 and ranked[1][1] == top_n:  # tie for first place
            out[name] = FeatureValue(value=UNKNOWN, confidence=votes[UNKNOWN] / k)
            continue
        value = first[top_key]
        evidence = None
        if value != UNKNOWN:
            evidence = next((s[name][1] for s in samples
                             if name in s and _vote_key(s[name][0]) == top_key and s[name][1]),
                            None)
        out[name] = FeatureValue(value=value, confidence=top_n / k, evidence=evidence)
    return out


class LLMExtractor:
    """Extractor backed by the OpenAI chat completions API. ``client`` may be any object with
    an ``openai.OpenAI``-compatible ``chat.completions.create``; tests pass fakes."""

    def __init__(
        self,
        schema: FeatureSchema | None = None,
        rules: RuleSet | None = None,
        client: Any = None,
        model: str | None = None,
        temperature: float | None = None,
        samples: int | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        clarify_threshold: float | None = None,
    ):
        env = os.environ
        self.schema = schema if schema is not None else default_feature_schema()
        self._rules = rules
        self.model = model or env.get("LLM_MODEL") or DEFAULT_MODEL
        if temperature is None and env.get("LLM_TEMPERATURE", "0.7").strip():
            temperature = float(env.get("LLM_TEMPERATURE", "0.7"))
        self.temperature = temperature
        self.samples = int(env.get("LLM_SAMPLES", 3)) if samples is None else samples
        self.cache_dir = Path(cache_dir or env.get("LLM_CACHE_DIR") or DEFAULT_CACHE_DIR)
        self.use_cache = use_cache
        self.clarify_threshold = clarify_threshold
        self._client = client
        self.fallback_model = env.get("LLM_FALLBACK_MODEL") or None
        self._fallback_client: Any = None
        self.prompt = system_prompt(self.schema.features)
        self.json_schema = output_schema(self.schema.features)

    @property
    def client(self) -> Any:
        if self._client is None:
            import openai

            self._client = openai.OpenAI(
                base_url=os.environ.get("LLM_BASE_URL") or None,
                timeout=float(os.environ.get("LLM_TIMEOUT", 60)),
            )
        return self._client

    @property
    def fallback_client(self) -> Any:
        if self._fallback_client is None:
            import openai

            self._fallback_client = openai.OpenAI(
                base_url=os.environ.get("LLM_FALLBACK_BASE_URL") or OLLAMA_URL,
                api_key="local",  # required by the client, ignored by Ollama
                timeout=float(os.environ.get("LLM_FALLBACK_TIMEOUT", 900)),
            )
        return self._fallback_client

    def rules(self) -> RuleSet | None:
        if self._rules is None:
            try:
                self._rules = default_ruleset()
            except FileNotFoundError:
                return None
        return self._rules

    # ------------------------------------------------------------------ one call

    def chat_json(self, messages: list[dict], json_schema: dict[str, Any], sample: int = 0,
                  name: str = "reply") -> dict:
        """One (cached) structured-output call. Returns ``content``, ``prompt_tokens``,
        ``completion_tokens``, ``seconds``, ``cached`` and ``model`` (the one that answered).
        ``sample`` separates the cache entries of the k independent samples. On failure the
        fallback model is tried, if one is configured."""
        try:
            return self._call(self.model, lambda: self.client, messages, json_schema, sample,
                              name)
        except LLMError:
            if not self.fallback_model:
                raise
            return self._call(self.fallback_model, lambda: self.fallback_client, messages,
                              json_schema, sample, name, {"reasoning_effort": "none"})

    def _call(self, model: str, get_client: Any, messages: list[dict],
              json_schema: dict[str, Any], sample: int, name: str,
              extra: dict[str, Any] | None = None) -> dict:
        key = hashlib.sha256(json.dumps(
            [model, self.temperature, sample, messages, json_schema], sort_keys=True,
            ensure_ascii=False).encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if self.use_cache and path.exists():
            return {**json.loads(path.read_text(encoding="utf-8")), "cached": True,
                    "model": model}
        kwargs: dict[str, Any] = {
            **(extra or {}),
            "model": model,
            "messages": messages,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": name, "schema": json_schema, "strict": True}},
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        t0 = time.perf_counter()
        try:
            resp = get_client().chat.completions.create(**kwargs)
        except Exception as exc:  # no key, auth, network, rate limit, bad model name, ...
            raise LLMError(f"LLM call to {model} failed: {type(exc).__name__}: {exc}") from exc
        result = {
            "content": resp.choices[0].message.content or "",
            "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(resp.usage, "completion_tokens", 0) or 0,
            "seconds": round(time.perf_counter() - t0, 3),
        }
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return {**result, "cached": False, "model": model}

    def _sample(self, description: str, i: int) -> tuple[Parsed, dict]:
        messages = [{"role": "system", "content": self.prompt},
                    {"role": "user", "content": user_prompt(description)}]
        reply = self.chat_json(messages, self.json_schema, sample=i, name="features")
        parsed, errors = parse_output(reply["content"], self.schema)
        parsed, dropped = check_evidence(parsed, description)
        return parsed, {**reply, "sample": i, "valid": not errors, "errors": errors,
                        "evidence_dropped": dropped}

    # ------------------------------------------------------------------ API

    def extract(self, description: str, k: int | None = None) -> ExtractionResult:
        k = max(1, int(k or self.samples))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=k) as pool:
            runs = list(pool.map(lambda i: self._sample(description, i), range(k)))
        samples = [parsed for parsed, _ in runs]
        calls = [call for _, call in runs]
        features = FeatureVector(values=aggregate(samples, self.schema.names))
        rules = self.rules()
        questions = (clarifying_questions(features, rules, self.schema,
                                          threshold=self.clarify_threshold)
                     if rules is not None else [])
        usage = {
            "model": ", ".join(sorted({c["model"] for c in calls})),
            "k": k,
            "calls": [{c: call[c] for c in ("sample", "model", "valid", "errors",
                                             "prompt_tokens", "completion_tokens", "seconds",
                                             "cached")}
                      for call in calls],
            "cached_calls": sum(c["cached"] for c in calls),
            "valid_calls": sum(c["valid"] for c in calls),
            "evidence_dropped": sum(c["evidence_dropped"] for c in calls),
            "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
            "completion_tokens": sum(c["completion_tokens"] for c in calls),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
        return ExtractionResult(features=features, clarifying_questions=questions, samples=k,
                                usage=usage)
