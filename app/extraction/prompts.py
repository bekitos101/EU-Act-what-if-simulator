"""Prompt and output-schema builders for LLM feature extraction.

Everything is derived from the feature schema (``features.json``), so the extractor works with
any schema of the documented shape.

Model output (OpenAI structured output, every feature present)::

    {"<feature>": {"value": <value>, "evidence": "<short quote from the description>"}, ...}

``<value>`` is ``"yes"``/``"no"``/``"unknown"`` for tristate features, one listed value or
``"unknown"`` for enums, and a list of listed values (or ``"unknown"``) for multi_enums.
``evidence`` is ``""`` when there is nothing to quote.
"""

from __future__ import annotations

import re
from typing import Any

from app.core.models import UNKNOWN, FeatureDef

#: evidence quotes longer than this many words are cut
MAX_EVIDENCE_WORDS = 25

INSTRUCTIONS = """\
You read a description of an AI system and report facts about it as JSON.

Rules:
- Use only the description. Never mention laws, articles, risk levels or legal conclusions. \
Only facts.
- Answer "yes" (or a listed value) when the description states it or clearly implies it.
- The description tells you what the system does and how it is used. A capability, purpose \
or use that the system plainly does not have is "no" ([] for lists, "none" where that value \
exists). Example: a tool that only translates documents plainly does not recognise faces or \
score people's behaviour, so those features are "no".
- Use "unknown" only if the description could reasonably be read either way, or the fact \
depends on information that is not given (e.g. safeguards, or a context of use that is not \
described).
- For every feature give {"value": ..., "evidence": "..."}. Evidence is copied word for word \
from the description (one short contiguous span, at most 15 words), or "" if there is \
nothing to quote.

Value types: [yes/no] takes "yes", "no" or "unknown"; [one of: ...] takes exactly one listed \
value or "unknown"; [list of: ...] takes a JSON list of the listed values ([] if none apply) \
or "unknown"."""


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def type_hint(fdef: FeatureDef) -> str:
    if fdef.type == "tristate":
        return "[yes/no]"
    kind = "one of" if fdef.type == "enum" else "list of"
    return f"[{kind}: {'|'.join(fdef.values)}]"


def feature_line(fdef: FeatureDef) -> str:
    line = f"- {fdef.name} {type_hint(fdef)}: {_clean(fdef.definition) or _clean(fdef.question)}"
    value_defs = (fdef.model_extra or {}).get("value_definitions")
    if isinstance(value_defs, dict):
        for value in fdef.values:
            if value_defs.get(value):
                line += f"\n    {value} = {_clean(str(value_defs[value]))}"
    return line


def system_prompt(features: list[FeatureDef]) -> str:
    lines = "\n".join(feature_line(f) for f in features)
    return f"{INSTRUCTIONS}\n\nFeatures:\n{lines}"


def user_prompt(description: str) -> str:
    return f"Description:\n{description.strip()}"


# --------------------------------------------------------------------------- output schema


def value_schema(fdef: FeatureDef) -> dict[str, Any]:
    """JSON schema of one feature's value (``unknown`` always allowed)."""
    if fdef.type == "tristate":
        return {"type": "string", "enum": ["yes", "no", UNKNOWN]}
    if fdef.type == "enum":
        return {"type": "string", "enum": [*fdef.values, UNKNOWN]}
    return {"anyOf": [
        {"type": "array", "items": {"type": "string", "enum": list(fdef.values)}},
        {"type": "string", "enum": [UNKNOWN]},
    ]}


def output_schema(features: list[FeatureDef]) -> dict[str, Any]:
    """Strict JSON schema of the extraction reply: every feature, each ``{value, evidence}``."""
    props = {
        f.name: {
            "type": "object",
            "properties": {"value": value_schema(f), "evidence": {"type": "string"}},
            "required": ["value", "evidence"],
            "additionalProperties": False,
        }
        for f in features
    }
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


def clip_evidence(text: str, max_words: int = MAX_EVIDENCE_WORDS) -> str | None:
    words = _clean(text).split(" ")
    if not words or words == [""]:
        return None
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
