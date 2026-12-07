"""Interview evaluation: accuracy after N engine-chosen clarifying questions.

Run as ``scripts/evaluate.py --interview``. For each case:

1. Start from the extracted features (same source as the main evaluation: the OpenAI API,
   cached, or ``--mock`` fixtures).
2. Ask the next question the engine would ask, highest impact first
   (:func:`app.extraction.clarify.clarifying_questions`). A simulated user answers with the
   case's gold value (``unknown`` if the gold leaves the fact open, so asking can be wasted).
3. Re-assess and record the result after 0, 1, ..., ``--max-questions`` answers. When the
   engine has nothing left to ask, the interview stops and the last result carries forward.

Two question policies:

* ``uncertain``: only facts that are unknown or have low confidence (< ``CLARIFY_THRESHOLD``,
  default 0.6). This is what the chat asks today.
* ``verify``: every fact whose value could change a rule's status, including confident ones,
  so the engine can also catch confident extraction mistakes.

Outputs ``<out>/interview_<stamp>.json`` and ``.md``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from check_scenarios import AS_OF

from app.core.engine import RuleSet, assess, default_feature_schema, load_rules
from app.core.models import UNKNOWN, FeatureSchema, FeatureValue, FeatureVector
from app.extraction.clarify import clarifying_questions, default_threshold
from app.extraction.mock_extractor import FIXTURES_DIR

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {"uncertain": None, "verify": 1.01}  # clarify threshold (None = default)
log = logging.getLogger("evaluate.interview")


def interview(case: dict, start: FeatureVector, rs: RuleSet, schema: FeatureSchema,
              threshold: float | None, max_questions: int) -> list[dict]:
    """One simulated interview. Returns one row per number of answered questions."""
    from evaluate import outcome_record

    values = dict(start.values)
    asked: set[str] = set()
    rows, question = [], None
    for n in range(max_questions + 1):
        fv = FeatureVector(values=values)
        rec = outcome_record(case, assess(fv, as_of=AS_OF, rules=rs), rs)
        rows.append({"n": n, "question": question, "headline": rec["headline"],
                     "headline_ok": rec["headline_match"], "applies_ok": rec["applies_match"],
                     "exact_ok": rec["exact_match"], "stopped": question is None and n > 0})
        nxt = next((q for q in clarifying_questions(fv, rs, schema, threshold=threshold)
                    if q.feature not in asked), None)
        if nxt is None:
            question = None
            continue
        asked.add(nxt.feature)
        gold = case["gold"].get(nxt.feature, UNKNOWN)
        values[nxt.feature] = FeatureValue(value=gold, confidence=1.0)
        question = nxt.feature
    return rows


def summarize(rows: list[dict], max_questions: int) -> list[dict]:
    out = []
    for n in range(max_questions + 1):
        sel = [r for r in rows if r["n"] == n]
        if not sel:
            continue
        k = len(sel)
        out.append({"n": n, "cases": k,
                    "headline_accuracy": round(sum(r["headline_ok"] for r in sel) / k, 4),
                    "applies_match": round(sum(r["applies_ok"] for r in sel) / k, 4),
                    "exact_match": round(sum(r["exact_ok"] for r in sel) / k, 4),
                    "still_asking": sum(not r["stopped"] for r in sel if n > 0)})
    return out


def evaluate_interview(args) -> dict:
    from evaluate import load_cases, make_llm_extractor, run_extraction_set

    rs = RuleSet(load_rules())
    schema = default_feature_schema()
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    cases_ = load_cases(only, args.label)
    extractor = None if args.mock else make_llm_extractor(args.model)
    fixtures_dir = Path(args.fixtures) if args.fixtures else FIXTURES_DIR
    extracted = run_extraction_set(cases_, args.k, extractor=extractor, fixtures_dir=fixtures_dir)
    rows: list[dict] = []
    for c in cases_:
        res, _src = extracted[c["id"]]
        if res is None:
            continue
        for policy, threshold in POLICIES.items():
            for r in interview(c, res.features, rs, schema, threshold, args.max_questions):
                rows.append({"case": c["id"], "label": c["label"], "policy": policy,
                             "expected_headline": c["expected_headline"], **r})
    summary = {
        policy: {sub: summarize([r for r in rows if r["policy"] == policy
                                 and (sub == "all" or r["label"] == sub)], args.max_questions)
                 for sub in ("all", "clear")}
        for policy in POLICIES
    }
    return {
        "kind": "interview", "created": datetime.now().isoformat(timespec="seconds"),
        "source": "mock" if args.mock else "llm",
        "model": "fixtures" if extractor is None else extractor.model, "k": args.k,
        "as_of": AS_OF.isoformat(), "max_questions": args.max_questions,
        "clarify_threshold": default_threshold(), "summary": summary, "rows": rows,
    }


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render_markdown(r: dict) -> str:
    lines = ["# Interview evaluation", "",
             f"Created {r['created']}; source **{r['source']}**; model `{r['model']}`, k={r['k']}; "
             f"as_of {r['as_of']}. The engine asks its highest-impact question; a simulated user "
             "answers with the gold value.", "",
             "| policy | subset | " + " | ".join(f"headline after {n}" for n in
                                                range(r["max_questions"] + 1)) + " |",
             "|---|---|" + "---|" * (r["max_questions"] + 1)]
    for policy, subs in r["summary"].items():
        for sub, curve in subs.items():
            lines.append(f"| {policy} | {sub} | " + " | ".join(
                _pct(p["headline_accuracy"]) for p in curve) + " |")
    lines += ["", "`uncertain` asks only about unknown / low-confidence facts (what the chat does "
              "today); `verify` also asks to confirm confident facts that decide a rule.", ""]
    return "\n".join(lines)


def main_interview(args) -> int:
    report = evaluate_interview(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    jpath, mpath = out / f"interview_{stamp}.json", out / f"interview_{stamp}.md"
    jpath.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str),
                     encoding="utf-8")
    mpath.write_text(render_markdown(report), encoding="utf-8")
    print(f"report: {mpath}")
    for policy, subs in report["summary"].items():
        curve = subs["clear"]
        print(f"[{policy}] headline (clear) by questions: "
              + ", ".join(f"{p['n']}: {_pct(p['headline_accuracy'])}" for p in curve))
    return 0
