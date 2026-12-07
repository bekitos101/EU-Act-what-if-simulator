"""Phase 10: evaluation of extraction, uncertainty, rules, end-to-end, comparisons, counterfactuals.

Usage::

    python scripts/evaluate.py [--k 3] [--model gpt-4.1-mini] [--only S01,S03]
                               [--label clear|debatable] [--mock] [--fixtures DIR]
                               [--write-fixtures] [--out reports/]
    python scripts/evaluate.py --multiturn [--mock] [--k 1] [--only S01,S03]
                               [--mt-base extracted|gold|both] [--write-chat-fixtures]

``--multiturn`` evaluates the chat (Phase 8b): turn 1 = base description, turn 2 = the
variant's ``change`` text as a follow-up (see ``scripts/eval_multiturn.py``).

Metrics (spec Phase 10), each reported separately and split into ``clear`` / ``debatable``:

1. Extraction: per-feature accuracy, macro-F1 and confusion counts vs ``gold_features``
   (gold ``unknown`` ignored).
2. Uncertainty: accuracy by confidence bucket, AUROC of (1 - confidence) for detecting
   errors; ablation k=1 (sample 0 of the same run, from the LLM cache) vs k.
3. Rule correctness: engine on gold features vs expected outcomes.
4. End-to-end: engine on extracted features vs expected outcomes.
5. Comparisons: base/variant ``expected_change`` (added / removed / headline).
6. Counterfactuals (gold features): validity, minimality, edits, runtime.
7. LLM usage: tokens, seconds per call, valid-reply rate.

Extraction sources: by default the OpenAI API (``LLM_MODEL``; every reply is cached in
``.cache/llm``, so re-running costs nothing); ``--mock`` uses the recorded fixtures
``data/recordings/extractions/gpt-4.1-mini.json`` (no network). To compare models, run once per
``--model`` and compare the reports.

Scoring conventions (see DECISIONS.md, Phase 10):

* An extraction *item* is one (case, feature) with a known gold value. tristate and enum
  features are one item each (label = value; enum labels are prefixed ``feature=value``);
  a predicted ``unknown`` is an error (abstention). multi_enum features are one item each,
  correct iff the predicted set equals the gold set; their codes are also scored as
  positive-code precision / recall.
* macro-F1 is over the gold classes of the tristate + enum items (yes, no, role=provider,
  ...); predicted ``unknown`` counts as a miss of the gold class.
* Outcome sets: ``applies`` set and ``possible`` set vs ``expected_outcomes`` /
  ``expected_possible``; cited provisions = union of ``provision_ids`` of applying rules.

Outputs ``<out>/eval_<timestamp>.json`` and ``.md``. Exit code 0 unless the Phase 10 gate
fails (rule correctness on clear cases < 100% or counterfactual validity < 100%).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_scenarios import AS_OF, cases, headline_text, load_scenarios  # noqa: E402

from app.core.counterfactual import _reached, search, target_rules  # noqa: E402
from app.core.diff import compare  # noqa: E402
from app.core.engine import (  # noqa: E402
    RuleSet,
    assess,
    default_feature_schema,
    load_rules,
)
from app.core.models import (  # noqa: E402
    UNKNOWN,
    Assessment,
    CounterfactualTarget,
    ExtractionResult,
    FeatureSchema,
    FeatureVector,
)
from app.extraction.mock_extractor import FIXTURES_DIR  # noqa: E402

logger = logging.getLogger("evaluate")

LABELS = ("clear", "debatable")
TIERS_ORDER = ["prohibited", "high_risk", "high_risk_derogation", "transparency", "minimal"]
THRESHOLDS = {
    "extraction_macro_f1_clear": 0.80,
    "e2e_headline_accuracy_clear": 0.80,
    "valid_json_rate": 0.90,
}
CONF_BUCKETS = [(0.0, 0.5, "< 0.50"), (0.5, 0.9, "0.50-0.89"), (0.9, 1.01, ">= 0.90")]
LABEL_REVIEW = ROOT / "data" / "scenarios" / "label_review.yaml"


# =========================================================================== cases


def fixture_id(case_id: str) -> str:
    """``S03`` -> ``S03``; ``S03v`` -> ``S03_variant``."""
    return f"{case_id[:-1]}_variant" if case_id.endswith("v") else case_id


def load_cases(only: list[str] | None = None, label: str | None = None) -> list[dict]:
    """Flat list of cases: id, scenario id, kind, label, description, gold, expectations."""
    out = []
    for cid, case, sc in cases(load_scenarios()):
        if only and sc["id"] not in only and cid not in only:
            continue
        lab = case.get("confidence_label") or sc.get("confidence_label")
        if label and lab != label:
            continue
        out.append({
            "id": cid,
            "scenario": sc["id"],
            "kind": "variant" if cid.endswith("v") else "base",
            "label": lab,
            "title": sc.get("title", ""),
            "description": " ".join(case["description"].split()),
            "gold": case["gold_features"],
            "expected_outcomes": sorted(case.get("expected_outcomes") or []),
            "expected_possible": sorted(case.get("expected_possible") or []),
            "expected_headline": case.get("expected_headline"),
            "expected_change": (case.get("expected_change") if cid.endswith("v") else None),
        })
    return out


# =========================================================================== extraction










def make_llm_extractor(model: str | None = None, client: Any = None):
    from app.extraction.llm_extractor import LLMExtractor

    return LLMExtractor(model=model, client=client)








def extract_case(case: dict, k: int, *, extractor: Any = None,
                 fixtures_dir: Path | None = None) -> tuple[ExtractionResult | None, str]:
    """Return ``(ExtractionResult | None, source)``: the LLM extractor if given (``llm``),
    otherwise the recorded fixture (``fixture``), else ``(None, "missing")``."""
    if extractor is not None:
        return extractor.extract(case["description"], k=k), "llm"
    if fixtures_dir is not None:
        from app.extraction.mock_extractor import load_recordings, parse_fixture

        data = load_recordings(fixtures_dir).get(fixture_id(case["id"]))
        if data is not None:
            return parse_fixture(data), "fixture"
    return None, "missing"


# =========================================================================== metrics


def _auroc(errors: list[int], scores: list[float]) -> float | None:
    if len(set(errors)) < 2 or len(set(scores)) < 2:  # undefined (e.g. k=1: all conf 1.0)
        return None
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(errors, scores)), 4)


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    if not y_true:
        return None
    from sklearn.metrics import f1_score

    labels = sorted(set(y_true))
    return round(float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                zero_division=0)), 4)


def _label(fdef, value) -> str:
    if value == UNKNOWN:
        return UNKNOWN
    if fdef.type == "enum":
        return f"{fdef.name}={value}"
    return str(value)


def extraction_items(case_id: str, gold: dict, result: ExtractionResult,
                     schema: FeatureSchema) -> list[dict]:
    """One item per feature with a known gold value."""
    items = []
    for name, gval in gold.items():
        fdef = schema.get(name)
        if fdef is None or gval == UNKNOWN:
            continue
        fv = result.features.values.get(name)
        pval = fv.value if fv is not None else UNKNOWN
        conf = fv.confidence if fv is not None else 0.0
        if fdef.type == "multi_enum":
            g = sorted(gval)
            p = UNKNOWN if pval == UNKNOWN else sorted(pval)
            correct = p == g
            gl, pl = json.dumps(g), (UNKNOWN if p == UNKNOWN else json.dumps(p))
        else:
            correct = pval == gval
            gl, pl = _label(fdef, gval), _label(fdef, pval)
        items.append({
            "case": case_id, "feature": name, "type": fdef.type,
            "gold": gval, "pred": pval, "gold_label": gl, "pred_label": pl,
            "confidence": round(float(conf), 4), "correct": bool(correct),
            "abstained": pval == UNKNOWN,
            "evidence": fv.evidence if fv is not None else None,
        })
    return items


def extraction_metrics(items: list[dict]) -> dict:
    if not items:
        return {"n_items": 0}
    single = [i for i in items if i["type"] != "multi_enum"]
    multi = [i for i in items if i["type"] == "multi_enum"]
    n = len(items)
    answered = [i for i in items if not i["abstained"]]
    # confusion for tristate items: gold yes/no x pred yes/no/unknown
    conf = {g: {p: 0 for p in ("yes", "no", "unknown")} for g in ("yes", "no")}
    enum_counts = Counter()
    for i in single:
        if i["type"] == "tristate":
            conf[i["gold"]][i["pred"] if i["pred"] in ("yes", "no") else "unknown"] += 1
        else:
            enum_counts["correct" if i["correct"] else
                        ("unknown" if i["abstained"] else "wrong")] += 1
    # multi_enum code-level precision / recall over positive codes
    tp = fp = fn = 0
    for i in multi:
        g = set(i["gold"])
        p = set() if i["abstained"] else set(i["pred"])
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    per_feature: dict[str, dict] = {}
    for i in items:
        d = per_feature.setdefault(i["feature"], {"n": 0, "correct": 0, "abstained": 0})
        d["n"] += 1
        d["correct"] += i["correct"]
        d["abstained"] += i["abstained"]
    for d in per_feature.values():
        d["accuracy"] = round(d["correct"] / d["n"], 4)
    return {
        "n_items": n,
        "accuracy": round(sum(i["correct"] for i in items) / n, 4),
        "macro_f1": _macro_f1([i["gold_label"] for i in single],
                              [i["pred_label"] for i in single]),
        "abstention_rate": round(sum(i["abstained"] for i in items) / n, 4),
        "accuracy_answered": (round(sum(i["correct"] for i in answered) / len(answered), 4)
                              if answered else None),
        "confusion_tristate": conf,
        "enum_counts": dict(enum_counts),
        "multi_enum_exact": (round(sum(i["correct"] for i in multi) / len(multi), 4)
                             if multi else None),
        "multi_enum_codes": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        },
        "per_feature": dict(sorted(per_feature.items())),
    }


def uncertainty_metrics(items: list[dict]) -> dict:
    if not items:
        return {}
    buckets = []
    for lo, hi, name in CONF_BUCKETS:
        sel = [i for i in items if lo <= i["confidence"] < hi]
        buckets.append({
            "bucket": name, "n": len(sel),
            "accuracy": round(sum(i["correct"] for i in sel) / len(sel), 4) if sel else None,
        })
    err = [0 if i["correct"] else 1 for i in items]
    score = [1 - i["confidence"] for i in items]
    ans = [i for i in items if not i["abstained"]]
    return {
        "buckets": buckets,
        "auroc": _auroc(err, score),
        "auroc_answered": _auroc([0 if i["correct"] else 1 for i in ans],
                                 [1 - i["confidence"] for i in ans]),
        "n_errors": sum(err),
        "mean_confidence_correct": _mean([i["confidence"] for i in items if i["correct"]]),
        "mean_confidence_error": _mean([i["confidence"] for i in items if not i["correct"]]),
    }


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def unknown_as_no(values: dict, schema: FeatureSchema) -> dict:
    """Diagnostic closed-world reading: every unknown tristate -> "no", unknown multi_enum ->
    [] (enums stay unknown). Shows how much of the end-to-end error is abstention."""
    out = dict(values)
    for f in schema.features:
        if out.get(f.name, UNKNOWN) == UNKNOWN:
            if f.type == "tristate":
                out[f.name] = "no"
            elif f.type == "multi_enum":
                out[f.name] = []
    return out


def statuses(a: Assessment, status: str) -> set[str]:
    return {o.rule_id for o in a.outcomes if o.status == status}


def provisions_of(rule_ids: set[str], rs: RuleSet) -> set[str]:
    return {p for r in rule_ids for p in rs.by_id[r].provision_ids}


def outcome_record(case: dict, a: Assessment, rs: RuleSet) -> dict:
    """Compare one assessment with the case's expectations."""
    got_app, got_pos = statuses(a, "applies"), statuses(a, "possible")
    exp_app, exp_pos = set(case["expected_outcomes"]), set(case["expected_possible"])
    got_prov, exp_prov = provisions_of(got_app, rs), provisions_of(exp_app, rs)
    return {
        "applies": sorted(got_app), "possible": sorted(got_pos),
        "headline": a.headline_tier, "max_possible_tier": a.max_possible_tier,
        "applies_match": got_app == exp_app,
        "exact_match": got_app == exp_app and got_pos == exp_pos,
        "headline_match": a.headline_tier == case["expected_headline"],
        "missing": sorted(exp_app - got_app), "extra": sorted(got_app - exp_app),
        "extra_possible": sorted(got_pos - exp_pos),
        "prov_tp": len(got_prov & exp_prov), "prov_fp": len(got_prov - exp_prov),
        "prov_fn": len(exp_prov - got_prov),
        "rule_tp": len(got_app & exp_app), "rule_fp": len(got_app - exp_app),
        "rule_fn": len(exp_app - got_app),
    }


def outcome_metrics(records: list[dict]) -> dict:
    if not records:
        return {"n": 0}
    n = len(records)

    def pr(tp, fp, fn):
        return (round(tp / (tp + fp), 4) if tp + fp else 1.0,
                round(tp / (tp + fn), 4) if tp + fn else 1.0)

    ptp, pfp, pfn = (sum(r[k] for r in records) for k in ("prov_tp", "prov_fp", "prov_fn"))
    rtp, rfp, rfn = (sum(r[k] for r in records) for k in ("rule_tp", "rule_fp", "rule_fn"))
    prov_p, prov_r = pr(ptp, pfp, pfn)
    rule_p, rule_r = pr(rtp, rfp, rfn)
    return {
        "n": n,
        "exact_match": round(sum(r["exact_match"] for r in records) / n, 4),
        "applies_match": round(sum(r["applies_match"] for r in records) / n, 4),
        "headline_accuracy": round(sum(r["headline_match"] for r in records) / n, 4),
        "provision_precision": prov_p, "provision_recall": prov_r,
        "rule_precision": rule_p, "rule_recall": rule_r,
    }


def change_record(base: dict, var: dict, ab: Assessment, av: Assessment,
                  fb: FeatureVector, fv: FeatureVector) -> dict:
    exp = var["expected_change"] or {}
    cmp = compare(ab, av, fb, fv)
    added_ok = set(exp.get("added") or []) == set(cmp.added)
    removed_ok = set(exp.get("removed") or []) == set(cmp.removed)
    head = headline_text(ab, av)
    head_ok = exp.get("headline") == head
    return {
        "added": sorted(cmp.added), "removed": sorted(cmp.removed), "headline": head,
        "added_ok": added_ok, "removed_ok": removed_ok, "headline_ok": head_ok,
        "all_ok": added_ok and removed_ok and head_ok,
    }


def change_metrics(records: list[dict]) -> dict:
    if not records:
        return {"n": 0}
    n = len(records)
    return {"n": n, **{k: round(sum(r[k] for r in records) / n, 4)
                       for k in ("added_ok", "removed_ok", "headline_ok", "all_ok")}}


# --------------------------------------------------------------------------- counterfactuals


def cf_targets(headline: str) -> list[dict]:
    """escape the headline tier; enter high-risk where the system is not already there."""
    out = []
    if headline != "minimal":
        out.append({"kind": "escape_tier", "tier": headline})
    if headline in ("minimal", "transparency", "high_risk_derogation"):
        out.append({"kind": "enter_tier", "tier": "high_risk"})
    return out


def _cf_statuses(values: dict, rs: RuleSet) -> dict:
    return rs.statuses(values)


def check_counterfactual(values: dict, target: CounterfactualTarget, edits: dict,
                         rs: RuleSet) -> tuple[bool, bool]:
    """(valid, minimal): the edits reach the target; no strict subset of them does."""
    ids = target_rules(rs, target)
    before = _cf_statuses(values, rs)
    valid = _reached(target, ids, before, _cf_statuses({**values, **edits}, rs))
    minimal = True
    feats = list(edits)
    for size in range(1, len(feats)):
        for sub in combinations(feats, size):
            new = {**values, **{f: edits[f] for f in sub}}
            if _reached(target, ids, before, _cf_statuses(new, rs)):
                minimal = False
                break
        if not minimal:
            break
    return valid, minimal


def n_edit_units(values: dict, edits: dict) -> int:
    n = 0
    for f, v in edits.items():
        cur = values.get(f, UNKNOWN)
        if isinstance(v, list) and isinstance(cur, list):
            n += len(set(v) ^ set(cur))
        else:
            n += 1
    return n


def counterfactual_eval(case: dict, values: dict, headline: str, rs: RuleSet,
                        schema: FeatureSchema, max_edits: int = 3) -> list[dict]:
    out = []
    for tgt in cf_targets(headline):
        target = CounterfactualTarget.model_validate(tgt)
        t0 = time.perf_counter()
        results = search(FeatureVector.of(values), target, max_edits=max_edits, rules=rs,
                         feature_schema=schema, as_of=AS_OF)
        secs = time.perf_counter() - t0
        checks = [check_counterfactual(values, target, r.edits, rs) for r in results]
        out.append({
            "case": case["id"], "label": case["label"], "target": f"{tgt['kind']}:{tgt['tier']}",
            "n_results": len(results), "seconds": round(secs, 4),
            "valid": sum(v for v, _ in checks), "minimal": sum(m for _, m in checks),
            "edits": [n_edit_units(values, r.edits) for r in results],
            "examples": [r.edits for r in results[:3]],
        })
    return out


def cf_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"searches": 0}
    n_res = sum(r["n_results"] for r in rows)
    edits = [e for r in rows for e in r["edits"]]
    secs = [r["seconds"] for r in rows]
    return {
        "searches": len(rows),
        "searches_with_result": sum(r["n_results"] > 0 for r in rows),
        "counterfactuals": n_res,
        "validity": round(sum(r["valid"] for r in rows) / n_res, 4) if n_res else None,
        "minimality": round(sum(r["minimal"] for r in rows) / n_res, 4) if n_res else None,
        "avg_edits": _mean(edits),
        "mean_seconds": _mean(secs),
        "max_seconds": round(max(secs), 4),
    }


# --------------------------------------------------------------------------- latency


def latency_metrics(results: dict[str, ExtractionResult]) -> dict:
    if not results:
        return {}
    per = [r.usage for r in results.values()]
    calls = [c for u in per for c in u.get("calls", [])]
    live = [c for c in calls if not c.get("cached")]
    return {
        "analyses": len(per),
        "calls": len(calls),
        "valid_json_rate": (round(sum(bool(c.get("valid")) for c in calls) / len(calls), 4)
                            if calls else None),
        "seconds_per_call_mean": _mean([c.get("seconds", 0) for c in live]),
        "prompt_tokens_per_analysis": _mean([u.get("prompt_tokens", 0) for u in per]),
        "completion_tokens_per_analysis": _mean([u.get("completion_tokens", 0) for u in per]),
        "evidence_dropped": sum(u.get("evidence_dropped", 0) for u in per),
    }






# =========================================================================== error analysis


def rule_features(rid: str, rs: RuleSet) -> set[str]:
    rule = rs.by_id[rid]
    feats = rule.features()
    if rule.is_annex_iii or rule.tier == "high_risk_derogation":
        for r in rs.rules:
            if r.tier == "high_risk_derogation":
                feats |= r.features()
    return feats


def load_label_review() -> dict[tuple[str, str], str]:
    """Manual review of extraction disagreements (``data/scenarios/label_review.yaml``):
    entries ``{case, feature, note}`` where the gold label itself looks questionable."""
    if not LABEL_REVIEW.is_file():
        return {}
    import yaml

    data = yaml.safe_load(LABEL_REVIEW.read_text(encoding="utf-8")) or []
    return {(d["case"], d["feature"]): d.get("note", "") for d in data}


def error_analysis(case: dict, gold_rec: dict, e2e_rec: dict | None, items: list[dict],
                   gold_a: Assessment, pred_a: Assessment | None, rs: RuleSet,
                   review: dict, pred_values: dict | None = None) -> list[dict]:
    """Classify the errors of one case as ``rule base``, ``scenario label`` or ``extraction``."""
    errors = []
    if not (gold_rec["exact_match"] and gold_rec["headline_match"]):
        errors.append({
            "case": case["id"], "class": "rule base / scenario label",
            "detail": f"engine on gold: missing {gold_rec['missing']}, extra "
                      f"{gold_rec['extra']}, headline {gold_rec['headline']} (expected "
                      f"{case['expected_headline']}); needs manual review",
        })
    gold_st = {o.rule_id: o.status for o in gold_a.outcomes}

    def n_diff(values: dict) -> int:
        st = rs.statuses(values)
        return sum(st[r] != gold_st[r] for r in gold_st)

    base_diff = n_diff(pred_values) if pred_values is not None else 0

    def decisive(it: dict) -> bool:
        """Fixing this one feature (gold value) moves the rule statuses closer to gold."""
        if pred_values is None:
            return False
        return n_diff({**pred_values, it["feature"]: it["gold"]}) < base_diff

    for it in items:
        if it["correct"]:
            continue
        note = review.get((case["id"], it["feature"]))
        errors.append({
            "case": case["id"],
            "class": "scenario label (suspected)" if note is not None else "extraction",
            "feature": it["feature"], "gold": it["gold"], "pred": it["pred"],
            "confidence": it["confidence"],
            "kind": "abstention" if it["abstained"] else "wrong value",
            "decisive": decisive(it),
            "detail": note or "",
        })
    if e2e_rec is not None and not e2e_rec["exact_match"]:
        cause = sorted(e["feature"] for e in errors if e.get("decisive"))
        errors.append({
            "case": case["id"], "class": "extraction (outcome)",
            "detail": f"missing {e2e_rec['missing']}, extra {e2e_rec['extra']}, extra possible "
                      f"{len(e2e_rec['extra_possible'])}; headline {e2e_rec['headline']} "
                      f"(expected {case['expected_headline']}); caused by {cause}",
        })
    return errors


# =========================================================================== run


def _split(rows: list[dict], fn, key: str = "label") -> dict:
    out = {"all": fn(rows)}
    for lab in LABELS:
        out[lab] = fn([r for r in rows if r.get(key) == lab])
    return out


def run_extraction_set(cases_: list[dict], k: int, *, extractor: Any,
                       fixtures_dir: Path | None) -> dict[str, tuple]:
    """Extract every case with ``k`` samples. Returns {case_id: (result, source)}."""
    out = {}
    for n, case in enumerate(cases_, 1):
        t0 = time.perf_counter()
        out[case["id"]] = extract_case(case, k, extractor=extractor, fixtures_dir=fixtures_dir)
        if extractor is not None:
            logger.info("[%d/%d] %s k=%d: %.1fs", n, len(cases_), case["id"], k,
                        time.perf_counter() - t0)
    return out


def evaluate(args: argparse.Namespace) -> dict:
    rs = RuleSet(load_rules())
    schema = default_feature_schema()
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    cases_ = load_cases(only, args.label)
    by_id = {c["id"]: c for c in cases_}
    source = "mock" if args.mock else "llm"
    fixtures_dir = Path(args.fixtures) if args.fixtures else FIXTURES_DIR
    extractor = None if args.mock else make_llm_extractor(args.model)
    model = "fixtures" if extractor is None else extractor.model
    review = load_label_review()

    # ---- 3. rule correctness + 6. counterfactuals (gold features)
    gold_assess, gold_recs, cf_rows = {}, [], []
    for c in cases_:
        a = assess(FeatureVector.of(c["gold"]), as_of=AS_OF, rules=rs)
        gold_assess[c["id"]] = a
        gold_recs.append({"case": c["id"], "label": c["label"], **outcome_record(c, a, rs)})
        cf_rows += counterfactual_eval(c, c["gold"], a.headline_tier, rs, schema)

    # ---- 1/2/4. extraction with k and the k=1 ablation (k=1 reuses sample 0 from the cache;
    # fixtures hold one recorded result, so mock mode has no ablation)
    extr: dict[int, dict] = {}
    ks = [args.k] + ([1] if args.k != 1 and extractor is not None else [])
    for k in ks:
        extr[k] = run_extraction_set(cases_, k, extractor=extractor, fixtures_dir=fixtures_dir)

    per_k: dict[str, Any] = {}
    case_details: dict[str, dict] = {}
    all_errors: list[dict] = []
    for k in ks:
        results = {cid: r for cid, (r, _s) in extr[k].items() if r is not None}
        items, e2e_recs, cw_recs, pred_assess = [], [], [], {}
        for cid, res in results.items():
            c = by_id[cid]
            its = extraction_items(cid, c["gold"], res, schema)
            for i in its:
                i["label"] = c["label"]
            items += its
            a = assess(res.features, as_of=AS_OF, rules=rs)
            pred_assess[cid] = a
            rec = {"case": cid, "label": c["label"], **outcome_record(c, a, rs)}
            e2e_recs.append(rec)
            cw = assess(FeatureVector.of(unknown_as_no(res.features.raw(), schema)),
                        as_of=AS_OF, rules=rs)
            cw_recs.append({"case": cid, "label": c["label"], **outcome_record(c, cw, rs)})
            if k == args.k:
                errs = error_analysis(c, next(g for g in gold_recs if g["case"] == cid), rec,
                                      its, gold_assess[cid], a, rs, review,
                                      pred_values=res.features.raw())
                all_errors += [{**e, "label": c["label"]} for e in errs]
                case_details[cid] = {
                    "label": c["label"], "source": extr[k][cid][1],
                    "end_to_end": rec,
                    "features": {n: {"value": fv.value, "confidence": fv.confidence,
                                     "evidence": fv.evidence}
                                 for n, fv in res.features.values.items()
                                 if fv.value != UNKNOWN or n in c["gold"]},
                    "usage": {kk: v for kk, v in res.usage.items() if kk != "calls"},
                }
        chg = []
        for c in cases_:
            if c["kind"] != "variant":
                continue
            bid = c["scenario"]
            if bid in pred_assess and c["id"] in pred_assess and bid in by_id:
                lab = "debatable" if "debatable" in (c["label"], by_id[bid]["label"]) else "clear"
                chg.append({"pair": bid, "label": lab, **change_record(
                    by_id[bid], c, pred_assess[bid], pred_assess[c["id"]],
                    results[bid].features, results[c["id"]].features)})
        per_k[str(k)] = {
            "cases_available": len(results),
            "cases_missing": sorted(cid for cid, (r, _s) in extr[k].items() if r is None),
            "sources": dict(Counter(s for _r, s in extr[k].values())),
            "extraction": _split(items, extraction_metrics),
            "uncertainty": _split(items, uncertainty_metrics),
            "end_to_end": _split(e2e_recs, outcome_metrics),
            # diagnostic only (not the pipeline): abstentions read as "no" / "none"
            "end_to_end_unknown_as_no": _split(cw_recs, outcome_metrics),
            "comparisons": _split(chg, change_metrics),
            "comparison_records": chg,
            "latency": latency_metrics(results),
        }

    # ---- 5. comparisons on gold
    gold_chg = []
    for c in cases_:
        if c["kind"] == "variant" and c["scenario"] in by_id:
            b = by_id[c["scenario"]]
            lab = "debatable" if "debatable" in (c["label"], b["label"]) else "clear"
            gold_chg.append({"pair": b["id"], "label": lab, **change_record(
                b, c, gold_assess[b["id"]], gold_assess[c["id"]],
                FeatureVector.of(b["gold"]), FeatureVector.of(c["gold"]))})

    lat = per_k[str(args.k)]["latency"]
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "source": source, "model": model, "k": args.k,
            "only": only, "label": args.label, "as_of": AS_OF.isoformat(),
            "temperature": None if extractor is None else extractor.temperature,
        },
        "n_cases": len(cases_),
        "rule_correctness": _split(gold_recs, outcome_metrics),
        "rule_correctness_records": gold_recs,
        "comparisons_gold": _split(gold_chg, change_metrics),
        "comparison_records_gold": gold_chg,
        "counterfactuals": _split(cf_rows, cf_metrics),
        "counterfactual_rows": cf_rows,
        "per_k": per_k,
        "errors": all_errors,
        "error_summary": error_summary(all_errors),
        "cases": case_details,
    }
    report["phase10b"] = phase10b(report, lat)
    report["gate"] = gate(report)
    return report




def error_summary(errors: list[dict]) -> dict:
    out: dict[str, Any] = {"by_class": dict(Counter(e["class"] for e in errors))}
    feat = [e for e in errors if "feature" in e]
    out["feature_errors_by_kind"] = dict(Counter(e["kind"] for e in feat))
    out["decisive_feature_errors"] = sum(e["decisive"] for e in feat)
    out["most_frequent_features"] = Counter(e["feature"] for e in feat).most_common(10)
    out["most_frequent_decisive"] = Counter(
        e["feature"] for e in feat if e["decisive"]).most_common(10)
    return out


def phase10b(report: dict, lat: dict) -> dict:
    pk = report["per_k"][str(report["config"]["k"])]
    f1 = pk["extraction"]["clear"].get("macro_f1")
    head = pk["end_to_end"]["clear"].get("headline_accuracy")
    vj = lat.get("valid_json_rate")
    checks = {
        "extraction_macro_f1_clear": (f1, f1 is not None and f1 < THRESHOLDS[
            "extraction_macro_f1_clear"]),
        "e2e_headline_accuracy_clear": (head, head is not None and head < THRESHOLDS[
            "e2e_headline_accuracy_clear"]),
        "valid_json_rate": (vj, vj is not None and vj < THRESHOLDS["valid_json_rate"]),
    }
    return {
        "thresholds": THRESHOLDS,
        "values": {k: v for k, (v, _t) in checks.items()},
        "triggered": [k for k, (_v, t) in checks.items() if t],
        "escalate": any(t for _v, t in checks.values()),
        "note": "decision is the user's; rule correctness on gold must be 100% first",
    }


def gate(report: dict) -> dict:
    rc = report["rule_correctness"]["clear"]
    cf = report["counterfactuals"]["all"]
    ok_rules = rc.get("n", 0) > 0 and rc["exact_match"] == 1.0 and rc["headline_accuracy"] == 1.0
    ok_cf = cf.get("validity") in (1.0, None)
    return {"rule_correctness_clear_100": ok_rules, "counterfactual_validity_100": ok_cf,
            "passed": ok_rules and ok_cf}


# =========================================================================== report


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render_markdown(r: dict) -> str:
    cfg = r["config"]
    k = str(cfg["k"])
    pk = r["per_k"][k]
    L = []
    a = L.append
    a(f"# Evaluation report ({r['generated']})\n")
    a("Educational tool, not legal advice. Source: consolidated text of Regulation (EU) "
      "2024/1689 (version 27.07.2026), documentation without legal effect.\n")
    a(f"- Extraction source: **{cfg['source']}** "
      f"(per case: {pk['sources']}); model `{cfg['model']}`, "
      f"k={cfg['k']}, temperature {cfg['temperature']}")
    a(f"- Cases: {r['n_cases']} (clear and debatable reported separately); "
      f"engine as_of {cfg['as_of']}")
    if pk["cases_missing"]:
        a(f"- **No extraction available** for: {', '.join(pk['cases_missing'])}")
    a("")

    # headline table
    a("## Summary\n")
    a("| Metric | all | clear | debatable |\n|---|---|---|---|")

    def row(name, block, key, fmt=_pct):
        a(f"| {name} | " + " | ".join(fmt(block[s].get(key)) for s in ("all", *LABELS)) + " |")

    row("Rule correctness (gold): exact outcome sets", r["rule_correctness"], "exact_match")
    row("Rule correctness (gold): headline", r["rule_correctness"], "headline_accuracy")
    for kk in r["per_k"]:
        p = r["per_k"][kk]
        row(f"Extraction macro-F1 (k={kk})", p["extraction"], "macro_f1", _num)
        row(f"Extraction accuracy (k={kk})", p["extraction"], "accuracy")
        row(f"Abstention rate (k={kk})", p["extraction"], "abstention_rate")
        row(f"AUROC (1-conf -> error) (k={kk})", p["uncertainty"], "auroc", _num)
        row(f"End-to-end exact outcome sets (k={kk})", p["end_to_end"], "exact_match")
        row(f"End-to-end applies set (k={kk})", p["end_to_end"], "applies_match")
        row(f"End-to-end headline (k={kk})", p["end_to_end"], "headline_accuracy")
        row(f"Diagnostic: e2e headline, unknown read as no (k={kk})",
            p["end_to_end_unknown_as_no"], "headline_accuracy")
        row(f"Diagnostic: e2e exact sets, unknown read as no (k={kk})",
            p["end_to_end_unknown_as_no"], "exact_match")
        row(f"Comparisons all correct (k={kk})", p["comparisons"], "all_ok")
    row("Comparisons all correct (gold)", r["comparisons_gold"], "all_ok")
    row("Counterfactual validity", r["counterfactuals"], "validity")
    row("Counterfactual minimality", r["counterfactuals"], "minimality")
    lat = pk["latency"]
    if lat:
        a(f"\nLLM (k={k}): {_num(lat.get('seconds_per_call_mean'), 1)} s per uncached call, "
          f"{_num(lat.get('prompt_tokens_per_analysis'), 0)} prompt + "
          f"{_num(lat.get('completion_tokens_per_analysis'), 0)} output tokens per analysis; "
          f"valid replies {_pct(lat.get('valid_json_rate'))}; evidence quotes dropped "
          f"{lat.get('evidence_dropped')}.\n")

    # 1. extraction
    a("## 1. Extraction\n")
    a("Items = (case, feature) with a known gold value; a predicted `unknown` is an error "
      "(abstention). macro-F1 over the gold classes of tristate + enum features; multi_enum "
      "features scored as exact set match and code-level precision/recall.\n")
    for kk, p in r["per_k"].items():
        for s in ("clear", "debatable"):
            e = p["extraction"][s]
            if not e.get("n_items"):
                continue
            c = e["confusion_tristate"]
            mc = e["multi_enum_codes"]
            a(f"**k={kk}, {s}** ({e['n_items']} items): accuracy {_pct(e['accuracy'])}, "
              f"macro-F1 {_num(e['macro_f1'])}, accuracy on answered "
              f"{_pct(e['accuracy_answered'])}, abstention {_pct(e['abstention_rate'])}, "
              f"enum {e['enum_counts']}, multi_enum exact {_pct(e['multi_enum_exact'])} "
              f"(codes P {_num(mc['precision'])} / R {_num(mc['recall'])})\n")
            a("| gold \\ pred | yes | no | unknown |\n|---|---|---|---|")
            for g in ("yes", "no"):
                a(f"| {g} | {c[g]['yes']} | {c[g]['no']} | {c[g]['unknown']} |")
            a("")
    pf = pk["extraction"]["all"].get("per_feature", {})
    if pf:
        a(f"Per-feature accuracy (k={k}, all cases; worst first):\n")
        a("| feature | n | accuracy | abstained |\n|---|---|---|---|")
        for f, d in sorted(pf.items(), key=lambda t: (t[1]["accuracy"], t[0])):
            a(f"| {f} | {d['n']} | {_pct(d['accuracy'])} | {d['abstained']} |")
        a("")

    # 2. uncertainty
    a("## 2. Uncertainty quality\n")
    a("| k | subset | AUROC | AUROC (answered only) | errors | " +
      " | ".join(f"acc conf {b[2]} (n)" for b in CONF_BUCKETS) + " |")
    a("|---|---|---|---|---|" + "---|" * len(CONF_BUCKETS))
    for kk, p in r["per_k"].items():
        for s in ("all", *LABELS):
            u = p["uncertainty"][s]
            if not u:
                continue
            a(f"| {kk} | {s} | {_num(u['auroc'])} | {_num(u['auroc_answered'])} | "
              f"{u['n_errors']} | " + " | ".join(
                  f"{_pct(b['accuracy'])} ({b['n']})" for b in u["buckets"]) + " |")
    a("\nWith k=1 every confidence is 1.0, so AUROC is undefined (n/a). An `unknown` that "
      "all samples agree on has confidence 1.0 but counts as an error against a known gold "
      "value; 'answered only' excludes abstentions.\n")

    # 3/4
    a("## 3. Rule correctness (engine on gold features)\n")
    _outcome_table(a, r["rule_correctness"])
    bad = [g for g in r["rule_correctness_records"] if not g["exact_match"]]
    a(f"Mismatches: {', '.join(g['case'] for g in bad) or 'none'}\n")
    a(f"## 4. End-to-end (engine on extracted features, k={k})\n")
    _outcome_table(a, pk["end_to_end"])
    a("| case | label | headline (expected) | missing | extra applies | extra possible |")
    a("|---|---|---|---|---|---|")
    for cid, d in r["cases"].items():
        e = d["end_to_end"]
        exp_h = next((g for g in r["rule_correctness_records"] if g["case"] == cid), {})
        a(f"| {cid} | {d['label']} | {e['headline']}"
          f"{'' if e['headline_match'] else ' (' + str(exp_h.get('headline')) + ')'} | "
          f"{', '.join(e['missing']) or '-'} | {', '.join(e['extra']) or '-'} | "
          f"{len(e['extra_possible'])} |")
    a("")

    # 5
    a("## 5. Comparisons (base -> variant expected_change)\n")
    a("| source | subset | n | added | removed | headline | all |\n|---|---|---|---|---|---|---|")
    for name, block in [("gold", r["comparisons_gold"])] + [
            (f"extracted k={kk}", p["comparisons"]) for kk, p in r["per_k"].items()]:
        for s in ("all", *LABELS):
            m = block[s]
            if m.get("n"):
                a(f"| {name} | {s} | {m['n']} | {_pct(m['added_ok'])} | "
                  f"{_pct(m['removed_ok'])} | {_pct(m['headline_ok'])} | {_pct(m['all_ok'])} |")
    a("")

    # 6
    a("## 6. Counterfactuals (gold features, max 3 edits)\n")
    a("Targets per case: escape the headline tier; enter high-risk when the headline is "
      "minimal, transparency or derogation.\n")
    a("| subset | searches | with result | counterfactuals | validity | minimality | avg edits "
      "| mean s | max s |\n|---|---|---|---|---|---|---|---|---|")
    for s in ("all", *LABELS):
        m = r["counterfactuals"][s]
        if m.get("searches"):
            a(f"| {s} | {m['searches']} | {m['searches_with_result']} | {m['counterfactuals']} "
              f"| {_pct(m['validity'])} | {_pct(m['minimality'])} | {_num(m['avg_edits'], 2)} "
              f"| {_num(m['mean_seconds'], 3)} | {_num(m['max_seconds'], 3)} |")
    none = [f"{x['case']} {x['target']}" for x in r["counterfactual_rows"] if not x["n_results"]]
    a(f"\nNo counterfactual within 3 edits: {', '.join(none) or 'none'}\n")

    # 10b
    pb = r["phase10b"]
    a("## Phase 10b escalation check\n")
    a("| check | threshold | value | triggered |\n|---|---|---|---|")
    for key, thr in pb["thresholds"].items():
        v = pb["values"][key]
        a(f"| {key} | < {thr} | "
          f"{_num(v)} | {'yes' if key in pb['triggered'] else 'no'} |")
    a(f"\nEscalation indicated: **{'yes' if pb['escalate'] else 'no'}** ({pb['note']}).\n")

    # errors
    a("## Error analysis\n")
    es = r["error_summary"]
    a(f"Errors by class: {es['by_class']}; feature errors by kind: "
      f"{es['feature_errors_by_kind']}; decisive (setting only this feature to its gold value "
      f"brings the rule statuses closer to the gold run): {es['decisive_feature_errors']}.\n")
    a(f"Most frequent feature errors: {es['most_frequent_features']}\n")
    a(f"Most frequent decisive errors: {es['most_frequent_decisive']}\n")
    for lab in LABELS:
        errs = [e for e in r["errors"] if e["label"] == lab]
        if not errs:
            continue
        a(f"### {lab} cases\n")
        a("| case | class | feature | gold | pred (conf) | kind | decisive | detail |")
        a("|---|---|---|---|---|---|---|---|")
        for e in errs:
            if "feature" in e:
                a(f"| {e['case']} | {e['class']} | {e['feature']} | {_v(e['gold'])} | "
                  f"{_v(e['pred'])} ({e['confidence']:.2f}) | {e['kind']} | "
                  f"{'yes' if e['decisive'] else 'no'} | {e['detail']} |")
            else:
                a(f"| {e['case']} | {e['class']} | | | | | | {e['detail']} |")
        a("")

    g = r["gate"]
    a("## Phase 10 gate\n")
    a(f"- rule correctness on gold = 100% (clear): "
      f"{'PASS' if g['rule_correctness_clear_100'] else 'FAIL'}")
    a(f"- counterfactual validity = 100%: "
      f"{'PASS' if g['counterfactual_validity_100'] else 'FAIL'}")
    a("- report generated: PASS\n")
    return "\n".join(L)


def _v(x: Any) -> str:
    return ",".join(x) if isinstance(x, list) else str(x)


def _outcome_table(a, block: dict) -> None:
    a("| subset | n | exact sets | applies set | headline | provision P | provision R | "
      "rule P | rule R |\n|---|---|---|---|---|---|---|---|---|")
    for s in ("all", *LABELS):
        m = block[s]
        if m.get("n"):
            a(f"| {s} | {m['n']} | {_pct(m['exact_match'])} | {_pct(m['applies_match'])} | "
              f"{_pct(m['headline_accuracy'])} | {_num(m['provision_precision'])} | "
              f"{_num(m['provision_recall'])} | {_num(m['rule_precision'])} | "
              f"{_num(m['rule_recall'])} |")
    a("")


# =========================================================================== fixtures


def write_fixtures(args: argparse.Namespace, out_file: Path) -> list[str]:
    """Record mock fixtures from the k-sample LLM extraction of every case into one JSON file
    (``{fixture id: fixture}``); other recorded ids in the file are kept."""
    from app.extraction.mock_extractor import fixture_dump, load_recordings

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    ex = make_llm_extractor(args.model)
    records = load_recordings(out_file)
    written = []
    for c in load_cases(only, args.label):
        res, _src = extract_case(c, args.k, extractor=ex)
        fid = fixture_id(c["id"])
        records[fid] = fixture_dump(res, c["scenario"], c["description"])
        written.append(fid)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(dict(sorted(records.items())), indent=1, ensure_ascii=False)
                        + "\n", encoding="utf-8")
    return written


# =========================================================================== CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mock", action="store_true",
                    help="no LLM: replay recorded extractions (default: the gpt-4.1-mini ones)")
    ap.add_argument("--fixtures",
                    help="recordings file, e.g. data/recordings/extractions/qwen3.5-4b.json")
    ap.add_argument("--k", type=int, default=int(os.environ.get("LLM_SAMPLES", 3)))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL") or None,
                    help="OpenAI model (default LLM_MODEL)")
    ap.add_argument("--only", help="comma-separated scenario or case ids (S01,S03v)")
    ap.add_argument("--label", choices=LABELS, help="only clear or only debatable cases")
    ap.add_argument("--write-fixtures", action="store_true",
                    help="record the LLM extraction into the --fixtures file")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--tag", default="", help="suffix for the report file names")
    ap.add_argument("--multiturn", action="store_true",
                    help="chat evaluation: base description, then the variant change as a "
                         "follow-up (scripts/eval_multiturn.py)")
    ap.add_argument("--interview", action="store_true",
                    help="accuracy after N engine-chosen clarifying questions answered with the "
                         "gold values (scripts/eval_interview.py)")
    ap.add_argument("--max-questions", type=int, default=5,
                    help="interview: maximum number of questions")
    ap.add_argument("--mt-base", choices=("extracted", "gold", "both"), default="both",
                    help="multiturn: turn-1 facts as extracted, the base gold facts, or both")
    ap.add_argument("--chat-fixtures", help="multiturn: router fixtures directory "
                                            "(default data/recordings/chat/multiturn.json)")
    ap.add_argument("--write-chat-fixtures", action="store_true",
                    help="multiturn: write ORACLE router fixtures from the gold diffs")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # OPENAI_API_KEY, LLM_MODEL, ...
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    if args.multiturn:
        from eval_multiturn import main_multiturn

        return main_multiturn(args)
    if args.interview:
        from eval_interview import main_interview

        return main_interview(args)
    if args.write_fixtures:
        paths = write_fixtures(args, Path(args.fixtures) if args.fixtures else FIXTURES_DIR)
        print(f"wrote {len(paths)} fixtures")
        return 0
    t0 = time.perf_counter()
    report = evaluate(args)
    report["eval_seconds"] = round(time.perf_counter() - t0, 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    jpath, mpath = out / f"eval_{stamp}.json", out / f"eval_{stamp}.md"
    jpath.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str),
                     encoding="utf-8")
    mpath.write_text(render_markdown(report), encoding="utf-8")
    pk = report["per_k"][str(args.k)]
    print(f"report: {mpath}")
    rc = report["rule_correctness"]["clear"].get("exact_match")
    print(f"rule correctness (clear): {_pct(rc)}"
          f"; CF validity {_pct(report['counterfactuals']['all'].get('validity'))}")
    print(f"extraction cases available: {pk['cases_available']}/{report['n_cases']}; "
          f"macro-F1 clear {_num(pk['extraction']['clear'].get('macro_f1'))}; "
          f"e2e headline clear {_pct(pk['end_to_end']['clear'].get('headline_accuracy'))}")
    pb = report["phase10b"]
    print(f"Phase 10b values: {pb['values']}; triggered: {pb['triggered'] or 'none'}")
    print(f"Phase 10 gate: {'PASSED' if report['gate']['passed'] else 'FAILED'}")
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
