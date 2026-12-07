"""Multi-turn evaluation of the chat (Phase 8b), run as ``scripts/evaluate.py --multiturn``.

For each scenario:

* turn 1 = the base description as a new system (``ChatService.start``; the extraction comes
  from the OpenAI API or, with ``--mock``, from the recorded fixtures);
* turn 2 = the variant's ``change`` text as a follow-up message. It should be routed to
  ``correction`` or ``what_if``; the resulting assessment (the new current state, or the
  hypothetical) is compared with the variant's ``expected_outcomes`` / ``expected_headline``,
  and the turn-1 -> turn-2 diff with its ``expected_change``.

Two bases for turn 2 (``--mt-base``): ``extracted`` (turn 1 as extracted, so extraction errors
carry over) and ``gold`` (turn 1 replaced by the base gold features, which isolates the
follow-up interpretation). Delta-extraction accuracy compares the facts the router proposed
with the gold diff between base and variant ``gold_features`` (precision / recall / F1 of
(feature, value) pairs; "consistent" also counts proposed facts outside the diff whose value
equals the variant's gold value).

Router: the OpenAI API by default (cached on disk); ``--mock`` replays the fixtures
(``data/recordings/chat/multiturn.json``). The
multi-turn fixtures written by ``--write-chat-fixtures`` are ORACLE outputs built from the gold
diff (not LLM recordings): mock mode therefore tests the pipeline (routing, validation, state
update, engine, diff), not the language model.
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from check_scenarios import AS_OF

from app.chat.router import LLMRouter, mock_router
from app.chat.service import ChatService
from app.core import provisions as provisions_mod
from app.core.engine import RuleSet, default_feature_schema, load_rules
from app.core.models import UNKNOWN, ExtractionResult, FeatureSchema, FeatureVector, Provision
from app.extraction.mock_extractor import FIXTURES_DIR

ROOT = Path(__file__).resolve().parents[1]
MT_FIXTURES = ROOT / "data" / "recordings" / "chat" / "multiturn.json"
OK_INTENTS = ("correction", "what_if")
log = logging.getLogger("evaluate.multiturn")


class FixedExtractor:
    """Returns a precomputed extraction (turn 1 is extracted once, outside the service)."""

    def __init__(self, result: ExtractionResult):
        self.result = result

    def extract(self, description: str, k: int | None = None) -> ExtractionResult:
        return self.result


def _norm_value(v: Any) -> Any:
    return sorted(set(v)) if isinstance(v, list) else v


def gold_delta(base: dict, var: dict, schema: FeatureSchema) -> dict[str, Any]:
    """Facts that differ between base and variant gold features (missing = unknown)."""
    out = {}
    for name in schema.names:
        b, v = _norm_value(base.get(name, UNKNOWN)), _norm_value(var.get(name, UNKNOWN))
        if b != v:
            out[name] = v
    return out


def delta_record(pred: dict[str, Any], gold: dict[str, Any], var_gold: dict) -> dict:
    tp = sum(1 for f, v in pred.items() if f in gold and _norm_value(v) == gold[f])
    wrong = sum(1 for f, v in pred.items() if f in gold and _norm_value(v) != gold[f])
    extra = [f for f in pred if f not in gold]
    consistent = sum(
        1 for f in extra if _norm_value(pred[f]) == _norm_value(var_gold.get(f, UNKNOWN))
    )
    fp = wrong + len(extra)
    fn = len(gold) - tp
    return {"tp": tp, "fp": fp, "fn": fn, "wrong_value": wrong, "extra": len(extra),
            "extra_consistent": consistent, "exact": tp == len(gold) and fp == 0}


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def make_router(source: str, model: str | None, schema, rules, fixtures_dir: Path,
                client=None) -> LLMRouter:
    """The OpenAI router (``llm``) or the fixture router (``mock``)."""
    if source == "mock":
        return mock_router(schema, rules, fixtures_dir)
    from evaluate import make_llm_extractor

    return LLMRouter(make_llm_extractor(model, client=client), rules)


def run_case(base: dict, var: dict, base_result: ExtractionResult, rs: RuleSet,
             schema: FeatureSchema, provs: dict, router: LLMRouter) -> dict:
    svc = ChatService(rs, schema, provs, FixedExtractor(base_result), router)
    r1 = svc.start(base["description"], as_of=AS_OF)  # turn 1: a new system, no routing
    t0 = time.perf_counter()
    r2 = svc.handle(r1.state, var["change"], as_of=AS_OF)
    seconds = time.perf_counter() - t0
    if r2.intent == "what_if" and r2.state.hypothetical is not None:
        a2, f2 = r2.state.hypothetical.assessment, r2.state.hypothetical.features
    else:
        a2, f2 = r2.state.assessment, r2.state.features
    a1, f1 = r1.state.assessment, r1.state.features
    from evaluate import change_record, outcome_record

    gold = gold_delta(base["gold"], var["gold"], schema)
    # facts the router repeated with their turn-1 value change nothing: not scored
    effective = {f: v for f, v in r2.proposed_facts.items()
                 if _norm_value(v) != _norm_value(f1.get(f))}
    usage = r2.timings.get("router_usage") or {}
    return {
        "intent": r2.intent, "intent_ok": r2.intent in OK_INTENTS, "routed_by": r2.routed_by,
        "proposed": r2.proposed_facts, "dropped": r2.dropped_facts, "gold_delta": gold,
        "proposed_effective": effective,
        "echoed": len(r2.proposed_facts) - len(effective),
        "delta": delta_record(effective, gold, var["gold"]),
        "outcome": outcome_record(var, a2, rs),
        "change": change_record(base, var, a1, a2, f1, f2),
        "turn1_headline": a1.headline_tier,
        "seconds": round(seconds, 3),
        "llm_seconds": usage.get("seconds"),
        "cached": usage.get("cached"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "citation_problems": r2.timings.get("citation_problems", []),
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    n = len(rows)
    tp, fp, fn = (sum(r["delta"][k] for r in rows) for k in ("tp", "fp", "fn"))
    cons = sum(r["delta"]["extra_consistent"] for r in rows)
    live = [r["llm_seconds"] for r in rows if r.get("llm_seconds") and not r.get("cached")]
    return {
        "n": n,
        "intent_accuracy": round(sum(r["intent_ok"] for r in rows) / n, 4),
        "intents": {i: sum(r["intent"] == i for r in rows) for i in
                    sorted({r["intent"] for r in rows})},
        "delta": {**_prf(tp, fp, fn),
                  "exact": round(sum(r["delta"]["exact"] for r in rows) / n, 4),
                  "consistent_precision": _prf(tp + cons, fp - cons, fn)["precision"]},
        "applies_match": round(sum(r["outcome"]["applies_match"] for r in rows) / n, 4),
        "exact_match": round(sum(r["outcome"]["exact_match"] for r in rows) / n, 4),
        "headline_accuracy": round(sum(r["outcome"]["headline_match"] for r in rows) / n, 4),
        "change_all_ok": round(sum(r["change"]["all_ok"] for r in rows) / n, 4),
        "change_headline_ok": round(sum(r["change"]["headline_ok"] for r in rows) / n, 4),
        "seconds_per_followup_live_mean": round(statistics.mean(live), 1) if live else None,
        "seconds_per_followup_live_median": round(statistics.median(live), 1) if live else None,
        "citation_problems": sum(len(r["citation_problems"]) for r in rows),
    }


def evaluate_multiturn(args) -> dict:
    from evaluate import extract_case, load_cases, make_llm_extractor

    rs = RuleSet(load_rules())
    schema = default_feature_schema()
    provs = {p["id"]: Provision.model_validate(p) for p in provisions_mod.all()}
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    cases_ = load_cases(only, args.label)
    by_id = {c["id"]: c for c in cases_}
    source = "mock" if args.mock else "llm"
    fixtures_dir = Path(args.fixtures) if args.fixtures else FIXTURES_DIR
    mt_dir = Path(args.chat_fixtures) if getattr(args, "chat_fixtures", None) else MT_FIXTURES
    router = make_router(source, args.model, schema, rs, mt_dir)
    extractor = None if source == "mock" else make_llm_extractor(args.model)
    bases = ("extracted", "gold") if args.mt_base == "both" else (args.mt_base,)
    rows: dict[str, list[dict]] = {b: [] for b in bases}
    missing = []
    for c in cases_:
        if c["kind"] != "base" or f"{c['id']}v" not in by_id:
            continue
        var = by_id[f"{c['id']}v"]
        var = {**var, "change": _change_text(c["scenario"])}
        for b in bases:
            if b == "gold":
                res = ExtractionResult(features=FeatureVector.of(c["gold"]), samples=1)
            else:
                res, _src = extract_case(c, args.k, extractor=extractor,
                                         fixtures_dir=fixtures_dir)
                if res is None:
                    missing.append(c["id"])
                    continue
            row = run_case(c, var, res, rs, schema, provs, router)
            row.update(case=c["id"], label=var["label"], base=b, change_text=var["change"])
            rows[b].append(row)
            log.info("%s [%s] intent=%s delta F1 tp=%s fp=%s fn=%s headline %s (exp %s) "
                     "%.1fs", c["id"], b, row["intent"], row["delta"]["tp"], row["delta"]["fp"],
                     row["delta"]["fn"], row["outcome"]["headline"], var["expected_headline"],
                     row["seconds"])
    summary = {
        b: {"all": summarize(r), "clear": summarize([x for x in r if x["label"] == "clear"])}
        for b, r in rows.items()
    }
    return {
        "kind": "multiturn", "created": datetime.now().isoformat(timespec="seconds"),
        "source": source, "model": router.llm.model, "k": args.k, "as_of": AS_OF.isoformat(),
        "router_fixtures": str(mt_dir), "missing_turn1": missing,
        "summary": summary, "rows": rows,
    }


_CHANGES: dict[str, str] | None = None


def _change_text(scenario_id: str) -> str:
    global _CHANGES
    if _CHANGES is None:
        from check_scenarios import load_scenarios

        _CHANGES = {s["id"]: " ".join(s["variant"]["change"].split())
                    for s in load_scenarios() if s.get("variant")}
    return _CHANGES[scenario_id]


def write_oracle_fixtures(out_file: Path = MT_FIXTURES) -> list[str]:
    """Router fixtures for every variant ``change`` text, built from the gold diff: intent
    ``correction``, changed facts = the gold delta (no evidence). NOT an LLM recording."""
    from evaluate import load_cases

    schema = default_feature_schema()
    cases_ = {c["id"]: c for c in load_cases()}
    entries = []
    for cid, c in cases_.items():
        if c["kind"] != "base" or f"{cid}v" not in cases_:
            continue
        delta = gold_delta(c["gold"], cases_[f"{cid}v"]["gold"], schema)
        content = {"intent": "correction", "changed_facts": delta}
        entries.append({
            "message": _change_text(c["scenario"]), "scenario": cid,
            "content": json.dumps(content, ensure_ascii=False),
            "source": "oracle: gold diff between base and variant gold_features (not an LLM "
                      "recording)",
        })
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    return [e["scenario"] for e in entries]


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render_markdown(r: dict) -> str:
    lines = [
        "# Multi-turn chat evaluation", "",
        f"Created {r['created']}; source **{r['source']}**; model `{r['model']}`; as_of "
        f"{r['as_of']}; router fixtures `{r['router_fixtures']}`.", "",
        "Turn 1 = base description (new_system), turn 2 = the variant's `change` text. "
        "`extracted` = turn 1 as extracted; `gold` = turn 1 replaced by the base gold features.",
        "",
    ]
    if r["source"] == "mock" and "multiturn" in r["router_fixtures"]:
        lines += ["**Note:** with fixtures, turn-2 router outputs are ORACLE outputs built from "
                  "the gold diff, so intent / delta numbers are 100% by construction; the "
                  "outcome numbers test the pipeline on top of the turn-1 state.", ""]
    lines += ["| base | cases | intent acc. | delta P / R / F1 | delta exact | applies set | "
              "headline | expected change | s/follow-up (live, mean) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for b, s in r["summary"].items():
        for lab in ("all", "clear"):
            x = s[lab]
            if not x.get("n"):
                continue
            d = x["delta"]
            lines.append(
                f"| {b} ({lab}) | {x['n']} | {_pct(x['intent_accuracy'])} | "
                f"{d['precision']:.2f} / {d['recall']:.2f} / {d['f1']:.2f} | "
                f"{_pct(d['exact'])} "
                f"| {_pct(x['applies_match'])} | {_pct(x['headline_accuracy'])} | "
                f"{_pct(x['change_all_ok'])} | {x['seconds_per_followup_live_mean'] or 'n/a'} |"
            )
    lines += ["", "## Cases", "",
              "| case | base | intent | routed | proposed facts | gold delta | headline (exp.) "
              "| change ok | s |", "|---|---|---|---|---|---|---|---|---|"]
    for b, rows in r["rows"].items():
        for x in rows:
            prop = ", ".join(f"{k}={v}" for k, v in x["proposed_effective"].items()) or "-"
            if x.get("echoed"):
                prop += f" (+{x['echoed']} repeated unchanged)"
            gold = ", ".join(f"{k}={v}" for k, v in x["gold_delta"].items()) or "-"
            lines.append(
                f"| {x['case']} | {b} | {x['intent']} | {x['routed_by']} | {prop} | {gold} | "
                f"{x['outcome']['headline']} ({'ok' if x['outcome']['headline_match'] else 'x'}) "
                f"| {'yes' if x['change']['all_ok'] else 'no'} | {x['llm_seconds'] or '-'} |"
            )
    if r["missing_turn1"]:
        lines += ["", f"No turn-1 extraction available for: {', '.join(r['missing_turn1'])}"]
    return "\n".join(lines) + "\n"


def main_multiturn(args) -> int:
    if args.write_chat_fixtures:
        paths = write_oracle_fixtures(Path(args.chat_fixtures) if args.chat_fixtures
                                      else MT_FIXTURES)
        print(f"wrote {len(paths)} oracle chat fixtures")
        return 0
    report = evaluate_multiturn(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    jpath, mpath = out / f"multiturn_{stamp}.json", out / f"multiturn_{stamp}.md"
    jpath.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str),
                     encoding="utf-8")
    mpath.write_text(render_markdown(report), encoding="utf-8")
    print(f"report: {mpath}")
    for b, s in report["summary"].items():
        x = s["all"]
        if x.get("n"):
            print(f"[{b}] n={x['n']} intent {_pct(x['intent_accuracy'])}; delta F1 "
                  f"{x['delta']['f1']:.2f}; headline {_pct(x['headline_accuracy'])}; applies "
                  f"{_pct(x['applies_match'])}; change {_pct(x['change_all_ok'])}; s/follow-up "
                  f"{x['seconds_per_followup_live_mean']}")
    return 0
