"""Export evaluation results to an Excel workbook.

Usage::

    python scripts/export_excel.py [--eval reports/eval_X.json]
                                   [--interview reports/interview_Y.json]
                                   [--out reports/results.xlsx]

Defaults: the newest ``reports/eval_*.json`` and ``reports/interview_*.json``.

Sheets: ``Summary`` (headline metrics and the interview curve, as formulas over the detail
sheets where possible, plus a chart), ``Cases`` (end-to-end result per case), ``Interview``
(result after each answered question), ``Features`` (extraction accuracy per feature) and
``Errors`` (error analysis). Metrics that need the full computation (macro-F1, AUROC, rule
correctness, counterfactuals) are copied as values from the evaluation report and marked so.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="1F3864")
SECTION_FILL = PatternFill("solid", start_color="D9E1F2")
VALUE_FONT = Font(name=FONT, size=10, color="0000FF")  # copied from the report (not a formula)
THIN = Side(style="thin", color="BFBFBF")
PCT = "0.0%"
SUBSETS = ("all", "clear", "debatable")


def newest(pattern: str) -> Path | None:
    files = sorted((ROOT / "reports").glob(pattern))
    return files[-1] if files else None


def style_header(ws, row: int, ncols: int, col: int = 1) -> None:
    for c in range(col, col + ncols):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def table(ws, headers: list[str], rows: list[list], widths: list[int]) -> None:
    """Header row 1, data from row 2, frozen header, filter, Arial everywhere."""
    ws.append(headers)
    for r in rows:
        ws.append(r)
    style_header(ws, 1, len(headers))
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name=FONT, size=10)
            cell.border = Border(bottom=THIN)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def col_of(headers: list[str], name: str) -> str:
    return get_column_letter(headers.index(name) + 1)


# --------------------------------------------------------------------------- detail sheets

CASE_HEADERS = ["case", "label", "expected headline", "predicted headline", "headline ok",
                "applies set ok", "exact sets ok", "missing rules", "extra rules",
                "extra possible (n)"]
INTERVIEW_HEADERS = ["case", "label", "policy", "questions answered", "last fact asked",
                     "headline", "expected headline", "headline ok", "applies set ok",
                     "exact sets ok"]


def cases_sheet(wb, ev: dict) -> int:
    ws = wb.create_sheet("Cases")
    expected = {g["case"]: g["headline"] for g in ev["rule_correctness_records"]}
    rows = []
    for cid, d in ev["cases"].items():
        e = d["end_to_end"]
        rows.append([cid, d["label"], expected.get(cid), e["headline"], int(e["headline_match"]),
                     int(e["applies_match"]), int(e["exact_match"]), ", ".join(e["missing"]),
                     ", ".join(e["extra"]), len(e["extra_possible"])])
    table(ws, CASE_HEADERS, rows, [8, 10, 22, 22, 11, 13, 12, 30, 30, 14])
    return len(rows)


def interview_sheet(wb, iv: dict) -> int:
    ws = wb.create_sheet("Interview")
    rows = [[r["case"], r["label"], r["policy"], r["n"], r["question"] or "", r["headline"],
             r["expected_headline"], int(r["headline_ok"]), int(r["applies_ok"]),
             int(r["exact_ok"])] for r in iv["rows"]]
    table(ws, INTERVIEW_HEADERS, rows, [8, 10, 11, 11, 32, 22, 22, 11, 13, 12])
    return len(rows)


def features_sheet(wb, ev: dict, k: str) -> None:
    ws = wb.create_sheet("Features")
    pf = ev["per_k"][k]["extraction"]["all"].get("per_feature", {})
    rows = [[f, d["n"], d["correct"], d["abstained"], None] for f, d in
            sorted(pf.items(), key=lambda t: (t[1]["accuracy"], t[0]))]
    table(ws, ["feature", "items (n)", "correct", "abstained (unknown)", "accuracy"], rows,
          [34, 10, 10, 18, 11])
    for r in range(2, len(rows) + 2):
        ws[f"E{r}"] = f"=IF(B{r}=0,\"\",C{r}/B{r})"
        ws[f"E{r}"].number_format = PCT
        ws[f"E{r}"].font = Font(name=FONT, size=10)


def errors_sheet(wb, ev: dict) -> None:
    ws = wb.create_sheet("Errors")
    rows = []
    for e in ev["errors"]:
        gold, pred = e.get("gold", ""), e.get("pred", "")
        rows.append([e["case"], e["label"], e["class"], e.get("feature", ""),
                     ",".join(gold) if isinstance(gold, list) else gold,
                     ",".join(pred) if isinstance(pred, list) else pred,
                     e.get("confidence", ""), e.get("kind", ""),
                     {True: "yes", False: "no"}.get(e.get("decisive"), ""), e.get("detail", "")])
    table(ws, ["case", "label", "class", "feature", "gold", "predicted", "confidence", "kind",
               "decisive", "detail"], rows, [8, 10, 24, 30, 18, 18, 11, 13, 9, 70])


# --------------------------------------------------------------------------- summary


def summary_sheet(ws, ev: dict, iv: dict | None, n_cases: int, n_iv: int) -> None:
    cfg, k = ev["config"], str(ev["config"]["k"])
    pk = ev["per_k"][k]
    bold = Font(name=FONT, size=10, bold=True)
    normal = Font(name=FONT, size=10)
    ws["A1"] = "EU AI Act What-If Simulator: evaluation results"
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    info = [("Generated", ev["generated"]), ("Model", cfg["model"]), ("Samples (k)", cfg["k"]),
            ("Temperature", cfg["temperature"]), ("Cases", ev["n_cases"]),
            ("Engine date (as_of)", cfg["as_of"])]
    for i, (key, val) in enumerate(info, 3):
        ws.cell(row=i, column=1, value=key).font = bold
        ws.cell(row=i, column=2, value=val).font = normal

    # ---- main metrics
    r0 = 10
    ws.cell(row=r0, column=1, value="Main metrics").font = Font(name=FONT, size=12, bold=True)
    hdr = r0 + 1
    for j, h in enumerate(["Metric", "all", "clear", "debatable", "Source"], 1):
        ws.cell(row=hdr, column=j, value=h)
    style_header(ws, hdr, 5)
    last = n_cases + 1
    lab = f"Cases!$B$2:$B${last}"

    def formula_row(r: int, name: str, col: str) -> None:
        rng = f"Cases!${col}$2:${col}${last}"
        ws.cell(row=r, column=1, value=name)
        ws.cell(row=r, column=2, value=f"=IF(COUNT({rng})=0,\"\",AVERAGE({rng}))")
        for j, sub in ((3, "clear"), (4, "debatable")):
            ws.cell(row=r, column=j, value=f"=IF(COUNTIF({lab},\"{sub}\")=0,\"\","
                                           f"AVERAGEIFS({rng},{lab},\"{sub}\"))")
        ws.cell(row=r, column=5, value="formula over sheet Cases")

    def value_row(r: int, name: str, block: dict, key: str, fmt: str = PCT) -> None:
        ws.cell(row=r, column=1, value=name)
        for j, sub in enumerate(SUBSETS, 2):
            cell = ws.cell(row=r, column=j, value=block[sub].get(key))
            cell.number_format = fmt
            cell.font = VALUE_FONT
        ws.cell(row=r, column=5, value="value from scripts/evaluate.py report")

    r = hdr + 1
    for name, col in (("End-to-end: headline correct", "E"), ("End-to-end: applies set exact", "F"),
                      ("End-to-end: outcome sets exact", "G")):
        formula_row(r, f"{name} (k={k})", col)
        r += 1
    for kk, p in ev["per_k"].items():
        value_row(r, f"Extraction macro-F1 (k={kk})", p["extraction"], "macro_f1", "0.000")
        value_row(r + 1, f"Extraction accuracy (k={kk})", p["extraction"], "accuracy")
        value_row(r + 2, f"Unknown (abstention) rate (k={kk})", p["extraction"], "abstention_rate")
        r += 3
    value_row(r, f"Confidence AUROC (k={k})", pk["uncertainty"], "auroc", "0.000")
    value_row(r + 1, "Rule correctness on gold: exact sets", ev["rule_correctness"],
              "exact_match")
    value_row(r + 2, "Counterfactual validity", ev["counterfactuals"], "validity")
    value_row(r + 3, "Counterfactual minimality", ev["counterfactuals"], "minimality")
    r += 4
    for row in ws.iter_rows(min_row=hdr + 1, max_row=r - 1, max_col=5):
        for cell in row:
            if cell.font != VALUE_FONT:
                cell.font = normal
            cell.border = Border(bottom=THIN)
            if cell.column in (2, 3, 4) and cell.number_format == "General":
                cell.number_format = PCT
    note = ws.cell(row=r, column=1, value="Blue numbers are copied from the evaluation report "
                                          "(they need the full computation); black numbers are "
                                          "formulas over the detail sheets.")
    note.font = Font(name=FONT, size=9, italic=True)

    # ---- interview curve
    if iv is None:
        _widths(ws)
        return
    t0 = r + 2
    ws.cell(row=t0, column=1, value="Interview: headline correct after N answered questions"
            ).font = Font(name=FONT, size=12, bold=True)
    ws.cell(row=t0 + 1, column=1, value="The engine asks its highest-impact question; a simulated "
            "user answers with the gold value. 'uncertain' = only unknown / low-confidence facts "
            "(what the chat does today); 'verify' = also confirms confident facts that decide a "
            "rule.").font = Font(name=FONT, size=9, italic=True)
    hdr2 = t0 + 2
    heads = ["Questions answered", "uncertain (clear)", "verify (clear)", "uncertain (all)",
             "verify (all)"]
    for j, h in enumerate(heads, 1):
        ws.cell(row=hdr2, column=j, value=h)
    style_header(ws, hdr2, len(heads))
    lr = n_iv + 1
    rng = {c: f"Interview!${col_of(INTERVIEW_HEADERS, c)}$2:${col_of(INTERVIEW_HEADERS, c)}${lr}"
           for c in ("label", "policy", "questions answered", "headline ok")}
    for i in range(iv["max_questions"] + 1):
        rr = hdr2 + 1 + i
        ws.cell(row=rr, column=1, value=i).font = normal
        for j, (policy, sub) in enumerate((("uncertain", "clear"), ("verify", "clear"),
                                           ("uncertain", None), ("verify", None)), 2):
            crit = (f"{rng['policy']},\"{policy}\",{rng['questions answered']},$A{rr}"
                    + (f",{rng['label']},\"{sub}\"" if sub else ""))
            cell = ws.cell(row=rr, column=j,
                           value=f"=IFERROR(AVERAGEIFS({rng['headline ok']},{crit}),\"\")")
            cell.number_format = PCT
            cell.font = normal
            cell.border = Border(bottom=THIN)
    last_row = hdr2 + 1 + iv["max_questions"]
    ws.cell(row=hdr2, column=1).comment = Comment(
        "Source: reports/interview_*.json, created by scripts/evaluate.py --interview", "export")

    chart = LineChart()
    chart.title = "Headline correct vs. questions answered (clear cases)"
    chart.y_axis.title = "Headline correct"
    chart.x_axis.title = "Questions answered"
    chart.y_axis.number_format = "0%"
    chart.y_axis.scaling.min = 0.5
    chart.y_axis.scaling.max = 1.0
    chart.add_data(Reference(ws, min_col=2, max_col=3, min_row=hdr2, max_row=last_row),
                   titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=hdr2 + 1, max_row=last_row))
    chart.height, chart.width = 8, 16
    chart.roundedCorners = False
    chart.legend.position = "b"
    chart.legend.overlay = False
    chart.title.overlay = False
    chart.x_axis.title.overlay = False
    chart.y_axis.title.overlay = False
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    ws.add_chart(chart, "G10")
    _widths(ws)


def _widths(ws) -> None:
    for col, w in zip("ABCDE", (44, 16, 16, 16, 36), strict=True):
        ws.column_dimensions[col].width = w


def export(eval_path: Path, interview_path: Path | None, out: Path) -> Path:
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    iv = (json.loads(interview_path.read_text(encoding="utf-8"))
          if interview_path is not None else None)
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    n_cases = cases_sheet(wb, ev)
    n_iv = interview_sheet(wb, iv) if iv is not None else 0
    features_sheet(wb, ev, str(ev["config"]["k"]))
    errors_sheet(wb, ev)
    summary_sheet(ws, ev, iv, n_cases, n_iv)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval", help="evaluation report JSON (default: newest reports/eval_*.json)")
    ap.add_argument("--interview", help="interview report JSON (default: newest "
                                        "reports/interview_*.json; 'none' to skip)")
    ap.add_argument("--out", help="output .xlsx (default: reports/results_<eval stamp>.xlsx)")
    args = ap.parse_args(argv)
    eval_path = Path(args.eval) if args.eval else newest("eval_*.json")
    if eval_path is None:
        raise SystemExit("no evaluation report found: run scripts/evaluate.py first")
    if args.interview == "none":
        iv_path = None
    else:
        iv_path = Path(args.interview) if args.interview else newest("interview_*.json")
    out = Path(args.out) if args.out else (
        ROOT / "reports" / f"results_{eval_path.stem.removeprefix('eval_')}.xlsx")
    print(f"wrote {export(eval_path, iv_path, out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
