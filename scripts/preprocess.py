"""Phase 1: turn the consolidated AI Act PDF into addressable provisions.

Pipeline:
1. ``pdftotext -layout`` the PDF (UTF-8).
2. Clean per page: drop the running header ``02024R1689 — EN — 27.07.2026 — 001.001 — <n>``,
   drop footnotes (from a ``(n) Directive/Regulation ...`` line to the end of the page),
   track and strip amendment markers (▼B, ▼M1, ►M1 ... ◄), drop deletion lines (``_____``).
3. Segment the in-scope articles / Annex III into a tree (article -> paragraph ->
   subparagraph -> point -> sub-point) and flatten it into provisions with stable IDs.
4. Join lines: soft hyphen (U+00AD) at a line end -> join without space and drop it;
   hard hyphen after a letter followed by a lowercase word -> join without space
   (``general-`` + ``purpose``); otherwise join with one space. Whitespace runs collapse
   to a single space; no newlines inside a provision.

Outputs ``data/processed/act_clean.txt`` and ``data/processed/provisions.json``.
See DECISIONS.md (Phase 1) for the ID scheme and normalisation rules.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "raw" / "eli_reg_2024_1689_2026-07-27_EN_TXT.pdf"
OUT_DIR = ROOT / "data" / "processed"
EURLEX_URL = "https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng"
AMENDING_ACT = {"M1": "2026/1744"}

SOFT_HYPHEN = "­"
HEADER_RE = re.compile(r"^\s*02024R1689 — EN — 27\.07\.2026 — 001\.001 — \d+\s*$")
FOOTER_PATTERN = re.compile(r"02024R1689 — EN — \d{2}\.\d{2}\.\d{4} — \d{3}\.\d{3} — \d+")
FOOTNOTE_RE = re.compile(r"^\s*\(\d+\)\s+(Directive|Regulation|Decision|Council|Commission|OJ)\b")
MARKER_LINE_RE = re.compile(r"^\s*[▼►](B|M\d+)\b\s*(.*)$")
INLINE_OPEN_RE = re.compile(r"►(B|M\d+)\s?")
INLINE_CLOSE = "◄"
DELETION_RE = re.compile(r"^_{3,}$")

ARTICLES_IN_SCOPE = (3, 5, 6, 50, 111, 113)
# Art. 3: only the definitions the simulator needs (spec list + a few closely related ones).
ART3_DEFINITIONS = {
    "1",
    "3",
    "4",
    "12",
    "14",
    "34",
    "35",
    "36",
    "39",
    "40",
    "41",
    "42",
    "43",
    "44",
    "52",
    "60",
}

ROMAN = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x")
ORDINALS = (
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
)


# --------------------------------------------------------------------------- lines


@dataclass
class Line:
    text: str  # stripped content
    indent: int
    amended: bool  # under a ▼M1 block or inside ►M1 ... ◄
    blank_before: bool = False


def run_pdftotext(pdf: Path) -> str:
    res = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf), "-"],
        check=True,
        capture_output=True,
    )
    return res.stdout.decode("utf-8")


def clean_lines(raw: str) -> list[Line | None]:
    """Return content lines (None = blank line) with amendment state, markers stripped."""
    out: list[Line | None] = []
    state = "B"
    for page in raw.split("\f"):
        page_lines = page.split("\n")
        # footnotes: from the first footnote line to the end of the page
        for i, ln in enumerate(page_lines):
            if FOOTNOTE_RE.match(ln):
                page_lines = page_lines[:i]
                break
        for ln in page_lines:
            if HEADER_RE.match(ln):
                continue
            m = MARKER_LINE_RE.match(ln)
            if m:
                state = m.group(1)
                rest = m.group(2).strip()
                if not rest or DELETION_RE.match(rest):
                    out.append(None)
                    continue
                ln = rest
            inline = False
            if "►" in ln or INLINE_CLOSE in ln:
                inline = bool(re.search(r"►M\d+", ln))
                ln = INLINE_OPEN_RE.sub("", ln).replace(INLINE_CLOSE, "")
            if "▼" in ln:  # defensive: marker not at line start
                ln = re.sub(r"▼(B|M\d+)\s?", "", ln)
            stripped = re.sub(r"\s+", " ", ln.strip())
            if not stripped or DELETION_RE.match(stripped):
                out.append(None)
                continue
            indent = len(ln) - len(ln.lstrip(" "))
            out.append(Line(stripped, indent, state != "B" or inline))
    # compute blank_before and drop the None markers
    result: list[Line | None] = []
    blank = True
    for item in out:
        if item is None:
            blank = True
            result.append(None)
            continue
        item.blank_before = blank
        blank = False
        result.append(item)
    return result


def join_text(parts: list[str]) -> str:
    """Join line fragments into one whitespace-normalised string."""
    acc = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not acc:
            acc = part
        elif acc.endswith(SOFT_HYPHEN):
            acc = acc[:-1] + part
        elif acc.endswith("-") and len(acc) > 1 and acc[-2].isalpha() and part[0].islower():
            acc = acc + part
        else:
            acc = acc + " " + part
    acc = acc.replace(SOFT_HYPHEN, "")
    return re.sub(r"\s+", " ", acc).strip()


def make_act_clean(lines: list[Line | None]) -> str:
    paragraphs: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if ln is None:
            # a word split by a soft hyphen at a page end continues after the page break
            if buf and not buf[-1].endswith(SOFT_HYPHEN):
                paragraphs.append(join_text(buf))
                buf = []
            continue
        buf.append(ln.text)
    if buf:
        paragraphs.append(join_text(buf))
    return "\n\n".join(p for p in paragraphs if p) + "\n"


# --------------------------------------------------------------------------- tree


@dataclass
class Node:
    kind: str  # root | top (paragraph / Annex point / definition) | point | subpoint
    key: str  # "1a", "ba", "ii", ...
    label_line_indent: int = 0  # indent of the line carrying the item label
    lines: list[Line] = field(default_factory=list)  # full subtree text, document order
    children: list[Node] = field(default_factory=list)
    subparas: list[list[Line]] = field(default_factory=list)  # containers only
    parent: Node | None = None


PARA_RE = re.compile(r"^(\d+[a-z]?)\.\s+(.*)$")
DEF_RE = re.compile(r"^\((\d+[a-z]?)\)\s+(.*)$")
POINT_RE = re.compile(r"^\(([a-z]{1,4})\)\s+(.*)$")
HEADING_STOP_RE = re.compile(r"^(Article \d+|CHAPTER [IVXLC]+|SECTION \d+|ANNEX [IVXLC]+)$")


def find_article(lines: list[Line | None], number: int) -> tuple[str, list[Line]]:
    """Locate 'Article N' heading; return (title, body lines up to the next heading)."""
    content = list(lines)
    start = None
    for i, ln in enumerate(content):
        if ln is not None and ln.text == f"Article {number}" and ln.blank_before:
            start = i
            break
    if start is None:
        raise SystemExit(f"Article {number} heading not found")
    # title: the next non-blank lines until a blank line (may follow a blank line)
    i = start + 1
    while i < len(content) and content[i] is None:
        i += 1
    title_parts: list[str] = []
    while i < len(content) and content[i] is not None:
        title_parts.append(content[i].text)
        i += 1
    body: list[Line] = []
    for ln in content[i:]:
        if ln is None:
            continue
        if HEADING_STOP_RE.match(ln.text):
            break
        body.append(ln)
    return join_text(title_parts), body


def find_annex(lines: list[Line | None], roman: str) -> tuple[str, list[Line]]:
    content = list(lines)
    start = next(
        i for i, ln in enumerate(content) if ln is not None and ln.text == f"ANNEX {roman}"
    )
    i = start + 1
    while content[i] is None:
        i += 1
    title_parts = []
    while content[i] is not None:
        title_parts.append(content[i].text)
        i += 1
    body = []
    for ln in content[i:]:
        if ln is None:
            continue
        if HEADING_STOP_RE.match(ln.text):
            break
        body.append(ln)
    return join_text(title_parts), body


def ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", ";", ":"))


def _top_order(key: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([a-z]?)", key)
    assert m
    return int(m.group(1)), m.group(2)


def _next_point_keys(last: str) -> set[str]:
    """Allowed successors of a point letter: (b) -> (c) or inserted (ba); (ba) -> (bb) or (c)."""
    base = last[0]
    nxt = {chr(ord(base) + 1), last + "a"}
    if len(last) > 1:
        nxt.add(last[:-1] + chr(ord(last[-1]) + 1))
    return nxt


def parse_container_body(body: list[Line], top_item_re: re.Pattern[str] | None) -> Node:
    """Build a tree for an article/annex body.

    Levels: root -> top items (numbered paragraphs / Annex III points / Art. 3 definitions)
    -> points ``(a)`` -> sub-points ``(i)``. Unnumbered subparagraphs are tracked on the
    innermost container (the open top item, or the root when there are no top items).
    Numbering must increase monotonically, so a wrapped line that happens to start with
    ``(a)`` or ``2.`` is treated as running text, not as a new item.

    ``Node.lines`` holds the full text of the subtree in document order; a node's own
    label (``1.``, ``(a)``) is stripped from its first line, children keep theirs.
    """
    root = Node("root", "")
    top: Node | None = None
    point: Node | None = None
    sub: Node | None = None
    prev: Line | None = None

    def container() -> Node:
        return top if top is not None else root

    def strip_label(ln: Line, rest: str) -> Line:
        return Line(rest, ln.indent, ln.amended, ln.blank_before)

    for ln in body:
        text = ln.text
        c = container()
        # every item (paragraph, point, sub-point) starts after a blank line in the layout;
        # a wrapped line such as "(ba) and (bb) is only prohibited" does not
        m_top = top_item_re.match(text) if (top_item_re and ln.blank_before) else None
        if m_top and top is not None and _top_order(m_top.group(1)) <= _top_order(top.key):
            m_top = None
        m_pt = POINT_RE.match(text) if ln.blank_before else None
        is_sub = False
        is_point = False
        if m_pt and not m_top:
            key = m_pt.group(1)
            if point is not None and key in ROMAN:
                expected = ROMAN[len(point.children)]
                is_sub = key == expected
            if not is_sub:
                last = c.children[-1].key if c.children else None
                is_point = (last is None and key == "a") or (
                    last is not None and key in _next_point_keys(last)
                )

        if m_top:
            top = Node("top", m_top.group(1), ln.indent, parent=root)
            root.children.append(top)
            point = sub = None
            first = strip_label(ln, m_top.group(2))
            root.lines.append(ln)
            top.lines.append(first)
            top.subparas.append([first])
        elif is_sub:
            assert point is not None and m_pt is not None
            sub = Node("subpoint", m_pt.group(1), ln.indent, parent=point)
            point.children.append(sub)
            sub.lines.append(strip_label(ln, m_pt.group(2)))
            for node in (point, top, root):
                if node is not None:
                    node.lines.append(ln)
            c.subparas[-1].append(ln)
        elif is_point:
            assert m_pt is not None
            point = Node("point", m_pt.group(1), ln.indent, parent=c)
            c.children.append(point)
            sub = None
            point.lines.append(strip_label(ln, m_pt.group(2)))
            for node in (top, root):
                if node is not None:
                    node.lines.append(ln)
            if not c.subparas:
                c.subparas.append([])
            c.subparas[-1].append(ln)
        else:
            new_subpara = bool(
                ln.blank_before and prev is not None and ends_sentence(prev.text) and c.subparas
            )
            if new_subpara and point is not None:
                if ln.indent > point.label_line_indent:
                    new_subpara = False  # indented under the point: still part of it
                else:
                    point = sub = None
            if new_subpara:
                for node in (top, root):
                    if node is not None:
                        node.lines.append(ln)
                c.subparas.append([ln])
            else:
                for node in (sub, point, top, root):
                    if node is not None:
                        node.lines.append(ln)
                if not c.subparas:
                    c.subparas.append([])
                c.subparas[-1].append(ln)
        prev = ln
    return root


# --------------------------------------------------------------------------- flatten


@dataclass
class Provision:
    id: str
    article: str
    label: str
    title: str
    text: str
    amended_by: str | None
    amended_partially: bool
    eurlex_url: str = EURLEX_URL

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "article": self.article,
            "label": self.label,
            "title": self.title,
            "text": self.text,
            "amended_by": self.amended_by,
            "amended_partially": self.amended_partially,
            "eurlex_url": self.eurlex_url,
        }


def amendment(lines: list[Line]) -> tuple[str | None, bool]:
    flags = [ln.amended for ln in lines]
    if not any(flags):
        return None, False
    return AMENDING_ACT["M1"], not all(flags)


def make(pid: str, article: str, label: str, title: str, lines: list[Line]) -> Provision:
    amended_by, partial = amendment(lines)
    return Provision(
        pid, article, label, title, join_text([ln.text for ln in lines]), amended_by, partial
    )


def flatten_article(number: int, title: str, root: Node) -> list[Provision]:
    art = str(number)
    out: list[Provision] = []
    if number != 3:
        out.append(make(f"art{art}", art, f"Article {art}", title, root.lines))
    if root.children and root.children[0].kind == "top":
        for top in root.children:
            if number == 3:
                if top.key not in ART3_DEFINITIONS:
                    continue
                pid, label = f"art3.{top.key}", f"Article 3({top.key})"
            else:
                pid, label = f"art{art}.{top.key}", f"Article {art}({top.key})"
            out.append(make(pid, art, label, title, top.lines))
            subs = [s for s in top.subparas if s]
            if len(subs) > 1:
                for n, sub in enumerate(subs, start=1):
                    out.append(
                        make(
                            f"{pid}.s{n}",
                            art,
                            f"{label}, {ORDINALS[n - 1]} subparagraph",
                            title,
                            sub,
                        )
                    )
            out.extend(flatten_points(top, pid, label, art, title, paren=True))
    else:
        subs = [s for s in root.subparas if s]
        if len(subs) > 1:
            for n, sub in enumerate(subs, start=1):
                out.append(
                    make(
                        f"art{art}.s{n}",
                        art,
                        f"Article {art}, {ORDINALS[n - 1]} paragraph",
                        title,
                        sub,
                    )
                )
        out.extend(flatten_points(root, f"art{art}", f"Article {art}", art, title, paren=False))
    return out


def flatten_points(
    node: Node, pid: str, label: str, art: str, title: str, paren: bool
) -> list[Provision]:
    out = []
    for pt in node.children:
        if pt.kind != "point":
            continue
        ppid = f"{pid}.{pt.key}"
        plabel = f"{label}({pt.key})" if paren else f"{label}, point ({pt.key})"
        out.append(make(ppid, art, plabel, title, pt.lines))
        for sp in pt.children:
            out.append(make(f"{ppid}.{sp.key}", art, f"{plabel}({sp.key})", title, sp.lines))
    return out


def flatten_annex3(title: str, root: Node) -> list[Provision]:
    out = [make("annex3", "Annex III", "Annex III", title, root.lines)]
    for top in root.children:
        pid, label = f"annex3.{top.key}", f"Annex III, point {top.key}"
        out.append(make(pid, "Annex III", label, title, top.lines))
        for pt in top.children:
            ppid = f"{pid}.{pt.key}"
            out.append(make(ppid, "Annex III", f"{label}({pt.key})", title, pt.lines))
    return out


# --------------------------------------------------------------------------- main


def build(raw: str) -> tuple[str, list[Provision]]:
    lines = clean_lines(raw)
    act_clean = make_act_clean(lines)
    provisions: list[Provision] = []
    for number in ARTICLES_IN_SCOPE:
        title, body = find_article(lines, number)
        top_re = DEF_RE if number == 3 else (PARA_RE if number != 113 else None)
        root = parse_container_body(body, top_re)
        provisions.extend(flatten_article(number, title, root))
    title, body = find_annex(lines, "III")
    # Annex III: line 1 is the chapeau ("High-risk AI systems pursuant to ..."), then points
    root = parse_container_body(body, PARA_RE)
    provisions.extend(flatten_annex3(title, root))
    ids = [p.id for p in provisions]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise SystemExit(f"duplicate provision ids: {sorted(dupes)}")
    return act_clean, provisions


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdf", type=Path, default=PDF)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    raw = run_pdftotext(args.pdf)
    act_clean, provisions = build(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "act_clean.txt").write_text(act_clean, encoding="utf-8")
    data = [p.to_json() for p in provisions]
    (args.out / "provisions.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(data)} provisions to {args.out / 'provisions.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
