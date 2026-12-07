"""Streamlit chat UI (Phase 8b; replaces the step-by-step page of Phase 8).

The chat is the main view. The user describes an AI system, then asks follow-up questions,
corrects facts, explores what-ifs and asks about the AI Act; the sidebar shows the current
facts (grouped, editable, with confidence) and the headline tier.

Talks to the FastAPI backend over HTTP (``API_URL``, default http://localhost:8000); the chat
API is stateless, so the whole chat state lives in ``st.session_state`` and is sent with every
message. Run: ``streamlit run ui/streamlit_app.py``.

The language model only reads messages (facts and intent); the rules engine decides, and every
legal quote shown here is verbatim from the PDF-derived text.
"""

from __future__ import annotations

import html
import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
API_TIMEOUT = float(os.environ.get("API_TIMEOUT", 120))
LOW_CONFIDENCE = float(os.environ.get("CLARIFY_THRESHOLD", 0.6))

DISCLAIMER = (
    "**Educational tool, not legal advice.** The consolidated text used here is a "
    "documentation tool without legal effect; only the texts published in the Official "
    "Journal of the European Union are authentic."
)
SOURCE_NOTE = (
    "Source: Regulation (EU) 2024/1689 (AI Act) as amended by Regulation (EU) 2026/1744, "
    "EUR-Lex consolidated text, version 27.07.2026. "
    "ELI: http://data.europa.eu/eli/reg/2024/1689/oj. "
    "Scope: Art. 5, Art. 6(2)-(4) with Annex III, Art. 50, and application dates "
    "(Art. 111(4), Art. 113) only."
)
EURLEX_URL = "https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng"
TIER_ORDER = ["prohibited", "high_risk", "high_risk_derogation", "transparency", "minimal"]
TIER_LABEL = {
    "prohibited": "Prohibited",
    "high_risk": "High-risk",
    "high_risk_derogation": "Annex III derogation (document + register)",
    "transparency": "Transparency obligations",
    "minimal": "No obligation identified",
}
TIER_COLOUR = {
    "prohibited": "#b71c1c",
    "high_risk": "#e65100",
    "high_risk_derogation": "#8d6e00",
    "transparency": "#1565c0",
    "minimal": "#2e7d32",
}
STATUS_LABEL = {
    "applies": "applies",
    "possible": "possibly applies",
    "excepted": "exception applies",
    "not_applicable": "does not apply",
}
RESULT_LABEL = {"yes": "met", "no": "not met", "unknown": "unknown"}
ADDRESSEE_LABEL = {
    "provider": "Provider",
    "deployer": "Deployer",
    "provider_and_deployer": "Provider and deployer",
}
GROUP_TITLE = {
    "role": "Role of the organisation",
    "interaction": "Interaction and generated content",
    "art5": "Art. 5 risk factors",
    "biometrics": "Biometrics",
    "context": "Context of use",
    "annex_iii": "Annex III use cases",
    "art6_3": "Art. 6(3) derogation factors",
}
INTENT_LABEL = {
    "new_system": "new system", "correction": "correction", "what_if": "what-if",
    "answer": "answer", "result_question": "question about the result",
    "how_to_change": "how to change", "general_question": "AI Act question",
    "out_of_scope": "other",
}

st.set_page_config(page_title="EU AI Act What-If Simulator", layout="wide")


# --------------------------------------------------------------------------- API client


class ApiError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _detail(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        return resp.text or f"HTTP {resp.status_code}"
    if isinstance(detail, list):  # FastAPI body validation errors
        return "; ".join(
            f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg')}" for d in detail
        )
    return str(detail)


@st.cache_resource
def http_client() -> httpx.Client:
    """One shared client: creating a client per call rebuilds the SSL context, which is slow
    on Windows (seconds per request)."""
    return httpx.Client(timeout=60)


def call(method: str, path: str, payload: Any = None, timeout: float = 60) -> Any:
    try:
        resp = http_client().request(method, f"{API_URL}{path}", json=payload, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise ApiError(f"The API did not answer within {timeout:.0f} s.") from exc
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {API_URL} ({exc}).") from exc
    if resp.status_code >= 400:
        raise ApiError(f"{_detail(resp)} (HTTP {resp.status_code})", resp.status_code)
    return resp.json()


@st.cache_data(show_spinner=False, ttl=300)
def get_cached(path: str) -> Any:
    return call("GET", path)


# --------------------------------------------------------------------------- helpers


def ss() -> Any:
    return st.session_state


def badge(text: str, colour: str, size: str = "0.85rem") -> str:
    return (
        f"<span style='background:{colour};color:white;padding:2px 9px;border-radius:10px;"
        f"font-size:{size};font-weight:600;white-space:nowrap'>{text}</span>"
    )


def tier_badge(tier: str, size: str = "0.85rem") -> str:
    return badge(TIER_LABEL.get(tier, tier), TIER_COLOUR.get(tier, "#555"), size)


def fmt_value(v: Any) -> str:
    if isinstance(v, list):
        return ", ".join(v) if v else "none"
    return str(v)


def short(text: str, n: int = 110) -> str:
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."


def groups(schema: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in schema["features"]:
        out.setdefault(f.get("group") or "other", []).append(f)
    return out


def add_message(role: str, content: str, payload: dict | None = None, kind: str = "") -> None:
    ss().messages.append({"role": role, "content": content, "payload": payload, "kind": kind})


def queue(action: dict) -> None:
    """Button callback: the action runs at the top of the next script run."""
    ss().pending = action


def feature_input(fdef: dict, current: Any, key: str) -> Any:
    """One input widget for a feature; returns the selected raw value."""
    label = short(fdef.get("question") or fdef["name"], 90)
    help_text = f"`{fdef['name']}`: {fdef.get('question', '')}\n\n{fdef.get('definition', '')}"
    if fdef["type"] in ("tristate", "enum"):
        options = ["unknown"] + (["yes", "no"] if fdef["type"] == "tristate" else fdef["values"])
        index = options.index(current) if current in options else 0
        return st.selectbox(label, options, index=index, key=key, help=help_text)
    unknown = st.checkbox(f"{label} (not known)", value=current == "unknown", key=key + "__unk",
                          help=help_text)
    defs = fdef.get("value_definitions") or {}
    chosen = st.multiselect(
        "Select all that apply", fdef["values"],
        default=[c for c in current if c in fdef["values"]] if isinstance(current, list) else [],
        format_func=lambda c: f"{c}: {short(defs.get(c, ''), 50)}" if defs.get(c) else c,
        key=key, label_visibility="collapsed",
    )
    return "unknown" if unknown else sorted(chosen)


# --------------------------------------------------------------------------- rendering


def render_outcome(o: dict, e: dict | None) -> None:
    colour = TIER_COLOUR.get(o["tier"], "#555")
    with st.container(border=True):
        st.markdown(
            f"{tier_badge(o['tier'])} &nbsp; {badge(STATUS_LABEL[o['status']], '#455a64')}"
            f" &nbsp; <b style='color:{colour}'>{o['label']}</b>",
            unsafe_allow_html=True,
        )
        st.write(o["plain_language"])
        st.caption(
            f"Addressee: {ADDRESSEE_LABEL.get(o['addressee'], o['addressee'])} · "
            + (e["applies_from_text"] if e else f"Applies from {o['applies_from']}")
        )
        with st.expander("Legal text (verbatim) and source"):
            st.markdown(f"> {o['quote']}")
            for exc in o.get("triggered_exceptions") or []:
                if exc.get("quote"):
                    st.markdown(f"Exception:\n\n> {exc['quote']}")
            st.markdown(f"[{o['label']} on EUR-Lex]({e['eurlex_url'] if e else EURLEX_URL})")
        if e and e["because"]:
            with st.expander("Because"):
                for b in e["because"]:
                    if b["value"] == "unknown":
                        continue
                    ev = f' - "{b["evidence"]}"' if b.get("evidence") else ""
                    st.markdown(
                        f"- {short(b['question'], 140)} **{b['value']}** "
                        f"<span style='color:#888'>({RESULT_LABEL.get(b['result'], '')}{ev})"
                        "</span>",
                        unsafe_allow_html=True,
                    )


def render_assessment(a: dict, explanations: list[dict], key: str) -> None:
    expl = {e["rule_id"]: e for e in explanations}
    tier = a["headline_tier"]
    st.markdown(
        f"<div class='verdict' style='border-color:{TIER_COLOUR.get(tier, '#555')}'>"
        f"<span class='verdict-label'>Headline result</span>"
        f"<span class='verdict-tier' style='color:{TIER_COLOUR.get(tier, '#555')}'>"
        f"{TIER_LABEL.get(tier, tier)}</span></div>",
        unsafe_allow_html=True,
    )

    def by_status(status: str) -> list[dict]:
        return sorted((o for o in a["outcomes"] if o["status"] == status),
                      key=lambda o: TIER_ORDER.index(o["tier"]))

    applies, possible = by_status("applies"), by_status("possible")
    for o in applies:
        render_outcome(o, expl.get(o["rule_id"]))
    # toggles, not expanders: the cards contain expanders, which cannot be nested
    if possible and st.toggle(f"Show what possibly applies ({len(possible)})",
                              value=not applies and len(possible) <= 4, key=f"pos_{key}"):
        for o in possible:
            render_outcome(o, expl.get(o["rule_id"]))
    excepted = by_status("excepted")
    if excepted and st.toggle(f"Show rules excepted from applying ({len(excepted)})",
                              key=f"exc_{key}"):
        for o in excepted:
            render_outcome(o, expl.get(o["rule_id"]))


def outcome_line(o: dict, mark: str = "", colour: str = "") -> str:
    style = f"color:{colour};font-weight:600" if colour else ""
    tag = f" <span style='{style}'>[{mark}]</span>" if mark else ""
    return (f"- <span style='color:{TIER_COLOUR.get(o['tier'], '#555')}'>&#9632;</span> "
            f"**{o['label']}** ({STATUS_LABEL[o['status']]}){tag}")


def render_comparison(c: dict, after_title: str) -> None:
    added, removed = set(c["added"]), set(c["removed"])
    changed = {s["rule_id"]: s for s in c["status_changed"]}
    left, right = st.columns(2)
    for col, side, title in ((left, "before", "Before"), (right, "after", after_title)):
        a = c[side]
        with col, st.container(border=True):
            st.markdown(f"**{title}** &nbsp; {tier_badge(a['headline_tier'])}",
                        unsafe_allow_html=True)
            lines = []
            for o in sorted(a["outcomes"], key=lambda o: TIER_ORDER.index(o["tier"])):
                rid = o["rule_id"]
                if side == "before" and rid in removed:
                    lines.append(outcome_line(o, "removed", "#c62828"))
                elif side == "after" and rid in added:
                    lines.append(outcome_line(o, "added", "#2e7d32"))
                elif rid in changed:
                    s = changed[rid]
                    lines.append(outcome_line(
                        o, f"{STATUS_LABEL[s['before']]} -> {STATUS_LABEL[s['after']]}",
                        "#ef6c00"))
                elif o["status"] == "applies":
                    lines.append(outcome_line(o))
            st.markdown("\n".join(lines) or "_Nothing applies._", unsafe_allow_html=True)
    if c["changed_features"]:
        st.caption("Changed facts: " + "; ".join(
            f"`{f['feature']}` {fmt_value(f['before'])} → {fmt_value(f['after'])}"
            for f in c["changed_features"]))


def is_latest(i: int) -> bool:
    return i == len(ss().messages) - 1


def render_payload(resp: dict, i: int) -> None:
    intent = resp["intent"]
    state = ss().chat_state or {}
    if resp.get("comparison"):
        render_comparison(resp["comparison"],
                          "What-if" if intent == "what_if" else "After")
    if resp.get("assessment"):
        if intent == "new_system":
            render_assessment(resp["assessment"], resp.get("explanations") or [], f"m{i}")
        elif st.toggle("Show the outcome details", key=f"det_{i}"):
            render_assessment(resp["assessment"], resp.get("explanations") or [], f"m{i}")
    if resp.get("suggestions"):
        for j, sg in enumerate(resp["suggestions"]):
            st.button(
                f"Try: {short(sg['label'], 120)}", key=f"sg_{i}_{j}", on_click=queue,
                args=({"message": f"What if: {sg['label']}", "edits": sg["edits"]},),
                help=sg["summary"],
            )
    hyp = state.get("hypothetical")
    if (intent == "what_if" and hyp and resp["state"].get("hypothetical") == hyp
            and is_latest(i)):
        st.button("Adopt this change", key=f"adopt_{i}", type="primary", on_click=queue,
                  args=({"adopt": True},))
    pending = {q["feature"] for q in state.get("pending_questions") or []}
    if is_latest(i):
        for j, q in enumerate(resp.get("clarifying_questions") or []):
            if q["feature"] not in pending:
                continue
            fdef = FEATURES.get(q["feature"], {})
            if fdef.get("type") == "enum":
                options = [(v.replace("_", " "), v) for v in fdef["values"]]
            elif fdef.get("type") == "multi_enum":
                options = [("None of these", "none")]
            else:
                options = [("Yes", "yes"), ("No", "no")]
            options.append(("Don't know", "don't know"))
            st.markdown(f"**{j + 1}.** {short(q['question'], 160)}")
            if fdef.get("type") == "multi_enum":
                st.caption("Name the codes that apply in the chat (e.g. \"4a\"), or set them in "
                           "the sidebar.")
            cols = st.columns(max(4, len(options)))
            for col, (text, value) in zip(cols, options, strict=False):
                col.button(text, key=f"ans_{i}_{j}_{value[:2]}", on_click=queue,
                           args=({"message": value,
                                  "display": f"{text} ({short(q['question'], 60)})",
                                  "answer_to": q["feature"]},))
    t = resp.get("timings") or {}
    cite = ", ".join(resp.get("citations") or [])
    st.caption(f"{t.get('total_s', 0):.1f} s" + (f" · cites {cite}" if cite else ""),
               help=f"Understood as: {INTENT_LABEL.get(intent, intent)} "
                    f"({resp.get('routed_by', '')})")


# --------------------------------------------------------------------------- actions


def run_pending() -> bool:
    """Run the queued action at the bottom of the chat: the user's message is shown at once
    and the assistant bubble shows a spinner while the API works. Returns True if an action
    ran (the caller then reruns, so the sidebar shows the new state)."""
    action = ss().pending
    ss().pending = None
    if action is None:
        return False
    adopt = bool(action.get("adopt"))
    shown = "Adopt this change" if adopt else action.get("display") or action["message"]
    add_message("user", shown)
    with st.chat_message("user"):
        st.markdown(shown)
    if adopt:
        wait = "Updating the result..."
    elif ss().chat_state is None:
        wait = "Reading your description and checking it against 42 rules (about 10-20 s)..."
    else:
        wait = "Thinking..."
    with st.chat_message("assistant"), st.spinner(wait):
        try:
            if adopt:
                resp = call("POST", "/chat/adopt", {"state": ss().chat_state})
            else:
                payload = {"state": ss().chat_state, "message": action["message"]}
                for key in ("answer_to", "edits"):
                    if action.get(key):
                        payload[key] = action[key]
                resp = call("POST", "/chat", payload, timeout=API_TIMEOUT)
        except ApiError as exc:
            hint = ""
            if exc.status == 503:
                hint = ("\n\nThe language model is not available. You can still use **Skip "
                        "AI: fill facts manually** in the sidebar.")
            add_message("assistant", f"Sorry, that did not work: {exc}{hint}", kind="error")
            return True
    ss().chat_state = resp["state"]
    ss().fgen += 1
    add_message("assistant", resp["reply_markdown"], resp)
    return True


def start_manual(schema: dict) -> None:
    features = {"values": {f["name"]: {"value": "unknown"} for f in schema["features"]}}
    try:
        res = call("POST", "/assess", {"features": features})
    except ApiError as exc:
        add_message("assistant", f"Could not start manual mode: {exc}", kind="error")
        return
    ss().chat_state = {"features": features, "assessment": res["assessment"],
                       "description": None, "pending_questions": [], "hypothetical": None,
                       "history": [{"version": 1, "kind": "manual_start", "message": "",
                                    "changes": [], "features": features}], "turns": 0}
    ss().fgen += 1
    add_message("assistant", "Manual mode: every fact starts as *unknown*. Set what you know in "
                "the sidebar (**Facts**) and press **Apply fact changes**; then ask me why, "
                "when, who, what to do, or how to change the result.", kind="note")


def apply_fact_edits(edits: dict[str, Any], schema: dict) -> None:
    """Sidebar fact edits: re-assess via /assess and note the change in the chat."""
    state = ss().chat_state
    before = state.get("assessment") or {}
    values = dict(state["features"]["values"])
    changes = []
    for name, value in edits.items():
        old = values.get(name, {}).get("value", "unknown")
        values[name] = {"value": value, "confidence": 1.0, "evidence": "set by the user"}
        changes.append({"feature": name, "before": old, "after": value})
    features = {"values": values}
    try:
        res = call("POST", "/assess", {"features": features})
    except ApiError as exc:
        add_message("assistant", f"Could not apply the changes: {exc}", kind="error")
        return
    history = list(state.get("history") or [])
    history.append({"version": len(history) + 1, "kind": "manual_edit",
                    "message": "edited in the sidebar", "changes": changes,
                    "features": features})
    ss().chat_state = {
        **state, "features": features, "assessment": res["assessment"], "history": history,
        "hypothetical": None,
        "pending_questions": [q for q in state.get("pending_questions") or []
                              if q["feature"] not in edits],
    }
    ss().fgen += 1
    head_before = before.get("headline_tier")
    head_after = res["assessment"]["headline_tier"]
    lines = "\n".join(f"- `{c['feature']}`: {fmt_value(c['before'])} → **{fmt_value(c['after'])}**"
                      for c in changes)
    result = (f"Result: {TIER_LABEL.get(head_before, head_before)} → "
              f"**{TIER_LABEL[head_after]}**." if head_before != head_after
              else f"Result unchanged: **{TIER_LABEL[head_after]}**.")
    add_message("assistant", f"_System note: you changed facts in the sidebar._\n\n{lines}\n\n"
                f"{result}", {"intent": "manual_edit", "assessment": res["assessment"],
                              "explanations": res["explanations"], "state": ss().chat_state},
                kind="note")


# --------------------------------------------------------------------------- page

CSS = """
<style>
.block-container {max-width: 980px; padding-top: 2.2rem; padding-bottom: 6rem;}
section[data-testid="stSidebar"] .block-container {padding-top: 1.4rem;}
.hero {padding: 1.6rem 0 0.4rem 0;}
.hero .eyebrow {color: #2647b8; font-weight: 600; font-size: 0.85rem; letter-spacing: .04em;
  text-transform: uppercase;}
.hero h1 {font-size: 2.3rem; line-height: 1.15; margin: 0.35rem 0 0.6rem 0; padding: 0;}
.hero p {font-size: 1.08rem; color: #4a5368; max-width: 720px; margin: 0;}
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; margin: 1.4rem 0 1.6rem;}
.step {background: #f4f6fb; border-radius: 12px; padding: 0.9rem 1rem;}
.step b {display: block; margin-bottom: 0.2rem;}
.step span {color: #4a5368; font-size: 0.92rem;}
.step .num {display: inline-block; width: 1.5rem; height: 1.5rem; border-radius: 50%;
  background: #2647b8; color: white; text-align: center; font-size: 0.85rem;
  line-height: 1.5rem; margin-bottom: 0.4rem;}
.section-title {font-weight: 600; font-size: 1.05rem; margin: 0.6rem 0 0.2rem;}
.card-title {font-weight: 600; margin-bottom: 0.15rem; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis;}
.card-desc {color: #6b7389; font-size: 0.88rem; line-height: 1.4; height: 4.2em;
  overflow: hidden; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical;
  margin-bottom: 0.6rem;}
.verdict {border-left: 6px solid; background: #f4f6fb; border-radius: 8px;
  padding: 0.6rem 0.9rem; margin: 0.4rem 0 0.8rem;}
.verdict-label {display: block; font-size: 0.78rem; color: #6b7389; text-transform: uppercase;
  letter-spacing: .04em;}
.verdict-tier {font-size: 1.25rem; font-weight: 700;}
.brand {font-size: 1.1rem; font-weight: 700; margin-bottom: 0.8rem;}
.brand small {display: block; font-weight: 400; color: #6b7389; font-size: 0.8rem;}
.topbar {font-weight: 700; font-size: 1.15rem; margin-bottom: 0.6rem;}
.topbar span {font-weight: 400; color: #6b7389; font-size: 0.9rem; margin-left: 0.4rem;}
</style>
"""
STEPS = (
    ("Describe", "your AI system in plain language: what it does, for whom, and whether you "
                 "build it or use it."),
    ("Classify", "A language model reads the facts; a rules engine applies Art. 5, Annex III "
                 "and Art. 50 and quotes the law verbatim."),
    ("Explore", "Ask why, what if, and how to change the result. Answer a few questions to "
                "make it more precise."),
)
FEATURED = {"S03": "🎧", "S02": "📄", "S01": "💬", "S04": "💳", "S11": "🎬", "S06": "📹"}
LAW_QUESTIONS = ("What does Article 50 require?", "What does Article 5(1)(f) say?",
                 "What is a deep fake?")

st.markdown(CSS, unsafe_allow_html=True)

try:
    health = get_cached("/health")
    schema = get_cached("/features")
except ApiError as exc:
    st.title("EU AI Act What-If Simulator")
    st.error(f"The backend is not available: {exc}")
    st.info("Start it with `uvicorn app.api.main:app --port 8000` and reload this page.")
    st.caption(DISCLAIMER + " " + SOURCE_NOTE)
    st.stop()

for key, default in (("chat_state", None), ("messages", []), ("pending", None), ("fgen", 0)):
    ss().setdefault(key, default)
FEATURES = {f["name"]: f for f in schema["features"]}

try:
    examples = get_cached("/examples")
except ApiError:
    examples = []

prompt = st.chat_input("Describe your AI system, or ask a follow-up question")
if prompt and prompt.strip():
    queue({"message": prompt.strip()})


def start_over() -> None:
    ss().chat_state, ss().messages, ss().pending = None, [], None
    ss().fgen += 1


# ---- sidebar ---------------------------------------------------------------------------------

with st.sidebar:
    st.markdown("<div class='brand'>⚖️ AI Act Simulator<small>What-if analysis under the EU AI "
                "Act</small></div>", unsafe_allow_html=True)
    cs = ss().chat_state
    if cs and cs.get("assessment"):
        a = cs["assessment"]
        tier = a["headline_tier"]
        n_applies = sum(o["status"] == "applies" for o in a["outcomes"])
        n_possible = sum(o["status"] == "possible" for o in a["outcomes"])
        st.markdown(
            f"<div class='verdict' style='border-color:{TIER_COLOUR.get(tier, '#555')}'>"
            f"<span class='verdict-label'>Current result</span>"
            f"<span class='verdict-tier' style='color:{TIER_COLOUR.get(tier, '#555')}'>"
            f"{TIER_LABEL.get(tier, tier)}</span></div>",
            unsafe_allow_html=True,
        )
        st.caption(f"{n_applies} rule(s) apply · {n_possible} possibly")
        if tier == "minimal" and a.get("max_possible_tier"):
            st.caption(f"Could still be: {TIER_LABEL[a['max_possible_tier']]} "
                       "(depends on unknown facts)")
        if cs.get("hypothetical"):
            st.info("A what-if is open in the chat (not adopted yet).")
        ex = next((e for e in examples if e["description"] == cs.get("description")), None)
        if ex and ex.get("variant_change"):
            st.button(f"Try the follow-up: {short(ex['variant_change'], 70)}", key="use_variant",
                      use_container_width=True, on_click=queue,
                      args=({"message": ex["variant_change"]},))
        st.button("Start over", use_container_width=True, on_click=start_over)
    else:
        st.caption("Describe a system in the chat or pick an example. No AI available? Set the "
                   "facts yourself:")
        if st.button("Skip AI: fill facts manually", use_container_width=True):
            ss().messages = []
            start_manual(schema)

    cs = ss().chat_state
    if cs and cs.get("features"):
        current = cs["features"]["values"]
        pending = {q["feature"] for q in cs.get("pending_questions") or []}
        n_known = sum(1 for v in current.values() if v.get("value", "unknown") != "unknown")
        n_check = sum(1 for n, v in current.items()
                      if n in pending or v.get("confidence", 1.0) < LOW_CONFIDENCE)
        st.markdown("#### Facts")
        st.caption(f"{n_known} of {len(current)} known" +
                   (f" · **{n_check} to check**" if n_check else "") +
                   ". Correct anything that is wrong, then apply.")
        with st.form(f"facts_{ss().fgen}", border=False):
            chosen: dict[str, Any] = {}
            for group, feats in groups(schema).items():
                g_known = sum(1 for f in feats
                              if current.get(f["name"], {}).get("value", "unknown") != "unknown")
                g_flag = sum(1 for f in feats if f["name"] in pending or current.get(
                    f["name"], {}).get("confidence", 1.0) < LOW_CONFIDENCE)
                title = f"{GROUP_TITLE.get(group, group)} · {g_known}/{len(feats)}"
                if g_flag:
                    title += f" · {g_flag} to check"
                with st.expander(title, expanded=bool(g_flag)):
                    for f in feats:
                        fv = current.get(f["name"], {"value": "unknown"})
                        if f["name"] in pending:
                            st.markdown(":orange-background[**Open question**]")
                        chosen[f["name"]] = feature_input(
                            f, fv.get("value", "unknown"), f"fx{ss().fgen}__{f['name']}")
                        conf = float(fv.get("confidence", 1.0))
                        note = f"confidence {conf:.0%}"
                        if fv.get("evidence"):
                            note += f' · "{short(fv["evidence"], 80)}"'
                        st.caption(note)
            submitted = st.form_submit_button("Apply fact changes", type="primary",
                                              use_container_width=True)
        if submitted:
            edits = {n: v for n, v in chosen.items()
                     if v != current.get(n, {}).get("value", "unknown")}
            if edits:
                apply_fact_edits(edits, schema)
                st.rerun()

    for err in health.get("errors") or []:
        st.warning(err)
    st.write("")
    with st.expander("About this tool"):
        st.caption(DISCLAIMER)
        st.caption(SOURCE_NOTE)
        st.caption(f"Backend {health['status']} · extractor `{health['extractor']}` · "
                   f"{health['rules_count']} rules · legal text {health['provisions_version']}")

# ---- main ------------------------------------------------------------------------------------

# the landing page has its own slot, emptied explicitly as soon as the chat starts: otherwise
# its stale elements stay on screen (faded) until the API answers
landing_slot = st.empty()
if not ss().messages and ss().pending is None:
    with landing_slot.container():
        st.markdown(
            "<div class='hero'><div class='eyebrow'>EU AI Act · Regulation (EU) 2024/1689</div>"
            "<h1>Is your AI system prohibited, high-risk, or fine?</h1>"
            "<p>Describe your AI system in a few sentences and get its classification under the "
            "AI Act, with the exact legal text behind it. Then explore what-ifs in the chat.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='steps'>" + "".join(
                f"<div class='step'><div class='num'>{i}</div><b>{title}</b><span>{body}</span>"
                "</div>" for i, (title, body) in enumerate(STEPS, 1)) + "</div>",
            unsafe_allow_html=True,
        )
        if examples:
            st.markdown("<div class='section-title'>Start with an example</div>",
                        unsafe_allow_html=True)
            by_id = {e["id"]: e for e in examples}
            featured = [by_id[i] for i in FEATURED if i in by_id] or examples[:6]
            cols = st.columns(3)
            for n, ex in enumerate(featured):
                with cols[n % 3], st.container(border=True):
                    title = ex["title"] or ex["id"]
                    st.markdown(f"<div class='card-title' title='{html.escape(title)}'>"
                                f"{FEATURED.get(ex['id'], '🤖')} {title}</div>",
                                unsafe_allow_html=True)
                    st.markdown(f"<div class='card-desc'>{html.escape(ex['description'])}</div>",
                                unsafe_allow_html=True)
                    st.button("Analyse", key=f"card_{ex['id']}", on_click=queue,
                              args=({"message": ex["description"]},), help=ex["description"])
            with st.expander(f"All {len(examples)} examples"):
                labels = {f"{e['id']}: {e['title'] or short(e['description'], 40)}": e
                          for e in examples}
                pick = labels[st.selectbox("Example", list(labels), key="example_pick",
                                           label_visibility="collapsed")]
                st.caption(pick["description"])
                st.button("Use this example", key="use_example", on_click=queue,
                          args=({"message": pick["description"]},))
        st.markdown("<div class='section-title'>Or ask about the law</div>", unsafe_allow_html=True)
        qcols = st.columns(len(LAW_QUESTIONS))
        for col, q in zip(qcols, LAW_QUESTIONS, strict=True):
            col.button(q, key=f"lawq_{q}", on_click=queue, args=({"message": q},),
                       use_container_width=True)
        st.write("")
        st.caption(DISCLAIMER)
else:
    landing_slot.empty()
    st.markdown("<div class='topbar'>⚖️ AI Act Simulator<span>the language model reads, the "
                "rules engine decides</span></div>", unsafe_allow_html=True)
    for i, m in enumerate(ss().messages):
        with st.chat_message(m["role"]):
            if m["kind"] == "error":
                st.error(m["content"])
            else:
                st.markdown(m["content"])
            payload = m.get("payload")
            if payload and m["role"] == "assistant":
                if payload.get("intent") == "manual_edit":
                    if st.toggle("Show the outcome details", key=f"det_{i}"):
                        render_assessment(payload["assessment"], payload["explanations"],
                                          f"m{i}")
                else:
                    render_payload(payload, i)

# the queued action runs last: the chat above stays visible while the API works
if run_pending():
    st.rerun()
