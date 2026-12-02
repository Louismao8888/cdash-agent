"""NiceGUI renderers for the agent's events (see events.py) and the tools' structured display data.

Structured data comes from deterministic code and gets real components (tables, collapsible diffs, PR cards). The
model's Markdown goes through `segments` / `decorate_links` first, so whatever format a model picks, long code
blocks are collapsed and CDash / GitHub links become labelled chips. Markdown is rendered with NiceGUI's
sanitizer on, since PR descriptions and test output are external content.
"""

from __future__ import annotations

import re
from typing import Any, Protocol

from nicegui import ui

from events import Answer, Notice, ToolResult, ToolStart
import perfregress
from gui_i18n import t as tr
from repos import REPO_SPECS

CDASH = "https://my.cdash.org"
LONG_CODE_LINES = 8   # longer code blocks in the model's Markdown start collapsed

TOOL_ICONS = {
    "new_failures": "new_releases", "list_incidents": "list", "get_incident": "report", "get_transition": "timeline",
    "investigate": "travel_explore", "commit_range": "commit", "pr_details": "merge", "show_diff": "difference",
    "test_definition": "description", "remember": "bookmark_add", "recall": "bookmarks", "list_builds": "build",
    "get_build": "build", "build_triage": "construction", "get_configure_log": "settings", "find_tests": "search", "failure_summary": "summarize",
    "get_test": "science", "search_outputs": "manage_search", "slow_tests": "speed", "test_history": "history",
    "compare_with_date": "compare_arrows", "cdash_graphql": "api",
}
STATUS_STYLE = {   # incident status -> (icon, color); the label is gui_i18n "st_<status>"
    "open": ("error", "red"),
    "needs-human": ("help", "orange"),
    "explained": ("check_circle", "green"),
    "dismissed": ("do_not_disturb_on", "grey"),
}
CONFIDENCE_STYLE = {"high": ("verified", "green"), "medium": ("rule", "orange"), "low": ("help_outline", "red")}


class Actions(Protocol):
    """What cards can ask the page to do (implemented in gui.py)."""
    def open_incident(self, incident_id: str) -> Any: ...
    def investigate(self, incident_id: str, window: str = "tight") -> Any: ...
    def ask(self, question: str, code: bool = False) -> Any: ...
    def resolve(self, incident_id: str, text: str = "") -> Any: ...
    def dismiss(self, incident_id: str, reason: str = "") -> Any: ...
    def approve(self, action_id: int) -> Any: ...
    def reject(self, action_id: int) -> Any: ...


# ---- the model's Markdown --------------------------------------------------------------------------------------

FENCE = re.compile(r"^ {0,3}(```|~~~)\s*([\w+#.-]*)\s*$")


def segments(md: str) -> list[tuple[str, str, str]]:
    """Split Markdown into ("md", "", text) and ("code", language, code) parts. An unclosed fence runs to the end."""
    out: list[tuple[str, str, str]] = []
    buf: list[str] = []
    fence, lang = None, ""
    for line in md.splitlines():
        m = FENCE.match(line)
        if fence is None and m:
            if buf:
                out.append(("md", "", "\n".join(buf)))
            buf, fence, lang = [], m.group(1), m.group(2)
        elif fence is not None and line.strip() == fence:
            out.append(("code", lang, "\n".join(buf)))
            buf, fence = [], None
        else:
            buf.append(line)
    if buf or fence is not None:
        out.append(("code", lang, "\n".join(buf)) if fence is not None else ("md", "", "\n".join(buf)))
    return [s for s in out if s[0] == "code" or s[2].strip()]


LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)|(?<![(<\[\w])(https?://[^\s)<>\]]+)")


def link_label(url: str) -> str | None:
    """A short label with an emoji for CDash / GitHub urls, or None for other links."""
    if m := re.match(rf"{CDASH}/tests/(\d+)", url):
        return f"🧪 test {m.group(1)}"
    if m := re.match(rf"{CDASH}/builds/(\d+)", url):
        return f"🏗️ build {m.group(1)}"
    if m := re.match(r"https://github\.com/[\w.-]+/([\w.-]+)/pull/(\d+)", url):
        return f"🔀 {m.group(1)}#{m.group(2)}"
    if m := re.match(r"https://github\.com/[\w.-]+/([\w.-]+)/commit/([0-9a-f]{7,40})", url):
        return f"📌 {m.group(1)}@{m.group(2)[:9]}"
    return None


def decorate_links(md: str) -> str:
    """Bare CDash/GitHub urls become labelled links; existing links to them get the emoji prefix."""
    def sub(m: re.Match) -> str:
        if m.group(3):
            url = m.group(3).rstrip(".,;:")
            tail = m.group(3)[len(url):]
            label = link_label(url)
            return (f"[{label}]({url})" if label else f"[{url}]({url})") + tail
        text, url = m.group(1), m.group(2)
        label = link_label(url)
        if label and not text.startswith(label.split()[0]):
            text = f"{label.split()[0]} {text}"
        return f"[{text}]({url})"
    return LINK.sub(sub, md)


def evidence_link(ref: str) -> tuple[str, str | None, str | None]:
    """(label, url, incident id) for an evidence reference from final_answer, e.g. "pr:albany#1222"."""
    kind, _, rest = ref.partition(":")
    kind = kind.strip().lower()
    if kind == "incident":
        return f"🧾 {rest}", None, rest.strip()
    if kind == "test" and rest.strip().isdigit():
        return f"🧪 test {rest.strip()}", f"{CDASH}/tests/{rest.strip()}", None
    if kind == "build" and rest.strip().isdigit():
        return f"🏗️ build {rest.strip()}", f"{CDASH}/builds/{rest.strip()}", None
    if kind == "pr" and (m := re.match(r"\s*([\w.-]+)#(\d+)", rest)):
        spec = REPO_SPECS.get(m.group(1).lower())
        return f"🔀 {m.group(1)}#{m.group(2)}", (f"https://github.com/{spec.slug}/pull/{m.group(2)}" if spec else None), None
    if kind == "file" and (m := re.match(r"\s*([\w.-]+):(.+)", rest)):
        spec = REPO_SPECS.get(m.group(1).lower())
        path = m.group(2).strip()
        return (f"📄 {path.rsplit('/', 1)[-1]}",
                f"https://github.com/{spec.slug}/blob/{spec.branch}/{path}" if spec else None, None)
    # Models also invent their own forms, e.g. "investigate:I261007-151b58" or "show_diff:albany:<sha>:<path>".
    if m := INCIDENT_ID.search(ref):
        return f"🧾 {m.group(0)}", None, m.group(0)
    if "/" in ref:
        parts = [x for x in re.split(r"[:\s]+", ref) if x]
        path = next((x for x in reversed(parts) if "/" in x), "")
        spec = next((REPO_SPECS[x.lower()] for x in parts if x.lower() in REPO_SPECS), None)
        return (f"📄 {path.rsplit('/', 1)[-1]}",
                f"https://github.com/{spec.slug}/blob/{spec.branch}/{path}" if spec else None, None)
    return ref, None, None


INCIDENT_ID = re.compile(r"\bI\d{6}-[0-9a-f]{6}\b")


def markdown(md: str) -> None:
    """Render the model's Markdown: prose as sanitized Markdown, long code blocks collapsed."""
    for kind, lang, text in segments(md):
        if kind == "md":
            ui.markdown(decorate_links(text), extras=["tables", "fenced-code-blocks", "cuddled-lists", "code-friendly"]) \
                .classes("w-full answer-md")
        elif len(text.splitlines()) > LONG_CODE_LINES:
            with ui.expansion(tr("code_block", lang=" · " + lang if lang else "", n=len(text.splitlines())),
                              icon="code").classes("w-full code-exp"):
                ui.code(text, language=lang or None).classes("w-full")
        else:
            ui.code(text, language=lang or None).classes("w-full")


# ---- small pieces ----------------------------------------------------------------------------------------------

def status_badge(status: str | None) -> None:
    status = status or "open"
    icon, color = STATUS_STYLE.get(status, ("circle", "grey"))
    label = tr(f"st_{status}") if status in STATUS_STYLE else status
    with ui.row().classes("items-center gap-1 no-wrap"):
        ui.icon(icon, color=color).classes("text-base")
        ui.label(label).classes(f"text-xs text-{color}-8")


def link(text: str, url: str | None) -> None:
    if url:
        ui.link(text, url, new_tab=True).classes("text-primary no-underline hover:underline")
    else:
        ui.label(text)


def chip(text: str, icon: str | None = None, color: str = "grey-3", text_color: str = "grey-9",
         on_click=None, url: str | None = None) -> None:
    c = ui.chip(text, icon=icon, color=color, text_color=text_color).props("dense square")
    if url:
        c.on("click", lambda: ui.navigate.to(url, new_tab=True))
        c.props("clickable")
    elif on_click:
        c.on("click", on_click)
        c.props("clickable")


def short(sha: str | None) -> str:
    return sha[:11] if sha else "?"


def args_text(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "_raw") or args.get("_raw") or ""


# ---- tool steps ------------------------------------------------------------------------------------------------

class ToolStep:
    """One tool call in the "working" panel: a spinner while it runs, then a collapsible card with its result."""

    def __init__(self, e: ToolStart, actions: Actions):
        self.actions, self.start = actions, e
        with ui.row().classes("w-full items-start no-wrap gap-2 tool-step") as self.row:
            with ui.element("div").classes("pt-2") as self.state_box:
                ui.spinner(size="sm")
            with ui.expansion(f"{e.name}({args_text(e.args)})", icon=TOOL_ICONS.get(e.name, "build_circle")) \
                    .classes("w-full tool-exp").props("dense") as self.exp:
                self.body = ui.column().classes("w-full gap-2")

    def finish(self, r: ToolResult) -> None:
        self.state_box.clear()
        with self.state_box:
            if r.error:
                ui.icon("error", color="red").classes("text-lg")
            elif r.repeated:
                ui.icon("replay", color="grey").classes("text-lg").tooltip(tr("repeated"))
            else:
                ui.icon("check_circle", color="green").classes("text-lg")
        if r.repeated:
            self.exp.props(f'caption="{tr("repeated")}"')
        with self.body:
            render_display(r.display, r.text, self.actions)


def render_display(display: dict | None, text: str, actions: Actions) -> None:
    kind = (display or {}).get("kind")
    try:
        if kind == "incidents":
            incidents_view(display, actions)
        elif kind == "incident":
            incident_view(display["incident"], actions)
        elif kind == "investigation":
            investigation_view(display["evidence"], display.get("judgements") or [], actions)
        elif kind == "diff":
            diff_view(display)
        elif kind == "pr":
            pr_view(display)
        elif kind == "proposal":
            proposal_view(display, actions)
        else:
            raw_text(text)
            return
    except Exception as exc:  # a renderer bug must not hide the result
        ui.label(tr("render_failed", kind=kind, err=f"{type(exc).__name__}: {exc}")).classes("text-red text-xs")
        raw_text(text)
        return
    with ui.expansion(tr("raw_text"), icon="notes").classes("w-full text-grey-7").props("dense"):
        raw_text(text)


def raw_text(text: str) -> None:
    ui.code(text, language=None).classes("w-full raw-text")


# ---- cards for structured tool results -------------------------------------------------------------------------

def incidents_view(d: dict, actions: Actions) -> None:
    if d.get("counts"):
        c = d["counts"]
        with ui.row().classes("gap-2 items-center"):
            ui.label(f"{d.get('day')}:").classes("font-medium")
            chip(tr("n_failed", n=c.get("failed", 0)), "close", "red-1", "red-9")
            chip(tr("n_new", n=c.get("new", 0)), "new_releases", "orange-1", "orange-9")
            chip(tr("n_persistent", n=c.get("persistent", 0)), "repeat", "grey-3")
            chip(tr("n_fixed", n=c.get("fixed", 0)), "healing", "green-1", "green-9")
    items = d.get("items") or []
    if not items:
        ui.label(tr("no_incidents")).classes("text-grey-7")
        return
    for it in items:
        with ui.row().classes("w-full items-center no-wrap gap-3 incident-row cursor-pointer") \
                .on("click", lambda _, i=it["id"]: actions.open_incident(i)):
            status_badge(it.get("status"))
            ui.label(it["id"]).classes("font-mono text-sm")
            chip(it.get("kind") or "?", None, "blue-1", "blue-9")
            ui.label(f"{it.get('n_tests')} tests · {it.get('build')} @ {it.get('site')}").classes("text-sm text-grey-8 ellipsis")
            ui.space()
            if it.get("code_changed") is False:
                ui.icon("cloud_off", color="grey").tooltip(tr("no_code_change"))
    if d.get("more"):
        ui.label(tr("n_more", n=d["more"])).classes("text-xs text-grey-7")


def incident_view(inc: dict, actions: Actions) -> None:
    iid = inc["id"]
    with ui.row().classes("items-center gap-2"):
        status_badge(inc.get("status"))
        ui.label(iid).classes("font-mono font-medium")
        chip(inc.get("kind") or "?", None, "blue-1", "blue-9")
    ui.label(inc.get("title") or "").classes("text-sm")
    r = inc.get("ranges") or {}
    with ui.row().classes("gap-4 text-xs font-mono text-grey-8"):
        for name in ("albany", "trilinos"):
            if name in r:
                changed = r[name].get("from") != r[name].get("to")
                ui.label(f"{name} {short(r[name].get('from'))} → {short(r[name].get('to'))}"
                         + ("" if changed else tr("unchanged")))
    if inc.get("conclusion"):
        with ui.row().classes("items-start gap-1 no-wrap"):
            ui.icon("lightbulb", color="amber")
            ui.label(tr("conclusion_so_far", c=inc["conclusion"])).classes("text-sm")
    with ui.row().classes("gap-2"):
        ui.button(tr("btn_investigate"), icon="travel_explore", on_click=lambda: actions.investigate(iid)) \
            .props("flat dense")
        if (inc.get("perf") or {}).get("expanded"):
            ui.button(tr("btn_expanded"), icon="unfold_more",
                      on_click=lambda: actions.investigate(iid, window="expanded")).props("flat dense") \
                .tooltip(tr("tip_expanded", s=inc["perf"]["expanded"]["nights"][0], e=inc["perf"]["expanded"]["nights"][1]))
        ui.button(tr("btn_ask_why"), icon="psychology",
                  on_click=lambda: actions.ask(tr("ask_why_q", id=iid), code=True)).props("flat dense")
        ui.button(tr("btn_resolve"), icon="check", on_click=lambda: actions.resolve(iid)).props("flat dense color=green")
        ui.button(tr("btn_dismiss"), icon="do_not_disturb_on", on_click=lambda: actions.dismiss(iid)) \
            .props("flat dense color=grey")
    for t in (inc.get("transitions") or [])[:30]:
        transition_view(t)


def _pct(v) -> str:
    return "-" if v is None else f"{v:+.1f}%"


def _num(v) -> str:
    return "-" if v is None else f"{v:.4g}"


def perf_transition_view(t: dict) -> None:
    """One detector event of a perf incident: before/after medians, last good / first bad night, profile."""
    a = t["perf"]
    e = a["event"]
    site, _, name = t["key"][:3]
    caption = f"{site} · {e['label']} {e['direction']} · " + (tr("perf_measured", pct=_pct(a.get("pct")))
                                                              if a.get("ok") else tr("perf_not_aligned"))
    with ui.expansion(name, caption=caption, icon="speed").classes("w-full").props("dense"):
        if not a.get("ok"):
            ui.label("; ".join(a.get("gaps") or [])).classes("text-xs text-red-8")
            return
        with ui.row().classes("gap-2 items-center"):
            if a.get("agrees"):
                chip(tr("perf_confirmed"), "check", "green-1", "green-9")
            else:
                chip(tr("perf_not_confirmed"), "help", "orange-1", "orange-9")
            if not e["review"].get("reviewed"):
                chip(tr("perf_unreviewed"), "smart_toy", "grey-3")
            ui.label(tr("perf_window", s=e["window"]["start"], e=e["window"]["end"])).classes("text-xs text-grey-8")
        lp, ff, b, af = a["last_good"], a["first_bad"], a["before"], a["after"]
        with ui.row().classes("gap-4 text-xs"):
            with ui.column().classes("gap-0"):
                ui.label(tr("perf_last_good", day=lp["day"])).classes("text-green-8 font-medium")
                ui.label(f"{_num(lp['value'])} s · " + tr("perf_median", v=_num(b["median"]), n=b["n"]))
                ui.label(f"albany {short(lp.get('albany'))} · trilinos {short(lp.get('trilinos'))}").classes("font-mono")
            ui.icon("arrow_forward", color="grey")
            with ui.column().classes("gap-0"):
                ui.label(tr("perf_first_bad", day=ff["day"])).classes("text-red-8 font-medium")
                ui.label(f"{_num(ff['value'])} s · " + tr("perf_median", v=_num(af["median"]), n=af["n"]))
                ui.label(f"albany {short(ff.get('albany'))} · trilinos {short(ff.get('trilinos'))}").classes("font-mono")
        if "inferred" in (ff.get("commit_source") or ""):
            ui.label(ff["commit_source"]).classes("text-xs text-grey-7")
        st = a.get("step")
        if st:
            with ui.row().classes("items-center gap-1 no-wrap text-xs"):
                ui.icon("stairs", color="primary")
                ui.label(tr("perf_step", p=st["prev_night"], n=st["night"], pct=_pct(st["pct"]))
                         + (f" · albany {short(st['albany'][0])}→{short(st['albany'][1])} · trilinos "
                            f"{short(st['trilinos'][0])}→{short(st['trilinos'][1])}" if st["commits_changed"]
                            else tr("perf_step_no_commits"))).classes("font-mono")
        fs = a.get("failed_step")
        if fs:
            with ui.column().classes("gap-0 text-xs perf-failed-step"):
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.icon("stairs", color="deep-orange")
                    ui.label(tr("perf_failed_step", k=fs["n_failed_nights"], p=fs["prev_night"],
                                pv=_num(fs["prev_value"]), n=fs["night"], v=_num(fs["value"]),
                                m=_num(fs["failed_after"]["median"]))).classes("font-medium")
                ui.label(f"albany {short(fs['albany'][0])}→{short(fs['albany'][1])} · trilinos "
                         f"{short(fs['trilinos'][0])}→{short(fs['trilinos'][1])}"
                         + ("" if perfregress.locates(fs) else tr("perf_failed_step_unused"))).classes("font-mono")
        rows = [{"timer": p["timer"], "before": _num(p["before"]), "after": _num(p["after"]), "pct": _pct(p["pct"])}
                for p in a.get("profile") or []]
        if rows:
            cols = [{"name": k, "label": tr(f"col_{k}"), "field": k, "align": "left"}
                    for k in ("timer", "before", "after", "pct")]
            ui.table(columns=cols, rows=rows).props("dense flat").classes("w-full text-xs")


def transition_view(t: dict) -> None:
    if t.get("perf"):
        perf_transition_view(t)
        return
    lp, ff = t["last_pass"], t["first_fail"]
    site, build, test = t["key"][:3]
    with ui.expansion(test, caption=f"{site} / {build}", icon="science").classes("w-full").props("dense"):
        with ui.row().classes("gap-4 text-xs"):
            with ui.column().classes("gap-0"):
                ui.label(tr("last_pass", day=lp["day"])).classes("text-green-8 font-medium")
                link(f"🧪 test {lp['test_id']}", f"{CDASH}/tests/{lp['test_id']}")
                ui.label(f"albany {short(lp.get('albany'))} · trilinos {short(lp.get('trilinos'))}").classes("font-mono")
            ui.icon("arrow_forward", color="grey")
            with ui.column().classes("gap-0"):
                ui.label(tr("first_fail", day=ff["day"])).classes("text-red-8 font-medium")
                link(f"🧪 test {ff['test_id']}", f"{CDASH}/tests/{ff['test_id']}")
                ui.label(f"albany {short(ff.get('albany'))} · trilinos {short(ff.get('trilinos'))}").classes("font-mono")
        prev = {str(k): v for k, v in (t.get("previous_values") or {}).items()}
        names = {str(k): v.get("name") for k, v in (ff.get("responses") or {}).items()}
        rows = []
        for c in ff.get("comparisons") or []:
            key = str(c.get("response"))
            p = prev.get(key) if c.get("kind") == "response" else None
            rows.append({"label": c["label"] + (f" ({names[key]})" if names.get(key) else ""),
                         "computed": c.get("computed_text"), "expected": c.get("expected_text"),
                         "abs": f"{c.get('abs_excess', 0):.3g}× tol", "rel": f"{c.get('rel_excess', 0):.3g}× tol",
                         "last": (p or {}).get("text") or "-"})
        if rows:
            cols = [{"name": k, "label": tr(f"col_{c}"), "field": k, "align": "left"} for k, c in
                    [("label", "cmp"), ("computed", "computed"), ("expected", "expected"), ("abs", "abs"),
                     ("rel", "rel"), ("last", "last")]]
            ui.table(columns=cols, rows=rows).props("dense flat").classes("w-full text-xs")
        if t.get("kind") != "numerical" and ff.get("evidence"):
            raw_text(str(ff["evidence"]))
        st = t.get("stability") or {}
        if st.get("statuses"):
            ui.label(tr("later_days", s=", ".join(st["statuses"]) + (f"; {st['inference']}" if st.get("inference") else ""))) \
                .classes("text-xs text-grey-8")


def investigation_view(ev: dict, judgements: list[dict], actions: Actions) -> None:
    with ui.row().classes("items-center gap-2"):
        ui.icon("travel_explore", color="primary")
        ui.label(tr("card_investigate", id=ev["incident"])).classes("font-medium")
        chip(tr("open_incident"), "open_in_new", on_click=lambda: actions.open_incident(ev["incident"]))
    with ui.column().classes("gap-1 w-full"):
        for s in ev.get("summary") or []:
            warn = "WARNING" in s or "cannot" in s
            with ui.row().classes("items-start gap-1 no-wrap"):
                ui.icon("warning" if warn else "fact_check", color="orange" if warn else "grey").classes("text-base mt-0.5")
                ui.label(s).classes("text-sm")
    for name in ("albany", "trilinos"):
        r = (ev.get("code") or {}).get(name) or {}
        if r.get("status") != "changed":
            continue
        ui.label(tr("ranked_prs", repo=name, range=f"{short(r.get('from'))}..{short(r.get('to'))}",
                    n=r.get("n_commits"))).classes("text-sm font-medium mt-2")
        for u in r.get("units", [])[:8]:
            pr_unit_card(name, r.get("slug"), u)
    config = ev.get("config") or []
    if config:
        ui.label(tr("applies_q")).classes("text-sm font-medium mt-2")
        rows = [{"param": c["param"], "how": c["how"],
                 "values": c["values"] if isinstance(c["values"], str) else
                 "; ".join(f"{k}: {v}" for k, v in c["values"].items())} for c in config]
        ui.table(columns=[{"name": "param", "label": tr("col_param"), "field": "param", "align": "left"},
                          {"name": "how", "label": tr("col_how"), "field": "how", "align": "left"},
                          {"name": "values", "label": tr("col_values"), "field": "values", "align": "left"}],
                 rows=rows).props("dense flat wrap-cells").classes("w-full text-xs")
    if judgements:
        judgements_view(judgements)


def pr_unit_card(repo: str, slug: str | None, u: dict) -> None:
    s = u.get("signals") or {}
    with ui.card().classes("w-full p-2 gap-1").props("flat bordered"):
        with ui.row().classes("items-center gap-2 no-wrap w-full"):
            ui.badge(str(u.get("score")), color="primary").tooltip(tr("score_tip"))
            if u.get("pr"):
                link(f"🔀 {repo}#{u['pr']}", u.get("url") or (f"https://github.com/{slug}/pull/{u['pr']}" if slug else None))
            else:
                ui.label(tr("no_pr")).classes("text-grey-7")
            ui.label(u.get("title") or "").classes("text-sm ellipsis")
        with ui.row().classes("gap-1"):
            pos = u.get("window_position")       # perf incidents, expanded window (perfregress._mark_positions)
            if pos == "after":
                chip(tr("pos_after"), "schedule", "grey-4", "grey-9")
            elif pos == "before":
                chip(tr("pos_before"), "history", "grey-3")
            if s.get("changes_test_values"):
                chip(tr("sig_test_values", n=len(s["changes_test_values"])), "tune", "purple-1", "purple-9")
            m = s.get("matches_build_errors") or {}
            if m.get("files") or m.get("identifiers"):
                chip(tr("sig_build_errors"), "build", "red-1", "red-9")
            if s.get("area_files"):
                chip(tr("sig_area", n=s["area_files"]), "my_location", "orange-1", "orange-9")
            if s.get("packages"):
                chip("packages " + ", ".join(s["packages"][:4]), "inventory_2")
            if "enabled" in s:
                chip(tr("sig_enabled", p=", ".join(s["enabled"]) or tr("none")), "power" if s["enabled"] else "power_off")
            chip(tr("sig_source", a=s.get("source_files", 0), b=s.get("n_files", 0)), "description")
            for k in (s.get("keywords") or [])[:5]:
                chip(k, "label", "blue-1", "blue-9")
        if u.get("body"):
            with ui.expansion(tr("pr_description"), icon="subject").classes("w-full").props("dense"):
                ui.markdown(u["body"]).classes("text-sm")
        files = u.get("files") or []
        if files:
            with ui.expansion(tr("changed_files", n=u.get("n_files", len(files))), icon="folder").classes("w-full").props("dense"):
                for st, p in files:
                    ui.label(f"{st} {p}").classes("font-mono text-xs")
        dx = u.get("diff_excerpt") or {}
        if dx.get("text"):
            with ui.expansion(tr("diff_excerpt", n=len(dx.get("files", [])), range=dx.get("range")),
                              icon="difference").classes("w-full code-exp").props("dense"):
                ui.code(dx["text"], language="diff").classes("w-full")


def judgements_view(judgements: list[dict]) -> None:
    with ui.expansion(tr("judgements", n=len(judgements)), icon="smart_toy").classes("w-full") \
            .props("dense"):
        ui.label(tr("judgements_note")).classes("text-xs text-grey-7")
        for j in judgements:
            jd = j.get("judgement") or {}
            with ui.row().classes("items-start gap-2 no-wrap"):
                ui.label(f"{j['repo']}#{j['pr']}").classes("font-mono text-xs")
                if "error" in jd:
                    ui.label(tr("judge_failed", e=jd["error"])).classes("text-xs text-red")
                    continue
                rel = str(jd.get("relevance"))
                chip(f"relevance {rel}", None, {"high": "red-1", "medium": "orange-1"}.get(rel, "grey-3"))
                if jd.get("intended_numerical_change"):
                    chip(tr("intended_change"), "tune", "purple-1", "purple-9")
                ui.label(jd.get("mechanism") or "").classes("text-xs")


def split_diff(text: str) -> list[tuple[str, str]]:
    """[(path, diff text of that file)] from a unified git diff."""
    parts: list[tuple[str, str]] = []
    for chunk in re.split(r"(?m)^(?=diff --git )", text):
        if not chunk.strip():
            continue
        m = re.match(r"diff --git a/(\S+) b/(\S+)", chunk)
        parts.append((m.group(2) if m else "(diff)", chunk))
    return parts


def diff_view(d: dict) -> None:
    with ui.row().classes("items-center gap-2"):
        ui.icon("difference", color="primary")
        ui.label(f"{d['slug']} {short(d['base'])}..{short(d['head'])}").classes("font-mono text-sm")
        if d.get("path"):
            chip(d["path"].rsplit("/", 1)[-1], "filter_alt")
    if d.get("note"):
        ui.label(d["note"]).classes("text-xs text-grey-7")
    files = split_diff(d.get("diff") or "")
    for path, chunk in files[:40]:
        lines = chunk.splitlines()
        add = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
        rem = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
        with ui.expansion(path, caption=f"+{add} −{rem}", icon="description", value=len(files) == 1 and add + rem < 40) \
                .classes("w-full code-exp").props("dense"):
            ui.code(chunk, language="diff").classes("w-full")
    if len(files) > 40:
        ui.label(tr("n_more_files", n=len(files) - 40)).classes("text-xs text-grey-7")


def pr_view(d: dict) -> None:
    pr = d["pr"]
    with ui.row().classes("items-center gap-2 no-wrap"):
        link(f"🔀 {d['repo']}#{pr['number']}", pr.get("url"))
        ui.label(pr.get("title") or "").classes("font-medium ellipsis")
    with ui.row().classes("gap-1"):
        chip(pr.get("state") or "?", "merge")
        chip(f"by {pr.get('author')}", "person")
        chip(f"+{pr.get('additions')} −{pr.get('deletions')} · {pr.get('changed_files')} files", "description")
        for lb in pr.get("labels") or []:
            chip(lb, "label", "blue-1", "blue-9")
    if pr.get("body"):
        with ui.expansion(tr("description"), icon="subject").classes("w-full").props("dense"):
            ui.markdown(pr["body"][:6000]).classes("text-sm")
    if pr.get("files"):
        with ui.expansion(tr("files_n", n=len(pr["files"])), icon="folder").classes("w-full").props("dense"):
            for f in pr["files"][:200]:
                ui.label(f"{f['status']:8} +{f['additions']}/-{f['deletions']} {f['path']}").classes("font-mono text-xs")


def proposal_view(d: dict, actions: Actions) -> None:
    with ui.row().classes("items-center gap-2"):
        ui.icon("pending_actions", color="orange")
        ui.label(tr("proposal_title", id=d["id"], tool=d["tool"])).classes("font-medium")
    raw_text(d.get("preview") or "")
    with ui.row():
        ui.button(tr("approve"), icon="check", on_click=lambda: actions.approve(d["id"])).props("dense color=green")
        ui.button(tr("reject"), icon="close", on_click=lambda: actions.reject(d["id"])).props("dense flat color=red")


# ---- the answer ------------------------------------------------------------------------------------------------

def notice_view(n: Notice) -> None:
    with ui.row().classes("items-center gap-1 no-wrap text-xs"):
        ui.icon("warning" if n.level == "warning" else "info", color="orange" if n.level == "warning" else "grey")
        ui.label(n.text)


def answer_view(a: Answer, actions: Actions) -> None:
    f = a.final
    if f and (f.summary or f.cause):
        icon, color = CONFIDENCE_STYLE.get(f.confidence or "", ("lightbulb", "primary"))
        with ui.card().classes("w-full conclusion-card gap-2").props("flat bordered"):
            with ui.row().classes("items-center gap-2 no-wrap w-full"):
                ui.icon(icon, color=color).classes("text-2xl")
                ui.label(f.summary or tr("conclusion")).classes("text-base font-medium")
                ui.space()
                if f.confidence:
                    chip(tr("confidence", c=tr(f"conf_{f.confidence}")), None, f"{color}-1",
                         f"{color}-9")
            if f.cause:
                with ui.row().classes("items-start gap-1 no-wrap"):
                    ui.icon("psychology", color="grey").classes("mt-0.5")
                    ui.markdown(decorate_links(tr("proposed_cause", c=f.cause))).classes("text-sm")
            if f.human_decision:
                with ui.row().classes("items-start gap-1 no-wrap human-box w-full p-2"):
                    ui.icon("gavel", color="orange").classes("mt-0.5")
                    ui.markdown(decorate_links(tr("human_decides", c=f.human_decision))).classes("text-sm")
            if f.evidence:
                with ui.row().classes("gap-1 items-center"):
                    ui.label(tr("evidence")).classes("text-xs text-grey-7")
                    for ref in f.evidence[:20]:
                        label, url, iid = evidence_link(ref)
                        chip(label, None, url=url, on_click=(lambda _, i=iid: actions.open_incident(i)) if iid else None)
            if f.incident_id:
                with ui.row().classes("gap-2"):
                    iid = f.incident_id
                    ui.button(tr("btn_confirm_this"), icon="check",
                              on_click=lambda: actions.resolve(iid, f.cause or "")).props("dense color=green")
                    ui.button(tr("btn_view_incident"), icon="open_in_new",
                              on_click=lambda: actions.open_incident(iid)).props("dense flat")
                    ui.button(tr("btn_dismiss"), icon="do_not_disturb_on",
                              on_click=lambda: actions.dismiss(iid)).props("dense flat color=grey")
    markdown(a.text)
    if a.recorded:
        with ui.row().classes("items-center gap-1 text-xs text-grey-7"):
            ui.icon("save")
            ui.label(a.recorded)
    if a.code_mode:
        if a.code_reads:
            with ui.row().classes("gap-1 items-center"):
                ui.icon("code", color="green")
                ui.label(tr("code_read")).classes("text-xs text-grey-7")
                for r in a.code_reads:
                    chip(r.strip(), "difference", "green-1", "green-9")
        elif a.code_relevant:
            with ui.row().classes("items-center gap-1 no-wrap human-box w-full p-2"):
                ui.icon("warning", color="orange")
                ui.label(tr("no_code_read")).classes("text-sm")
        else:
            with ui.row().classes("items-center gap-1 text-xs text-grey-7"):
                ui.icon("info")
                ui.label(tr("no_code_needed"))
    if a.judgements:
        judgements_view(a.judgements)
