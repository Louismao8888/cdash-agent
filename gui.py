"""Web GUI for the triage agent (NiceGUI), on top of the same Agent as the REPL.

    .venv/bin/python gui.py --date 2026-10-07                # http://127.0.0.1:8080
    .venv/bin/python gui.py --date 2026-10-07 --offline --port 8090

Questions go to the model; while it works, each tool call appears as a step (events.ToolStart / ToolResult) and
the answer is rendered from final_answer's fields. Incidents, investigations, resolve/dismiss and approvals are
deterministic and run without the model, like the REPL commands marked *. One agent (one conversation) is shared
by all browser tabs; the server only listens on localhost by default.

The transcript (questions with their events, and the deterministic cards) is kept on the server, so a reload or a
language switch (English / 中文, saved in .nicegui/) re-renders it instead of losing it.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from nicegui import app, run, ui

import gui_i18n
import gui_render as gr
from agent import (Agent, add_common_args, cost_report, describe_error, describe_spec, free_quota, load_dotenv,
                   make_router, missing_keys, model_menu, parse_date, switch_prompt)
from llm import MissingKey, parse_model_ref
from events import Answer, Notice, ToolResult, ToolStart
from gui_i18n import t as tr
from history import DayStore
from perfdata import PerfData
from repos import Repos
from store import Store

CSS = """
.answer-md table { border-collapse: collapse; font-size: 0.85rem; display: block; overflow-x: auto; }
.answer-md th, .answer-md td { border: 1px solid #ddd; padding: 2px 8px; }
.answer-md pre { white-space: pre-wrap; }
.answer-md h1 { font-size: 1.35rem; line-height: 1.3; margin: 0.6rem 0 0.4rem; }
.answer-md h2 { font-size: 1.15rem; line-height: 1.3; margin: 0.5rem 0 0.3rem; }
.answer-md h3, .answer-md h4 { font-size: 1rem; margin: 0.4rem 0 0.2rem; }
.cost-report { font-size: 0.75rem; white-space: pre; overflow-x: auto; }
.tool-exp .q-item { min-height: 32px; padding: 0 4px; }
.tool-exp .q-item__label { font-family: ui-monospace, monospace; font-size: 0.8rem; }
.code-exp .q-item__label { font-family: ui-monospace, monospace; font-size: 0.8rem; }
.raw-text { max-height: 360px; overflow: auto; font-size: 0.75rem; }
.nicegui-code { max-height: 520px; overflow: auto; }
.incident-row { padding: 2px 6px; border-radius: 6px; }
.incident-row:hover { background: rgba(0,0,0,0.05); }
.human-box { background: #fff7e6; border-radius: 6px; }
.body--dark .human-box { background: #3a2f1a; }
.user-bubble { background: #e8f0fe; border-radius: 12px; }
.q-btn { text-transform: none; }
.q-footer .q-card { color: #333; }
.body--dark .q-footer .q-card { color: #eee; }
.body--dark .user-bubble { background: #233; }
"""


class Shared:
    """State shared by all tabs: the agent, the transcript, and whether a question is being answered."""

    def __init__(self, agent: Agent, api_key: str | None, lookback: int):
        self.agent, self.api_key, self.lookback = agent, api_key, lookback
        # {"type": "card", "title": (key, kwargs), "icon", "display", "text"} or
        # {"type": "turn", "question", "code", "events": [...], "error": str | None, "done": bool}
        self.log: list[dict] = []
        self.busy = False


class TurnView:
    """One question with its tool steps and answer; built live from events, or again from the transcript."""

    def __init__(self, page: "Page", entry: dict):
        self.page = page
        with page.chat:
            with ui.row().classes("w-full justify-end"):
                with ui.column().classes("user-bubble px-4 py-2 max-w-3xl gap-0"):
                    if entry["code"]:
                        ui.label("</> code mode").classes("text-xs text-grey-7")
                    ui.label(entry["question"]).classes("whitespace-pre-wrap")
            self.turn = ui.column().classes("w-full gap-2")
        with self.turn:
            self.exp = ui.expansion(tr("working"), icon="construction", value=True).classes("w-full").props("dense")
            with self.exp:
                self.steps = ui.column().classes("w-full gap-0")
        self.cards: dict[str, gr.ToolStep] = {}
        self.n_tools = 0

    def add(self, e) -> None:
        if isinstance(e, ToolStart):
            self.n_tools += 1
            with self.steps:
                self.cards[e.call_id] = gr.ToolStep(e, self.page)
        elif isinstance(e, ToolResult) and e.call_id in self.cards:
            self.cards[e.call_id].finish(e)
        elif isinstance(e, Notice):
            with self.steps:
                gr.notice_view(e)
        elif isinstance(e, Answer):
            with self.turn:
                with ui.card().classes("w-full gap-2").props("flat"):
                    gr.answer_view(e, self.page)

    def finish(self, error: str | None) -> None:
        if error:
            with self.turn:
                with ui.row().classes("human-box w-full p-2 items-start gap-2 no-wrap"):
                    ui.icon("error", color="red")
                    ui.label(error).classes("whitespace-pre-wrap text-sm")
        self.exp.text = tr("steps_n", n=self.n_tools) if self.n_tools else tr("steps_none")
        self.exp.value = False


class Page:
    """One browser tab. All of them drive the same Agent and show the same transcript."""

    def __init__(self, shared: Shared):
        self.shared = shared
        self.agent, self.api_key, self.lookback = shared.agent, shared.api_key, shared.lookback
        self.router, self.store = self.agent.router, self.agent.store
        gui_i18n.LANG = app.storage.general.get("lang", "en")
        self.build()
        for entry in shared.log:
            self.replay(entry)

    # ---- layout --------------------------------------------------------------------------------------------

    def build(self) -> None:
        ui.add_css(CSS)
        ui.page_title(tr("page_title"))
        dark = ui.dark_mode()
        with ui.header().classes("items-center gap-3 py-1"):
            ui.button(icon="menu", on_click=lambda: self.drawer.toggle()).props("flat round color=white dense")
            ui.label(tr("title")).classes("text-lg font-medium")
            self.date_input = ui.input(value=self.agent.day.isoformat()).props("dense dark borderless") \
                .classes("w-28").on("keydown.enter", lambda: self.set_day())
            ui.button(icon="event", on_click=lambda: self.set_day()).props("flat round color=white dense") \
                .tooltip(tr("tip_date"))
            ui.button(icon="refresh", on_click=lambda: self.set_day(refresh=True)) \
                .props("flat round color=white dense").tooltip(tr("tip_refresh"))
            ui.space()
            # Human in the loop: the user picks the orchestrator model; a paid one needs a confirmation.
            self.model_select = ui.select(self.model_options(), value=self.router.spec("orchestrator").ref,
                                          with_input=True, new_value_mode="add-unique",
                                          on_change=lambda e: self.change_model(e.value)) \
                .props("dense dark borderless options-dense").classes("w-72 text-xs")
            self.model_select.tooltip(tr("tip_model"))
            self.usage = ui.label().classes("text-xs opacity-80")
            with self.usage:
                self.usage_tip = ui.tooltip("no LLM calls")
            self.show_usage(None)
            ui.button(icon="payments", on_click=self.show_costs).props("flat round color=white dense") \
                .tooltip(tr("tip_costs"))
            ui.button(tr("lang_button"), on_click=self.toggle_lang).props("flat dense color=white no-caps") \
                .tooltip(tr("tip_lang"))
            ui.button(icon="dark_mode", on_click=dark.toggle).props("flat round color=white dense") \
                .tooltip(tr("tip_dark"))
            ui.button(icon="restart_alt", on_click=self.reset).props("flat round color=white dense") \
                .tooltip(tr("tip_reset"))

        with ui.left_drawer(value=True).classes("gap-2 p-3").props("width=330 bordered") as self.drawer:
            ui.button(tr("new_failures_btn"), icon="new_releases", on_click=self.new_failures) \
                .props("unelevated").classes("w-full")
            ui.button(tr("perf_btn"), icon="speed", on_click=self.perf_regressions) \
                .props("outline").classes("w-full").tooltip(tr("perf_tip"))
            with ui.row().classes("w-full items-center"):
                ui.label("Incidents").classes("font-medium")
                ui.space()
                self.status = ui.select({s: tr(f"st_{s}") if s != "all" else "all"
                                         for s in ("all", "open", "needs-human", "explained", "dismissed")},
                                        value="all", on_change=lambda: self.incident_list.refresh()) \
                    .props("dense borderless")
            self.incident_list()
            ui.separator()
            self.pending_list()

        self.chat = ui.column().classes("w-full max-w-5xl mx-auto gap-4 pb-40")
        with self.chat:
            if missing_keys(self.router):
                with ui.row().classes("human-box w-full p-2 items-center gap-2"):
                    ui.icon("key_off", color="orange")
                    ui.label(tr("no_key", keys=", ".join(missing_keys(self.router))))
            else:
                ui.label(tr("intro")).classes("text-grey-7 text-sm")

        with ui.footer().classes("bg-transparent py-2"):
            with ui.card().classes("w-full max-w-5xl mx-auto p-2"):
                with ui.row().classes("w-full items-end no-wrap gap-2"):
                    self.input = ui.textarea(placeholder=tr("placeholder")) \
                        .props("autogrow dense borderless").classes("w-full") \
                        .on("keydown.enter.exact.prevent", lambda: self.send())
                    self.code = ui.switch(tr("code_switch")).classes("shrink-0 whitespace-nowrap") \
                        .tooltip(tr("code_tip"))
                    self.send_btn = ui.button(icon="send", on_click=lambda: self.send()).props("round unelevated")
                    if self.shared.busy:
                        self.send_btn.props("loading")

    @ui.refreshable_method
    def incident_list(self) -> None:
        rows = self.store.incidents(self.status.value, 60)
        if not rows:
            ui.label(tr("no_incidents_sidebar")).classes("text-xs text-grey-7")
        with ui.column().classes("w-full gap-0"):
            for r in rows:
                with ui.row().classes("w-full items-center no-wrap gap-2 incident-row cursor-pointer") \
                        .on("click", lambda _, i=r["id"]: self.open_incident(i)):
                    gr.status_badge(r["status"])
                    with ui.column().classes("gap-0 min-w-0"):
                        ui.label(r["id"]).classes("font-mono text-xs")
                        ui.label(f"{r['n_tests']} {r['kind']} · {r['site']}").classes("text-xs text-grey-7 ellipsis")

    @ui.refreshable_method
    def pending_list(self) -> None:
        acts = self.store.pending()
        if acts:
            ui.label(tr("pending_n", n=len(acts))).classes("font-medium")
            for a in acts:
                self.pending_button(a)

    def pending_button(self, a: dict) -> None:
        ui.button(f"#{a['id']} {a['tool']}", icon="pending_actions",
                  on_click=lambda: self.add_card(("pending_title", {"id": a["id"]}), "pending_actions",
                                                 {**a, "kind": "proposal"}, a.get("preview") or "")) \
            .props("flat dense align=left").classes("w-full")

    def toggle_lang(self) -> None:
        app.storage.general["lang"] = "zh" if gui_i18n.LANG == "en" else "en"
        ui.navigate.reload()

    # ---- the transcript ------------------------------------------------------------------------------------

    def replay(self, entry: dict) -> None:
        if entry["type"] == "card":
            self.card_view(entry)
            return
        view = TurnView(self, entry)
        for e in entry["events"]:
            view.add(e)
        if entry["done"]:
            view.finish(entry["error"])
        else:
            with view.turn:
                ui.label(tr("still_running")).classes("text-xs text-grey-7")

    def card_view(self, entry: dict) -> None:
        key, kwargs = entry["title"]
        with self.chat:
            with ui.card().classes("w-full gap-2").props("flat bordered"):
                with ui.row().classes("items-center gap-2 text-grey-8"):
                    ui.icon(entry["icon"])
                    ui.label(tr(key, **kwargs)).classes("text-sm font-medium")
                    ui.label(tr("deterministic")).classes("text-xs text-grey-6")
                gr.render_display(entry["display"], entry["text"], self)

    def add_card(self, title: tuple[str, dict], icon: str, display: dict | None, text: str) -> None:
        entry = {"type": "card", "title": title, "icon": icon, "display": display, "text": text}
        self.shared.log.append(entry)
        self.card_view(entry)
        self.scroll()

    # ---- deterministic cards (no LLM) ----------------------------------------------------------------------

    async def run_tool_card(self, title: tuple[str, dict], icon: str, tool: str, **kwargs) -> None:
        """Run a tool directly (as the REPL commands do) and show its structured result."""
        with self.chat:
            spinner = ui.spinner(size="lg")
        self.scroll()
        state = self.agent.state

        def work():
            state.pop("display", None)
            text = self.agent.tools[tool].fn(**kwargs)
            return text, state.pop("display", None)
        try:
            text, display = await run.io_bound(work)
        except Exception as exc:
            ui.notify(tr("tool_failed", tool=tool, err=f"{type(exc).__name__}: {exc}"), type="negative",
                      multi_line=True)
            return
        finally:
            spinner.delete()
        self.add_card(title, icon, display, text)
        self.incident_list.refresh()

    async def new_failures(self) -> None:
        d = self.agent.day.isoformat()
        await self.run_tool_card(("card_new_failures", {"day": d}), "new_releases", "new_failures", day=d,
                                 lookback_days=self.lookback, limit=40)

    async def perf_regressions(self) -> None:
        await self.run_tool_card(("card_perf", {}), "speed", "perf_regressions", limit=25)

    async def open_incident(self, incident_id: str) -> None:
        await self.run_tool_card(("card_incident", {"id": incident_id}), "report", "get_incident",
                                 incident_id=incident_id, max_tests=30)

    async def investigate(self, incident_id: str, window: str = "tight") -> None:
        title = ("card_investigate_expanded" if window == "expanded" else "card_investigate", {"id": incident_id})
        await self.run_tool_card(title, "travel_explore", "investigate", incident_id=incident_id, window=window)

    def resolve(self, incident_id: str, text: str = "") -> None:
        ui.notify(self.agent.resolve(incident_id, text), type="positive")
        self.incident_list.refresh()

    async def dismiss(self, incident_id: str, reason: str = "") -> None:
        with ui.dialog() as dialog, ui.card():
            ui.label(tr("dismiss_title", id=incident_id))
            why = ui.input(tr("reason"), value=reason).classes("w-80")
            with ui.row():
                ui.button(tr("btn_dismiss"), on_click=lambda: dialog.submit(why.value or "dismissed by user"))
                ui.button(tr("cancel"), on_click=lambda: dialog.submit(None)).props("flat")
        r = await dialog
        if r is not None:
            ui.notify(self.agent.dismiss(incident_id, r))
            self.incident_list.refresh()

    def model_options(self) -> dict[str, str]:
        opts = {}
        for ref, has_key in model_menu():
            opts[ref] = ("" if has_key else "🔒 ") + ref + (" · free" if ref.endswith(":free") else "")
        current = self.router.spec("orchestrator").ref
        opts.setdefault(current, current)
        return opts

    async def change_model(self, ref: str | None) -> None:
        current = self.router.spec("orchestrator").ref
        if not ref or ref == current:
            return
        if self.shared.busy:
            ui.notify(tr("busy"), type="warning")
            self.model_select.set_value(current)
            return
        try:
            new = parse_model_ref(ref)
        except ValueError as exc:
            ui.notify(str(exc), type="negative")
            self.model_select.set_value(current)
            return
        question = switch_prompt(self.router, "orchestrator", new)
        if question:
            with ui.dialog() as dialog, ui.card().classes("max-w-lg"):
                ui.label(tr("switch_title")).classes("font-medium")
                ui.label(question).classes("text-sm")
                with ui.row():
                    ui.button(tr("switch_ok"), on_click=lambda: dialog.submit(True)).props("unelevated")
                    ui.button(tr("cancel"), on_click=lambda: dialog.submit(False)).props("flat")
            if not await dialog:
                self.model_select.set_value(current)
                return
        try:
            self.router.set_model("orchestrator", new)
        except MissingKey as exc:
            ui.notify(str(exc), type="negative")
            self.model_select.set_value(current)
            return
        ui.notify(tr("switched", model=describe_spec(new)))

    def approve(self, action_id: int) -> None:
        ui.notify(self.agent.approve(action_id), multi_line=True)
        self.pending_list.refresh()

    def reject(self, action_id: int) -> None:
        self.store.decide_action(action_id, "rejected", reason="rejected in the GUI")
        ui.notify(tr("rejected", id=action_id))
        self.pending_list.refresh()

    async def set_day(self, refresh: bool = False) -> None:
        try:
            d = parse_date(self.date_input.value.strip())
        except ValueError:
            ui.notify(tr("date_format"), type="warning")
            return
        n = ui.notification(tr("loading_day", day=d), spinner=True, timeout=None)
        try:
            await run.io_bound(self.agent.set_day, d, refresh)
        except Exception as exc:
            ui.notify(tr("load_failed", day=d, err=exc), type="negative")
            return
        finally:
            n.dismiss()
        self.date_input.value = d.isoformat()
        ui.notify(tr("day_now", day=d))

    def reset(self) -> None:
        if self.shared.busy:
            ui.notify(tr("busy"), type="warning")
            return
        self.agent.messages = []
        self.agent.memory.summary = ""
        self.shared.log.clear()
        self.chat.clear()
        ui.notify(tr("cleared"))

    # ---- questions to the model ----------------------------------------------------------------------------

    async def send(self) -> None:
        q = (self.input.value or "").strip()
        if q:
            self.input.value = ""
            await self.ask(q, self.code.value)

    async def ask(self, question: str, code: bool = False) -> None:
        shared = self.shared
        if shared.busy:
            ui.notify(tr("busy"), type="warning")
            return
        missing = missing_keys(self.router)
        if missing:
            ui.notify(tr("no_key_short", keys=", ".join(missing)), type="negative")
            return
        shared.busy = True
        self.send_btn.props("loading")
        entry = {"type": "turn", "question": question, "code": code, "events": [], "error": None, "done": False}
        shared.log.append(entry)
        view = TurnView(self, entry)
        self.scroll()

        # The transcript entry is updated on the event loop as events arrive, independently of this tab, so a
        # reload (or a language switch) during the question still shows every step afterwards.
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        done = object()

        def deliver(e) -> None:
            if e is not done:
                entry["events"].append(e)
            queue.put_nowait(e)

        def work():
            try:
                self.agent.ask(question, require_code=code, on_event=lambda e: loop.call_soon_threadsafe(deliver, e))
            except Exception as exc:
                entry["error"] = describe_error(exc, self.api_key, self.router.last_provider
                                                or self.router.spec("orchestrator").provider)
            finally:
                entry["done"] = True
                shared.busy = False
                loop.call_soon_threadsafe(deliver, done)

        before = self.router.snapshot_totals()
        task = asyncio.create_task(run.io_bound(work))
        while (e := await queue.get()) is not done:
            view.add(e)
            self.scroll()
        await task
        view.finish(entry["error"])
        self.send_btn.props(remove="loading")
        self.show_usage(before)
        self.incident_list.refresh()
        self.pending_list.refresh()
        self.scroll()

    def show_usage(self, before: dict | None) -> None:
        totals = self.router.totals.values()
        self.usage.text = (f"{sum(t['calls'] for t in totals)} calls · "
                           f"session ${sum(t['cost'] for t in totals):.4f}")
        if before is not None:
            self.usage_tip.text = f"last question ({self.router.last_model}): {self.router.usage_line(before)}"

    def show_costs(self) -> None:
        sid = self.router.session_id
        with ui.dialog() as dialog, ui.card().classes("max-w-6xl w-full"):
            ui.label(tr("costs_title")).classes("font-medium")
            for text in ([cost_report(self.store, session_id=sid)] if sid else []) + \
                    [cost_report(self.store, days=1, title=tr("costs_24h")), cost_report(self.store)]:
                ui.label(text).classes("cost-report font-mono w-full")
            ui.label(tr("costs_note")).classes("text-xs text-grey-7")
            ui.button(tr("close"), on_click=dialog.close).props("flat")
        dialog.open()

    def scroll(self) -> None:
        # after the browser has rendered the new elements
        ui.run_javascript("setTimeout(() => window.scrollTo({top: document.body.scrollHeight, behavior: 'smooth'}), 150)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--host", default="127.0.0.1", help="interface to listen on (default localhost only)")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args(argv)
    load_dotenv()

    store = Store()
    ds = DayStore(offline=args.offline, log=print)
    repos = Repos(store, offline=args.offline, log=print)
    perf = PerfData(repos["ali-perf-data"])
    api_key = os.environ.get("OPENROUTER_API_KEY")
    router = make_router(args, store, None)
    has_llm = not missing_keys(router)
    if has_llm:
        router.session_id = store.start_session(args.profile)
    agent = Agent(ds, parse_date(args.date), router, store, repos, perf, lookback=args.lookback,
                  perf_events_path=args.perf_events)
    shared = Shared(agent, api_key, args.lookback)
    print(f"Orchestrator: {describe_spec(router.spec('orchestrator'))} (change it in the page header)")
    if api_key and router.spec("orchestrator").free:
        print(free_quota(api_key))

    @app.on_shutdown
    def save_summary() -> None:
        if has_llm and agent.messages:
            try:
                agent.memory.end_session(agent.messages)
            except Exception as exc:
                print(f"(could not save the session summary: {exc})", file=sys.stderr)

    @ui.page("/")
    def index() -> None:
        Page(shared)

    ui.run(host=args.host, port=args.port, title="CDash Triage Agent", reload=False, show=False, favicon="🧪")


if __name__ == "__main__":
    main()
