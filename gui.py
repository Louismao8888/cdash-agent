"""Web GUI for the triage agent (NiceGUI), on top of the same Agent as the REPL.

    .venv/bin/python gui.py --date 2026-10-07                # http://127.0.0.1:8080
    .venv/bin/python gui.py --date 2026-10-07 --offline --port 8090

Questions go to the model; while it works, each tool call appears as a step (events.ToolStart / ToolResult) and
the answer is rendered from final_answer's fields. Incidents, investigations, resolve/dismiss and approvals are
deterministic and run without the model, like the REPL commands marked *. One agent (one conversation) is shared
by all browser tabs; the server only listens on localhost by default.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from nicegui import app, run, ui

import gui_render as gr
from agent import Agent, add_common_args, describe_error, free_quota, load_dotenv, make_router, parse_date
from events import Answer, Notice, ToolResult, ToolStart
from history import DayStore
from perfdata import PerfData
from repos import Repos
from store import Store

CSS = """
.answer-md table { border-collapse: collapse; font-size: 0.85rem; display: block; overflow-x: auto; }
.answer-md th, .answer-md td { border: 1px solid #ddd; padding: 2px 8px; }
.answer-md pre { white-space: pre-wrap; }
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
.q-footer .q-card { color: #333; }
.body--dark .q-footer .q-card { color: #eee; }
.body--dark .user-bubble { background: #233; }
"""


class Page:
    """One browser tab. All of them drive the same Agent."""

    def __init__(self, agent: Agent, api_key: str | None, lookback: int):
        self.agent, self.api_key, self.lookback = agent, api_key, lookback
        self.router, self.store = agent.router, agent.store
        self.busy = False
        self.build()

    # ---- layout --------------------------------------------------------------------------------------------

    def build(self) -> None:
        ui.add_css(CSS)
        dark = ui.dark_mode()
        with ui.header().classes("items-center gap-3 py-1"):
            ui.button(icon="menu", on_click=lambda: self.drawer.toggle()).props("flat round color=white dense")
            ui.label("CDash 分诊 Agent · Albany").classes("text-lg font-medium")
            self.date_input = ui.input(value=self.agent.day.isoformat()).props("dense dark borderless") \
                .classes("w-28").on("keydown.enter", lambda: self.set_day())
            ui.button(icon="event", on_click=lambda: self.set_day()).props("flat round color=white dense") \
                .tooltip("切换日期（对话保留）")
            ui.button(icon="refresh", on_click=lambda: self.set_day(refresh=True)) \
                .props("flat round color=white dense").tooltip("重新抓取当天数据")
            ui.space()
            spec = self.router.spec("orchestrator")
            ui.label(f"{self.router.profile} · {spec.id}").classes("text-xs opacity-80")
            self.usage = ui.label("session $0.0000").classes("text-xs opacity-80")
            with self.usage:
                self.usage_tip = ui.tooltip("no LLM calls")
            ui.button(icon="dark_mode", on_click=dark.toggle).props("flat round color=white dense")
            ui.button(icon="restart_alt", on_click=self.reset).props("flat round color=white dense") \
                .tooltip("清空对话（incident 和笔记保留）")

        with ui.left_drawer(value=True).classes("gap-2 p-3").props("width=330 bordered") as self.drawer:
            ui.button("当天新失败", icon="new_releases", on_click=self.new_failures).props("unelevated").classes("w-full")
            with ui.row().classes("w-full items-center"):
                ui.label("Incidents").classes("font-medium")
                ui.space()
                self.status = ui.select(["open", "needs-human", "explained", "dismissed", "all"], value="all",
                                        on_change=lambda: self.incident_list.refresh()).props("dense borderless")
            self.incident_list()
            ui.separator()
            self.pending_list()

        self.chat = ui.column().classes("w-full max-w-5xl mx-auto gap-4 pb-40")
        with self.chat:
            if not self.api_key:
                with ui.row().classes("human-box w-full p-2 items-center gap-2"):
                    ui.icon("key_off", color="orange")
                    ui.label("没有设置 OPENROUTER_API_KEY：只能用不调用模型的功能（左侧栏、incident、调查）。")
            else:
                ui.label("提问，或者从左侧栏打开一个 incident。打开“读代码”开关时，模型必须先读代码 diff 再回答（code mode）。") \
                    .classes("text-grey-7 text-sm")

        with ui.footer().classes("bg-transparent py-2"):
            with ui.card().classes("w-full max-w-5xl mx-auto p-2"):
                with ui.row().classes("w-full items-end no-wrap gap-2"):
                    self.input = ui.textarea(placeholder="例如：10-07 新坏了哪些测试？是哪个改动导致的？") \
                        .props("autogrow dense borderless").classes("w-full") \
                        .on("keydown.enter.exact.prevent", lambda: self.send())
                    self.code = ui.switch("读代码").classes("shrink-0 whitespace-nowrap").tooltip("code mode：模型必须先用 show_diff 读代码再回答")
                    self.send_btn = ui.button(icon="send", on_click=lambda: self.send()).props("round unelevated")

    @ui.refreshable_method
    def incident_list(self) -> None:
        rows = self.store.incidents(self.status.value, 60)
        if not rows:
            ui.label("没有 incident。先点“当天新失败”。").classes("text-xs text-grey-7")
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
            ui.label(f"待批准的操作 ({len(acts)})").classes("font-medium")
            for a in acts:
                self.pending_button(a)

    def pending_button(self, a: dict) -> None:
        ui.button(f"#{a['id']} {a['tool']}", icon="pending_actions",
                         on_click=lambda: self.show_card(f"待批准 #{a['id']}", "pending_actions",
                                                         lambda: gr.proposal_view({**a, "kind": "proposal"}, self))) \
            .props("flat dense align=left").classes("w-full")

    # ---- deterministic cards (no LLM) ----------------------------------------------------------------------

    def show_card(self, title: str, icon: str, body) -> None:
        with self.chat:
            with ui.card().classes("w-full gap-2").props("flat bordered"):
                with ui.row().classes("items-center gap-2 text-grey-8"):
                    ui.icon(icon)
                    ui.label(title).classes("text-sm font-medium")
                    ui.label("· 确定性结果，没有调用模型").classes("text-xs text-grey-6")
                body()
        self.scroll()

    async def run_tool_card(self, title: str, icon: str, tool: str, **kwargs) -> None:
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
            spinner.delete()
            ui.notify(f"{tool} 失败：{type(exc).__name__}: {exc}", type="negative", multi_line=True)
            return
        spinner.delete()
        self.show_card(title, icon, lambda: gr.render_display(display, text, self))
        self.incident_list.refresh()

    async def new_failures(self) -> None:
        d = self.agent.day.isoformat()
        await self.run_tool_card(f"{d} 的新失败", "new_releases", "new_failures", day=d, lookback_days=self.lookback,
                                 limit=40)

    async def open_incident(self, incident_id: str) -> None:
        await self.run_tool_card(f"Incident {incident_id}", "report", "get_incident", incident_id=incident_id,
                                 max_tests=30)

    async def investigate(self, incident_id: str) -> None:
        await self.run_tool_card(f"调查 {incident_id}", "travel_explore", "investigate", incident_id=incident_id)

    def resolve(self, incident_id: str, text: str = "") -> None:
        ui.notify(self.agent.resolve(incident_id, text), type="positive")
        self.incident_list.refresh()

    async def dismiss(self, incident_id: str, reason: str = "") -> None:
        with ui.dialog() as dialog, ui.card():
            ui.label(f"忽略 {incident_id}")
            why = ui.input("原因", value=reason).classes("w-80")
            with ui.row():
                ui.button("忽略", on_click=lambda: dialog.submit(why.value or "dismissed by user"))
                ui.button("取消", on_click=lambda: dialog.submit(None)).props("flat")
        r = await dialog
        if r is not None:
            ui.notify(self.agent.dismiss(incident_id, r))
            self.incident_list.refresh()

    def approve(self, action_id: int) -> None:
        ui.notify(self.agent.approve(action_id), multi_line=True)
        self.pending_list.refresh()

    def reject(self, action_id: int) -> None:
        self.store.decide_action(action_id, "rejected", reason="rejected in the GUI")
        ui.notify(f"已拒绝 #{action_id}")
        self.pending_list.refresh()

    async def set_day(self, refresh: bool = False) -> None:
        try:
            d = parse_date(self.date_input.value.strip())
        except ValueError:
            ui.notify("日期格式：YYYY-MM-DD", type="warning")
            return
        n = ui.notification(f"加载 {d}…", spinner=True, timeout=None)
        try:
            await run.io_bound(self.agent.set_day, d, refresh)
        except Exception as exc:
            ui.notify(f"无法加载 {d}：{exc}", type="negative")
            return
        finally:
            n.dismiss()
        self.date_input.value = d.isoformat()
        ui.notify(f"当前日期 {d}（对话保留）")

    def reset(self) -> None:
        self.agent.messages = []
        self.agent.memory.summary = ""
        self.chat.clear()
        ui.notify("对话已清空（incident 和笔记保留）")

    # ---- questions to the model ----------------------------------------------------------------------------

    async def send(self) -> None:
        q = (self.input.value or "").strip()
        if q:
            self.input.value = ""
            await self.ask(q, self.code.value)

    async def ask(self, question: str, code: bool = False) -> None:
        if self.busy:
            ui.notify("上一个问题还在回答中", type="warning")
            return
        if not self.api_key:
            ui.notify("没有设置 OPENROUTER_API_KEY", type="negative")
            return
        self.busy = True
        self.send_btn.props("loading")
        with self.chat:
            with ui.row().classes("w-full justify-end"):
                with ui.column().classes("user-bubble px-4 py-2 max-w-3xl gap-0"):
                    if code:
                        ui.label("</> code mode").classes("text-xs text-grey-7")
                    ui.label(question).classes("whitespace-pre-wrap")
            turn = ui.column().classes("w-full gap-2")
        with turn:
            steps_exp = ui.expansion("工作中…", icon="construction", value=True).classes("w-full").props("dense")
            with steps_exp:
                steps = ui.column().classes("w-full gap-0")
        self.scroll()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        done = object()

        def push(e) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, e)

        def work():
            try:
                return self.agent.ask(question, require_code=code, on_event=push)
            finally:
                push(done)

        before = self.router.snapshot_totals()
        task = asyncio.create_task(run.io_bound(work))
        cards: dict[str, gr.ToolStep] = {}
        n_tools = 0
        while (e := await queue.get()) is not done:
            if isinstance(e, ToolStart):
                n_tools += 1
                with steps:
                    cards[e.call_id] = gr.ToolStep(e, self)
            elif isinstance(e, ToolResult) and e.call_id in cards:
                cards[e.call_id].finish(e)
            elif isinstance(e, Notice):
                with steps:
                    gr.notice_view(e)
            elif isinstance(e, Answer):
                with turn:
                    with ui.card().classes("w-full gap-2").props("flat"):
                        gr.answer_view(e, self)
            self.scroll()
        try:
            await task
        except Exception as exc:
            with turn:
                with ui.row().classes("human-box w-full p-2 items-start gap-2 no-wrap"):
                    ui.icon("error", color="red")
                    ui.label(describe_error(exc, self.api_key)).classes("whitespace-pre-wrap text-sm")
        finally:
            self.busy = False
            self.send_btn.props(remove="loading")
            steps_exp.text = f"工作过程 · {n_tools} 次工具调用" if n_tools else "工作过程 · 没有调用工具"
            steps_exp.value = False
            self.show_usage(before)
            self.incident_list.refresh()
            self.pending_list.refresh()
            self.scroll()

    def show_usage(self, before: dict) -> None:
        totals = self.router.totals.values()
        self.usage.text = (f"{sum(t['calls'] for t in totals)} calls · "
                           f"session ${sum(t['cost'] for t in totals):.4f}")
        self.usage_tip.text = f"last question ({self.router.last_model}): {self.router.usage_line(before)}"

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
    router = make_router(args, store, store.start_session(args.profile) if api_key else None)
    agent = Agent(ds, parse_date(args.date), router, store, repos, perf, lookback=args.lookback)
    if api_key and router.spec("orchestrator").free:
        print(free_quota(api_key))

    @app.on_shutdown
    def save_summary() -> None:
        if api_key and agent.messages:
            try:
                agent.memory.end_session(agent.messages)
            except Exception as exc:
                print(f"(could not save the session summary: {exc})", file=sys.stderr)

    @ui.page("/")
    def index() -> None:
        Page(agent, api_key, args.lookback)

    ui.run(host=args.host, port=args.port, title="CDash 分诊 Agent", reload=False, show=False, favicon="🧪")


if __name__ == "__main__":
    main()
