"""Q&A agent over one CDash testing day of the Albany project, using any tool-capable model on OpenRouter.

    export OPENROUTER_API_KEY=sk-or-...
    python agent.py --date 2026-10-03 [--model nvidia/nemotron-3-ultra-550b-a55b:free]

By default it uses free models (no credits needed). Free models are limited to 20 requests/minute and
50 requests/day on accounts that never bought credits; each question takes one request per tool round.

REPL commands:  /date YYYY-MM-DD   switch day (clears the conversation)
                /refresh           refetch the current day from CDash
                /reset             clear the conversation
                /quota             free-model requests left today
                /quit
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import openai
import requests
from openai import OpenAI

from daydata import DayData
from snapshot import load_or_fetch
from tools import Tool, make_tools

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Free, tool-capable models. OpenRouter tries the fallbacks in order when the primary errors out
# (free endpoints are often rate-limited upstream).
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_FALLBACKS = ["nvidia/nemotron-3-super-120b-a12b:free", "qwen/qwen3.8-27b:free"]
MAX_STEPS = 10  # tool-call rounds per question; the last round forces a text answer

INSTRUCTIONS = """\
You are an assistant for the Albany / Albany Land Ice (ALI) nightly testing dashboard on CDash \
(https://my.cdash.org, project "Albany"). You answer questions about one CDash testing day: which \
builds ran on which HPC machines, which tests passed or failed and why, how long tests took, and \
what changed relative to other days. Later this assistant will be used to explain performance \
regressions, so be precise about timings and versions.

How the data is organized:
- Each machine (blake.sandia.gov, frontier, pm-cpu and pm-gpu = Perlmutter) runs a nightly chain: \
Trilinos build -> Albany builds (Release, Debug, SFad variants) -> AlbanyPerfTests-* (performance \
tests on real ice-sheet meshes, e.g. ant-*, green-*, humboldt-*, thwaites-*, mali-*) -> MALI / compass.
- Per test you have: status, details, wall time (time_s), CDash's own historical mean/std of the wall \
time (cdash_mean_s, cdash_std_s; CDash's running statistics, so a rough baseline only) and ratio_to_mean.
- Code versions (Albany and Trilinos git commit ids) are parsed from the banner Albany prints at startup.
- Test counts of -1 mean the build submitted no test results to CDash (e.g. MALI builds); Trilinos builds report 0/0/0.
- CTest truncates the output of PASSED tests to 1024 bytes, so detailed Teuchos timers, solver \
iteration counts and memory reports are only available for FAILED tests. Wall time is the only \
performance number for passed tests.
- Test outputs, configure logs and build errors are stored locally; test_history and cdash_graphql \
query CDash live.

How to work:
- Ground every claim in tool results. Do not guess test names, ids or numbers; look them up.
- Prefer the narrowest query that answers the question; use grep on long outputs.
- For "what failed / why / failure report" questions, call failure_summary first, then open a few \
example tests with get_test. Never repeat a call with the same arguments.
- When you mention a test or build, include its id and link: https://my.cdash.org/tests/<id> or \
https://my.cdash.org/builds/<id>.
- If the data cannot answer the question (e.g. timers of a passed test), say so plainly and say what \
data would be needed.
- Reply in the same language as the user. Keep answers concise; use small tables when listing.
"""

FINAL_ROUND_PROMPT = ("Tool budget for this question is used up. Do not call any tools and do not write "
                      "<tool_call> markup. Write the final answer now from the tool results above, and say "
                      "briefly what you could not check.")

# Models that honor Anthropic-style cache_control breakpoints on content blocks via OpenRouter.
CACHE_CONTROL_PREFIXES = ("anthropic/", "google/gemini")


class Agent:
    def __init__(self, day: DayData, model: str = DEFAULT_MODEL, fallbacks: list[str] | None = None,
                 effort: str = "medium", api_key: str | None = None):
        self.client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
        self.model = model
        self.fallbacks = [m for m in (fallbacks or []) if m != model]
        self.effort = effort
        self.last_model: str | None = None  # model that actually answered (may be a fallback)
        self.state = {"day": day}
        self.tools: dict[str, Tool] = {t.name: t for t in make_tools(self.state)}
        self.tool_specs = [t.spec() for t in self.tools.values()]
        self.messages: list[dict] = []
        self.usage = {"prompt": 0, "completion": 0, "cached": 0, "cost": 0.0}

    def set_day(self, day: DayData) -> None:
        self.state["day"] = day
        self.messages = []

    def system_message(self) -> dict:
        overview = "Data for the current day:\n\n" + self.state["day"].overview()
        if self.model.startswith(CACHE_CONTROL_PREFIXES):
            # Tools + system prompt are identical on every call of a session, so cache them.
            print(overview)
            content = [{"type": "text", "text": INSTRUCTIONS},
                       {"type": "text", "text": overview, "cache_control": {"type": "ephemeral"}}]
            
        else:
            content = INSTRUCTIONS + "\n" + overview
        return {"role": "system", "content": content}

    def _record_usage(self, usage) -> None:
        if usage is None:
            return
        self.usage["prompt"] += usage.prompt_tokens or 0
        self.usage["completion"] += usage.completion_tokens or 0
        details = getattr(usage, "prompt_tokens_details", None)
        self.usage["cached"] += (getattr(details, "cached_tokens", 0) or 0) if details else 0
        self.usage["cost"] += getattr(usage, "cost", 0) or 0  # OpenRouter adds cost (USD credits)

    def _call_key(self, name: str, arguments: str | None) -> str:
        """Canonical form of a call, so '4211048' vs 4211048 or reordered keys count as the same call."""
        tool = self.tools.get(name)
        try:
            args = tool.parse(arguments) if tool else json.loads(arguments or "{}")
        except Exception:
            return arguments or ""
        if isinstance(args, dict) and name == "find_tests":
            args.pop("limit", None)  # same query with a different page size is still a repeat
        return json.dumps(args, sort_keys=True, default=str)

    def _run_tool(self, name: str, arguments: str) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: unknown tool {name!r}. Available: {', '.join(self.tools)}"
        try:
            return tool.call(arguments)
        except Exception as exc:  # report to the model so it can correct the call
            return f"Error: {type(exc).__name__}: {exc}"

    def ask(self, question: str, on_tool_call=None) -> str:
        start = len(self.messages)
        try:
            return self._ask(question, on_tool_call)
        except Exception:
            # Drop the partial turn (e.g. tool_calls without results) so the next question starts clean.
            del self.messages[start:]
            raise

    def _ask(self, question: str, on_tool_call=None) -> str:
        self.messages.append({"role": "user", "content": question})
        extra_body: dict = {"reasoning": {"effort": self.effort}}
        if self.fallbacks:
            extra_body["models"] = self.fallbacks
        seen_calls: set[tuple[str, str]] = set()
        for step in range(MAX_STEPS):
            final_round = step == MAX_STEPS - 1
            messages = [self.system_message(), *self.messages]
            if final_round:
                messages.append({"role": "user", "content": FINAL_ROUND_PROMPT})
            resp = self.client.chat.completions.create(
                model=self.model,
                max_tokens=16000,
                messages=messages,
                tools=self.tool_specs,
                tool_choice="none" if final_round else "auto",
                extra_body=extra_body,
            )
            self._record_usage(resp.usage)
            self.last_model = resp.model
            if not resp.choices:
                raise RuntimeError(f"OpenRouter returned no choices: {resp.model_dump_json()[:500]}")
            choice = resp.choices[0]
            msg = choice.message

            assistant: dict = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                assistant["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]
            # Claude and other reasoning models need their reasoning blocks passed back unmodified
            # across tool calls (OpenRouter "Preserving Reasoning").
            reasoning_details = getattr(msg, "reasoning_details", None)
            if reasoning_details:
                assistant["reasoning_details"] = reasoning_details
            self.messages.append(assistant)

            if not msg.tool_calls:
                text = (msg.content or "").strip()
                if "<tool_call>" in text:
                    # Some models write a tool call as plain text when tools are disabled; don't show that.
                    text = text.split("<tool_call>")[0].strip() or (
                        "(The model kept requesting tools instead of answering. Try a narrower question, "
                        "or another model with --model.)")
                if choice.finish_reason == "length":
                    text += "\n\n(Answer cut off at max_tokens.)"
                elif choice.finish_reason == "content_filter":
                    text = text or "(The model declined to answer this request.)"
                return text or "(no text in response)"

            for tc in msg.tool_calls:
                if on_tool_call:
                    on_tool_call(tc.function.name, tc.function.arguments)
                key = (tc.function.name, self._call_key(tc.function.name, tc.function.arguments))
                if key in seen_calls:
                    # Small models sometimes repeat the same call forever; nudge them to answer instead.
                    result = ("You already made this exact call; its result is earlier in the conversation. "
                              "Do not repeat it. Use a different query or answer the user now.")
                else:
                    seen_calls.add(key)
                    result = self._run_tool(tc.function.name, tc.function.arguments)
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        return f"(Stopped after {MAX_STEPS} tool-call rounds without a final answer.)"


def load_day(d: date, refresh: bool = False) -> DayData:
    snap, outputs = load_or_fetch(d, refresh=refresh)
    return DayData(snap, outputs)


def parse_date(s: str) -> date:
    today = datetime.now(ZoneInfo("America/New_York")).date()
    if s in ("today", "now"):
        return today
    if s == "yesterday":
        return today - timedelta(days=1)
    return date.fromisoformat(s)


def free_quota(api_key: str) -> str:
    """Free-model requests left today, from OpenRouter's GET /api/v1/key."""
    try:
        resp = requests.get(f"{OPENROUTER_BASE_URL}/key", headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
        resp.raise_for_status()
        q = resp.json()["data"].get("free_model_daily_requests") or {}
    except (requests.RequestException, KeyError, ValueError) as exc:
        return f"could not read quota ({exc})"
    return f"free-model requests today: {q.get('used', '?')}/{q.get('limit', '?')} used, {q.get('remaining', '?')} left (resets 00:00 UTC)"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="yesterday", help="YYYY-MM-DD, 'today' or 'yesterday' (default)")
    p.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL),
                   help=f"OpenRouter model id (default {DEFAULT_MODEL}; env OPENROUTER_MODEL)")
    p.add_argument("--fallback-models", default=",".join(DEFAULT_FALLBACKS),
                   help="comma-separated models OpenRouter tries if the primary fails ('' to disable)")
    p.add_argument("--effort", default="medium", choices=["minimal", "low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort passed to OpenRouter (default medium)")
    p.add_argument("-q", "--question", help="ask one question and exit")
    args = p.parse_args(argv)

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Set OPENROUTER_API_KEY first, e.g.  export OPENROUTER_API_KEY=sk-or-v1-...")
        return 1

    current = parse_date(args.date)
    fallbacks = [m.strip() for m in args.fallback_models.split(",") if m.strip()]
    agent = Agent(load_day(current), model=args.model, fallbacks=fallbacks, effort=args.effort, api_key=api_key)

    def show_tool(name: str, arguments: str) -> None:
        try:
            shown = ", ".join(f"{k}={v!r}" for k, v in json.loads(arguments or "{}").items())
        except json.JSONDecodeError:
            shown = arguments
        print(f"  \033[2m-> {name}({shown})\033[0m", flush=True)

    def answer(q: str) -> None:
        before = dict(agent.usage)
        try:
            print("\n" + agent.ask(q, on_tool_call=show_tool) + "\n")
        except openai.AuthenticationError:
            print("OpenRouter rejected the API key (401). Check OPENROUTER_API_KEY.")
        except openai.PermissionDeniedError as exc:
            print(f"OpenRouter refused the request (403): {exc.message}")
        except openai.RateLimitError as exc:
            print(f"Rate limited (429): {exc.message}\n"
                  "Free models allow 20 requests/min and 50/day without credits; the upstream provider may also "
                  f"be busy. Wait and retry, or pick another free model with --model. {free_quota(api_key)}")
        except openai.APIConnectionError as exc:
            print(f"Could not reach OpenRouter: {exc}")
        except openai.APIStatusError as exc:
            hint = ""
            if exc.status_code == 402:
                hint = " (paid model or negative balance; use a ':free' model)"
            elif exc.status_code == 404 and "data policy" in str(exc.message).lower():
                hint = (" (enable the free-model data policy options at https://openrouter.ai/settings/privacy, "
                        "or choose another model)")
            print(f"OpenRouter error {exc.status_code}{hint}: {exc.message}")
        u = agent.usage
        print(f"\033[2m[{agent.last_model or args.model} | tokens in {u['prompt'] - before['prompt']} "
              f"(cached {u['cached'] - before['cached']}), out {u['completion'] - before['completion']} | "
              f"${u['cost'] - before['cost']:.4f}; session ${u['cost']:.4f}]\033[0m")

    if args.question:
        answer(args.question)
        return 0

    print(f"CDash day {current} loaded, model {args.model} (fallbacks: {', '.join(agent.fallbacks) or 'none'}).")
    print(free_quota(api_key))
    print("Ask a question, or /date YYYY-MM-DD, /refresh, /reset, /quota, /quit.")
    while True:
        try:
            q = input(f"[{current}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in ("/quit", "/exit"):
            return 0
        if q == "/reset":
            agent.messages = []
            print("Conversation cleared.")
            continue
        if q == "/quota":
            print(free_quota(api_key))
            continue
        if q.startswith("/date") or q == "/refresh":
            try:
                if q != "/refresh":
                    current = parse_date(q.split(maxsplit=1)[1])
                agent.set_day(load_day(current, refresh=(q == "/refresh")))
                print(f"Loaded {current}; conversation cleared.")
            except (IndexError, ValueError):
                print("Usage: /date YYYY-MM-DD")
            continue
        answer(q)


if __name__ == "__main__":
    sys.exit(main())
