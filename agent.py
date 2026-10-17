"""Triage and Q&A agent for the Albany CDash dashboard, using tool-capable models on OpenRouter.

    export OPENROUTER_API_KEY=sk-or-...           # GITHUB_TOKEN is read from the environment or .env
    python agent.py --date 2026-10-07                       # REPL, free models (default profile)
    python agent.py --date 2026-10-07 --profile paid        # Claude Sonnet 5.5 + Haiku 4.5, budget-capped
    python agent.py --triage --date 2026-10-07              # deterministic report, no LLM at all

By default it uses free models (no credits needed). Free models are limited to 20 requests/minute and
50 requests/day on accounts that never bought credits (1000/day after buying >= $10); each question
takes one request per tool round.

REPL commands (the ones marked * run without any LLM call):
    /date YYYY-MM-DD    switch the current day (the conversation is kept)
    /refresh            refetch the current day from CDash
    /new [DATE]       * new PASSED->FAILED failures, grouped into incidents
    /incidents [STATUS]* stored incidents (open | explained | needs-human | dismissed | all)
    /incident ID      * one incident in full
    /investigate ID   * commits/PRs/files behind an incident
    /code QUESTION      ask, but the model must read the code change (show_diff) before answering
    /resolve ID [TEXT]* confirm the cause (marks the incident explained; default: the agent's proposed conclusion)
    /dismiss ID REASON* mark an incident as not worth action
    /remember TEXT    * save a note for future sessions;   /notes [WORDS] * search notes
    /pending          * actions proposed by the model;     /approve N, /reject N [REASON]
    /usage            * token use and cost by role;        /profile        * models in use
    /reset              clear the conversation;            /quota          free-model requests left
    /quit
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import openai
import requests

import investigate as inv
import regress
from history import DayStore
from llm import OPENROUTER_BASE_URL, PROFILES, BudgetExceeded, EmptyResponse, LLMTimeout, ModelRouter
from memory import SessionMemory
from perfdata import PerfData
from repos import Repos
from store import Store
from tools import Tool, make_tools
from tools_triage import make_triage_tools

MAX_STEPS = 12  # tool-call rounds per question; the last round forces a text answer
QUESTION_DEADLINE_S = float(os.environ.get("AGENT_QUESTION_DEADLINE_S", "150"))  # wall clock, then answer now
FINAL_ROUND_S = float(os.environ.get("AGENT_FINAL_ROUND_S", "25"))  # extra time the forced final answer may take

INSTRUCTIONS = """\
You are a test-triage assistant for the Albany / Albany Land Ice (ALI) nightly testing on CDash \
(https://my.cdash.org, project "Albany"). You find which tests newly broke, why, and which code change \
caused it, and you answer questions about any CDash testing day: builds, machines, failures, timings, versions.

How the data is organized:
- Each machine (blake.sandia.gov, frontier, pm-cpu and pm-gpu = Perlmutter) runs a nightly chain: \
Trilinos (develop) -> Albany (master) builds (Release, Debug, SFad variants) -> AlbanyPerfTests-* (tests on \
real ice-sheet meshes, defined in github.com/sandialabs/ali-perf-tests) -> MALI / compass.
- Regression tests compare computed responses with a reference "Test Value" from their yaml; a comparison \
fails only if |computed-expected| exceeds BOTH abs tol and rel tol*(mean magnitude). Failed comparisons are \
printed as "Response Test N: computed != expected (rel R abs A)".
- Code versions per test come from the Albany banner (Albany + Trilinos commit), else the configure log. \
ali-perf-tests is pulled when a perf run starts, so its revision is inferred from the run's start time.
- CTest truncates PASSED test output to 1024 bytes on CDash. For perf tests the full logs are in \
github.com/sandialabs/ali-perf-data; the tools use them for previous values when the commits match.
- The current day's builds and tests are local; test_history, cdash_graphql, pr_details and \
investigate may use the network.

How to work on "what broke / why / which commit":
1. new_failures(day) -> incidents (tests that went PASSED->FAILED together for the same reason).
2. get_incident(id) for values, tolerances, last passing value, commit pair, later-day stability.
3. investigate(id) for the commits/PRs/files in each repository between the two runs and their signals.
4. Check the top suspects with pr_details / show_diff / test_definition before concluding. For a numerical
incident you MUST read code before naming a root cause: the diff excerpt that investigate includes, and at
least one show_diff call on the top suspect's most relevant source file. Say which files and lines you read.
If you did not read the code, say the cause is "inferred from the PR description" instead of stating it.
Distinguish facts from the evidence (commits, files, values) from your interpretation of the physics.
Use investigate's "Does the changed code apply to these tests?" section: only attribute the failure to a code change
whose controlling parameters are active in the failing tests' inputs (e.g. transient terms do nothing when
"Number Of Time Derivatives" is 0). show_diff without base shows the whole incident range; use single_commit=true
only when you want one commit. Use response names exactly as printed (e.g. "Response Test 1 (<name>)").
5. Reason explicitly: if no code changed, it is environment/infrastructure; if values are identical on later \
days while one repository kept changing, that repository is ruled out; a PR that intentionally changes \
equations and updates other tests' reference values suggests an intended numerical change.
6. record_conclusion(id, "needs-human", conclusion) to store your proposed cause; only the user can confirm it.
Always write the full analysis in your answer as well.
Never claim a test should be "reblessed" (reference values updated) as a fact: present the evidence and \
recommend it for human review. A small difference can still be a real bug. You cannot run code.

General:
- Ground every claim in tool results. Do not guess ids, commits, PR numbers or values; look them up.
- Prefer the narrowest query; never repeat a call with the same arguments.
- Link tests/builds/PRs: https://my.cdash.org/tests/<id>, https://my.cdash.org/builds/<id>, PR urls.
- If the data cannot answer the question, say so and say what data would be needed.
- Use remember() only for facts that will matter in later sessions.
- Reply in the same language as the user. Keep answers concise; use small tables when listing.
"""

CODE_MODE = """
CODE MODE is on for this question: the user requires that you read the actual code change. Before your final
answer you must call show_diff at least once on the most relevant source file of the top suspect (the diff
excerpt in investigate's result names candidate files). Quote or paraphrase the specific changed lines you rely
on, with file names. Do not answer from PR descriptions alone. If the failure is intermittent (the evidence says it
passed again on a later day with the same or newer code), do not attribute it to a diff: say a code change is
unlikely to be the cause, even if you read one.
"""
ANSWER_NUDGE = ("[code mode] Your reply is not a complete answer. Write the full analysis for the user now (do not "
                "call tools): the proposed cause, the specific files and changed lines you read and what they change, "
                "which evidence is fact (commits, values, test inputs) and what is your interpretation, and what a "
                "human must decide. Recording a conclusion does not replace the answer.")
CODE_NUDGE = ("[code mode] You have not read any code diff yet. Call show_diff now on the most relevant source file "
              "of the top suspect (repo, commit and path from the investigate result), then answer.")
# Used when no investigated range with code changes exists in this question: reading a diff is not forced, so a
# question that has nothing to do with a code change still gets answered.
CODE_SOFT_NUDGE = ("[code mode] You have not read any code diff. If the question is about why something changed or "
                   "broke, call investigate on the incident and then show_diff before answering. If the question does "
                   "not involve a code change, do not read code: answer the question itself directly now.")
# Tools whose output is derived evidence: their results in the history expire when the evidence version changes.
EVIDENCE_TOOLS = {"new_failures", "get_incident", "get_transition", "investigate", "test_definition", "list_incidents"}

FINAL_ROUND_PROMPT = ("Tool or time budget for this question is used up. Do not call any tools and do not write "
                      "<tool_call> markup. Write the final answer now from the tool results above, and say "
                      "briefly what you could not check.")


class Agent:
    def __init__(self, ds: DayStore, day: date, router: ModelRouter, store: Store, repos: Repos,
                 perf: PerfData | None = None, memory: SessionMemory | None = None, lookback: int = 7):
        self.ds, self.router, self.store = ds, router, store
        self.version = inv.evidence_version()
        self.memory = memory or SessionMemory(store, router, router.session_id, version=self.version)

        self.state = {"ds": ds, "store": store, "repos": repos, "perf": perf, "router": router,
                      "date": day, "day": ds.day(day), "lookback": lookback}
        tools = make_tools(self.state) + make_triage_tools(self.state)
        self.tools: dict[str, Tool] = {t.name: t for t in tools}
        self.tool_specs = [t.spec() for t in self.tools.values()]
        self.messages: list[dict] = []

    @property
    def day(self) -> date:
        return self.state["date"]

    def set_day(self, d: date, refresh: bool = False) -> None:
        if refresh:
            from snapshot import load_or_fetch

            load_or_fetch(d, refresh=True, log=lambda *_: None)
            self.ds._snaps.pop(d.isoformat(), None)
            self.ds._runs.pop(d.isoformat(), None)
            self.ds._days.pop(d.isoformat(), None)
        self.state["day"] = self.ds.day(d)
        self.state["date"] = d

    def system_message(self) -> dict:
        digest = self.memory.digest()
        text = INSTRUCTIONS
        if digest:
            text += "\nMemory (from the agent's store; may be out of date):\n" + digest + "\n"
        text += f"\nCurrent day: {self.day}. Data for the current day:\n\n" + self.state["day"].overview()
        return {"role": "system", "content": text}

    def _call_key(self, name: str, arguments: str | None) -> str:
        """Canonical form of a call, so '4211048' vs 4211048 or reordered keys count as the same call."""
        tool = self.tools.get(name)
        try:
            args = tool.parse(arguments) if tool else json.loads(arguments or "{}")
        except Exception:
            return arguments or ""
        if isinstance(args, dict) and name in ("find_tests", "new_failures", "commit_range"):
            args.pop("limit", None)  # same query with a different page size is still a repeat
        return json.dumps(args, sort_keys=True, default=str)

    def _run_tool(self, name: str, arguments: str) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: unknown tool {name!r}. Available: {', '.join(self.tools)}"
        try:
            args = tool.parse(arguments)
        except Exception as exc:
            return f"Error: invalid arguments for {name}: {exc}"
        if tool.level == "write":
            # The model can only propose changes outside the agent; a human runs /approve N.
            preview = tool.preview(**args) if tool.preview else json.dumps(args, indent=1)
            n = self.store.propose(name, args, preview, self.router.session_id)
            return (f"Proposed action #{n} ({name}) is waiting for human approval and has NOT been executed. "
                    f"Tell the user what it would do; they can run /approve {n} or /reject {n}.")
        try:
            return tool.fn(**args)
        except Exception as exc:  # report to the model so it can correct the call
            print(f"  \033[2m[tool {name} raised {type(exc).__name__}: {exc}]\033[0m", file=sys.stderr)
            return f"Error: {type(exc).__name__}: {exc}"

    def approve(self, action_id: int) -> str:
        a = self.store.action(action_id)
        if not a or a["status"] != "pending":
            return f"No pending action #{action_id}."
        tool = self.tools.get(a["tool"])
        if tool is None:
            return f"Tool {a['tool']} is not available in this session."
        try:
            result = tool.fn(**json.loads(a["args"]))
        except Exception as exc:
            self.store.decide_action(action_id, "failed", f"{type(exc).__name__}: {exc}")
            return f"Action #{action_id} failed: {exc}"
        self.store.decide_action(action_id, "approved", result)
        return f"Action #{action_id} executed:\n{result}"

    def _expire_stale(self) -> int:
        """Replace tool results produced under another evidence version with a short 'expired' stub."""
        n = 0
        for i, m in enumerate(self.messages):
            meta = m.get("_meta")  # private bookkeeping; stripped before messages are sent (see _api)
            if (m["role"] == "tool" and meta and meta["name"] in EVIDENCE_TOOLS and meta["version"] != self.version
                    and not m["content"].startswith("[expired")):
                self.messages[i] = {**m, "content": f"[expired: produced by {meta['name']} under evidence version "
                                                    f"{meta['version']}, current is {self.version}; call it again]"}
                n += 1
        return n

    def _supersede(self, name: str, key: str) -> None:
        """An older result of the same call (e.g. investigate before refresh=True) is replaced by a pointer.
        Called before the new result is appended."""
        for i, m in enumerate(self.messages):
            meta = m.get("_meta")
            if (m["role"] == "tool" and meta and meta["name"] == name and meta["key"] == key
                    and not m["content"].startswith(("[superseded", "[expired"))):
                self.messages[i] = {**m, "content": f"[superseded: a newer result of this {name} call is further below]"}

    def ask(self, question: str, on_tool_call=None, require_code: bool = False) -> str:
        start = len(self.messages)
        try:
            return self._ask(question, on_tool_call, require_code)
        except BaseException:
            # Drop the partial turn (e.g. tool_calls without results) so the next question starts clean.
            del self.messages[start:]
            raise

    def _ask(self, question: str, on_tool_call=None, require_code: bool = False) -> str:
        self._expire_stale()
        self.messages = self.memory.compact(self.messages)
        self.messages.append({"role": "user", "content": question})
        seen_calls: set[tuple[str, str]] = set()
        code_reads: list[str] = []      # successful show_diff calls in this question
        read_files: list[str] = []      # files those diffs covered
        nudges, force_diff, answer_nudged = 0, False, False
        self.state["judgements"] = []
        self.state["code_ranges_found"] = False   # set by investigate when it finds a range with code changes
        deadline = time.monotonic() + QUESTION_DEADLINE_S
        out_of_time = False
        for step in range(MAX_STEPS):
            # Past the deadline the next round is the last one: no more tools, answer from what is there.
            final_round = out_of_time or step == MAX_STEPS - 1 or time.monotonic() >= deadline
            sys_msg = self.system_message()
            if require_code:
                sys_msg = {**sys_msg, "content": sys_msg["content"] + CODE_MODE}
            messages = [sys_msg, *({k: v for k, v in m.items() if not k.startswith("_")} for m in self.messages)]
            if final_round:
                messages.append({"role": "user", "content": FINAL_ROUND_PROMPT})
            # Tools stay defined on the last round (Anthropic rejects tool calls in the history otherwise),
            # but tool_choice="none" asks for text, and any tool calls are discarded unexecuted.
            choice = "none" if final_round else (
                {"type": "function", "function": {"name": "show_diff"}} if force_diff else "auto")
            force_diff = False
            # Every request ends by the deadline; the final round gets FINAL_ROUND_S more, so a question takes at
            # most about QUESTION_DEADLINE_S + FINAL_ROUND_S (plus the time of tools already running).
            req_deadline = max(deadline, time.monotonic()) + FINAL_ROUND_S if final_round else deadline
            try:
                res = self.router.chat("orchestrator", messages, tools=self.tool_specs, tool_choice=choice,
                                       deadline=req_deadline)
            except (LLMTimeout, EmptyResponse) as exc:
                if final_round:
                    return (f"(No answer: the model did not respond in time ({type(exc).__name__}). The tool "
                            "results gathered so far are kept; ask again, or try a narrower question.)")
                out_of_time = True
                continue
            if final_round and res.tool_calls:
                res.message.pop("tool_calls", None)
                res.tool_calls = []
            self.messages.append(res.message)
            if not res.tool_calls:
                text = (res.text or "").strip()
                if "<tool_call>" in text:
                    # Some models write a tool call as plain text when tools are disabled; don't show that.
                    text = text.split("<tool_call>")[0].strip() or (
                        "(The model kept requesting tools instead of answering. Try a narrower question, "
                        "or another profile.)")
                code_relevant = bool(self.state.get("code_ranges_found"))
                if require_code and not code_reads and not final_round and nudges < (2 if code_relevant else 1):
                    # Code mode: an answer without reading code is not accepted when an investigated range has code
                    # changes; ask again, forcing show_diff once. Otherwise remind once, without forcing.
                    nudges += 1
                    force_diff = code_relevant and nudges == 1
                    self.messages.append({"role": "user", "content": CODE_NUDGE if code_relevant else CODE_SOFT_NUDGE})
                    continue
                if require_code and code_reads and not final_round and not answer_nudged and \
                        not _complete_answer(text, read_files):
                    # Code mode: the answer must explain what was read, not just acknowledge a recorded conclusion.
                    answer_nudged = True
                    self.messages.append({"role": "user", "content": ANSWER_NUDGE})
                    continue
                if res.finish_reason == "length":
                    text += "\n\n(Answer cut off at max_tokens.)"
                elif res.finish_reason == "content_filter":
                    text = text or "(The model declined to answer this request.)"
                if require_code:
                    if code_reads:
                        text += "\n\n[code mode] Code read for this answer: " + "; ".join(code_reads)
                    elif self.state.get("code_ranges_found"):
                        text += ("\n\n[code mode] WARNING: the model did not read any code diff; treat the cause as "
                                 "inferred from PR descriptions only.")
                    else:
                        text += ("\n\n[code mode] No code diff read: no investigated range with code changes was "
                                 "involved in this question.")
                if self.state.get("judgements"):
                    text += "\n\n[sub-call judgements, cheap model, verify against the evidence]\n" + "\n".join(
                        f"- {j['repo']} PR #{j['pr']} {j.get('title') or ''}: "
                        + (f"relevance {j['judgement'].get('relevance')}, intended numerical change "
                           f"{j['judgement'].get('intended_numerical_change')}; {j['judgement'].get('mechanism', '')}"
                           if "error" not in j["judgement"] else f"failed ({j['judgement']['error']})")
                        for j in self.state["judgements"])
                return text or "(no text in response)"
            for tc in res.tool_calls:
                fn = tc["function"]
                if on_tool_call:
                    on_tool_call(fn["name"], fn.get("arguments"))
                key = (fn["name"], self._call_key(fn["name"], fn.get("arguments")))
                if key in seen_calls:
                    # Small models sometimes repeat the same call forever; nudge them to answer instead.
                    result = ("You already made this exact call; its result is earlier in the conversation. "
                              "Do not repeat it. Use a different query or answer the user now.")
                else:
                    seen_calls.add(key)
                    result = self._run_tool(fn["name"], fn.get("arguments") or "{}")
                    if fn["name"] == "show_diff" and result.startswith("diff "):
                        label, files = _diff_read(fn.get("arguments"), result)
                        code_reads.append(result.splitlines()[0][len("diff "):] + label)
                        read_files += files
                self._supersede(fn["name"], key[1])
                self.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result,
                                      "_meta": {"name": fn["name"], "key": key[1], "version": self.version}})
        return f"(Stopped after {MAX_STEPS} tool-call rounds without a final answer.)"


CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")


def _answer_length(text: str) -> int:
    """Length in Latin-text characters: one CJK character carries about as much as three Latin ones."""
    cjk = len(CJK_RE.findall(text))
    return len(text) + 2 * cjk


def _complete_answer(text: str, read_files: list[str]) -> bool:
    """A code-mode answer must be substantial and name at least one of the files it read (by file name, with or
    without extension)."""
    names = {f.rsplit("/", 1)[-1].strip() for f in read_files if f.strip()}
    stems = {n.split(".")[0] for n in names if n.split(".")[0]}
    return _answer_length(text) >= 600 and (not stems or any(st in text for st in stems))


def _diff_read(arguments: str | None, result: str) -> tuple[str, list[str]]:
    """Label for a successful show_diff call and the files its diff covered (from the stat lines of the result)."""
    try:
        args = json.loads(arguments or "{}")
        path, base = args.get("path"), args.get("base")
    except (json.JSONDecodeError, AttributeError):
        path = base = None
    lines = result.splitlines()[1:]
    files = [ln.split(" ", 1)[1] for ln in lines[:200] if re.match(r"^[ACDMRTUX] \S", ln)]
    if path:
        return f" {path}", files or [path]
    if base:
        label = " (range, all files)"
    elif "base defaulted to the start of the investigated incident range" in result:
        label = " (whole investigated range, all files)"
    else:
        label = " (whole commit)"
    return label, files


def parse_date(s: str) -> date:
    """'today' is the CDash testing day in progress: after 21:00 ET it is already tomorrow's date."""
    now = datetime.now(ZoneInfo("America/New_York"))
    today = now.date() + (timedelta(days=1) if now.hour >= 21 else timedelta())
    if s in ("today", "now"):
        return today
    if s == "yesterday":
        return today - timedelta(days=1)
    return date.fromisoformat(s)


def load_dotenv(path: Path = Path(__file__).parent / ".env") -> None:
    """KEY=VALUE lines from a local .env (gitignored) into os.environ, without overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def free_quota(api_key: str) -> str:
    """Free-model requests left today, from OpenRouter's GET /api/v1/key."""
    try:
        resp = requests.get(f"{OPENROUTER_BASE_URL}/key", headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
        resp.raise_for_status()
        q = resp.json()["data"].get("free_model_daily_requests") or {}
    except (requests.RequestException, KeyError, ValueError) as exc:
        return f"could not read quota ({exc})"
    return f"free-model requests today: {q.get('used', '?')}/{q.get('limit', '?')} used, {q.get('remaining', '?')} left (resets 00:00 UTC)"


def triage_report(ds: DayStore, d: date, store: Store, repos: Repos, perf: PerfData | None, lookback: int,
                  investigate_all: bool = True, router: ModelRouter | None = None) -> str:
    """Deterministic daily report: new failures, incidents and their code evidence (+ optional LLM judgement)."""
    scan = regress.detect(ds, d, lookback=lookback, perf=perf)
    incidents = regress.group(scan)
    for i in incidents:
        store.upsert_incident(i)
    out = [regress.render_scan(scan, incidents, limit=30)]
    for inc in incidents:
        out.append("\n" + "=" * 100 + "\n" + regress.render_incident(store.incident(inc["id"]) or inc, max_tests=6))
        # Perf tests can also break through ali-perf-tests (inputs), even when Albany/Trilinos did not change.
        if investigate_all and (inc["code_changed"] is not False or "ali-perf-tests" in inc["ranges"]):
            ev = inv.investigate(inc, ds, repos, store)
            out.append("\n" + inv.render(ev))
            if router is not None:
                for j in inv.judge(ev, repos, router):
                    out.append(f"- judgement {j['repo']} PR #{j['pr']}: {j['judgement']}")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="yesterday", help="YYYY-MM-DD, 'today' or 'yesterday' (default)")
    p.add_argument("--profile", default=os.environ.get("AGENT_PROFILE", "free"), choices=sorted(PROFILES),
                   help="models per role: free (default, no credits), paid (Sonnet 5.5 + Haiku 4.5), opus")
    p.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL"),
                   help="override the orchestrator model id (e.g. another :free model)")
    p.add_argument("--effort", default=None, choices=["minimal", "low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort of the orchestrator (default medium)")
    p.add_argument("--session-budget", type=float, default=None, help="USD cap per session for paid models (default 2)")
    p.add_argument("--daily-budget", type=float, default=None, help="USD cap per UTC day for paid models (default 5)")
    p.add_argument("--lookback", type=int, default=7, help="days to search back for the last result (default 7)")
    p.add_argument("--offline", action="store_true", help="never touch the network; use cached data only")
    p.add_argument("--triage", action="store_true", help="print the deterministic triage report for --date and exit")
    p.add_argument("--judge", action="store_true", help="with --triage: also rate top PRs with the sub-call model")
    p.add_argument("-q", "--question", help="ask one question and exit")
    p.add_argument("--code", action="store_true", help="with -q: require the model to read code diffs (show_diff)")
    args = p.parse_args(argv)
    load_dotenv()

    current = parse_date(args.date)
    store = Store()
    log = (lambda *_: None) if args.triage else print
    ds = DayStore(offline=args.offline, log=log)
    repos = Repos(store, offline=args.offline, log=log)
    perf = PerfData(repos["ali-perf-data"])
    if not os.environ.get("GITHUB_TOKEN") and not args.offline:
        print("Note: GITHUB_TOKEN is not set; PR lookups fall back to local matching (60 API requests/hour).")

    api_key = os.environ.get("OPENROUTER_API_KEY")
    needs_llm = not args.triage or args.judge
    if needs_llm and not api_key:
        print("Set OPENROUTER_API_KEY first, e.g.  export OPENROUTER_API_KEY=sk-or-v1-...  "
              "(or run --triage, which needs no LLM)")
        return 1
    session_id = store.start_session(args.profile) if needs_llm else None
    overrides = {}
    if args.model or args.effort:
        base = PROFILES[args.profile]["orchestrator"]
        overrides["orchestrator"] = replace(base, id=args.model or base.id, effort=args.effort or base.effort,
                                            free=(args.model or base.id).endswith(":free"),
                                            fallbacks=base.fallbacks if not args.model else [])
    router = ModelRouter(args.profile, store=store, session_id=session_id, session_budget=args.session_budget,
                         daily_budget=args.daily_budget, overrides=overrides)

    if args.triage:
        print(triage_report(ds, current, store, repos, perf, args.lookback, router=router if args.judge else None))
        if args.judge:
            print(f"\n[{router.usage_line()}]")
        return 0

    agent = Agent(ds, current, router, store, repos, perf, lookback=args.lookback)

    def show_tool(name: str, arguments: str) -> None:
        try:
            shown = ", ".join(f"{k}={v!r}" for k, v in json.loads(arguments or "{}").items())
        except json.JSONDecodeError:
            shown = arguments
        print(f"  \033[2m-> {name}({shown})\033[0m", flush=True)

    def answer(q: str, require_code: bool = False) -> None:
        before = router.snapshot_totals()
        try:
            print("\n" + agent.ask(q, on_tool_call=show_tool, require_code=require_code) + "\n")
        except BudgetExceeded as exc:
            print(f"Budget limit: {exc}")
        except KeyboardInterrupt:
            print("\n(interrupted; this question was discarded)")
        except openai.AuthenticationError:
            print("OpenRouter rejected the API key (401). Check OPENROUTER_API_KEY.")
        except openai.PermissionDeniedError as exc:
            print(f"OpenRouter refused the request (403): {exc.message}")
        except openai.RateLimitError as exc:
            print(f"Rate limited (429): {exc.message}\n"
                  "Free models allow 20 requests/min and 50/day without credits; the upstream provider may also "
                  f"be busy. Wait and retry, or pick another profile. {free_quota(api_key)}")
        except openai.APIConnectionError as exc:
            print(f"Could not reach OpenRouter: {exc}")
        except openai.APIStatusError as exc:
            hint = ""
            if exc.status_code == 402:
                hint = " (paid model or negative balance; use --profile free)"
            elif exc.status_code == 404 and "data policy" in str(exc.message).lower():
                hint = (" (enable the free-model data policy options at https://openrouter.ai/settings/privacy, "
                        "or choose another model)")
            elif exc.status_code == 400 and "context" in str(exc.message).lower():
                hint = " (conversation too long: /reset)"
            print(f"OpenRouter error {exc.status_code}{hint}: {exc.message}")
        except Exception as exc:  # keep the REPL alive on unexpected errors
            print(f"Error: {type(exc).__name__}: {exc}")
        print(f"\033[2m[{router.last_model or router.spec('orchestrator').id} | {router.usage_line(before)}]\033[0m")

    def finish() -> int:
        try:
            agent.memory.end_session(agent.messages)
        except Exception as exc:
            print(f"(could not save the session summary: {exc})")
        return 0

    if args.question:
        answer(args.question, require_code=args.code)
        return finish()

    spec = router.spec("orchestrator")
    print(f"CDash day {current} loaded. Profile {args.profile}: orchestrator {spec.id}, "
          f"sub-calls {router.spec('subcall').id}.")
    if spec.free:
        print(free_quota(api_key))
    print("Ask a question, or /new, /incidents, /investigate ID, /date YYYY-MM-DD, /usage, /quit (see --help).")
    while True:
        try:
            q = input(f"[{agent.day}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return finish()
        if not q:
            continue
        cmd, _, rest = q.partition(" ")
        rest = rest.strip()
        try:
            if cmd in ("/quit", "/exit"):
                return finish()
            elif cmd == "/reset":
                agent.messages = []
                agent.memory.summary = ""
                print("Conversation cleared (stored incidents and notes are kept).")
            elif cmd == "/quota":
                print(free_quota(api_key))
            elif cmd in ("/date", "/refresh"):
                d = parse_date(rest) if cmd == "/date" else agent.day
                agent.set_day(d, refresh=(cmd == "/refresh"))
                print(f"Current day is now {d} (conversation kept).")
            elif cmd == "/new":
                d = parse_date(rest) if rest else agent.day
                print(agent.tools["new_failures"].fn(day=d.isoformat(), lookback_days=args.lookback))
            elif cmd == "/incidents":
                print(agent.tools["list_incidents"].fn(status=rest or "open"))
            elif cmd == "/incident":
                print(agent.tools["get_incident"].fn(incident_id=rest, max_tests=20))
            elif cmd == "/investigate":
                print(agent.tools["investigate"].fn(incident_id=rest))
            elif cmd == "/resolve":
                iid, _, text = rest.partition(" ")
                inc = store.incident(iid)
                conclusion = text or (inc or {}).get("conclusion") or "confirmed by user"
                ok = store.set_incident_status(iid, "explained", conclusion, by="user", reason=text,
                                               version=agent.version)
                print(f"Marked {iid} explained: {conclusion}" if ok else f"No incident {iid}.")
            elif cmd == "/dismiss":
                iid, _, reason = rest.partition(" ")
                ok = store.set_incident_status(iid, "dismissed", reason or "dismissed by user", by="user", reason=reason)
                print(f"Dismissed {iid}." if ok else f"No incident {iid}.")
            elif cmd == "/remember":
                print(f"Saved note #{store.add_note(rest, 'user', None, author='user')}." if rest else "Usage: /remember TEXT")
            elif cmd == "/notes":
                print(agent.tools["recall"].fn(query=rest or None))
            elif cmd == "/pending":
                acts = store.pending()
                print("\n".join(f"#{a['id']} {a['tool']}\n{a['preview']}" for a in acts) or "No pending actions.")
            elif cmd == "/approve":
                print(agent.approve(int(rest)))
            elif cmd == "/reject":
                n, _, reason = rest.partition(" ")
                store.decide_action(int(n), "rejected", reason=reason)
                print(f"Rejected action #{n}.")
            elif cmd == "/usage":
                rows = store.usage_by_role(session_id)
                print("\n".join(f"{r['role']:12} {r['model']:45} calls {r['calls']:3}  in {r['prompt']} (cached "
                                f"{r['cached']})  out {r['completion']}  ${r['cost']:.4f}" for r in rows) or "No LLM calls yet.")
                print(f"session ${store.spent(session_id=session_id):.4f}; today (UTC) "
                      f"${store.spent(since_iso=datetime.now(timezone.utc).strftime('%Y-%m-%dT00:00:00')):.4f}")
            elif cmd == "/profile":
                for role, s in router.specs.items():
                    print(f"{role:12} {s.id}  fallbacks={s.fallbacks}  {'free' if s.free else 'paid'}")
            elif cmd == "/code":
                if rest:
                    answer(rest, require_code=True)
                else:
                    print("Usage: /code QUESTION   (the model must read code diffs with show_diff before answering)")
            elif cmd.startswith("/"):
                print(f"Unknown command {cmd}; see python agent.py --help")
            else:
                answer(q)
        except (ValueError, IndexError) as exc:
            print(f"Bad command arguments: {exc}")
        except Exception as exc:  # e.g. CDash/GitHub unreachable; keep the session
            print(f"Error: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(main())
