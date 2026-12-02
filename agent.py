"""Triage and Q&A agent for the Albany CDash dashboard, using tool-capable models on OpenRouter or the
Stanford AI API Gateway.

    # keys go in .env: OPENROUTER_API_KEY, STANFORD_AI_API_KEY, GITHUB_TOKEN
    python agent.py --date 2026-10-07                       # REPL; asks which model to use
    python agent.py --date 2026-10-07 --profile free        # free OpenRouter models, no question asked
    python agent.py --date 2026-10-07 --profile stanford    # Stanford gateway: Claude Sonnet 5 + Haiku 4.5
    python agent.py --date 2026-10-07 --model stanford:claude-opus-5-5   # one orchestrator model
    python agent.py --date 2026-10-07 --profile paid        # OpenRouter Claude Sonnet 5.5 + Haiku 4.5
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
    /investigate ID   * commits/PRs/files behind an incident (failure I... or perf P...)
    /perf [SINCE [UNTIL]] * performance regressions of passing tests (detector events), as perf incidents
    /code QUESTION      ask, but the model must read the code change (show_diff) before answering
    /resolve ID [TEXT]* confirm the cause (marks the incident explained; default: the agent's proposed conclusion)
    /dismiss ID REASON* mark an incident as not worth action
    /remember TEXT    * save a note for future sessions;   /notes [WORDS] * search notes
    /pending          * actions proposed by the model;     /approve N, /reject N [REASON]
    /usage            * token use and cost by role;        /profile        * models in use
    /model [ROLE] [REF] * show or switch a role's model (asks before a paid one); /models * list choices
    /costs [DAYS]     * cost per API (provider) and model, with the average cost per question (default: all time)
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
from events import Answer, FinalAnswer, Notice, ToolResult, ToolStart
from history import DayStore
from llm import (MODEL_CHOICES, OPENROUTER_BASE_URL, PROFILES, PROVIDERS, BudgetExceeded, EmptyResponse, LLMTimeout,
                 MissingKey, ModelRouter, ModelSpec, parse_model_ref, provider_key)
from memory import SessionMemory
from perfdata import PerfData
from repos import Repos
from store import Store
from tools import Tool, make_tools
from tools_perf import make_perf_tools
from tools_triage import ANSWER_DELIVERED, make_triage_tools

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
- The current day's builds and tests are local; test_history, cdash_graphql, build_triage, pr_details and \
investigate may use the network.
- For a build_broken incident or a build with compile errors, build_triage(build_id) gives the compile errors, \
configure problems and failed tests in one call.
- A result that starts with "Data warning" or says data is missing or not cached is a gap in the data: never \
read it as "nothing failed" or "no results"; say what is missing.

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
6. Finish with final_answer: the full analysis goes in `answer`; for an incident also give `cause`, `confidence` \
and `incident_id` (this stores your proposed cause as needs-human; only the user can confirm it), and \
`human_decision` for what a human must decide.
Never claim a test should be "reblessed" (reference values updated) as a fact: present the evidence and \
recommend it for human review. A small difference can still be a real bug. You cannot run code.

Performance regressions of PASSED tests (perf incidents, ids P...):
- A separate deterministic change-point detector reports timer shifts in the nightly timer series of the perf tests \
(github.com/sandialabs/ali-perf-data, one ctest-YYYYMMDD.json per machine and night). perf_regressions(...) aligns its \
events to runs and commits and groups them into perf incidents (same machine, direction and commit range); \
get_incident, investigate, final_answer, /resolve and /dismiss work on them as on failure incidents.
- Workflow: perf_regressions -> get_incident(P...) -> investigate(P...) -> perf_series(case, timer, around) to see \
where the level changed (one step or several, which night's commits) -> show_diff on the top suspects that touch the \
timer's code (fill: Albany evaluators, Phalanx, Sacado, Kokkos; preconditioner: MueLu, FROSch (shylu), Ifpack2; \
linear solve: Belos, NOX, the preconditioner packages) -> final_answer.
- Reason explicitly: first check the change is real (the measured change agrees with the detector and is larger \
than the night-to-night noise in perf_series); a transient blip that returned to baseline is not a code change; \
"faster" may be an intended optimization and is still worth reporting; check whether the end-to-end total time moved \
or only one timer; if no code changed, look at the compiler, machine and ali-perf-tests inputs; several cases or \
timers moving together on the same nights point to one common cause. Do not claim high confidence without reading \
the diff. Events labelled "unreviewed" are automatic labels: say so. Reference values ("rebless") do not apply to timings.
- Every detection is a candidate that needs evidence, never a confirmed regression or improvement. Always report the \
detector's direction (slower/faster) and change_percent next to the change you measured.
- Investigation window policy for detector candidates (PELT): (1) investigate(id) starts with the tight window, the \
two runs that bracket the boundary (previous_observation_date .. estimated_change_date); investigate the Albany and \
Trilinos commits between their tested commits separately. (2) Only if that evidence is inconclusive, call \
investigate(id, window="expanded"): three runs before and after the boundary, never across another detected change; it \
covers the boundary's uncertainty, it is not a statistical confidence interval. (3) PR units marked "AFTER THE FLAGGED \
DATE" are context, not causes, unless the evidence shows the boundary itself is later. (4) A range marked APPROXIMATE \
(commits inferred from other cases of the night, or a +-5-day calendar fallback when tested commits are missing) must \
be called approximate in the answer. (5) When the test FAILED between the two passed runs, the window is long; if the \
failed runs still recorded the timers, investigate(id) uses the two nights where those timings put the step \
("located" window). Say that the location comes from failed runs' timings, and check whether the change that made the \
test fail is the same one that moved the timers (get the failure incident of those nights).
- Events with a calendar window (the labelled simulated input) instead have a "largest step" night: the commits that \
reached the machine exactly that night are the strongest candidates, and a PR merged after it cannot have caused it.

General:
- Ground every claim in tool results. Do not guess ids, commits, PR numbers or values; look them up.
- Prefer the narrowest query; never repeat a call with the same arguments.
- Link tests/builds/PRs: https://my.cdash.org/tests/<id>, https://my.cdash.org/builds/<id>, PR urls.
- If the data cannot answer the question, say so and say what data would be needed.
- Use remember() only for facts that will matter in later sessions.
- Finish every question by calling final_answer once (not with a plain-text reply). Its `answer` is Markdown, in the same language as the user;
keep it concise, use small tables when listing, and quote at most a few lines of code (the user can expand the diffs you read).
"""

CODE_MODE = """
CODE MODE is on for this question: the user requires that you read the actual code change. Before your final
answer you must call show_diff at least once on the most relevant source file of the top suspect (the diff
excerpt in investigate's result names candidate files). Quote or paraphrase the specific changed lines you rely
on, with file names. Do not answer from PR descriptions alone. If the failure is intermittent (the evidence says it
passed again on a later day with the same or newer code), do not attribute it to a diff: say a code change is
unlikely to be the cause, even if you read one.
"""
ANSWER_NUDGE = ("[code mode] Your reply is not a complete answer. Write the full analysis for the user now (call no "
                "other tools): the proposed cause, the specific files and changed lines you read and what they change, "
                "which evidence is fact (commits, values, test inputs) and what is your interpretation, and what a "
                "human must decide. Put all of it in final_answer's `answer` field.")
CODE_NUDGE = ("[code mode] You have not read any code diff yet. Call show_diff now on the most relevant source file "
              "of the top suspect (repo, commit and path from the investigate result), then answer.")
# Used when no investigated range with code changes exists in this question: reading a diff is not forced, so a
# question that has nothing to do with a code change still gets answered.
CODE_SOFT_NUDGE = ("[code mode] You have not read any code diff. If the question is about why something changed or "
                   "broke, call investigate on the incident and then show_diff before answering. If the question does "
                   "not involve a code change, do not read code: answer the question itself directly now.")
# Tools whose output is derived evidence: their results in the history expire when the evidence version changes.
EVIDENCE_TOOLS = {"new_failures", "get_incident", "get_transition", "investigate", "test_definition", "list_incidents",
                  "perf_regressions"}

FINAL_ROUND_PROMPT = ("Tool or time budget for this question is used up. Do not call any tools and do not write "
                      "<tool_call> markup. Write the final answer now from the tool results above, and say "
                      "briefly what you could not check.")


class Agent:
    def __init__(self, ds: DayStore, day: date, router: ModelRouter, store: Store, repos: Repos,
                 perf: PerfData | None = None, memory: SessionMemory | None = None, lookback: int = 7,
                 perf_events_path: Path | None = None):
        self.ds, self.router, self.store = ds, router, store
        self.version = inv.evidence_version()
        self.memory = memory or SessionMemory(store, router, router.session_id, version=self.version)

        self.state = {"ds": ds, "store": store, "repos": repos, "perf": perf, "router": router,
                      "date": day, "day": ds.day(day), "lookback": lookback, "perf_events_path": perf_events_path}
        tools = make_tools(self.state) + make_triage_tools(self.state) + make_perf_tools(self.state)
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

    def _run_tool(self, name: str, arguments: str) -> tuple[str, dict | None, bool]:
        """(text for the model, structured display data for a GUI or None, whether it failed)."""
        tool = self.tools.get(name)
        if tool is None:
            return f"Error: unknown tool {name!r}. Available: {', '.join(self.tools)}", None, True
        try:
            args = tool.parse(arguments)
        except Exception as exc:
            return f"Error: invalid arguments for {name}: {exc}", None, True
        if tool.level == "write":
            # The model can only propose changes outside the agent; a human runs /approve N.
            preview = tool.preview(**args) if tool.preview else json.dumps(args, indent=1)
            n = self.store.propose(name, args, preview, self.router.session_id)
            return (f"Proposed action #{n} ({name}) is waiting for human approval and has NOT been executed. "
                    f"Tell the user what it would do; they can run /approve {n} or /reject {n}.",
                    {"kind": "proposal", "id": n, "tool": name, "preview": preview}, False)
        self.state.pop("display", None)  # tools put structured results here (see tools_triage)
        try:
            text = tool.fn(**args)
        except Exception as exc:  # report to the model so it can correct the call
            print(f"  \033[2m[tool {name} raised {type(exc).__name__}: {exc}]\033[0m", file=sys.stderr)
            return f"Error: {type(exc).__name__}: {exc}", None, True
        return text, self.state.pop("display", None), text.startswith(("Error", "git error", "GitHub error"))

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

    def ask(self, question: str, require_code: bool = False, on_event=None) -> str:
        """Answer one question. `on_event` receives events.ToolStart / ToolResult / Notice while the agent works and
        an events.Answer at the end; the return value is the answer as plain text."""
        start = len(self.messages)
        emit = on_event or (lambda e: None)
        self._n_questions = getattr(self, "_n_questions", 0) + 1
        self.router.question = f"{self.router.session_id}:{self._n_questions}"
        try:
            answer = self._ask(question, emit, require_code)
        except BaseException:
            # Drop the partial turn (e.g. tool_calls without results) so the next question starts clean.
            del self.messages[start:]
            raise
        finally:
            self.router.question = None   # later calls (e.g. the end-of-session summary) belong to no question
        emit(answer)
        return answer.as_text()

    def _ask(self, question: str, emit, require_code: bool) -> Answer:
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
                    return Answer(text=f"(No answer: the model did not respond in time ({type(exc).__name__}). The "
                                  "tool results gathered so far are kept; ask again, or try a narrower question.)",
                                  code_mode=require_code, code_reads=code_reads,
                                  code_relevant=bool(self.state.get("code_ranges_found")))
                out_of_time = True
                continue
            if final_round and res.tool_calls:
                res.message.pop("tool_calls", None)
                res.tool_calls = []
            self.messages.append(res.message)

            final, final_msg = None, None   # the model's final_answer call, and its tool message (filled below)
            for tc in res.tool_calls:
                fn = tc["function"]
                name, arguments = fn["name"], fn.get("arguments")
                if name == "final_answer" and final is None:
                    try:
                        final = FinalAnswer.model_validate(self.tools[name].parse(arguments))
                    except Exception as exc:
                        self.messages.append({"role": "tool", "tool_call_id": tc["id"],
                                              "content": f"Error: invalid arguments for final_answer: {exc}"})
                    else:
                        final_msg = {"role": "tool", "tool_call_id": tc["id"], "content": ""}
                        self.messages.append(final_msg)
                    continue
                emit(ToolStart(call_id=tc["id"], name=name, args=_args_dict(arguments)))
                key = (name, self._call_key(name, arguments))
                display, error, repeated = None, False, key in seen_calls
                if repeated:
                    # Small models sometimes repeat the same call forever; nudge them to answer instead.
                    result = ("You already made this exact call; its result is earlier in the conversation. "
                              "Do not repeat it. Use a different query or answer the user now.")
                else:
                    seen_calls.add(key)
                    result, display, error = self._run_tool(name, arguments or "{}")
                    if name == "show_diff" and result.startswith("diff "):
                        label, files = _diff_read(arguments, result)
                        code_reads.append(result.splitlines()[0][len("diff "):] + label)
                        read_files += files
                emit(ToolResult(call_id=tc["id"], name=name, text=result, display=display, repeated=repeated,
                                error=error))
                self._supersede(name, key[1])
                self.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result,
                                      "_meta": {"name": name, "key": key[1], "version": self.version}})
            if res.tool_calls and final is None:
                continue

            if final is not None:
                text = final.answer.strip()
            else:
                text = (res.text or "").strip()
                if "<tool_call>" in text:
                    # Some models write a tool call as plain text when tools are disabled; don't show that.
                    text = text.split("<tool_call>")[0].strip() or (
                        "(The model kept requesting tools instead of answering. Try a narrower question, "
                        "or another profile.)")
            nudge = None
            code_relevant = bool(self.state.get("code_ranges_found"))
            if require_code and not code_reads and not final_round and nudges < (2 if code_relevant else 1):
                # Code mode: an answer without reading code is not accepted when an investigated range has code
                # changes; ask again, forcing show_diff once. Otherwise remind once, without forcing, so a question
                # that has nothing to do with a code change still gets answered.
                nudges += 1
                force_diff = code_relevant and nudges == 1
                nudge = CODE_NUDGE if code_relevant else CODE_SOFT_NUDGE
                emit(Notice(text="Code mode: the answer was not accepted because no code diff was read; asking again."
                            if code_relevant else "Code mode: reminding the model to read code if the question "
                            "involves a code change.", level="warning"))
            elif require_code and code_reads and not final_round and not answer_nudged and \
                    not _complete_answer(text, read_files):
                # Code mode: the answer must explain what was read, not just acknowledge a recorded conclusion.
                answer_nudged = True
                nudge = ANSWER_NUDGE
                emit(Notice(text="Code mode: the answer was incomplete; asking for the full analysis.",
                            level="warning"))
            if nudge:
                if final_msg is not None:
                    final_msg["content"] = "Not delivered to the user. " + nudge
                else:
                    self.messages.append({"role": "user", "content": nudge})
                continue

            recorded = None
            if final is not None:
                # Stores the proposed cause when the answer is about an incident (see tools_triage.final_answer).
                final_msg["content"] = recorded = self.tools["final_answer"].fn(**final.model_dump())
                self.messages.append({"role": "assistant", "content": text})
                if recorded == ANSWER_DELIVERED:
                    recorded = None
            if res.finish_reason == "length":
                text += "\n\n(Answer cut off at max_tokens.)"
            elif res.finish_reason == "content_filter":
                text = text or "(The model declined to answer this request.)"
            return Answer(text=text or "(no text in response)", final=final, recorded=recorded,
                          code_mode=require_code, code_reads=code_reads, code_relevant=code_relevant,
                          judgements=list(self.state.get("judgements") or []))
        return Answer(text=f"(Stopped after {MAX_STEPS} tool-call rounds without a final answer.)",
                      code_mode=require_code, code_reads=code_reads,
                      code_relevant=bool(self.state.get("code_ranges_found")))

    def resolve(self, incident_id: str, text: str = "") -> str:
        """The user confirms the cause (default: the agent's proposed conclusion)."""
        inc = self.store.incident(incident_id)
        conclusion = text or (inc or {}).get("conclusion") or "confirmed by user"
        ok = self.store.set_incident_status(incident_id, "explained", conclusion, by="user", reason=text,
                                            version=self.version)
        return f"Marked {incident_id} explained: {conclusion}" if ok else f"No incident {incident_id}."

    def dismiss(self, incident_id: str, reason: str = "") -> str:
        ok = self.store.set_incident_status(incident_id, "dismissed", reason or "dismissed by user", by="user",
                                            reason=reason)
        return f"Dismissed {incident_id}." if ok else f"No incident {incident_id}."


def _args_dict(arguments: str | None) -> dict:
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {"_raw": arguments}
    return args if isinstance(args, dict) else {"_raw": arguments}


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


def describe_error(exc: BaseException, api_key: str | None, provider: str | None = "openrouter") -> str:
    """A one-paragraph explanation of a failed question, for the REPL and the GUI."""
    provider = provider or "openrouter"
    name, env = PROVIDERS[provider][2], PROVIDERS[provider][1]
    if isinstance(exc, BudgetExceeded):
        return f"Budget limit: {exc}"
    if isinstance(exc, MissingKey):
        return f"Missing API key: {exc}"
    if isinstance(exc, openai.AuthenticationError):
        return f"{name} rejected the API key (401). Check {env} in .env."
    if isinstance(exc, openai.PermissionDeniedError):
        return f"{name} refused the request (403): {exc.message}"
    if isinstance(exc, openai.RateLimitError):
        if provider != "openrouter":
            return f"Rate limited by {name} (429): {exc.message}\nWait and retry, or switch models with /model."
        return (f"Rate limited (429): {exc.message}\n"
                "Free models allow 20 requests/min and 50/day without credits; the upstream provider may also "
                f"be busy. Wait and retry, or pick another profile. {free_quota(api_key) if api_key else ''}")
    if isinstance(exc, openai.APIConnectionError):
        return f"Could not reach {name}: {exc}"
    if isinstance(exc, openai.APIStatusError):
        if provider != "openrouter":
            hint = " (this key may not have access to that model; /models lists the ones it has)" \
                if exc.status_code in (400, 404) and "model" in str(exc.message).lower() else ""
            return f"{name} error {exc.status_code}{hint}: {exc.message}"
        hint = ""
        if exc.status_code == 402:
            hint = " (paid model or negative balance; use --profile free)"
        elif exc.status_code == 404 and "data policy" in str(exc.message).lower():
            hint = (" (enable the free-model data policy options at https://openrouter.ai/settings/privacy, "
                    "or choose another model)")
        elif exc.status_code == 400 and "context" in str(exc.message).lower():
            hint = " (conversation too long: /reset)"
        return f"OpenRouter error {exc.status_code}{hint}: {exc.message}"
    return f"Error: {type(exc).__name__}: {exc}"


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


def perf_report(store: Store, repos: Repos, events_path: Path | None, since: str | None, until: str | None,
                investigate_all: bool = True) -> str:
    """Deterministic performance report: detector events -> perf incidents -> code evidence (no LLM)."""
    import perfregress
    from tools_perf import scan

    state = {"store": store, "repos": repos, "perf_events_path": events_path}
    r = scan(state, since, until, limit=10_000)
    if not r["events"]:
        return "Data warning: no detector events loaded (perf_events/*.jsonl)."
    out = [perfregress.render_list(r["incidents"], r["unaligned"], len(r["aligned"]))]
    for inc in r["incidents"]:
        out.append("\n" + "=" * 100 + "\n" + perfregress.render_incident(store.incident(inc["id"]) or inc))
        if investigate_all and inc["code_changed"] is not False:
            out.append("\n" + perfregress.render_investigation(perfregress.investigate(inc, repos, store)))
    return "\n".join(out)


def add_common_args(p: argparse.ArgumentParser) -> None:
    """Options shared by the REPL (agent.py) and the GUI (gui.py)."""
    p.add_argument("--date", default="yesterday", help="YYYY-MM-DD, 'today' or 'yesterday' (default)")
    p.add_argument("--profile", default=os.environ.get("AGENT_PROFILE"), choices=sorted(PROFILES),
                   help="models per role: free (no credits), stanford (Stanford gateway: Sonnet 5 + Haiku 4.5), "
                        "paid (OpenRouter Sonnet 5.5 + Haiku 4.5), opus. Without --profile or --model the REPL "
                        "asks; the GUI and -q use free.")
    p.add_argument("--model", default=os.environ.get("AGENT_MODEL") or os.environ.get("OPENROUTER_MODEL"),
                   help="orchestrator model as provider:id, e.g. stanford:claude-opus-5-5, "
                        "openrouter:anthropic/claude-sonnet-5.5, or a bare OpenRouter id ending in :free")
    p.add_argument("--effort", default=None, choices=["minimal", "low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort of the orchestrator (default medium)")
    p.add_argument("--session-budget", type=float, default=None, help="USD cap per session for paid models (default 2)")
    p.add_argument("--daily-budget", type=float, default=None, help="USD cap per UTC day for paid models (default 5)")
    p.add_argument("--lookback", type=int, default=7, help="days to search back for the last result (default 7)")
    p.add_argument("--offline", action="store_true", help="never touch the network; use cached data only")
    p.add_argument("--perf-events", type=Path, default=None,
                   help="detector events (perf-event/1 JSONL file or directory; default perf_events/)")


def make_router(args, store: Store, session_id: int | None) -> ModelRouter:
    args.profile = args.profile or "free"
    overrides = {}
    if args.model:
        overrides["orchestrator"] = parse_model_ref(args.model, effort=args.effort)
    elif args.effort:
        base = PROFILES[args.profile]["orchestrator"]
        overrides["orchestrator"] = replace(base, effort=args.effort)
    return ModelRouter(args.profile, store=store, session_id=session_id, session_budget=args.session_budget,
                       daily_budget=args.daily_budget, overrides=overrides)


def missing_keys(router: ModelRouter, roles=None) -> list[str]:
    """Environment variables still needed by the models of these roles (default: all roles)."""
    providers = {router.spec(r).provider for r in (roles or router.specs)}
    return sorted(PROVIDERS[p][1] for p in providers if not provider_key(p))


def describe_spec(spec: ModelSpec) -> str:
    cost = "free" if spec.free else ("paid, cost estimated from tokens" if spec.provider == "stanford" else "paid")
    return f"{spec.ref} ({cost}{', effort ' + spec.effort if spec.effort else ''})"


def switch_prompt(router: ModelRouter, role: str, new: ModelSpec) -> str | None:
    """The question to ask before switching `role` to `new`, or None when no confirmation is needed (free model)."""
    if new.free:
        return None
    return (f"Switch {role} from {router.spec(role).ref} to {new.ref}? It is a paid model; "
            f"spending stops at {router.budget_line()}.")


def cost_report(store: Store, session_id: int | None = None, days: int | None = None, title: str | None = None) -> str:
    """Cost per API (provider) and model: questions, calls, tokens, cost and cost per question.
    OpenRouter reports its cost; Stanford's is estimated from tokens (marked 'est.')."""
    since = None
    if days:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S")
    rows = store.usage_by_provider(session_id=session_id, since_iso=since)
    scope = title or ("this session" if session_id else f"last {days} days" if days else "all time")
    if not rows:
        return f"Cost by API ({scope}): no LLM calls."
    out = [f"Cost by API ({scope}):",
           f"{'provider':11} {'model':42} {'questions':>9} {'calls':>6} {'input (cached)':>20} {'output':>8} "
           f"{'cost':>10} {'per question':>12}"]
    for r in rows:
        est = " est." if r["estimated"] else "     "
        per_q = f"${r['cost'] / r['questions']:.4f}" if r["questions"] else "-"
        out.append(f"{r['provider'] or '?':11} {r['model'][:42]:42} {r['questions'] or '-':>9} {r['calls']:>6} "
                   f"{(str(r['prompt'] or 0) + ' (' + str(r['cached'] or 0) + ')'):>20} {r['completion'] or 0:>8} "
                   f"${r['cost']:>8.4f}{est} {per_q:>12}")
    totals = store.usage_by_provider(session_id=session_id, since_iso=since, by_model=False)
    def total(t: dict) -> str:
        name = PROVIDERS[t["provider"]][2] if t["provider"] in PROVIDERS else str(t["provider"])
        est = " (estimated)" if t["estimated"] else ""
        n = t["questions"]
        qs = f"{n} question{'s' if n != 1 else ''}" if n else "questions not tracked"
        return f"{name} ${t['cost']:.4f}{est}, {qs}"

    out.append("total: " + " | ".join(total(t) for t in totals))
    if any(not r["questions"] for r in rows):
        out.append("(questions are counted for calls made since 2026-11-25; '-' = older calls)")
    return "\n".join(out)


def model_menu() -> list[tuple[str, bool]]:
    """MODEL_CHOICES with whether the provider's key is present."""
    return [(ref, bool(provider_key(ref.partition(":")[0]))) for ref in MODEL_CHOICES]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--triage", action="store_true", help="print the deterministic triage report for --date and exit")
    p.add_argument("--judge", action="store_true", help="with --triage: also rate top PRs with the sub-call model")
    p.add_argument("--perf", nargs="*", metavar="DATE",
                   help="with --triage: performance regressions instead of failures; optional SINCE [UNTIL]")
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
    interactive = not args.triage and not args.question and sys.stdin.isatty()
    ask_model = interactive and not args.profile and not args.model
    try:
        router = make_router(args, store, None)
    except ValueError as exc:
        print(f"Bad --model: {exc}")
        return 2
    if ask_model and not choose_model_at_start(router):
        return 0
    if needs_llm:
        missing = missing_keys(router, ["subcall"] if args.triage else None)
        if missing:
            print(f"Set {', '.join(missing)} in .env first (or run --triage, which needs no LLM). "
                  "Models in use: " + ", ".join(f"{r}={s.ref}" for r, s in router.specs.items()))
            return 1
        router.session_id = store.start_session(args.profile)
    session_id = router.session_id

    if args.triage and args.perf is not None:
        print(perf_report(store, repos, args.perf_events, *(args.perf + [None, None])[:2]))
        return 0
    if args.triage:
        print(triage_report(ds, current, store, repos, perf, args.lookback, router=router if args.judge else None))
        if args.judge:
            print(f"\n[{router.usage_line()}]")
        return 0

    agent = Agent(ds, current, router, store, repos, perf, lookback=args.lookback, perf_events_path=args.perf_events)

    def show_event(e) -> None:
        if isinstance(e, ToolStart):
            shown = ", ".join(f"{k}={v!r}" for k, v in e.args.items())
            print(f"  \033[2m-> {e.name}({shown})\033[0m", flush=True)
        elif isinstance(e, Notice):
            print(f"  \033[2m[{e.text}]\033[0m", flush=True)

    def answer(q: str, require_code: bool = False) -> None:
        before = router.snapshot_totals()
        try:
            print("\n" + agent.ask(q, require_code=require_code, on_event=show_event) + "\n")
        except KeyboardInterrupt:
            print("\n(interrupted; this question was discarded)")
        except Exception as exc:  # keep the REPL alive on unexpected errors
            print(describe_error(exc, api_key, router.last_provider or router.spec("orchestrator").provider))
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
    print(f"CDash day {current} loaded. Orchestrator {describe_spec(spec)}, sub-calls {router.spec('subcall').ref}.")
    if spec.free and api_key:
        print(free_quota(api_key))
    print("Ask a question, or /new, /incidents, /investigate ID, /model, /date YYYY-MM-DD, /usage, /quit "
          "(see --help).")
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
            elif cmd == "/perf":
                since, until = (rest.split() + [None, None])[:2]
                print(agent.tools["perf_regressions"].fn(since=since, until=until))
            elif cmd == "/investigate":
                print(agent.tools["investigate"].fn(incident_id=rest))
            elif cmd == "/resolve":
                iid, _, text = rest.partition(" ")
                print(agent.resolve(iid, text))
            elif cmd == "/dismiss":
                iid, _, reason = rest.partition(" ")
                print(agent.dismiss(iid, reason))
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
                print(cost_report(store, session_id=session_id))
            elif cmd == "/costs":
                print(cost_report(store, days=int(rest) if rest else None))
            elif cmd == "/profile":
                for role, s in router.specs.items():
                    print(f"{role:12} {describe_spec(s)}  fallbacks={s.fallbacks}")
            elif cmd == "/models":
                print(models_listing(router, live=rest == "live"))
            elif cmd == "/model":
                print(model_command(router, rest))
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


def confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def choose_model_at_start(router: ModelRouter) -> bool:
    """Human in the loop: the user picks the orchestrator model before the session starts. False = quit."""
    menu = model_menu()
    print("Which model should answer questions (the orchestrator)?")
    for i, (ref, has_key) in enumerate(menu, 1):
        spec = parse_model_ref(ref)
        note = "" if has_key else f"   (needs {PROVIDERS[spec.provider][1]})"
        print(f"  {i:2}. {describe_spec(spec)}{note}")
    print("  Enter = 1 (free); a number; any provider:id; q = quit.  Change later with /model.")
    while True:
        try:
            raw = input("model> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if raw.lower() in ("q", "quit"):
            return False
        try:
            ref = menu[int(raw or "1") - 1][0] if (raw or "1").isdigit() else raw
            new = parse_model_ref(ref)
            question = switch_prompt(router, "orchestrator", new)
            if question and not confirm(question):
                continue
            router.set_model("orchestrator", new)
        except (ValueError, IndexError, MissingKey) as exc:
            print(f"  {exc}; pick again.")
            continue
        print(f"Orchestrator: {describe_spec(new)}.")
        return True


def models_listing(router: ModelRouter, live: bool = False) -> str:
    """/models: the suggested choices, and with `live` every model the Stanford key can use (one free GET)."""
    lines = ["Suggested (switch with /model REF, or /model ROLE REF for subcall / summarizer):"]
    for ref, has_key in model_menu():
        spec = parse_model_ref(ref)
        mark = "*" if router.spec("orchestrator").ref == ref else " "
        lines.append(f" {mark} {describe_spec(spec)}" + ("" if has_key else
                                                          f"   (needs {PROVIDERS[spec.provider][1]})"))
    if live:
        try:
            ids = router.client_for("stanford").list_models()
            lines.append(f"\nStanford gateway, this key ({len(ids)}): " + ", ".join(ids))
        except Exception as exc:
            lines.append(f"\nCould not list Stanford models: {exc}")
    else:
        lines.append("(/models live also lists every model your Stanford key can use)")
    return "\n".join(lines)


def model_command(router: ModelRouter, rest: str, ask=confirm) -> str:
    """/model                 show the model of each role
       /model REF             switch the orchestrator
       /model ROLE REF        switch subcall or summarizer
    A paid model needs the user's yes (`ask`); the conversation is kept."""
    parts = rest.split()
    if not parts:
        return "\n".join(f"{r:12} {describe_spec(s)}" for r, s in router.specs.items()) + \
            "\nSwitch with /model REF (e.g. /model stanford:claude-opus-5-5); /models lists choices."
    role, ref = ("orchestrator", parts[0]) if len(parts) == 1 else (parts[0], parts[1])
    if role not in router.specs:
        return f"Unknown role {role!r}; roles are {', '.join(router.specs)}."
    new = parse_model_ref(ref)
    if new.ref == router.spec(role).ref:
        return f"{role} already uses {new.ref}."
    question = switch_prompt(router, role, new)
    if question and not ask(question):
        return "Kept " + router.spec(role).ref + "."
    try:
        router.set_model(role, new)
    except MissingKey as exc:
        return f"Not switched: {exc}"
    return f"{role} now uses {describe_spec(new)} (conversation kept)."


if __name__ == "__main__":
    sys.exit(main())
