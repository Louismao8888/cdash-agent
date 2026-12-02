# CDash Triage Agent for Albany

An evidence-driven assistant for the nightly testing of [Albany](https://github.com/sandialabs/Albany) and
Albany Land Ice (ALI). It reads the results published on [CDash](https://my.cdash.org/index.php?project=Albany),
finds tests that newly fail and passing tests whose performance changes, and traces each finding to the commits
and pull requests that could have caused it. A language model explains the evidence, and a person makes the final
decision.

[Overview](#overview) · [Getting started](#getting-started) · [Usage](#usage) ·
[Performance regressions](#performance-regressions) · [Models and cost](#models-and-cost) ·
[Architecture](#architecture) · [Development](#development)

---

## Table of contents

- [Overview](#overview)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Performance regressions](#performance-regressions)
- [Models and cost](#models-and-cost)
- [Memory](#memory)
- [Architecture](#architecture)
- [Data sources and provenance](#data-sources-and-provenance)
- [Known data issues](#known-data-issues)
- [Development](#development)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Overview

### What it does

- **Failure triage.** For a given test day the agent finds every test that went from PASSED to FAILED. It parses the
  regression comparison (computed and expected values, tolerances) and identifies the machine, the build and the
  pair of tested Albany and Trilinos commits. Tests that broke together for the same reason are grouped into one
  incident.
- **Performance regressions.** It takes change-point candidates from a PELT detector that runs over the nightly
  timers of passing performance tests. Each candidate is checked against the raw timings, and its commit window is
  narrowed according to an explicit window policy.
- **Code investigation.** It lists the commits and pull requests between the last good run and the first bad run in
  Albany, Trilinos and the ALI performance-test inputs, and ranks them with deterministic signals. The model then
  reads the relevant diffs.
- **Explanation with a human in the loop.** The model answers in natural language and cites the tool results it
  relied on. Each answer ends in a structured conclusion with a confidence level and a question for a person.

### Design principles

1. **Deterministic first.** Ordinary, tested code does the detection, parsing, grouping, commit ranges and
   pull-request attribution. The language model never computes these. It reads their output and writes the
   explanation.
2. **Evidence before conclusions.** A detection is a candidate until the data confirms it. Claims are grounded in
   tool results, and each conclusion says how confident it is and what a person still has to decide.
3. **The person decides.** Users choose the model, approve paid models and any write action, and confirm or dismiss
   every conclusion.
4. **Reproducible and offline-capable.** Every fetched artifact is cached. With `--offline` the agent replays from the
   cache and never touches the network.

## Getting started

### Prerequisites

- Python 3 (developed and tested with Python 3.13).
- Git. The agent keeps partial clones of the investigated repositories under `data/repos/`.
- Network access to my.cdash.org, GitHub and the chosen model provider. None of these are needed with `--offline`.
- A key for at least one model provider: [OpenRouter](https://openrouter.ai) or the Stanford AI API Gateway. The
  deterministic reports (`--triage`) need no key.

### Installation

```bash
git clone https://github.com/Louismao8888/cdash-agent.git
cd cdash-agent
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The performance detector in `model/` has its own environment; see
[Setting up the detector](#setting-up-the-detector).

### Configuration

Credentials are read from a `.env` file in the repository root. The file is listed in `.gitignore` and must never
be committed. Provide only the keys you use; variables already set in the environment take precedence.

```dotenv
GITHUB_TOKEN=github_pat_...
OPENROUTER_API_KEY=sk-or-v1-...
STANFORD_AI_API_KEY=...
```

| Variable | Purpose |
|---|---|
| `GITHUB_TOKEN` | Read-only access to public repositories. It raises the GitHub API limit from 60 to 5,000 requests per hour. It is optional: without it, pull-request attribution falls back to local matching. |
| `OPENROUTER_API_KEY` | Models served by OpenRouter, both free and paid. |
| `STANFORD_AI_API_KEY` | Models served by the Stanford AI API Gateway. |

The following optional variables tune the agent's behavior:

| Variable | Default | Meaning |
|---|---|---|
| `AGENT_PROFILE` | `free` | Model profile; see [Profiles](#profiles). |
| `AGENT_MODEL` | — | Orchestrator model as `provider:id`; overrides the profile. |
| `AGENT_SESSION_BUDGET_USD` | `2` | Spending cap per session for paid models. |
| `AGENT_DAILY_BUDGET_USD` | `5` | Spending cap per UTC day for paid models. |
| `AGENT_LLM_TIMEOUT_S` | `60` | Longest silence allowed while a response is streaming. |
| `AGENT_LLM_REQUEST_LIMIT_S` | `90` | Wall-clock limit for a single model request. |
| `AGENT_QUESTION_DEADLINE_S` | `150` | Wall-clock limit for a question, after which the agent must answer. |

### Quick start

```bash
# An interactive session for one test day (asks which model to use)
.venv/bin/python agent.py --date 2026-10-07

# A deterministic triage report, without any language model
.venv/bin/python agent.py --triage --date 2026-10-07

# The web interface, served at http://127.0.0.1:8080
.venv/bin/python gui.py --date 2026-10-07
```

## Usage

### Command-line options

`agent.py` and `gui.py` share the following options:

| Option | Description |
|---|---|
| `--date D` | Test day: `YYYY-MM-DD`, `today` or `yesterday` (the default). |
| `--profile NAME` | Models per role: `free`, `stanford`, `paid` or `opus`. |
| `--model REF` | Orchestrator model as `provider:id`, for example `stanford:claude-opus-5-5`. |
| `--effort LEVEL` | Reasoning effort of the orchestrator: `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. |
| `--session-budget USD`, `--daily-budget USD` | Spending caps for paid models. |
| `--lookback N` | Days to search back for a test's last result (default 7). |
| `--offline` | Use cached data only. Network tools report an error rather than return empty results. |
| `--perf-events PATH` | Detector events to read (a `perf-event/1` JSONL file or a directory). |

`agent.py` also accepts:

| Option | Description |
|---|---|
| `--triage` | Print the deterministic triage report for `--date` and exit. |
| `--judge` | With `--triage`: also rate the top pull requests with the sub-call model. |
| `--perf [SINCE [UNTIL]]` | With `--triage`: report performance regressions instead of failures. |
| `-q`, `--question TEXT` | Ask one question and exit. |
| `--code` | With `-q`: the model must read code diffs before answering (as `/code`). |

`gui.py` also accepts `--host` (default `127.0.0.1`, local access only) and `--port` (default `8080`).

### Interactive commands

Commands marked with an asterisk run deterministic code only. They make no model call and cost nothing.

| Command | Description |
|---|---|
| `/new [DATE]` \* | New failures (PASSED → FAILED) of the day, grouped into incidents. |
| `/code QUESTION` | Ask a question that must be answered from the code. If the model has not read a diff with `show_diff`, it is asked once more and `show_diff` is forced; if it still has not, the answer carries a warning. The answer lists the diffs that were actually read. |
| `/incidents [STATUS]` \* | Stored incidents: `open`, `explained`, `needs-human`, `dismissed` or `all`. |
| `/incident ID` \* | One incident in full. |
| `/investigate ID` \* | The commit, pull-request and file evidence behind an incident, either a failure (`I…`) or a performance incident (`P…`). |
| `/perf [SINCE [UNTIL]]` \* | Performance regressions of passing tests: detector events, aligned and grouped into incidents. |
| `/resolve ID [CONCLUSION]` \* | Confirm the cause and mark the incident explained. Without a conclusion, the model's proposed one is used. The model itself can only mark an incident `needs-human`. |
| `/dismiss ID REASON` \* | Mark an incident as requiring no action. |
| `/remember TEXT`, `/notes [WORDS]` \* | Save a note that later sessions can see, or search the notes. |
| `/pending`, `/approve N`, `/reject N [REASON]` \* | Review the write actions the model has proposed. They run only after approval. |
| `/usage`, `/profile` \* | Token use and cost by role, and the models in use. |
| `/model [ROLE] [REF]` \* | Show the model of each role, or switch one: `/model stanford:claude-opus-5-5` changes the orchestrator, and `/model subcall stanford:claude-haiku-4-5` changes another role. Switching to a paid model asks for confirmation. The conversation is kept. |
| `/costs [DAYS]` \* | Cost per provider and model: questions, calls, tokens, total cost and average cost per question. All history by default; `/costs 7` shows the last seven days. |
| `/models [live]` \* | The recommended models. With `live`, also every model available to the Stanford key. |
| `/date D`, `/refresh` | Switch the test day (the conversation is kept), or refetch the day's data. |
| `/reset`, `/quota`, `/quit` | Clear the conversation, show the remaining free-tier requests, or exit. |

### Web interface

`gui.py` is a [NiceGUI](https://nicegui.io) application built on the same `Agent` as the REPL. All browser tabs share
one conversation.

- **Model selection.** A selector in the header decides which model answers. A lock marks a provider whose key is
  missing, and any `provider:id` can be typed in. Choosing a paid model opens a confirmation dialog. The model cannot
  be changed while it is answering.
- **Cost.** The payments button opens the cost report for the session, the last 24 hours and all time, by provider
  and model (the same report as `/costs`).
- **Sidebar.** The day's new failures, the incident list filtered by status, and pending actions; none of these
  call a model. An incident card shows each test's computed and expected values, how far it exceeds the tolerance,
  and the commit pair. It offers *Investigate code*, *Ask the agent why*, *Confirm cause* and *Dismiss*.
- **Questions.** While the model works, each tool call appears as a line that turns from a spinner into a check mark.
  It expands into a structured card: diffs folded by file with syntax highlighting, pull requests with their signal
  labels, incidents with a comparison table. The *Read code* switch is the equivalent of `/code`.
- **Answers.** The model returns its answer through the `final_answer` tool, and the interface renders it as a
  conclusion card above the Markdown body. The card shows a summary, a confidence level, the proposed cause, the
  decision left to a person, evidence links and a confirmation button. Code blocks longer than eight lines start
  folded, CDash and GitHub links appear as labelled chips, and all Markdown is sanitized.
- **Language.** The interface is in English by default; a toggle in the header switches it to Chinese, and the
  choice is stored in `.nicegui/`. All interface strings live in `gui_i18n.py`. The model answers in the language of
  the question. The conversation is kept on the server, so switching languages or reloading the page loses nothing.

Under the hood, `Agent.ask(on_event=...)` emits the events defined in `events.py` (`ToolStart`, `ToolResult`,
`Notice`, `Answer`). A tool may put structured data for the interface in `state["display"]`, while the model only
sees text. Tools without a dedicated card are shown as collapsible raw text, so a new tool needs no interface work.

## Performance regressions

Besides PASSED → FAILED transitions, the agent analyzes performance tests that still pass but whose timers change
level. A PELT change-point detector in [`model/`](model/README.md) does the detection; its parameters, evaluation
and limitations are documented in [`model/MODEL_CARD.md`](model/MODEL_CARD.md). The agent aligns, investigates and
explains its candidates.

### Setting up the detector

`model/` has its own dependencies (numpy, pandas, scipy and ruptures) and a separate environment:

```bash
python3 -m venv model/.venv && model/.venv/bin/pip install -e ./model
```

### Running the detector

```bash
.venv/bin/python perfdetect.py
```

This single command takes about eight seconds and runs three steps:

1. **`prepare-sandia-observations --mode latest`** downloads the latest Blake `ctest-*.json` files from
   [sandialabs/ali-perf-data](https://github.com/sandialabs/ali-perf-data) and keeps the passing runs of the nine
   planned series. Each run uses a temporary cache, so the pinned cache in `model/` is left untouched.
2. **`flag-performance-changes`** finds change points with `model/config/pelt.json` (`l1`, `c = 1`, `min_size = 7`).
3. **`perfevents.from_pelt`** turns every boundary into a `candidate` event: evidence still needed, not a confirmed
   regression.

The events are written to `data/perf/pelt-latest.jsonl`. `data/perf/pelt-latest.json` records the ali-perf-data
revision, the analysis cut-off date and the event counts.

The agent reads this file by default. Until `perfdetect.py` has been run, it falls back to
`perf_events/label_master.jsonl`, which holds 101 events converted from the reference labels in
`perf_events/source/label_master.csv`. The two inputs are never mixed, and the first line of `perf_regressions` names
the one in use. `--perf-events PATH` selects another input, and `python perfevents.py check` validates one.

### Investigation window policy

For each candidate:

1. **Tight window (default).** The window runs from `previous_observation_date` to `estimated_change_date`: the last
   run of the old segment and the first run of the new one. Their tested Albany and Trilinos commits bound the range,
   and the two repositories are investigated separately (`investigate(id)`).
2. **Located window.** When the test failed between those two passing runs, the tight window spans the whole failing
   stretch. Failed runs usually still record their timers. If they show a clean step and stay at the new level
   afterwards, the agent investigates the two nights around that step instead, and says that the location rests on
   failed runs. For example, humboldt-1-10km_cop_fro_slu_np96 failed from October 7 to November 11, 2026. The failed
   runs narrowed its linear-solve slowdown from 137 commits to 5.
3. **Expanded window, when the evidence is inconclusive.** Use `investigate(id, window="expanded")`, or the *Expanded
   window* button in the interface. The true boundary may lie up to three runs from PELT's (the tolerance used for
   model selection), so this window covers observations *i − 4* to *i + 3* and never crosses a neighboring detected
   boundary. It reflects the uncertainty of the boundary estimate; it is **not** a statistical confidence interval.
   On the reference labels, 34 of the 36 shifts matched by PELT fall within the tight window, and all 36 within the
   expanded one.
4. **Context, not cause.** Pull requests that arrived after the flagged date (or after the located step) are marked
   as context and ranked last.
5. **Approximate ranges.** When the tested commits are unavailable, the range comes from the git history five days
   either side of the change date. MALI cases log no commits, so the commits of other cases from the same night are
   used. Both kinds of range are marked `APPROXIMATE`.

Reports always keep the detector's `direction` and `change_percent` beside the measured change. Every detection is
presented as a candidate awaiting evidence.

### Alignment, grouping and investigation

`perfregress.py` does this work deterministically:

- **Alignment.** Baselines use passing runs only, matching the detector's series. Failed nights are listed separately,
  and their timers are used only to locate a step, as described above. Before aligning, the agent fetches
  ali-perf-data if the local copy is older than the event. Timer display names are mapped to their JSON keys (the
  machine's `config.json` plus the names used in the 2022–2024 reports). The agent then computes the medians before
  and after, the measured change (and whether it confirms the detector), and how the case's other timers moved. A
  baseline never reaches past a neighboring change in the same series.
- **Grouping.** Events from the same machine, in the same direction and over the same commit range, form one
  performance incident. Its id is `P<yymmdd>-…` and its kind is `perf_slower`, `perf_faster` or `perf_transient`.
  Performance incidents share a table with failure incidents, so `get_incident`, `investigate`, `final_answer`,
  `/resolve`, `/dismiss` and the interface handle both.
- **Investigation.** The failure investigation's per-PR evidence is reused, ranked by the code behind each timer.
  Fill timers point to Albany evaluators, Phalanx, Sacado and Kokkos; preconditioner timers to MueLu, FROSch (ShyLU)
  and Ifpack2; solve timers to Belos and NOX. The detector's suspect packages are added. Edits to regression test
  values carry no weight here.
- **Model workflow.** `perf_regressions` → `get_incident(P…)` → `investigate(P…)` (with `window="expanded"` if
  needed) → `perf_series` (night-by-night values and commits) → `show_diff` → `final_answer`.

```bash
# A deterministic performance report for candidates since 2026-09-01
.venv/bin/python agent.py --triage --perf 2026-09-01
```

In the interface, the *Performance regressions* button lists the incidents of the 25 most recent candidates. A
performance incident card shows the detector's change and the measured change, the two runs and their commits, the
failed runs' step when there is one, and the timer table.

### Labeling and model selection

[`model/`](model/README.md) also contains the selection plan of representative series, the human labeling notebook,
the final reference labels and the model-selection study that chose the detector configuration. Install it with the
labeling extras and open `model/notebooks/Labeling.ipynb`:

```bash
python -m pip install -e './model[labeling]'
```

To flag changes in normalized observations directly:

```bash
flag-performance-changes --input observations.csv --config model/config/pelt.json --output events.jsonl
```

The notebook downloads and prepares the public Sandia data when its input is missing. See
[`model/README.md`](model/README.md) for the standalone download command and the input contract.

## Models and cost

### Choosing a model

The person, not the model, decides which model runs. When neither `--profile` nor `--model` is given, the REPL lists
the models before starting; pressing Enter selects the free default. The model can be switched at any time with
`/model`, or with the selector in the interface. A paid model always requires confirmation, and the model has no
tool to change models itself.

### Model references

Models are written as `provider:id`:

- `openrouter:anthropic/claude-sonnet-5.5`, `openrouter:nvidia/nemotron-3.5-super-vl:free`
- `stanford:claude-opus-5-5`, `stanford:gpt-5.5` (Stanford model names carry no vendor prefix)

Without a provider prefix, an id that contains `/` or ends in `:free` is an OpenRouter model; any other id is a
Stanford model.

### Profiles

`--profile` selects a set of models per role. One-shot questions (`-q`) and the interface default to `free`.

| Role | Purpose | `free` (default) | `stanford` | `paid` | `opus` |
|---|---|---|---|---|---|
| orchestrator | Multi-turn conversation with tool calls and memory | `nvidia/nemotron-3-ultra-550b-a55b:free` (falls back to 3.5-super-vl, then lightning) | `claude-sonnet-5` | `anthropic/claude-sonnet-5.5` | `anthropic/claude-opus-5.5` |
| subcall | Stateless JSON call: rates suspect pull requests | `nvidia/nemotron-3.5-super-vl:free` | `claude-haiku-4-5` | `anthropic/claude-haiku-4.5` | as `paid` |
| summarizer | Stateless call: compresses older conversation | as subcall | as subcall | as subcall | as subcall |
| *(no model)* | Detection, parsing, grouping, commit ranges, PR attribution, test-definition lookup | — | — | — | — |

### Stanford AI API Gateway

The gateway (`https://aiapi-prod.stanford.edu/v1`) is OpenAI-compatible.

- A key comes from the AI API Gateway request email and covers only the models chosen in the request; `/models live`
  lists them.
- Responses report tokens but no cost. Cost is estimated from `STANFORD_PRICES` in `llm.py`, counted against the
  same budgets and labelled *estimated*. Models missing from that table are priced at the Opus level ($5 / $25 per
  million input / output tokens), so the budget errs on the side of stopping early.
- There is no fallback model. Reasoning is off unless `--effort` is given (for Claude it enables extended thinking,
  which costs more), and the value is sent as `reasoning_effort`. Claude models receive `cache_control` here too, and
  prompt caching is effective.

### Budgets and cost accounting

- Paid models, across both providers, are capped per session (`--session-budget`, $2 by default) and per UTC day
  (`--daily-budget`, $5 by default). Reaching a cap stops the run with a message.
- Every call is recorded in the `llm_usage` table of `data/agent.db`: provider, model, tokens, cost, whether the cost
  is estimated, and the question it belongs to. Providers can therefore be compared by cost per question. Calls made
  before 2026-11-25 carry no question id and appear as `-`.
- For `anthropic/` and `google/gemini` models, the system prompt and the latest user message carry `cache_control`,
  so the shared prefix is served from the cache across tool rounds.

### OpenRouter free tier

Free models allow 20 requests per minute. Accounts that have never bought credits are limited to 50 requests per
day; after a purchase of at least $10 the limit is 1,000. Each tool round of a question counts as one request.

## Memory

Model APIs are stateless; memory is implemented by the agent.

1. **Conversation memory.** The history is sent with every step. Beyond a budget of about 60,000 tokens, older tool
   results are replaced with short placeholders. If that is not enough, the summarizer condenses the earliest turns
   into the system prompt and removes them from the history.
2. **Persistent memory** (`data/agent.db`). This holds incidents with their status and conclusions, human decisions,
   notes and the summary of the previous session. The summary is placed in the system prompt when a session starts, so
   each new session knows what was found and decided before. Investigations are cached per commit range.
3. **Notes.** The model can call `remember` and `recall`; users have `/remember` and `/notes`.

**Evidence freshness.** The evidence version combines `failparse.PARSER_VERSION` and
`investigate.INVESTIGATE_VERSION` (for example `p2.i4`).

- *Within a session*, results of derived-evidence tools such as `investigate` and `get_incident` record the version
  that produced them. When the version changes, they are replaced in the history with `[expired …]`. When a later
  question repeats the same call, the earlier result becomes `[superseded …]`.
- *Across sessions*, session summaries and incident conclusions record their version and are marked `STALE` in the
  system prompt when it no longer matches. Session summaries are written by a model and may be wrong; they are always
  presented as unverified, with ids and figures to be checked again with tools.

## Architecture

```mermaid
flowchart LR
    cdash[("CDash<br/>my.cdash.org")] --> snap["snapshot.py<br/>daily snapshot"]
    snap --> reg["history.py · regress.py<br/>PASSED → FAILED"]
    data[("ali-perf-data")] --> det["model/ · perfdetect.py<br/>PELT candidates"]
    det --> pr["perfregress.py<br/>align · group"]
    reg --> store[("Incidents<br/>data/agent.db")]
    pr --> store
    store --> inv["investigate.py<br/>commits · PRs · signals"]
    repos[("Albany · Trilinos<br/>ali-perf-tests")] --> inv
    inv --> agent["agent.py<br/>tool-calling loop"]
    agent --> ui["REPL · web interface"]
    ui --> person(("Human<br/>decision"))
```

| Module | Responsibility |
|---|---|
| `cdash_client.py` | Read-only CDash GraphQL client; `cdash_time` corrects CDash timestamps (see [Known data issues](#known-data-issues)). |
| `snapshot.py` | Fetches every build and test of a test day and caches it under `data/Albany/<date>/` (schema v2). |
| `daydata.py` | Single-day queries and compact text for the model. `build_triage` summarizes one build: changes since its previous run, configure problems, compile errors, and failing tests grouped by cause. |
| `failparse.py` | Deterministic parsing of regression comparisons, response values, commits in banners and configure logs, and failure classes. |
| `history.py` | Multi-day data: one run per site, build, test and day. It merges duplicate submissions within a build, resolves each test's commits by priority, and caches each day's parse in `extracts.json`. |
| `regress.py` | PASSED → FAILED detection, last passing values, stability on later days, and incident grouping. |
| `repos.py` | Local partial clones (`data/repos/`), commit-to-PR attribution, and a cached GitHub API client. |
| `perfdata.py` | Full logs of performance tests from ali-perf-data, recovering values that CDash truncates. A log is used only when its commits match. |
| `perfdetect.py` | Runs the `model/` downloader and PELT in one command and converts the result into `data/perf/pelt-latest.jsonl`. |
| `perfevents.py` | The `perf-event/1` (JSONL) contract from detector to agent: conversion of PELT candidates under the window policy, conversion of `label_master.csv`, default input, validation. |
| `perfseries.py` | Nightly timer series from ali-perf-data `ctest-*.json`: machines, timer-name mapping and commits, with batched on-demand downloads and a fetch when the data is behind. |
| `perfregress.py` | Alignment of performance events, failed-run step location, grouping into `P…` incidents, investigation by window (tight, located, expanded, fallback), and rendering. |
| `model/` | The detector component: labeling notebook, Sandia data download, PELT and model selection, with its own dependencies. |
| `tools_perf.py` | The `perf_regressions` and `perf_series` tools; incidents aligned by an older version are re-aligned when read. |
| `testdefs.py` | Locates the YAML that defines a test (ali-perf-tests or Albany) and parses `Regression For Response` line by line, in preparation for reblessing. |
| `investigate.py` | The evidence bundle of an incident: pull-request units per repository, files, signals and ranking, with an optional sub-call rating. |
| `store.py` | Persistent SQLite state: incidents, investigation cache, notes, sessions, decisions, pending actions, usage and HTTP cache. |
| `llm.py` | Model routing by role and provider, budgets, prompt caching, retries and stateless JSON calls. |
| `events.py` | The events emitted by `Agent.ask` and the fields of `final_answer`. |
| `gui.py`, `gui_render.py`, `gui_i18n.py` | The NiceGUI interface, its cards and Markdown fallback, and its English and Chinese strings. |
| `memory.py` | Conversation compaction, the persistent-memory digest, and end-of-session summaries. |
| `tools.py`, `tools_triage.py` | Single-day and triage tools, declared with `@tool` and a permission level (`read`, `fetch`, `memory` or `write`). |
| `agent.py` | The tool-calling loop, the approval gate for write actions, the command line and the REPL. |
| `demo_reset.py` | Clears conclusions, decisions, notes and session summaries in `data/agent.db` before recording a demonstration. |

## Data sources and provenance

- **CDash.** Daily builds, tests, outputs and configure logs. Test day *D* runs from 21:00 US Eastern on *D − 1* to
  21:00 on *D*, matching `date=D` on the CDash website.
- **Tested commits.** The test's own Albany banner is preferred. Next comes the majority among tests submitted together
  (a consecutive run of test ids within one build), then the build's configure log (`ALBANY_GIT_COMMIT_ID`,
  `Trilinos_GIT_COMMIT_ID`). Trilinos is tracked on `develop`, Albany on `master`.
- **ali-perf-tests.** The YAML inputs of the performance tests. The nightly job runs `git pull` before testing but
  does not record the commit, so it is inferred as the last commit on `master` before the run started.
- **ali-perf-data.** Complete `LastTest_<stamp>.log.bz2` logs, whose names match the CDash build stamp, and the nightly
  `ctest-*.json` timer files. A log is used only when its commits agree with CDash.
- **Pull-request attribution.** The agent tries three sources in order:
  - merge and squash commit messages;
  - the GitHub API `commits/{sha}/pulls` (cached);
  - offline, a match of author email, author time and title against `refs/pull/*/head`. This finds pull requests
    merged by rebase, such as Albany #1222.

## Known data issues

These issues are handled by the agent:

- **CDash time zone.** CDash GraphQL reports times that are UTC but labelled `-04:00`. This was verified against the
  index API's epoch and CTest's own "Start testing: 03:01 MDT". `cdash_time()` removes the incorrect offset, and day
  boundaries are evaluated on the corrected time.
- **Truncated output.** CTest truncates the output of passing tests to 1,024 bytes. Albany's own tests mostly keep
  their response values; performance tests do not, so their values come from ali-perf-data.
- **Errors mixed with warnings.** GraphQL `buildErrors` returns errors and warnings interleaved in submission order.
  For the MALI build on Frontier, the first 20 entries were all CMake warnings, and no compile error was retrieved.
  - Snapshots now fetch them separately: `build_error_samples` holds errors only, and `build_warning_samples` holds the
    first five warnings.
  - Older snapshots were not refetched. When a cached snapshot has fewer errors than the build reports,
    `build_triage` fetches the rest from CDash, and offline it states how many are missing.
- **Incomplete data is reported, never hidden.**
  - If a snapshot was taken before the day's results were final, or a day has no builds (for example, 10-18 was
    captured on 10-17), tool results begin with `Data warning`.
  - `new_failures` reports an error for a day without data instead of "No new failures".
  - Uncached test output is marked as such rather than shown as empty.
- **Duplicate submissions.** One build may submit the same test more than once (on pm-gpu, NOT_RUN and then FAILED).
  The submission with the highest id that is not NOT_RUN is used.
- **Tests designed to fail.** `corePDEs_SteadyHeat2D_RegressFail` passes by design while its output contains `!=`.
  Only FAILED tests are treated as numerical failures.
- **Tolerance semantics.** Comparisons follow Albany's `RegressionTests::scaledCompare`. A value fails only when the
  absolute difference exceeds both the absolute tolerance and the relative tolerance times the mean magnitude of the
  two values. Reports give both ratios.

## Development

### Running the tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q tests
```

The suite runs offline against trimmed real data in `tests/fixtures/`. Tests that need git repositories are skipped
when `data/repos/` is absent. The detector component has its own suite, run from `model/` in its environment:

```bash
cd model && .venv/bin/python -m unittest discover -s tests -v
```

### Adding a tool

Write a function with type annotations and a docstring (including an `Args:` section) in `tools.py` or
`tools_triage.py`. Decorate it with `@tool`, or with `@tool(level="fetch")` for network access, and add it to the
returned list. A tool declared with `level="write"` is never run by the model directly: each call becomes a pending
action that a person must approve with `/approve N`.

### Troubleshooting

- **OpenRouter returns 404 "data policy".** Enable the data-sharing option for free models at
  [openrouter.ai/settings/privacy](https://openrouter.ai/settings/privacy).
- **Long answers stop with timeouts.** On a large context, a provider can stay silent for longer than the default
  60 seconds. Raise `AGENT_LLM_TIMEOUT_S`, and `AGENT_LLM_REQUEST_LIMIT_S` if needed.
- **Connection errors in restricted environments.** The OpenAI SDK needs outbound HTTPS to the provider. In sandboxes
  that block it, such as some coding-assistant sandboxes, run the agent outside the sandbox.

## Limitations and roadmap

- The agent does not rebuild or rerun tests. It ranks suspects and explains them with evidence; a person confirms
  the cause, with `git bisect` if necessary.
- Updating reference values ("reblessing") and opening pull requests are not implemented yet. The approval gate and
  the test-definition locator they will build on are already in place.
- Changes to the machine environment (modules, drivers, MPI) are not in git. They can only be inferred indirectly,
  from unchanged commits or from configure and compiler information.

## Acknowledgments

This project was developed in Stanford ICME's CME 290 (Xplore) program, with mentorship from Sandia National
Laboratories. It builds on the public [Albany](https://github.com/sandialabs/Albany),
[Trilinos](https://github.com/trilinos/Trilinos), [ali-perf-tests](https://github.com/sandialabs/ali-perf-tests) and
[ali-perf-data](https://github.com/sandialabs/ali-perf-data) repositories and on the Albany dashboard at
[my.cdash.org](https://my.cdash.org/index.php?project=Albany).

## License

This repository does not yet include a license. Until one is added, please contact the authors before reusing the
code.
