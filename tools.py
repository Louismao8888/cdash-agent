"""Agent tools over a DayData snapshot, in OpenAI function-calling format (works with OpenRouter).

`@tool` turns a typed, documented Python function into a JSON-schema tool: the summary line(s) of
the docstring become the description and the "Args:" section becomes per-parameter descriptions.

Every tool has a permission level:
    read    local data only
    fetch   may query CDash/GitHub over the network (read-only)
    memory  writes the agent's own store (notes, incident status); no external effect
    write   changes something outside the agent (files in a repo, a PR). The agent loop never runs these
            directly: it records a proposal that a human must /approve (see agent.Agent._run_tool).
"""

from __future__ import annotations

import inspect
import json
import re
import typing
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable

import pydantic

from daydata import DayData

LEVELS = ("read", "fetch", "memory", "write")


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., str]
    args_model: type[pydantic.BaseModel]
    level: str = "read"
    preview: Callable[..., str] | None = None  # write tools: what would change, shown before approval

    def spec(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def parse(self, arguments: str | dict | None) -> dict:
        args = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
        if args is None:  # some models send the literal "null" for no arguments
            args = {}
        return self.args_model.model_validate(args).model_dump()

    def call(self, arguments: str | dict | None) -> str:
        return self.fn(**self.parse(arguments))


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    doc = inspect.cleandoc(doc or "")
    summary, _, args_block = doc.partition("Args:")
    arg_docs: dict[str, str] = {}
    lines = [ln for ln in args_block.splitlines() if ln.strip()]
    base = min((len(ln) - len(ln.lstrip()) for ln in lines), default=0)
    current = None
    for line in lines:
        indent = len(line) - len(line.lstrip())
        m = re.match(r"\s*(\w+):\s*(.*)", line)
        if m and indent == base:
            current = m.group(1)
            arg_docs[current] = m.group(2).strip()
        elif current:
            arg_docs[current] += " " + line.strip()
    return " ".join(summary.split()), arg_docs


def _strip_titles(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def tool(fn: Callable[..., str] | None = None, *, level: str = "read",
         preview: Callable[..., str] | None = None):
    """Use as @tool or @tool(level="fetch")."""
    if fn is None:
        return lambda f: _make_tool(f, level, preview)
    return _make_tool(fn, level, preview)


def _make_tool(fn: Callable[..., str], level: str, preview: Callable[..., str] | None) -> Tool:
    if level not in LEVELS:
        raise ValueError(f"unknown tool level {level!r}")
    description, arg_docs = _parse_docstring(fn.__doc__)
    hints = typing.get_type_hints(fn)
    fields = {}
    for name, p in inspect.signature(fn).parameters.items():
        default = ... if p.default is inspect.Parameter.empty else p.default
        fields[name] = (hints[name], pydantic.Field(default=default, description=arg_docs.get(name)))
    # LLMs often send ids as numbers; accept them for str parameters.
    model = pydantic.create_model(f"{fn.__name__}_args",
                                  __config__=pydantic.ConfigDict(coerce_numbers_to_str=True, extra="forbid"),
                                  **fields)
    schema = _strip_titles(model.model_json_schema())
    schema.setdefault("properties", {})
    schema["additionalProperties"] = False
    return Tool(fn.__name__, description, schema, fn, model, level, preview)


def make_tools(state: dict) -> list[Tool]:
    """Day-level tools. They close over `state["day"]` so the REPL can swap the underlying day."""

    def day() -> DayData:
        return state["day"]

    @tool
    def list_builds(name_contains: str | None = None, site: str | None = None) -> str:
        """List the builds of the current CDash day with test counts, build errors and code versions.

        Args:
            name_contains: Optional case-insensitive substring of the build name, e.g. "PerfTests" or "Debug".
            site: Optional substring of the site name, e.g. "blake", "frontier", "pm-cpu", "pm-gpu".
        """
        return day().list_builds(name_contains, site)

    @tool
    def get_build(build_id: str) -> str:
        """Full details of one build: OS, compiler, configure command, durations, error/warning counts,
        site hardware, notes, the first build errors, and its slowest tests.

        Args:
            build_id: CDash build id, e.g. "4230184".
        """
        return day().build_details(build_id)

    @tool(level="fetch")
    def build_triage(build_id: str, max_errors: int = 10) -> str:
        """Triage one build in a single call: summary and code versions, what changed since the same build's
        previous run, configure problems, compile errors (fetched from CDash when the cache lacks them) and
        non-passing tests grouped by cause. Use it first for a broken or badly failing build instead of
        get_build + get_configure_log + find_tests.

        Args:
            build_id: CDash build id, e.g. "4278627".
            max_errors: Max compile errors to list (default 10, max 50).
        """
        dd = day()
        b = dd.builds_by_id.get(str(build_id))
        prev = state["ds"].previous_build(dd.date, b) if b else None
        return dd.build_triage(build_id, prev, max(1, min(max_errors, 50)))

    @tool
    def get_configure_log(build_id: str, grep: str | None = None) -> str:
        """Read a build's CMake configure log (compiler detection, TPL versions, options).

        Args:
            build_id: CDash build id.
            grep: Optional case-insensitive regex; only matching lines (with context) are returned.
        """
        return day().configure_log(build_id, grep)

    @tool
    def find_tests(
        name_contains: str | None = None,
        status: str | None = None,
        build_id: str | None = None,
        build_name_contains: str | None = None,
        site: str | None = None,
        label: str | None = None,
        sort_by: str = "name",
        limit: int = 50,
    ) -> str:
        """Search tests of the current day. Returns id, build, site, status, wall time, CDash mean/std,
        time/mean ratio and details for each match, plus total counts.

        Args:
            name_contains: Optional case-insensitive substring of the test name, e.g. "thwaites" or "_vel_".
            status: Optional "PASSED", "FAILED" or "NOT_RUN".
            build_id: Optional CDash build id to restrict to one build.
            build_name_contains: Optional substring of the build name, e.g. "PerfTests".
            site: Optional substring of the site name.
            label: Optional exact CTest label, e.g. "pop".
            sort_by: "name" (default), "time" (slowest first) or "ratio" (largest time/mean first).
            limit: Max rows to return (default 50, max 100).
        """
        return day().find_tests(name_contains, status, build_id, build_name_contains, site, label, sort_by, limit)

    @tool
    def failure_summary(build_name_contains: str | None = None, site: str | None = None) -> str:
        """Overview of every non-passing test of the day: counts per build, and failures grouped by likely
        cause (timeout, killed/OOM, GPU memory fault, exception, missing executable, ...) with example test
        ids. Start here for questions like "what failed today and why" or "write a failure report".

        Args:
            build_name_contains: Optional substring of the build name, e.g. "PerfTests".
            site: Optional substring of the site name, e.g. "frontier".
        """
        return day().failure_summary(build_name_contains, site)

    @tool
    def get_test(test_id: str, grep: str | None = None, max_output_chars: int = 6000) -> str:
        """Details and output of one test. Long outputs show the head and the tail (where errors,
        Teuchos timer tables and Kokkos memory reports usually are); use grep to search instead.

        Args:
            test_id: CDash test id (the number in https://my.cdash.org/tests/<id>).
            grep: Optional case-insensitive regex, e.g. "Albany Total Time|Linear Solve|Iter".
            max_output_chars: Max output characters to return (default 6000).
        """
        return day().test_details(test_id, grep, max_output_chars)

    @tool
    def search_outputs(pattern: str, status: str | None = None, build_id: str | None = None, limit: int = 30) -> str:
        """Regex search across the stored outputs of all tests of the day, e.g. to find every test that
        was killed, timed out, or threw a given exception. Returns matching tests and the first match.

        Args:
            pattern: Case-insensitive regex, e.g. "signal 9|Killed" or "Throw test that evaluated".
            status: Optional "PASSED", "FAILED" or "NOT_RUN".
            build_id: Optional CDash build id.
            limit: Max tests to list (default 30).
        """
        return day().search_outputs(pattern, status, build_id, limit)

    @tool
    def slow_tests(min_ratio: float = 1.3, min_seconds: float = 5.0, build_name_contains: str | None = None,
                   limit: int = 40) -> str:
        """Passed tests whose wall time is high relative to CDash's historical mean (time/mean >= min_ratio).
        A quick screen for possible slowdowns on this day; confirm with test_history.

        Args:
            min_ratio: Threshold on time/mean (default 1.3).
            min_seconds: Ignore tests shorter than this (default 5 s), they are noisy.
            build_name_contains: Optional substring of the build name, e.g. "PerfTests".
            limit: Max rows (default 40).
        """
        return day().slow_tests(min_ratio, min_seconds, build_name_contains, limit)

    @tool(level="fetch")
    def test_history(test_name: str, build_name: str, days: int = 30) -> str:
        """Wall time, status and Albany/Trilinos commit of one test over the previous N days, queried live
        from CDash. Use it to tell a real change from noise and to see when versions changed.

        Args:
            test_name: Exact test name, e.g. "ant-4-20km_vel_cpu_np96".
            build_name: Build name as shown by list_builds/find_tests (short or full CDash name).
            days: How many days back from the current day (default 30, max 120).
        """
        return day().test_history(test_name, build_name, min(days, 120))

    @tool(level="fetch")
    def compare_with_date(other_date: str | None = None, min_seconds: float = 5.0, limit: int = 40) -> str:
        """Compare the current day with another day (default: the previous day): builds that appeared or
        disappeared, per-build test count / build error / commit / configure changes, tests whose status
        changed, and the largest wall-time changes among tests that passed on both days.

        Args:
            other_date: Reference date "YYYY-MM-DD" (default: the day before the current day).
            min_seconds: Ignore runtime changes for tests shorter than this (default 5 s).
            limit: Max rows per section (default 40).
        """
        ref = date.fromisoformat(other_date) if other_date else day().date - timedelta(days=1)
        return day().compare_with(state["ds"].day(ref), min_seconds, limit)

    @tool(level="fetch")
    def cdash_graphql(query: str, variables_json: str | None = None) -> str:
        """Run a read-only GraphQL query against https://my.cdash.org/graphql for anything the other tools
        do not cover. Albany is project id "688". Useful types: project(id){builds(first,after,filters)},
        build(id){tests(first,filters), configure, buildErrors, notes}, test(id){output, testMeasurements},
        site(id){mostRecentInformation}. Filters look like {all: [{eq: {name: "X"}}, {ge: {startTime: "ISO"}}]}.

        Args:
            query: GraphQL query string (no mutations).
            variables_json: Optional JSON object with query variables.
        """
        variables = json.loads(variables_json) if variables_json else None
        return day().graphql(query, variables)

    return [list_builds, get_build, build_triage, get_configure_log, find_tests, failure_summary, get_test, search_outputs, slow_tests,
            test_history, compare_with_date, cdash_graphql]
