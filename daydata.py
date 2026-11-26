"""Query helpers over one day's CDash snapshot. Every method returns compact text for the LLM."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from datetime import date, datetime, timedelta

import failparse
from cdash_client import CDashClient, cdash_time

MAX_TOOL_CHARS = 12000


def short_build_name(name: str) -> str:
    # "Albany-Linux-4.18.0-553.77.1.el8_10.x86_64-gcc-12.2.0-Release" -> "Albany-gcc-12.2.0-Release"
    return re.sub(r"-Linux-\S+?\.x86_64", "", name)


def fmt_num(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def table(rows: list[dict], cols: list[str]) -> str:
    lines = [" | ".join(cols)]
    for r in rows:
        lines.append(" | ".join(fmt_num(r.get(c)) for c in cols))
    return "\n".join(lines)


def table_within(rows: list[dict], cols: list[str], budget: int) -> tuple[str, int]:
    """Like table(), but only as many whole rows as fit in `budget` chars. Returns (text, rows shown)."""
    lines = [" | ".join(cols)]
    size = len(lines[0])
    for r in rows:
        line = " | ".join(fmt_num(r.get(c)) for c in cols)
        if size + len(line) + 1 > budget:
            break
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines), len(lines) - 1


def classify_failure(test: dict, output: str, build: dict | None = None) -> str:
    """Failure kind, see failparse.classify (kept for the day-level tools)."""
    kind, _ = failparse.classify(test, output, build)
    return kind or test.get("status", "?").lower()


def clip(text: str, limit: int = MAX_TOOL_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [clipped {len(text) - limit} chars; narrow the query]"


OFFLINE_ERROR = "Error: offline mode, CDash was not queried (this is not an empty result)."
CONFIGURE_PROBLEM = r"CMake Error|error:|FATAL|Could NOT find|Configuring incomplete"


class DayData:
    def __init__(self, snap: dict, outputs: dict[str, str], client: CDashClient | None = None,
                 offline: bool = False):
        self.snap = snap
        self.outputs = outputs
        self.client = client or CDashClient()
        self.offline = offline
        self.date = date.fromisoformat(snap["date"])
        self.builds = snap["builds"]
        self.tests = snap["tests"]
        self.builds_by_id = {b["id"]: b for b in self.builds}
        self.tests_by_id = {t["id"]: t for t in self.tests}

    # ---- data gaps ----------------------------------------------------------------
    # An empty answer from an incomplete snapshot reads like "nothing failed"; say which one it is.

    def data_warning(self) -> str | None:
        s = self.snap
        if not self.builds:
            return (f"Data warning: the cached snapshot of {s['date']} has no builds (fetched {s['fetched_at']}). "
                    "This is missing data, not a day without failures.")
        if not s.get("complete"):
            return (f"Data warning: {s['date']} was fetched at {s['fetched_at']}, before its results were final "
                    f"(window ends {s['window_end']}; results keep arriving for hours after). Builds and tests may "
                    "be missing, so absent results do not mean passed or not run.")
        return None

    def _warn(self, text: str) -> str:
        w = self.data_warning()
        return f"{w}\n{text}" if w else text

    def build_errors(self, build: dict, limit: int = 20) -> dict:
        """Compile errors of a build: the cached samples, completed from CDash when the cache holds fewer than
        the build reports. Snapshots fetched before errors and warnings were stored apart mix in warnings."""
        count = build.get("build_errors") or 0
        errors = [e for e in build.get("build_error_samples") or [] if e.get("type") == "ERROR"]
        res = {"count": count, "errors": errors[:limit], "source": "local cache", "note": None}
        if count <= 0 or len(errors) >= min(count, limit):
            return res
        if self.offline:
            res["note"] = (f"only {len(errors)} of {count} compile errors are in the local cache "
                           "(offline mode, CDash was not queried)")
            return res
        try:
            res["errors"] = self.client.get_build_errors(build["id"], first=limit)
            res["source"] = "CDash (live)"
        except Exception as exc:
            res["note"] = (f"only {len(errors)} of {count} compile errors are in the local cache and fetching the "
                           f"rest from CDash failed: {exc}")
        return res

    # ---- overview (goes into the system prompt) ------------------------------

    def overview(self) -> str:
        s = self.snap
        status = Counter(t["status"] for t in self.tests)
        lines = [
            f"Project: {s['project']}  CDash testing day: {s['date']}",
            f"Window: {s['window_start']} -> {s['window_end']}  (complete={s['complete']}, fetched {s['fetched_at']})",
            f"Repositories: {', '.join(s.get('repositories', []))}",
            f"Totals: {len(self.builds)} builds, {len(self.tests)} tests, "
            + ", ".join(f"{k}={v}" for k, v in sorted(status.items())),
            "",
            "Builds (id | name | site | start | passed/failed/not_run | configure_err | build_err | albany@ | trilinos@):",
        ]
        for b in self.builds:
            v = b.get("versions", {})
            lines.append(
                f"{b['id']} | {short_build_name(b['name'])} | {b['site']} | {b['start'][5:16]} | "
                f"{b['tests_passed']}/{b['tests_failed']}/{b['tests_not_run']} | {b['configure_errors']} | "
                f"{b['build_errors']} | {v.get('albany_commit', '-')} | {v.get('trilinos_commit', '-')}"
            )
        lines.append("")
        lines.append("Sites:")
        for name, info in s.get("sites", {}).items():
            if info:
                lines.append(
                    f"{name}: {info.get('processorModelName')} | {info.get('numberPhysicalCpus')} phys / "
                    f"{info.get('numberLogicalCpus')} logical CPUs | {info.get('totalPhysicalMemory')} MB RAM"
                )
            else:
                lines.append(f"{name}: (no hardware info)")
        return "\n".join(lines)

    # ---- builds ---------------------------------------------------------------

    def list_builds(self, name_contains: str | None = None, site: str | None = None) -> str:
        rows = []
        for b in self.builds:
            if name_contains and name_contains.lower() not in b["name"].lower():
                continue
            if site and site.lower() not in b["site"].lower():
                continue
            rows.append({**b, "short_name": short_build_name(b["name"]),
                         "albany": b.get("versions", {}).get("albany_commit"),
                         "trilinos": b.get("versions", {}).get("trilinos_commit")})
        cols = ["id", "short_name", "site", "start", "tests_passed", "tests_failed", "tests_not_run",
                "build_errors", "build_warnings", "test_duration_s", "albany", "trilinos"]
        return self._warn(f"{len(rows)} builds\n" + table(rows, cols))

    def build_details(self, build_id: str) -> str:
        b = self.builds_by_id.get(str(build_id))
        if not b:
            return self._warn(f"No build {build_id} on {self.date}. Use list_builds to see valid ids.")
        tests = [t for t in self.tests if t["build_id"] == b["id"]]
        status = Counter(t["status"] for t in tests)
        info = {k: v for k, v in b.items()
                if k not in ("build_error_samples", "build_warning_samples", "configure_command", "notes")}
        out = [json.dumps(info, indent=1)]
        out.append(f"\nTest status counts: {dict(status)}")
        if tests:
            total = sum(t["time_s"] or 0 for t in tests)
            slowest = sorted(tests, key=lambda t: -(t["time_s"] or 0))[:5]
            out.append(f"Sum of test times: {total:.1f}s; slowest: "
                       + ", ".join(f"{t['name']} ({t['time_s']}s)" for t in slowest))
        site_info = self.snap.get("sites", {}).get(b["site"])
        if site_info:
            out.append(f"Site hardware: {json.dumps(site_info)}")
        out.append(f"\nConfigure command:\n{b.get('configure_command') or '-'}")
        if b.get("notes"):
            out.append("\nNotes:\n" + "\n".join(f"- {n['name']}: {n['text'][:2000]}" for n in b["notes"]))
        stored = [e for e in b.get("build_error_samples") or [] if e.get("type") == "ERROR"]
        if stored:
            out.append(f"\nFirst {len(stored)} of {b['build_errors']} compile errors:")
            for e in stored:
                out.append(f"- {e.get('sourceFile')}:{e.get('sourceLine')} target={e.get('targetName')}\n"
                           f"  {(e.get('stdError') or e.get('stdOutput') or '')[:800]}")
        if b["build_errors"] > len(stored):
            out.append(f"\n{b['build_errors'] - len(stored)} of {b['build_errors']} compile errors are not in the "
                       "local cache; build_triage fetches them from CDash.")
        return clip("\n".join(out))

    def configure_log(self, build_id: str, grep: str | None = None, max_chars: int = 8000) -> str:
        log = self.outputs.get(f"configure:{build_id}")
        if log is None:
            if str(build_id) not in self.builds_by_id:
                return self._warn(f"No build {build_id} on {self.date}. Use list_builds to see valid ids.")
            if not self.outputs:
                return f"Error: test outputs and configure logs of {self.date} are not in the local cache."
            return f"No configure log is cached for build {build_id}: CDash had none when the day was fetched."
        if grep:
            return grep_text(log, grep, max_chars=max_chars)
        return head_tail(log, max_chars)

    def build_triage(self, build_id: str, prev: dict | None = None, max_errors: int = 10, examples: int = 3) -> str:
        """Everything needed to triage one build in one result: summary, change since `prev` (the same build
        on an earlier day), configure problems, compile errors and failed tests grouped by cause."""
        b = self.builds_by_id.get(str(build_id))
        if not b:
            return self._warn(f"No build {build_id} on {self.date}. Use list_builds to see valid ids.")
        v = b.get("versions", {})
        out = [f"Build {b['id']} {short_build_name(b['name'])} @ {b['site']} ({b['type']}), started {b['start']}; "
               f"{b['url']}",
               f"Compiler {b.get('compiler') or '-'}; OS {b.get('os') or '-'}",
               f"Versions: Albany {v.get('albany_commit', '-')}, Trilinos {v.get('trilinos_commit', '-')} "
               "(majority of the test banners)",
               f"Configure: return {fmt_num(b.get('configure_return'))}, {b['configure_errors']} errors, "
               f"{b['configure_warnings']} warnings | Build: {b['build_errors']} errors, {b['build_warnings']} "
               f"warnings | Tests: {b['tests_passed']} passed, {b['tests_failed']} failed, "
               f"{b['tests_not_run']} not run"]
        if b["tests_passed"] < 0:
            peers = [x for x in self.builds if x["site"] == b["site"] and x["id"] != b["id"] and x["tests_passed"] < 0]
            clean = [x for x in peers if not x["build_errors"] and not x["configure_errors"]]
            out.append("CDash reports -1 tests: this build submitted no test results. That alone does not mean it "
                       "failed: some builds only compile and install, and their tests run in another build "
                       f"(e.g. AlbanyPerfTests-*). On {b['site']} {len(peers)} other build(s) report -1 today, "
                       f"{len(clean)} of them without configure or build errors"
                       + (f" ({', '.join(short_build_name(x['name']) for x in clean[:4])})" if clean else "")
                       + ". Judge success from the error counts, not from -1.")

        if prev is None:
            out.append("\nNo earlier run of this build (same name and site) in the previous days to compare with.")
        else:
            pv = prev.get("versions", {})
            counts = [(x["tests_passed"], x["tests_failed"], x["tests_not_run"]) for x in (prev, b)]
            changes = ["tests {}/{}/{} -> {}/{}/{} (passed/failed/not run)".format(*counts[0], *counts[1])
                       if counts[0] != counts[1] else "same test counts"]
            for key, label in (("configure_errors", "configure errors"), ("build_errors", "build errors")):
                if prev[key] != b[key]:
                    changes.append(f"{label} {prev[key]} -> {b[key]}")
            for key, label in (("albany_commit", "Albany"), ("trilinos_commit", "Trilinos")):
                if pv.get(key) != v.get(key):
                    changes.append(f"{label} {pv.get(key, '-')} -> {v.get(key, '-')}")
            if prev.get("configure_command") != b.get("configure_command"):
                changes.append("configure command changed")
            if prev.get("compiler") != b.get("compiler"):
                changes.append(f"compiler {prev.get('compiler')} -> {b.get('compiler')}")
            out.append(f"\nSince build {prev['id']} ({prev['start'][:10]}): " + "; ".join(changes))

        log = self.outputs.get(f"configure:{b['id']}")
        if b["configure_errors"] or (b.get("configure_return") or 0) != 0:
            if log is None:
                out.append("\nConfigure problems: the configure log is not in the local cache.")
            else:
                out.append("\nConfigure problems (log lines):\n"
                           + grep_text(log, CONFIGURE_PROBLEM, context=1, max_chars=1500))

        errs = self.build_errors(b, limit=max_errors)
        if errs["count"]:
            by_file = Counter(e.get("sourceFile") or "(no file)" for e in errs["errors"])
            out.append(f"\nCompile errors: {errs['count']} reported; {len(errs['errors'])} shown "
                       f"(source: {errs['source']})"
                       + (". Files: " + ", ".join(f"{f.split('/')[-1]} x{n}" for f, n in by_file.most_common(6))
                          if by_file else ""))
            if errs["note"]:
                out.append(f"Note: {errs['note']}.")
            for e in errs["errors"]:
                text = e.get("stdError") or e.get("stdOutput") or ""
                first = next((ln for ln in text.splitlines() if "error" in ln.lower()), text[:300])
                out.append(f"- {e.get('sourceFile') or '-'}:{e.get('sourceLine') or '-'}: {first.strip()[:300]}")

        failed = [t for t in self.tests if t["build_id"] == b["id"] and t["status"] != "PASSED"]
        if failed:
            out.append(f"\nNon-passing tests by cause ({len(failed)}; id name):")
            for cause, ts in sorted(self._cause_groups(failed).items(), key=lambda kv: -len(kv[1])):
                ex = "; ".join(f"{t['id']} {t['name']}" for t in ts[:examples])
                out.append(f"- {cause}: {len(ts)}, e.g. {ex}")
        elif b["tests_failed"] > 0:
            out.append(f"\nCDash counts {b['tests_failed']} failed tests but none is in the local cache.")
        out.append("\nNext: new_failures for what is new, get_test(id) for one test, get_configure_log(build_id, grep).")
        return clip(self._warn("\n".join(out)))

    # ---- tests ----------------------------------------------------------------

    def _filter_tests(self, name_contains=None, status=None, build_id=None, build_name_contains=None,
                      site=None, label=None):
        for t in self.tests:
            if name_contains and name_contains.lower() not in t["name"].lower():
                continue
            if status and t["status"] != status.upper():
                continue
            if build_id and t["build_id"] != str(build_id):
                continue
            if build_name_contains and build_name_contains.lower() not in t["build_name"].lower():
                continue
            if site and site.lower() not in t["site"].lower():
                continue
            if label and label not in t["labels"]:
                continue
            yield t

    def find_tests(self, name_contains=None, status=None, build_id=None, build_name_contains=None,
                   site=None, label=None, sort_by="name", limit=50) -> str:
        rows = list(self._filter_tests(name_contains, status, build_id, build_name_contains, site, label))
        keys = {
            "name": lambda t: (t["name"], t["build_id"]),
            "time": lambda t: -(t["time_s"] or 0),
            "ratio": lambda t: -(t["ratio_to_mean"] or 0),
        }
        rows.sort(key=keys.get(sort_by, keys["name"]))
        total, counts = len(rows), Counter(t["status"] for t in rows)
        rows = rows[: max(1, min(limit, 100))]
        display = [{**r, "build": short_build_name(r["build_name"])} for r in rows]
        cols = ["id", "name", "build_id", "build", "site", "status", "time_s", "cdash_mean_s", "ratio_to_mean",
                "details"]
        body, shown = table_within(display, cols, MAX_TOOL_CHARS - 500)
        head = f"{total} matching tests {dict(counts)}; showing {shown} sorted by {sort_by}"
        if shown < total:
            head += (". Not all rows are shown: add filters (build_id, site, name_contains), "
                     "or use failure_summary for an overview of failures")
        if build_id and str(build_id) not in self.builds_by_id:
            head = f"No build {build_id} on {self.date}. Use list_builds to see valid ids.\n" + head
        return self._warn(head + "\n" + body)

    def _cause_groups(self, failed: list[dict]) -> dict[str, list[dict]]:
        groups: dict[str, list[dict]] = {}
        for t in failed:
            cause = ("not run" if t["status"] == "NOT_RUN" else
                     classify_failure(t, self.outputs.get(t["id"], ""), self.builds_by_id.get(t["build_id"])))
            groups.setdefault(cause, []).append(t)
        return groups

    def failure_summary(self, build_name_contains: str | None = None, site: str | None = None,
                        examples: int = 3) -> str:
        failed = [t for t in self._filter_tests(build_name_contains=build_name_contains, site=site)
                  if t["status"] != "PASSED"]
        if not failed:
            return self._warn("No failed or not-run tests match.")
        out = [f"{len(failed)} non-passing tests: "
               + ", ".join(f"{k}={v}" for k, v in Counter(t["status"] for t in failed).items())]

        by_build: dict[str, list[dict]] = {}
        for t in failed:
            by_build.setdefault(t["build_id"], []).append(t)
        out.append("\nPer build (build_id | build | site | failed | not_run | build_errors):")
        for bid, ts in sorted(by_build.items(), key=lambda kv: -len(kv[1])):
            b = self.builds_by_id[bid]
            c = Counter(t["status"] for t in ts)
            out.append(f"{bid} | {short_build_name(b['name'])} | {b['site']} | {c.get('FAILED', 0)} | "
                       f"{c.get('NOT_RUN', 0)} | {b['build_errors']}")

        out.append("\nBy cause (deterministic rules on the output; numerical = regression comparison failed), "
                   "with example tests (id name @ site):")
        for cause, ts in sorted(self._cause_groups(failed).items(), key=lambda kv: -len(kv[1])):
            sites = Counter(t["site"] for t in ts)
            ex = "; ".join(f"{t['id']} {t['name']} @ {t['site']}" for t in ts[:examples])
            out.append(f"- {cause}: {len(ts)} tests ({', '.join(f'{s}={n}' for s, n in sites.most_common())}). "
                       f"e.g. {ex}")
        out.append("\nUse find_tests / get_test on a build or test id for details.")
        return clip(self._warn("\n".join(out)))

    def test_details(self, test_id: str, grep: str | None = None, max_output_chars: int = 6000) -> str:
        t = self.tests_by_id.get(str(test_id))
        if not t:
            return self._warn(f"No test {test_id} on {self.date}.")
        out = [json.dumps({**t, "url": f"{self.snap['cdash_url']}/tests/{t['id']}"}, indent=1)]
        if t["id"] not in self.outputs:
            out.append(f"\nThe output of this test is not in the local cache (CDash reported "
                       f"{t.get('output_chars', '?')} chars); comparisons and values could not be parsed.")
            return clip("\n".join(out))
        text = self.outputs[t["id"]]
        comps = failparse.parse_comparisons(text) if t["status"] == "FAILED" else []
        if comps:
            att, fail = failparse.comparison_counts(text)
            out.append(f"\nFailed regression comparisons ({fail}/{att}):\n" + "\n".join(c.short() for c in comps))
        resp = failparse.parse_responses(text)
        if resp:
            out.append("Response values printed: " + "; ".join(f"{k} {v['name']} = {v['text']}" for k, v in resp.items()))
        if t.get("output_truncated"):
            out.append("(CTest truncated this passed test's output to 1024 bytes on CDash)")
        max_output_chars = max(500, min(max_output_chars, MAX_TOOL_CHARS - sum(len(x) for x in out) - 300))
        if grep:
            out.append(f"\nOutput lines matching /{grep}/:\n" + grep_text(text, grep, max_chars=max_output_chars))
        else:
            out.append(f"\nOutput ({len(text)} chars):\n" + head_tail(text, max_output_chars))
        return clip("\n".join(out))

    def search_outputs(self, pattern: str, status: str | None = None, build_id: str | None = None,
                       limit: int = 30) -> str:
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            return f"Invalid regex: {exc}"
        hits, uncached = [], 0
        for t in self._filter_tests(status=status, build_id=build_id):
            if t["id"] not in self.outputs:
                uncached += 1
                continue
            text = self.outputs[t["id"]]
            matches = [m for m in (ln for ln in text.splitlines()) if rx.search(m)]
            if matches:
                hits.append({"id": t["id"], "name": t["name"], "build": short_build_name(t["build_name"]),
                             "site": t["site"], "status": t["status"], "n_match": len(matches),
                             "first_match": matches[0].strip()[:200]})
        hits.sort(key=lambda h: -h["n_match"])
        head = f"{len(hits)} tests whose output matches /{pattern}/; showing {min(len(hits), limit)}\n"
        if uncached:
            head += f"{uncached} tests were not searched: their output is not in the local cache.\n"
        return clip(self._warn(head + table(hits[:limit],
                                            ["id", "name", "build", "site", "status", "n_match", "first_match"])))

    def slow_tests(self, min_ratio: float = 1.3, min_seconds: float = 5.0, build_name_contains: str | None = None,
                   limit: int = 40) -> str:
        rows = [
            t for t in self._filter_tests(build_name_contains=build_name_contains)
            if t["status"] == "PASSED" and (t["time_s"] or 0) >= min_seconds
            and (t["ratio_to_mean"] or 0) >= min_ratio
        ]
        rows.sort(key=lambda t: -(t["ratio_to_mean"] or 0))
        display = [{**r, "build": short_build_name(r["build_name"])} for r in rows[:limit]]
        cols = ["id", "name", "build", "site", "time_s", "cdash_mean_s", "cdash_std_s", "ratio_to_mean"]
        return clip(self._warn(f"{len(rows)} passed tests with time >= {min_seconds}s and time/mean >= {min_ratio}\n"
                               + table(display, cols)))

    # ---- live CDash queries -----------------------------------------------------

    def resolve_build_name(self, name: str) -> tuple[str | None, str]:
        """Full CDash build name for a full or short name (list_builds/find_tests show the short one, CDash's
        history query needs the full one). Returns (name, "") or (None, message listing the known names)."""
        fulls = sorted({b["name"] for b in self.builds})
        if name in fulls:
            return name, ""
        want = name.strip().lower()
        hits = sorted({f for f in fulls if short_build_name(f).lower() == want or f.lower() == want})
        if len(hits) == 1:
            return hits[0], ""
        known = "; ".join(f"{short_build_name(f)} = {f}" for f in fulls)
        if hits:
            return None, (f"Build name '{name}' is ambiguous on {self.date}: " + "; ".join(hits)
                          + ". Pass one of these full names.")
        return None, f"No build named '{name}' on {self.date}. Builds on this day (short = full): {known}"

    def test_history(self, test_name: str, build_name: str, days: int = 30) -> str:
        from snapshot import parse_header

        if self.offline:
            return OFFLINE_ERROR
        full, err = self.resolve_build_name(build_name)
        if full is None:
            return clip(err)
        build_name = full
        end = datetime.fromisoformat(self.snap["window_end"])
        start = end - timedelta(days=days)
        nodes = self.client.get_test_history(self.snap["project_id"], build_name, test_name,
                                             start.isoformat(), end.isoformat())
        rows = []
        for n in nodes:
            edges = n["tests"]["edges"]
            if not edges:
                continue
            t = edges[0]["node"]
            h = parse_header(t.get("output") or "")
            start = cdash_time(n["startTime"]).astimezone(end.tzinfo).isoformat()[:16]
            rows.append({"start": start, "build_id": n["id"], "test_id": t["id"],
                         "status": t["status"], "time_s": t["runningTime"], "cdash_mean_s": t["meanRunningTime"],
                         "albany@": h.get("albany_commit"), "trilinos@": h.get("trilinos_commit")})
        if not rows:
            return (f"No history for test '{test_name}' in build '{build_name}' over {days} days. "
                    "Check the exact test name with find_tests.")
        rows.sort(key=lambda r: r["start"])
        passed = [r["time_s"] for r in rows if r["status"] == "PASSED" and r["time_s"] is not None]
        stats = ""
        if passed:
            stats = (f"PASSED runs: n={len(passed)} median={statistics.median(passed):.2f}s "
                     f"min={min(passed):.2f}s max={max(passed):.2f}s"
                     + (f" stdev={statistics.stdev(passed):.2f}s" if len(passed) > 1 else ""))
        cols = ["start", "build_id", "test_id", "status", "time_s", "cdash_mean_s", "albany@", "trilinos@"]
        return clip(f"History of '{test_name}' in '{short_build_name(build_name)}' ({len(rows)} runs)\n{stats}\n"
                    + table(rows, cols))

    def graphql(self, query: str, variables: dict | None = None) -> str:
        if re.search(r"\bmutation\b", query, re.IGNORECASE):
            return "Only read-only queries are allowed."
        if self.offline:
            return OFFLINE_ERROR
        data = self.client.query(query, variables or {})
        text = json.dumps(data, indent=1)
        if data and all(v is None for v in data.values()):
            text += ("\nCDash returned null: the requested id does not exist or is not visible. "
                     "This is not an empty result.")
        return clip(text)

    # ---- cross-day comparison -----------------------------------------------------

    def compare_with(self, other: "DayData", min_seconds: float = 5.0, limit: int = 40) -> str:
        a, b = other, self  # a = reference day, b = this day
        out = [w for w in (b.data_warning(), a.data_warning()) if w]
        out.append(f"Comparing {b.date} (this day) against {a.date} (reference)")

        key_b = lambda x: (x["name"], x["site"])  # noqa: E731
        ab, bb = {key_b(x): x for x in a.builds}, {key_b(x): x for x in b.builds}
        only_a = sorted(set(ab) - set(bb))
        only_b = sorted(set(bb) - set(ab))
        if only_a:
            out.append("Builds missing on this day: " + "; ".join(f"{short_build_name(n)}@{s}" for n, s in only_a))
        if only_b:
            out.append("Builds new on this day: " + "; ".join(f"{short_build_name(n)}@{s}" for n, s in only_b))

        out.append("\nPer-build changes (passed/failed/not_run, build errors, versions):")
        for k in sorted(set(ab) & set(bb)):
            x, y = ab[k], bb[k]
            cx = (x["tests_passed"], x["tests_failed"], x["tests_not_run"])
            cy = (y["tests_passed"], y["tests_failed"], y["tests_not_run"])
            vx, vy = x.get("versions", {}), y.get("versions", {})
            changes = []
            if cx != cy:
                changes.append(f"tests {cx[0]}/{cx[1]}/{cx[2]} -> {cy[0]}/{cy[1]}/{cy[2]}")
            if x["build_errors"] != y["build_errors"]:
                changes.append(f"build_errors {x['build_errors']} -> {y['build_errors']}")
            for vk in ("albany_commit", "trilinos_commit"):
                if vx.get(vk) and vy.get(vk) and vx[vk] != vy[vk]:
                    changes.append(f"{vk} {vx[vk]} -> {vy[vk]}")
            if x.get("configure_command") != y.get("configure_command"):
                changes.append("configure command changed")
            if x["os"] != y["os"]:
                changes.append(f"os {x['os']} -> {y['os']}")
            if changes:
                out.append(f"- {short_build_name(k[0])}@{k[1]} (build {y['id']}): " + "; ".join(changes))

        key_t = lambda t: (t["build_name"], t["site"], t["name"])  # noqa: E731
        at, bt = {key_t(t): t for t in a.tests}, {key_t(t): t for t in b.tests}
        status_changes, time_changes = [], []
        for k in set(at) & set(bt):
            x, y = at[k], bt[k]
            if x["status"] != y["status"]:
                status_changes.append({"test_id": y["id"], "name": k[2], "build": short_build_name(k[0]),
                                       "site": k[1], "change": f"{x['status']} -> {y['status']}",
                                       "details": y["details"]})
            elif (x["status"] == y["status"] == "PASSED" and x["time_s"] and y["time_s"]
                  and max(x["time_s"], y["time_s"]) >= min_seconds):
                time_changes.append({"test_id": y["id"], "name": k[2], "build": short_build_name(k[0]),
                                     "site": k[1], "ref_time_s": x["time_s"], "time_s": y["time_s"],
                                     "ratio": round(y["time_s"] / x["time_s"], 3)})
        status_changes.sort(key=lambda r: (r["change"], r["build"], r["name"]))
        out.append(f"\nStatus changes: {len(status_changes)} (showing {min(limit, len(status_changes))})")
        out.append(table(status_changes[:limit], ["test_id", "name", "build", "site", "change", "details"]))
        time_changes.sort(key=lambda r: -abs(math.log(r["ratio"])))
        out.append(f"\nLargest runtime changes among tests PASSED on both days (>= {min_seconds}s), "
                   f"showing {min(limit, len(time_changes))} of {len(time_changes)}:")
        out.append(table(time_changes[:limit], ["test_id", "name", "build", "site", "ref_time_s", "time_s", "ratio"]))
        return clip("\n".join(out))


def head_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 3
    tail = max_chars - head
    return (text[:head] + f"\n... [{len(text) - max_chars} chars omitted; use grep to search] ...\n"
            + text[-tail:])


def grep_text(text: str, pattern: str, context: int = 2, max_chars: int = 6000) -> str:
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return f"Invalid regex: {exc}"
    lines = text.splitlines()
    keep: set[int] = set()
    for i, ln in enumerate(lines):
        if rx.search(ln):
            keep.update(range(max(0, i - context), min(len(lines), i + context + 1)))
    if not keep:
        return "(no matches)"
    out, prev = [], -2
    for i in sorted(keep):
        if i != prev + 1:
            out.append("--")
        out.append(f"{i + 1}: {lines[i]}")
        prev = i
    return clip("\n".join(out), max_chars)
