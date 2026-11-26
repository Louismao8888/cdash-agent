"""PASSED -> FAILED transitions across CDash days, grouped into incidents. Deterministic, no LLM.

For each test that FAILED on day D we walk back up to `lookback` days, skipping days where it did not
run or was NOT_RUN, to its most recent real result:
    PASSED  -> new failure (a Transition: last_pass run, first_fail run)
    FAILED  -> persistent failure (reported as a count, with the day the streak started if in range)
    nothing -> no history in the window
Transitions are grouped into incidents by (site, build, failure kind, Albany range, Trilinos range):
tests that started failing together, for the same reason, in the same build, after the same code change.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

from history import DayStore, Run, TestKey
from repos import same_commit

NUMERIC_TOL = 0.0  # values are compared as printed (12 significant digits)


@dataclass
class Transition:
    id: str
    day: str
    key: TestKey
    kind: str
    last_pass: Run
    first_fail: Run
    gap_days: list[str]
    later: list[Run] = field(default_factory=list)
    previous_values: dict = field(default_factory=dict)   # response index -> {value, text, source}
    config_changes: list[str] = field(default_factory=list)

    @property
    def albany_changed(self) -> bool | None:
        s = same_commit(self.last_pass.albany, self.first_fail.albany)
        return None if s is None else not s

    @property
    def trilinos_changed(self) -> bool | None:
        s = same_commit(self.last_pass.trilinos, self.first_fail.trilinos)
        return None if s is None else not s

    @property
    def code_changed(self) -> bool | None:
        a, t = self.albany_changed, self.trilinos_changed
        if a or t:
            return True
        if a is False and t is False:
            return False
        return None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["key"] = list(self.key)
        d["last_pass"], d["first_fail"] = self.last_pass.to_dict(), self.first_fail.to_dict()
        d["later"] = [r.to_dict() for r in self.later]
        d.update(albany_changed=self.albany_changed, trilinos_changed=self.trilinos_changed,
                 code_changed=self.code_changed, stability=stability(self))
        return d


@dataclass
class Scan:
    day: str
    lookback: int
    transitions: list[Transition]
    counts: dict
    persistent: list[tuple[TestKey, str | None]]     # (key, first failing day seen in window or None)
    fixed: list[tuple[TestKey, Run]]                 # FAILED -> PASSED on this day
    missing_days: list[str]
    incomplete_days: list[str] = field(default_factory=list)  # cached, but fetched early or without builds
    no_data: bool = False                            # no builds cached for the day itself


def _run_or_none(ds: DayStore, d: date, key: TestKey) -> Run | None:
    return ds.runs(d).get(key)


def _config_changes(ds: DayStore, a: Run, b: Run) -> list[str]:
    ba, bb = ds.build(date.fromisoformat(a.day), a.build_id), ds.build(date.fromisoformat(b.day), b.build_id)
    if not ba or not bb:
        return []
    out = []
    for field_, label in (("configure_command", "configure command"), ("compiler", "compiler"), ("os", "OS")):
        if ba.get(field_) != bb.get(field_):
            out.append(f"{label} changed" + ("" if field_ == "configure_command" else
                                             f": {ba.get(field_)} -> {bb.get(field_)}"))
    if (ba.get("build_errors") or 0) != (bb.get("build_errors") or 0):
        out.append(f"build errors {ba.get('build_errors')} -> {bb.get('build_errors')}")
    return out


def detect(ds: DayStore, day: date, lookback: int = 7, lookahead: int = 3, perf=None) -> Scan:
    """Find transitions on `day`. `perf` (perfdata.PerfData) fills previous values of perf tests."""
    today = ds.runs(day)
    missing = [(day - timedelta(days=i)).isoformat() for i in range(1, lookback + 1)
               if ds.snapshot(day - timedelta(days=i)) is None]
    window = [(day - timedelta(days=i), ds.snapshot(day - timedelta(days=i))) for i in range(lookback + 1)]
    incomplete = [d.isoformat() for d, snap in window if snap and (not snap.get("complete") or not snap["builds"])]
    transitions, persistent, fixed = [], [], []
    counts = {"failed": 0, "new": 0, "persistent": 0, "no_history": 0, "fixed": 0, "flaky_in_build": 0}
    for key, run in today.items():
        if run.status not in ("FAILED", "PASSED"):
            continue
        gaps, prev = [], None
        for i in range(1, lookback + 1):
            d = day - timedelta(days=i)
            r = _run_or_none(ds, d, key)
            if r is None or r.status == "NOT_RUN":
                gaps.append(d.isoformat())
                continue
            prev = r
            break
        if run.status == "PASSED":
            if prev is not None and prev.status == "FAILED":
                counts["fixed"] += 1
                fixed.append((key, run))
            continue
        counts["failed"] += 1
        if run.flaky_in_build:
            counts["flaky_in_build"] += 1
        if prev is None:
            counts["no_history"] += 1
        elif prev.status == "FAILED":
            counts["persistent"] += 1
            since = prev.day
            for i in range((day - date.fromisoformat(prev.day)).days + 1, lookback + 1):
                r = _run_or_none(ds, day - timedelta(days=i), key)
                if r is None or r.status == "NOT_RUN":
                    continue
                if r.status != "FAILED":
                    break
                since = r.day
            persistent.append((key, since))
        else:
            later = [r for i in range(1, lookahead + 1)
                     if (r := _run_or_none(ds, day + timedelta(days=i), key)) is not None]
            t = Transition(id=f"{day.isoformat()}:{run.test_id}", day=day.isoformat(), key=key,
                           kind=run.kind or "other", last_pass=prev, first_fail=run, gap_days=gaps, later=later,
                           config_changes=_config_changes(ds, prev, run))
            t.previous_values = previous_values(t, perf)
            transitions.append(t)
            counts["new"] += 1
    transitions.sort(key=lambda t: (t.key.site, t.key.build, t.kind, t.key.test))
    return Scan(day.isoformat(), lookback, transitions, counts, persistent, fixed, missing, incomplete,
                no_data=not (ds.snapshot(day) or {}).get("builds"))


def previous_values(t: Transition, perf=None) -> dict:
    """Computed response values of the last passing run, with their source."""
    wanted = {c["response"] for c in t.first_fail.comparisons if c["kind"] == "response"}
    if not wanted:
        return {}
    out = {}
    lp = t.last_pass
    for r in wanted:
        if r in lp.responses:
            v = lp.responses[r]
            out[r] = {"value": v["value"], "text": v["text"], "name": v["name"],
                      "source": f"CDash output of test {lp.test_id}"}
    missing = wanted - set(out)
    if missing and perf is not None and lp.key.build.startswith("AlbanyPerfTests"):
        res = perf.run_values(lp)
        for r in missing:
            if res.get("ok") and r in res["responses"]:
                v = res["responses"][r]
                out[r] = {"value": v["value"], "text": v["text"], "name": v["name"], "source": res["source"]}
            else:
                out[r] = {"value": None, "text": None, "source": None,
                          "reason": res.get("reason") or "response not printed in the full log"}
    for r in wanted - set(out):
        out[r] = {"value": None, "text": None, "source": None,
                  "reason": "passing output truncated by CTest; the run was within tolerance of the expected value"}
    return out


def stability(t: Transition) -> dict:
    """How the failure behaved on later days: same computed values? which commits changed meanwhile?"""
    if not t.later:
        return {"later_runs": 0}
    ff = {c["label"]: c["computed_text"] for c in t.first_fail.comparisons}
    same, differ, statuses = [], [], []
    for r in t.later:
        statuses.append(f"{r.day}:{r.status}")
        if r.status != "FAILED" or not ff:
            continue
        vals = {c["label"]: c["computed_text"] for c in r.comparisons}
        (same if vals == ff else differ).append(r)
    failed_runs = [t.first_fail] + [r for r in t.later if r.status == "FAILED"]
    albany = sorted({r.albany for r in failed_runs if r.albany})
    trilinos = sorted({r.trilinos for r in failed_runs if r.trilinos})
    out = {"later_runs": len(t.later), "statuses": statuses, "same_values": [r.day for r in same],
           "different_values": [r.day for r in differ], "albany_seen": albany, "trilinos_seen": trilinos}
    if ff and same and not differ:
        if len(trilinos) > 1 and len(albany) == 1:
            out["inference"] = ("identical computed values on later days although Trilinos changed "
                                f"({', '.join(trilinos)}) and Albany did not: points to the Albany change")
        elif len(albany) > 1 and len(trilinos) == 1:
            out["inference"] = ("identical computed values on later days although Albany changed and Trilinos "
                                "did not: points to the Trilinos change")
        else:
            out["inference"] = "computed values are reproducible on later days (deterministic change)"
    elif differ:
        out["inference"] = "computed values vary between days: possibly nondeterministic or still changing"
    out.update(_passed_again(t, "inference" not in out))
    return out


def _passed_again(t: Transition, infer: bool) -> dict:
    """Did the test pass again later? With the code of the first failure, or failing again afterwards, the failure
    is intermittent. Passing with newer code only (and staying green) can also mean a later change fixed it."""
    passes = [r for r in t.later if r.status == "PASSED"]
    if not passes:
        return {}
    ff = t.first_fail
    same_code = [r.day for r in passes if same_commit(r.albany, ff.albany) and same_commit(r.trilinos, ff.trilinos)]
    refail = [r.day for r in t.later if r.status == "FAILED" and r.day > passes[0].day]
    out: dict = {"passed_again": [r.day for r in passes]}
    if same_code:
        out["intermittent"] = True
        why = f"passed again on {', '.join(same_code)} with the same Albany and Trilinos as the first failure"
    elif refail:
        out["intermittent"] = True
        why = f"passed again on {passes[0].day} and failed again on {', '.join(refail)}"
    else:
        why = (f"passed again on {passes[0].day} with newer code and has not failed since: either intermittent or "
               "fixed by a later change")
    if out.get("intermittent"):
        why += ": intermittent; a code change is unlikely to be the cause"
    if infer:
        out["inference"] = why
    else:
        out["pass_again_note"] = why
    return out


# ---- incidents -------------------------------------------------------------------

def _range(a: str | None, b: str | None) -> dict:
    return {"from": a, "to": b, "changed": (None if same_commit(a, b) is None else not same_commit(a, b))}


def incident_key(t: Transition) -> tuple:
    return (t.key.site, t.key.build, t.kind, t.last_pass.albany, t.first_fail.albany,
            t.last_pass.trilinos, t.first_fail.trilinos)


def range_key(ranges: dict) -> str:
    """Investigation cache key: the code ranges (and, for perf tests, the test-repo window)."""
    parts = [f"{k}:{v.get('from')}..{v.get('to')}" for k, v in sorted(ranges.items())]
    return "|".join(parts)


def group(scan: Scan) -> list[dict]:
    groups: dict[tuple, list[Transition]] = {}
    for t in scan.transitions:
        groups.setdefault(incident_key(t), []).append(t)
    incidents = []
    for key, ts in groups.items():
        site, build, kind = key[:3]
        lp, ff = ts[0].last_pass, ts[0].first_fail
        ranges = {"albany": _range(lp.albany, ff.albany), "trilinos": _range(lp.trilinos, ff.trilinos)}
        if build.startswith("AlbanyPerfTests"):
            ranges["ali-perf-tests"] = {"from_time": lp.build_start, "to_time": ff.build_start}
        h = hashlib.sha1(repr(key).encode()).hexdigest()[:6]
        code = ts[0].code_changed
        tag = {True: "after a code change", False: "with no code change", None: "code versions unknown"}[code]
        title = f"{len(ts)} {kind} failure(s) in {build} @ {site} {tag}"
        flaky = [t for t in ts if t.first_fail.flaky_in_build]
        if flaky:
            title += (f"; {len(flaky)} of them PASSED in an earlier attempt of the same build "
                      "(failed only on a re-run)")
        incidents.append({
            "id": f"I{scan.day.replace('-', '')[2:]}-{h}", "day": scan.day, "site": site, "build": build,
            "kind": kind, "ranges": ranges, "code_changed": code, "n_tests": len(ts), "title": title,
            "transitions": [t.to_dict() for t in ts],
        })
    # Perf tests run the executables of the same site's Albany builds: if those failed to compile, a
    # "cannot launch" failure in a perf build is a consequence, not a separate problem.
    broken = {(i["site"]): i["id"] for i in incidents if i["kind"] == "build_broken"}
    for i in incidents:
        if i["kind"] in ("launch_env", "missing_input", "other") and i["site"] in broken:
            i["related"] = broken[i["site"]]
            i["title"] += f" (same site has a broken Albany build: incident {broken[i['site']]})"
    incidents.sort(key=lambda i: (i["code_changed"] is not True, -i["n_tests"]))
    return incidents


# ---- rendering (compact text for the LLM and the REPL) ---------------------------------

def _fmt_cmp(c: dict, prev: dict | None, name: str | None = None) -> str:
    label = f"{c['label']} ({name})" if name else c["label"]
    s = (f"{label}: computed {c['computed_text']} vs expected {c['expected_text']}; "
         f"|diff| {c['abs_diff']:.3g} = {_x(c['abs_excess'])} abs tol {c['abs_tol']:g}, "
         f"rel {c['rel_diff']:.3g} = {_x(c['rel_excess'])} rel tol {c['rel_tol']:g}")
    if c["computed"] == 0 and c["expected"] != 0:
        s += " [computed exactly 0: the solve probably did not produce a result]"
    if prev:
        if prev.get("text"):
            s += f"; last passing value {prev['text']} ({prev['source']})"
        else:
            s += f"; last passing value unknown ({prev.get('reason')})"
    return s


def _x(v: float) -> str:
    return "inf x" if math.isinf(v) else f"{v:.3g}x"


def _short(sha: str | None) -> str:
    return sha[:11] if sha else "?"


def render_transition(t: dict, verbose: bool = True) -> str:
    lp, ff = t["last_pass"], t["first_fail"]
    lines = [f"{t['id']}  {t['key'][2]} @ {t['key'][0]} / {t['key'][1]}  kind={t['kind']}",
             f"  last pass : {lp['day']} test {lp['test_id']} (build {lp['build_id']})  "
             f"albany {_short(lp['albany'])} trilinos {_short(lp['trilinos'])}  [{lp['version_source']}]",
             f"  first fail: {ff['day']} test {ff['test_id']} (build {ff['build_id']})  "
             f"albany {_short(ff['albany'])} trilinos {_short(ff['trilinos'])}  [{ff['version_source']}]  "
             f"{ff['details']}  https://my.cdash.org/tests/{ff['test_id']}"]
    if t["gap_days"]:
        lines.append(f"  not run in between: {', '.join(t['gap_days'])}")
    prev = {int(k): v for k, v in (t.get("previous_values") or {}).items()}
    names = {int(k): v.get("name") for k, v in (ff.get("responses") or {}).items()}
    for c in ff["comparisons"]:
        nm = names.get(c["response"]) if c.get("response") is not None else None
        lines.append("  " + _fmt_cmp(c, prev.get(c["response"]) if c["kind"] == "response" else None,
                                     nm if c["kind"] == "response" else None))
    if ff.get("counts"):
        lines.append(f"  comparisons failed/attempted: {ff['counts'][1]}/{ff['counts'][0]}")
    if t["kind"] != "numerical" and ff.get("evidence"):
        lines.append(f"  evidence: {ff['evidence']}")
    changed = []
    for name in ("albany", "trilinos"):
        c = t.get(f"{name}_changed")
        changed.append(f"{name} {'changed' if c else ('unchanged' if c is False else 'unknown')}")
    lines.append("  code: " + ", ".join(changed) + (f"; config: {'; '.join(t['config_changes'])}"
                                                     if t["config_changes"] else ""))
    if ff.get("flaky_in_build") or ("PASSED" in ff["attempt_statuses"] and "FAILED" in ff["attempt_statuses"]):
        lines.append(f"  note: this build has several attempts of the test: {ff['attempt_statuses']}")
    st = t.get("stability") or {}
    if verbose and st.get("later_runs"):
        lines.append(f"  later runs: {', '.join(st['statuses'])}"
                     + (f"; {st['inference']}" if st.get("inference") else ""))
    return "\n".join(lines)


def render_incident(inc: dict, max_tests: int = 12) -> str:
    r = inc["ranges"]
    lines = [f"Incident {inc['id']} [{inc.get('status', 'open')}]: {inc['title']}"]
    lines.append(f"  albany   {_short(r['albany']['from'])} -> {_short(r['albany']['to'])}"
                 f"   trilinos {_short(r['trilinos']['from'])} -> {_short(r['trilinos']['to'])}")
    if "ali-perf-tests" in r:
        lines.append(f"  ali-perf-tests: runs started {r['ali-perf-tests']['from_time']} and "
                     f"{r['ali-perf-tests']['to_time']}")
    if inc.get("conclusion"):
        lines.append(f"  conclusion so far: {inc['conclusion']}")
    for t in inc["transitions"][:max_tests]:
        lines.append(render_transition(t, verbose=True))
    if len(inc["transitions"]) > max_tests:
        lines.append(f"  ... and {len(inc['transitions']) - max_tests} more tests: "
                     + ", ".join(t["key"][2] for t in inc["transitions"][max_tests:max_tests + 30]))
    return "\n".join(lines)


def render_scan(scan: Scan, incidents: list[dict], limit: int = 15) -> str:
    c = scan.counts
    if scan.no_data:
        return (f"Error: no CDash builds for {scan.day} in the local cache (not fetched, fetched too early, offline, "
                "or the fetch failed). This is missing data, not a day without new failures.")
    lines = [f"CDash day {scan.day} (lookback {scan.lookback} days): {c['failed']} failed tests = "
             f"{c['new']} new PASSED->FAILED + {c['persistent']} still failing + {c['no_history']} with no "
             f"result in the window; {c['fixed']} fixed (FAILED->PASSED)."]
    if scan.missing_days:
        lines.append(f"Days with no cached data in the window: {', '.join(scan.missing_days)}")
    if scan.incomplete_days:
        lines.append(f"Data warning: incomplete data (fetched before the day's results were final, or no builds) "
                     f"for {', '.join(scan.incomplete_days)}. Missing tests there are unknown, not passed; "
                     + ("new failures on this day may be missing." if scan.day in scan.incomplete_days else
                        "a test whose last result fell on those days may be misjudged."))
    if not incidents:
        lines.append("No new failures in the cached data." if scan.day in scan.incomplete_days else "No new failures.")
        return "\n".join(lines)
    lines.append(f"\n{len(incidents)} incident(s) (new failures grouped by site, build, kind and commit pair):")
    lines.append("id | tests | kind | site | build | albany | trilinos | code changed | example tests")
    for inc in incidents[:limit]:
        r = inc["ranges"]
        ex = ", ".join(t["key"][2] for t in inc["transitions"][:3])
        lines.append(f"{inc['id']} | {inc['n_tests']} | {inc['kind']} | {inc['site']} | {inc['build']} | "
                     f"{_short(r['albany']['from'])}->{_short(r['albany']['to'])} | "
                     f"{_short(r['trilinos']['from'])}->{_short(r['trilinos']['to'])} | "
                     f"{inc['code_changed']} | {ex}")
    if len(incidents) > limit:
        lines.append(f"... {len(incidents) - limit} more incidents")
    lines.append("\nUse get_incident(id) for values and commits, investigate(id) for the code changes.")
    return "\n".join(lines)
