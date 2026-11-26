"""Performance regressions of PASSED tests: detector events -> aligned runs -> incidents -> code evidence.

The detector (perfevents.py format) says which timer of which case shifted, and when (a change-point window).
Everything else is derived here, deterministically, the same way regress.py / investigate.py do it for failures:

1. align(event): the machine that ran the case, the timer's nightly values (perfseries.py, ali-perf-data ctest
   JSON), the last good run (last night at or before the window start) and the first bad run (first night at or
   after the window end), the median before and after, the measured change, the commits of both runs, the case's
   other timers (did the end-to-end time move too?) and the compiler.
   The commit range spans the whole window: the change point is uncertain by +-CI days, so every commit in it is a
   candidate. For a transient (one-night blip) the range ends at the blip itself.
2. group(aligned): events with the same machine, label, direction and commit range are one incident (one code
   change usually moves several timers and cases). Incidents use the same store table as failure incidents,
   ids "P<yymmdd>-<hash>", kinds perf_slower / perf_faster / perf_transient.
3. investigate(incident): the commits and PRs of the range with investigate.py's per-PR evidence, where the
   Albany code area and the Trilinos packages that rank higher come from the timer (fill -> evaluators, Phalanx,
   Sacado, Kokkos; prec -> MueLu/FROSch/Ifpack2; ...) and the detector's suspect packages; plus ali-perf-tests
   commits in the window (input changes) and deterministic findings about the timing itself.
"""

from __future__ import annotations

import hashlib
import statistics
from datetime import date, timedelta

import investigate as inv
from perfdata import SITE_DIRS
from perfevents import PerfEvent
from perfseries import PROFILE_TIMERS, PerfSeries
from regress import _range, range_key

ALIGN_VERSION = 3
STEP_NIGHTS = 5             # nights on each side compared when locating the step night
BASELINE_DAYS = 15          # nights before the window start / after the window end used for the medians
AGREE_MIN_PCT = 1.0         # a measured change smaller than this does not confirm the detector's event
MOVED_PCT = 3.0             # profile timers that changed at least this much "moved"

# Albany source areas per timer group (path prefixes, as investigate._area_for).
AREAS = {
    "fill": ["src/landIce/", "src/evaluators/", "src/disc/", "src/problems/", "src/Albany_", "src/PHAL_"],
    "prec": ["src/landIce/", "src/solvers/", "src/Albany_", "src/problems/"],
    "solve": ["src/landIce/", "src/solvers/", "src/Albany_", "src/problems/"],
}
DEFAULT_AREA = ["src/landIce/", "src/evaluators/", "src/disc/", "src/problems/", "src/Albany_"]
# Detector package names -> Trilinos packages/<dir> names (investigate._trilinos_package lowercases them).
TRILINOS_DIRS = {"tpetra": "tpetra", "phalanx": "phalanx", "sacado": "sacado", "kokkos": "kokkos",
                 "kokkos-kernels": "kokkos-kernels", "kokkoskernels": "kokkos-kernels", "muelu": "muelu",
                 "frosch": "shylu", "shylu": "shylu", "ifpack2": "ifpack2", "nox": "nox", "belos": "belos",
                 "amesos2": "amesos2", "teuchos": "teuchos", "thyra": "thyra", "stratimikos": "stratimikos",
                 "intrepid2": "intrepid2", "stk": "stk", "seacas": "seacas", "zoltan2": "zoltan2", "panzer": "panzer"}


# ---- 1. alignment ----------------------------------------------------------------------------------------------

def _median(vals: list[float]) -> float | None:
    return statistics.median(vals) if vals else None


def _pct(a: float | None, b: float | None) -> float | None:
    return (b - a) / a * 100 if a and b is not None else None


def _run(site: str, series: PerfSeries, d: date, entry: dict, timer: str) -> dict:
    c = series.commits(site, d, entry)
    return {"day": d.isoformat(), "value": series.value(site, entry, timer), "passed": entry.get("passed"),
            "albany": c["albany"], "trilinos": c["trilinos"], "commit_source": c["source"],
            "compiler": entry.get("Albany cxx compiler")}


def neighbours(ev: PerfEvent, events: list[PerfEvent]) -> tuple[str | None, str | None]:
    """End of the previous and start of the next *shift* window of the same case and timer: the baselines of an
    event must not reach into another level change of the same series (transients are blips and do not count)."""
    same = [e for e in events if e.case == ev.case and e.timer == ev.timer and e.label == "shift"
            and e.event_id != ev.event_id]
    prev = max((e.window_end for e in same if e.date < ev.date), default=None)
    nxt = min((e.window_start for e in same if e.date > ev.date), default=None)
    return prev, nxt


def align(ev: PerfEvent, series: PerfSeries, baseline_days: int = BASELINE_DAYS,
          bounds: tuple[str | None, str | None] = (None, None)) -> dict:
    """The runs, values and commits behind one detector event. `bounds` (from neighbours()) limits the before and
    after baselines to the nights between the neighbouring shifts. Never raises for missing data: `ok` is False and
    `gaps` says what is missing."""
    day = date.fromisoformat(ev.date)
    ws, we = date.fromisoformat(ev.window_start), date.fromisoformat(ev.window_end)
    out: dict = {"event_id": ev.event_id, "event": ev.to_json(), "version": ALIGN_VERSION, "ok": False, "gaps": []}
    sites = [ev.site] if ev.site else series.sites_with(ev.case, ws, we)
    if not sites:
        out["gaps"].append(f"case {ev.case} is in no machine's ali-perf-data timer files between {ws} and {we}")
        return out
    if len(sites) > 1:
        out["gaps"].append(f"case {ev.case} ran on several machines in the window ({', '.join(sites)}); the event "
                           "does not say which one shifted (add 'site' to the event)")
        out["candidates"] = sites
        return out
    site = out["site"] = sites[0]
    out["build"] = f"AlbanyPerfTests ({SITE_DIRS.get(site, site)})"
    lo, hi = ws - timedelta(days=baseline_days), we + timedelta(days=baseline_days)
    if bounds[0] and date.fromisoformat(bounds[0]) < ws:
        lo = max(lo, date.fromisoformat(bounds[0]))
    if bounds[1] and date.fromisoformat(bounds[1]) > we:
        hi = min(hi, date.fromisoformat(bounds[1]))
    out["baseline_bounds"] = [lo.isoformat(), hi.isoformat()]
    runs = series.runs(site, ev.case, lo, hi)
    key = next((k for _, e in runs if (k := series.timer_key(site, ev.timer, e))), None)
    if key is None:
        names = sorted({k for _, e in runs for k in e.get("timers", {})})
        out["gaps"].append(f"timer {ev.timer!r} not found for {ev.case} on {site}; its timers: {', '.join(names)}")
        return out
    out["timer_key"] = key
    pts = [(d, e, series.value(site, e, ev.timer)) for d, e in runs]
    pts = [p for p in pts if p[2] is not None]
    if ev.label == "transient":
        before = [p for p in pts if p[0] < day]
        after = [p for p in pts if day <= p[0] <= we]
        lg, fb = (before[-1] if before else None), (after[0] if after else None)
        rest = [p for p in pts if p[0] > (fb[0] if fb else day)]
        out["after_blip"] = {"n": len(rest), "median": _median([p[2] for p in rest[:baseline_days]])}
        after_vals = [fb[2]] if fb else []
    else:
        before = [p for p in pts if p[0] <= ws]
        after = [p for p in pts if p[0] >= we]
        lg, fb = (before[-1] if before else None), (after[0] if after else None)
        after_vals = [p[2] for p in after]
    if lg is None or fb is None:
        out["gaps"].append(f"no {ev.case} run on {site} " + ("before" if lg is None else "after")
                           + f" the window {ws}..{we} (within {baseline_days} nights)")
        return out
    out["last_good"], out["first_bad"] = _run(site, series, lg[0], lg[1], ev.timer), _run(site, series, fb[0], fb[1], ev.timer)
    b_med, a_med = _median([p[2] for p in before]), _median(after_vals)
    out["before"] = {"n": len(before), "median": b_med, "from": before[0][0].isoformat(), "to": before[-1][0].isoformat()}
    out["after"] = {"n": len(after_vals), "median": a_med,
                    "from": fb[0].isoformat(), "to": (after[-1][0] if ev.label != "transient" else fb[0]).isoformat()}
    out["pct"] = pct = _pct(b_med, a_med)
    out["measured_direction"] = None if pct is None else ("slower" if pct > 0 else "faster")
    out["agrees"] = pct is not None and abs(pct) >= AGREE_MIN_PCT and out["measured_direction"] == ev.direction
    # Nights inside the window, and where the commits changed between consecutive nights.
    inside = [_run(site, series, d, e, ev.timer) for d, e, _ in pts if lg[0] <= d <= fb[0]]
    out["window_runs"] = inside
    out["commit_changes"] = [r["day"] for prev, r in zip(inside, inside[1:])
                             if (prev["albany"], prev["trilinos"]) != (r["albany"], r["trilinos"])]
    out["failed_nights"] = [r["day"] for r in inside if r["passed"] is False]
    if ev.label != "transient":
        out["step"] = _step(site, series, pts, lg[0], fb[0], ev)
    # The case's other timers over the same before/after nights.
    prof = []
    b_entries = [e for d, e, _ in pts if d <= (ws if ev.label != "transient" else day - timedelta(days=1))]
    a_entries = [fb[1]] if ev.label == "transient" else [e for d, e, _ in pts if d >= we]
    for name in PROFILE_TIMERS:
        bv = [v for e in b_entries if (v := series.value(site, e, name)) is not None]
        av = [v for e in a_entries if (v := series.value(site, e, name)) is not None]
        if bv and av:
            prof.append({"timer": name, "before": _median(bv), "after": _median(av), "pct": _pct(_median(bv), _median(av))})
    out["profile"] = prof
    out["ok"] = True
    return out


def _step(site: str, series: PerfSeries, pts: list, lg: date, fb: date, ev: PerfEvent) -> dict | None:
    """The night inside [last good, first bad] where the level changed most in the event's direction (median of
    STEP_NIGHTS nights after vs before each boundary), and the commits that arrived exactly then: the narrowest
    candidate range for a one-step change."""
    sign = 1 if ev.direction == "slower" else -1
    best = None
    for j in range(1, len(pts)):
        if not (lg < pts[j][0] <= fb):
            continue
        b = _median([p[2] for p in pts[max(0, j - STEP_NIGHTS):j]])
        a = _median([p[2] for p in pts[j:j + STEP_NIGHTS]])
        pct = _pct(b, a)
        if pct is None:
            continue
        # medians tie on a clean step; the direct night-to-night jump breaks the tie
        key = (round(sign * pct, 6), sign * (pts[j][2] - pts[j - 1][2]))
        if best is None or key > best[0]:
            best = (key, j, pct, b, a)
    if best is None or best[0][0] <= 0:
        return None
    _, j, pct, b, a = best
    prev, cur = _run(site, series, pts[j - 1][0], pts[j - 1][1], ev.timer), _run(site, series, pts[j][0], pts[j][1], ev.timer)
    return {"prev_night": prev["day"], "night": cur["day"], "pct": pct, "before": b, "after": a,
            "albany": [prev["albany"], cur["albany"]], "trilinos": [prev["trilinos"], cur["trilinos"]],
            "commits_changed": (prev["albany"], prev["trilinos"]) != (cur["albany"], cur["trilinos"])}


def align_cached(ev: PerfEvent, series: PerfSeries, store=None, events: list[PerfEvent] | None = None) -> dict:
    """align() (baselines bounded by the neighbouring shifts in `events`), kept in the store once complete."""
    bounds = neighbours(ev, events or [])
    key = (f"perfalign|v{ALIGN_VERSION}|{ev.event_id}|{ev.window_start}|{ev.window_end}|{ev.site or ''}|{ev.label}"
           f"|{bounds[0]}|{bounds[1]}")
    if store is not None and (hit := store.get_investigation(key)):
        return hit
    a = align(ev, series, bounds=bounds)
    if store is not None and a["ok"]:
        store.put_investigation(key, a)
    return a


# ---- 2. incidents ----------------------------------------------------------------------------------------------

def kind_of(ev: dict) -> str:
    return "perf_transient" if ev["label"] == "transient" else f"perf_{ev['direction']}"


def group(aligned: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for a in aligned:
        if not a.get("ok"):
            continue
        e, lg, fb = a["event"], a["last_good"], a["first_bad"]
        key = (a["site"], kind_of(e), lg["albany"], fb["albany"], lg["trilinos"], fb["trilinos"])
        groups.setdefault(key, []).append(a)
    incidents = []
    for key, items in groups.items():
        site, kind = key[:2]
        items.sort(key=lambda a: (a["event"]["date"], a["event_id"]))
        first = items[0]
        lg = min((a["last_good"] for a in items), key=lambda r: r["day"])
        fb = max((a["first_bad"] for a in items), key=lambda r: r["day"])
        ranges = {"albany": _range(lg["albany"], fb["albany"]), "trilinos": _range(lg["trilinos"], fb["trilinos"]),
                  "ali-perf-tests": {"from_time": f"{lg['day']}T00:00:00", "to_time": f"{fb['day']}T23:59:59"}}
        a_ch, t_ch = ranges["albany"]["changed"], ranges["trilinos"]["changed"]
        code = True if (a_ch or t_ch) else (None if None in (a_ch, t_ch) else False)
        cases = sorted({a["event"]["case"] for a in items})
        timers = sorted({a["event"]["timer"] for a in items})
        pcts = [a["pct"] for a in items if a.get("pct") is not None]
        tag = {True: "code changed in the window", False: "no code change in the window",
               None: "code versions unknown"}[code]
        what = {"perf_slower": "slower", "perf_faster": "faster", "perf_transient": "transient"}[kind]
        title = (f"{len(items)} {what} timer event(s) on {site} ({', '.join(timers)}; {len(cases)} case(s)), "
                 f"median {statistics.median(pcts):+.1f}%; {tag}" if pcts else f"{len(items)} {what} timer event(s)")
        h = hashlib.sha1(repr(key).encode()).hexdigest()[:6]
        transitions = [{"id": a["event_id"], "day": a["event"]["date"], "kind": kind,
                        "key": [site, a["build"], f"{a['event']['case']} :: {a['event']['timer']}"],
                        "last_pass": {**a["last_good"], "build_id": None, "test_id": None},
                        "first_fail": {**a["first_bad"], "build_id": None, "test_id": None},
                        "perf": a} for a in items]
        incidents.append({
            "id": f"P{first['event']['date'].replace('-', '')[2:]}-{h}", "day": first["event"]["date"],
            "site": site, "build": first["build"], "kind": kind, "ranges": ranges, "code_changed": code,
            "n_tests": len(items), "title": title, "transitions": transitions,
            "perf": {"cases": cases, "timers": timers, "window": [lg["day"], fb["day"]],
                     "unreviewed": sum(1 for a in items if not a["event"]["review"].get("reviewed"))},
        })
    incidents.sort(key=lambda i: (i["day"], i["id"]))
    return incidents


# ---- rendering --------------------------------------------------------------------------------------------------

def _f(v: float | None, digits: int = 3) -> str:
    return "-" if v is None else f"{v:.{digits}g}"


def _p(v: float | None) -> str:
    return "-" if v is None else f"{v:+.1f}%"


def _s(sha: str | None) -> str:
    return (sha or "?")[:11]


def render_event(a: dict) -> str:
    e = a["event"]
    head = (f"{e['event_id']}  [{e['label']} {e['direction']}, detector {_p(e['stats'].get('pct'))}, "
            f"{'reviewed' if e['review'].get('reviewed') else 'UNREVIEWED ' + e['review'].get('labeler', '')}]")
    if not a.get("ok"):
        return head + "\n  NOT ALIGNED: " + "; ".join(a["gaps"])
    lg, fb, b, af = a["last_good"], a["first_bad"], a["before"], a["after"]
    lines = [head,
             f"  {a['site']} timer {a['timer_key']!r}; window {e['window']['start']}..{e['window']['end']}",
             f"  before: median {_f(b['median'])} s over {b['n']} nights ({b['from']}..{b['to']}); "
             f"after: median {_f(af['median'])} s over {af['n']} nights ({af['from']}..{af['to']}); "
             f"measured {_p(a['pct'])} -> {'agrees with' if a['agrees'] else 'does NOT confirm'} the detector",
             f"  last good {lg['day']} ({_f(lg['value'])} s) albany {_s(lg['albany'])} trilinos {_s(lg['trilinos'])}; "
             f"first bad {fb['day']} ({_f(fb['value'])} s) albany {_s(fb['albany'])} trilinos {_s(fb['trilinos'])}"]
    if "inferred" in (lg["commit_source"] + fb["commit_source"]):
        lines.append(f"  commits {fb['commit_source']}")
    if lg.get("compiler") != fb.get("compiler"):
        lines.append(f"  compiler changed: {lg.get('compiler')} -> {fb.get('compiler')}")
    if a.get("commit_changes"):
        lines.append(f"  commits changed on {len(a['commit_changes'])} night(s) in the range: "
                     + ", ".join(a["commit_changes"][:12]))
    if a.get("step"):
        st = a["step"]
        lines.append(f"  largest step: night {st['prev_night']} -> {st['night']} ({_p(st['pct'])}, median of "
                     f"{STEP_NIGHTS} nights each side); commits then: albany {_s(st['albany'][0])}->{_s(st['albany'][1])} "
                     f"trilinos {_s(st['trilinos'][0])}->{_s(st['trilinos'][1])}"
                     + ("" if st["commits_changed"] else " (NO commit change on that night)"))
    if a.get("failed_nights"):
        lines.append(f"  the test FAILED on: {', '.join(a['failed_nights'])}")
    if a.get("after_blip", {}).get("median") is not None:
        lines.append(f"  after the blip: median {_f(a['after_blip']['median'])} s "
                     f"({_p(_pct(b['median'], a['after_blip']['median']))} vs before)")
    if a.get("profile"):
        lines.append("  profile (before -> after): " + "; ".join(
            f"{p['timer']} {_f(p['before'])}->{_f(p['after'])} ({_p(p['pct'])})" for p in a["profile"]))
    return "\n".join(lines)


def render_incident(inc: dict, max_events: int = 12) -> str:
    r = inc["ranges"]
    lines = [f"Incident {inc['id']} [{inc.get('status', 'open')}]: {inc['title']}",
             f"  albany   {_s(r['albany']['from'])} -> {_s(r['albany']['to'])}   "
             f"trilinos {_s(r['trilinos']['from'])} -> {_s(r['trilinos']['to'])}",
             f"  range nights {inc['perf']['window'][0]} .. {inc['perf']['window'][1]} (detector window +- CI days; "
             "every commit in it is a candidate)"]
    if inc.get("conclusion"):
        lines.append(f"  conclusion so far: {inc['conclusion']}")
    if inc["perf"].get("unreviewed"):
        lines.append(f"  {inc['perf']['unreviewed']} of {inc['n_tests']} events are unreviewed automatic labels")
    for t in inc["transitions"][:max_events]:
        lines.append(render_event(t["perf"]))
    if len(inc["transitions"]) > max_events:
        lines.append(f"... {len(inc['transitions']) - max_events} more events")
    lines.append("Use investigate(id) for the commits and PRs of the range, perf_series(...) for the night-by-night "
                 "values.")
    return "\n".join(lines)


def render_list(incidents: list[dict], unaligned: list[dict], n_events: int, more: int = 0) -> str:
    lines = [f"{n_events} detector event(s) -> {len(incidents)} perf incident(s)"
             + (f"; {len(unaligned)} event(s) could not be aligned" if unaligned else "") + "."]
    if incidents:
        lines.append("id | kind | events | site | window | albany | trilinos | code changed | cases :: timers")
    for i in incidents:
        r = i["ranges"]
        lines.append(f"{i['id']} | {i['kind']} | {i['n_tests']} | {i['site']} | {i['perf']['window'][0]}..{i['perf']['window'][1]} | "
                     f"{_s(r['albany']['from'])}->{_s(r['albany']['to'])} | {_s(r['trilinos']['from'])}->{_s(r['trilinos']['to'])} | "
                     f"{i['code_changed']} | " + "; ".join(t["key"][2] for t in i["transitions"][:3])
                     + (" ..." if i["n_tests"] > 3 else ""))
    for a in unaligned:
        lines.append(f"not aligned: {a['event_id']}: {'; '.join(a['gaps'])}")
    if more:
        lines.append(f"({more} older matching events were not aligned in this call: use since/until/case, or "
                     "raise limit)")
    lines.append("Use get_incident(id) for values and runs, investigate(id) for the code changes.")
    return "\n".join(lines)


# ---- 3. investigation -------------------------------------------------------------------------------------------

def _area(inc: dict) -> list[str]:
    groups = {t["perf"]["event"].get("timer_group") for t in inc["transitions"]}
    out: list[str] = []
    for g in sorted(x for x in groups if x):
        out += [p for p in AREAS.get(g, DEFAULT_AREA) if p not in out]
    return out or DEFAULT_AREA


def _suspects(inc: dict) -> tuple[set[str] | None, list[str]]:
    """Trilinos package dirs to rank higher (None = no restriction), and the detector's names as given."""
    names = sorted({p for t in inc["transitions"] for p in t["perf"]["event"].get("suspect_packages") or []})
    dirs = {TRILINOS_DIRS[n.lower()] for n in names if n.lower() in TRILINOS_DIRS}
    return (dirs or None), names


def investigate(inc: dict, repos, store=None, use_api: bool = True, refresh: bool = False) -> dict:
    ranges = inc["ranges"]
    area = _area(inc)
    enabled, suspect_names = _suspects(inc)
    rk = (f"perf|v{inv.INVESTIGATE_VERSION}.{ALIGN_VERSION}.s2|" + range_key({k: v for k, v in ranges.items()
                                                                          if k != "ali-perf-tests"})
          + f"|area:{','.join(area)}|pk:{','.join(sorted(enabled or []))}")
    code = store.get_investigation(rk) if (store and not refresh) else None
    if not code:
        code = {"albany": inv._range_evidence(repos, "albany", ranges["albany"]["from"], ranges["albany"]["to"],
                                              area, None, use_api, perf=True),
                "trilinos": inv._range_evidence(repos, "trilinos", ranges["trilinos"]["from"], ranges["trilinos"]["to"],
                                                area, enabled, use_api, perf=True),
                "trilinos_enabled_packages_known": enabled is not None}
        complete = use_api and not repos.offline and bool(repos.api.token)
        if store and complete and all(code[k].get("status") in ("changed", "unchanged") for k in ("albany", "trilinos")):
            store.put_investigation(rk, code)
    ev = {"incident": inc["id"], "title": inc["title"], "kind": inc["kind"], "site": inc["site"], "build": inc["build"],
          "n_tests": inc["n_tests"], "code_changed": inc["code_changed"], "code": code,
          "perf_tests": inv._perf_tests_window(repos, inc, set()), "definitions": [], "build_errors": {}, "config": [],
          "perf": {"events": [t["perf"] for t in inc["transitions"]], "area": area, "suspect_packages": suspect_names,
                   "trilinos_dirs": sorted(enabled or [])}}
    ev["summary"] = summarize(inc, ev)
    return ev


def summarize(inc: dict, ev: dict) -> list[str]:
    """Deterministic findings about the timing and the range; the model writes the explanation."""
    items = [t["perf"] for t in inc["transitions"]]
    out = []
    pcts = [a["pct"] for a in items if a.get("pct") is not None]
    w = inc["perf"]["window"]
    kind = inc["kind"]
    out.append(f"{len(items)} {kind.replace('perf_', '')} event(s) on {inc['site']} in {len(inc['perf']['cases'])} "
               f"case(s), timers {', '.join(inc['perf']['timers'])}; measured change (median after vs before, nightly "
               f"ctest json) {_p(statistics.median(pcts)) if pcts else '-'}"
               + (f" (range {_p(min(pcts))}..{_p(max(pcts))})" if len(pcts) > 1 else "") + ".")
    bad = [a["event_id"] for a in items if not a.get("agrees")]
    if bad:
        out.append(f"WARNING: for {len(bad)} of {len(items)} event(s) the measured change is below "
                   f"{AGREE_MIN_PCT:g}% or in the other direction, so the data does not confirm the detector there: "
                   + ", ".join(bad[:5]) + ". Treat those as noise unless other evidence says otherwise.")
    if kind == "perf_transient":
        out.append("Transient: a one-night blip that returned to the baseline. Usually machine load or file-system "
                   "noise; a code change would normally persist, so do not attribute it to a commit unless the same "
                   "blip repeats with the same code.")
    moved = {}
    for a in items:
        for p in a.get("profile", []):
            if p["pct"] is not None and abs(p["pct"]) >= MOVED_PCT:
                moved.setdefault(p["timer"], []).append(p["pct"])
    totals = [t for t in moved if "Total Time" in t]
    if moved:
        out.append("Timers of the same case(s) that moved >= {:g}%: ".format(MOVED_PCT) + "; ".join(
            f"{t} {_p(statistics.median(v))}" for t, v in moved.items())
                   + ("." if totals else ". The end-to-end total time did not move that much: the change is local to "
                                          "these timers (or within noise of the total)."))
    a_st, t_st = ev["code"]["albany"].get("status"), ev["code"]["trilinos"].get("status")
    if inc["code_changed"] is False:
        pt = ev.get("perf_tests") or {}
        comp = {(a["last_good"].get("compiler"), a["first_bad"].get("compiler")) for a in items}
        comp_ch = [c for c in comp if c[0] != c[1]]
        out.append("Neither Albany nor Trilinos changed between the last good and first bad run: a code change cannot "
                   "explain it" + (f"; but ali-perf-tests changed ({pt.get('n_commits')} commits: inputs?)"
                                   if pt.get("status") == "changed" else "")
                   + (f"; the compiler changed: {comp_ch[0][0]} -> {comp_ch[0][1]}" if comp_ch else "")
                   + " (look at the machine, environment, inputs).")
    else:
        parts = []
        for name in ("albany", "trilinos"):
            c = ev["code"][name]
            if c.get("status") == "changed":
                parts.append(f"{name} {c.get('n_first_parent', '?')} first-parent commits")
            elif c.get("status") != "unchanged":
                parts.append(f"{name}: {c.get('status')}")
        out.append(f"Commit range over nights {w[0]}..{w[1]}: " + (", ".join(parts) or "unchanged")
                   + ". The detector's change point is uncertain by the window, so every commit in the range is a "
                     "candidate; suspects are ranked, not proven.")
    steps = [(a["event_id"], a["step"]) for a in items if a.get("step")]
    for eid, st in steps[:3]:
        if st["commits_changed"]:
            out.append(f"Largest step of {eid}: between nights {st['prev_night']} and {st['night']} ({_p(st['pct'])}). "
                       f"The commits that arrived that night are the strongest candidates: albany "
                       f"{_s(st['albany'][0])}..{_s(st['albany'][1])}, trilinos {_s(st['trilinos'][0])}.."
                       f"{_s(st['trilinos'][1])} (show_diff with these as base/head). A commit that reached the "
                       f"machine after {st['night']} cannot explain this step.")
        else:
            out.append(f"Largest step of {eid}: between nights {st['prev_night']} and {st['night']} ({_p(st['pct'])}), "
                       "but the commits did not change that night: environment/noise, or a gradual change.")
    for a in items:
        if a.get("commit_changes") and len(a["commit_changes"]) > 1:
            out.append(f"Commits changed on {len(a['commit_changes'])} nights inside the range ({a['event_id']}): "
                       "the slowdown may also have come in several steps; perf_series shows night-by-night values.")
            break
    if ev["perf"]["suspect_packages"]:
        out.append(f"Detector's suspect packages for these timers: {', '.join(ev['perf']['suspect_packages'])}. "
                   f"Albany PRs rank higher when they touch {', '.join(ev['perf']['area'])}; Trilinos PRs when they "
                   f"touch {', '.join(ev['perf']['trilinos_dirs']) or 'any package'}.")
    if "Albany-input" in ev["perf"]["suspect_packages"]:
        pt = ev.get("perf_tests") or {}
        out.append("ali-perf-tests (test inputs) in the window: " + (
            f"{pt.get('n_commits')} commits" if pt.get("status") == "changed" else str(pt.get("status") or "unknown")))
    inferred = [a["event_id"] for a in items if "inferred" in a["first_bad"]["commit_source"]]
    if inferred:
        out.append(f"Commits of {len(inferred)} event(s) are inferred from other cases of the same night (MALI cases "
                   "log no commit ids).")
    unrev = inc["perf"].get("unreviewed", 0)
    if unrev:
        out.append(f"{unrev} of {len(items)} event(s) are unreviewed automatic labels: lower trust in the event itself.")
    if a_st == "unchanged" and t_st == "unchanged" and inc["code_changed"] is not False:
        out.append("No code commits found in the range.")
    return out


def render_investigation(ev: dict) -> str:
    """investigate.render() with the timing evidence first."""
    lines = [inv.render(ev), "", "Timing evidence per event:"]
    for a in ev["perf"]["events"]:
        lines.append(render_event(a))
    return "\n".join(lines)
