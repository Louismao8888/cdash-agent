"""Tools for performance regressions of PASSED tests (detector events, see perfevents.py / perfregress.py).

Perf incidents live in the same store as failure incidents (ids "P<yymmdd>-..."), so get_incident, investigate,
final_answer, /resolve and /dismiss work on them too (tools_triage.py routes them here).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

import perfevents
import perfregress
from daydata import clip
from perfseries import PerfSeries
from tools import Tool, tool

MAX_ALIGN = 25   # events aligned per call (each needs ~40 nights of timer files the first time)


def perf_state(state: dict) -> PerfSeries:
    if state.get("perf_series") is None:
        state["perf_series"] = PerfSeries(state["repos"]["ali-perf-data"])
    return state["perf_series"]


def load_events(state: dict) -> tuple[list[perfevents.PerfEvent], list[str]]:
    if state.get("perf_events") is None:
        state["perf_events"] = perfevents.load(state.get("perf_events_path"))
    return state["perf_events"]


CHANGES = ("shift", "candidate")   # the default filter: level changes and detector candidates, not transients


def scan(state: dict, since: str | None = None, until: str | None = None, site: str | None = None,
         direction: str | None = None, label: str | None = None, case: str | None = None, timer: str | None = None,
         limit: int = MAX_ALIGN) -> dict:
    """Filter the detector events, align them (cached), group them into incidents and store those."""
    events, problems = load_events(state)
    labels = CHANGES if not label else None if label == "all" else (label,)
    sel = [e for e in events
           if (not since or e.date >= since) and (not until or e.date <= until)
           and (not direction or e.direction == direction) and (labels is None or e.label in labels)
           and (not case or case in e.case) and (not timer or timer.lower() in e.timer.lower())
           and (not site or not e.site or site in e.site)]
    todo, more = sel[-limit:], max(0, len(sel) - limit)    # the newest events; older ones need since/until
    series, store = perf_state(state), state["store"]
    aligned = [perfregress.align_cached(e, series, store, events) for e in todo]
    if site:
        aligned = [a for a in aligned if not a.get("ok") or site in a["site"]]
    incidents = perfregress.group(aligned)
    for inc in incidents:
        store.upsert_incident(inc)
    return {"events": events, "problems": problems, "selected": sel, "aligned": aligned, "incidents": incidents,
            "unaligned": [a for a in aligned if not a.get("ok")], "more": more}


def refresh_if_stale(state: dict, inc: dict) -> dict:
    """A perf incident stored by an older alignment version is re-aligned from its events before it is used."""
    if all(t["perf"].get("version") == perfregress.ALIGN_VERSION for t in inc["transitions"]):
        return inc
    events, _ = load_events(state)
    ids = {t["id"] for t in inc["transitions"]}
    todo = [e for e in events if e.event_id in ids]
    if not todo:
        return inc
    aligned = [perfregress.align_cached(e, perf_state(state), state["store"], events) for e in todo]
    for new in perfregress.group(aligned):
        state["store"].upsert_incident(new)
    return state["store"].incident(inc["id"]) or inc


def make_perf_tools(state: dict) -> list[Tool]:
    @tool(level="fetch")
    def perf_regressions(since: str | None = None, until: str | None = None, site: str | None = None,
                         direction: Literal["slower", "faster"] | None = None,
                         label: Literal["candidate", "shift", "transient", "all"] | None = None,
                         case: str | None = None, timer: str | None = None, limit: int = MAX_ALIGN) -> str:
        """Performance changes of PASSED perf tests found by the change-point detector (PELT boundaries in the
        ali-perf-data nightly timer series), aligned to runs and commits and grouped into perf incidents (same
        machine, direction and commit range). Every detection is a candidate that needs evidence. For every event:
        machine, timer, the detector's direction and change_percent, median before/after and the measured change, the
        two tested runs that bracket the boundary with their Albany and Trilinos commits, the expanded window, the
        case's other timers. Start here for "what got slower", "performance regressions", "why is X slower".

        Args:
            since: First event date, YYYY-MM-DD (default: all).
            until: Last event date, YYYY-MM-DD.
            site: Machine, e.g. "blake.sandia.gov".
            direction: "slower" or "faster" (default both).
            label: Default: detector candidates and labelled shifts. "transient" (one-night blips) or "all".
            case: Substring of the test case name, e.g. "humboldt".
            timer: Substring of the timer name, e.g. "Fill".
            limit: Max events aligned in this call (default 25, the newest matching ones).
        """
        r = scan(state, since, until, site, direction, label, case, timer, limit)
        if not r["events"]:
            return ("Data warning: no detector events loaded (perf_events/*.jsonl is empty or missing). This is not "
                    "'no regressions'." + (" Problems: " + "; ".join(r["problems"][:5]) if r["problems"] else ""))
        if not r["selected"]:
            span = f"{r['events'][0].date}..{r['events'][-1].date}"
            return (f"No detector events match (the {len(r['events'])} loaded events span {span}). This only means the "
                    "detector reported nothing for this filter.")
        state["display"] = {"kind": "incidents", "items": [
            {"id": i["id"], "kind": i["kind"], "n_tests": i["n_tests"], "build": i["build"], "site": i["site"],
             "code_changed": i["code_changed"], "status": (state["store"].incident(i["id"]) or {}).get("status")}
            for i in r["incidents"]], "more": r["more"]}
        text = (perfevents.describe_source(state.get("perf_events_path")) + "\n"
                + perfregress.render_list(r["incidents"], r["unaligned"], len(r["aligned"]), r["more"]))
        if r["problems"]:
            text += f"\nData warning: {len(r['problems'])} malformed event line(s) were skipped: " + "; ".join(r["problems"][:3])
        return clip(text, 9000)

    @tool(level="fetch")
    def perf_series(case: str, timer: str, around: str, site: str | None = None, days: int = 15) -> str:
        """Night-by-night values of one timer of one perf case, with the Albany/Trilinos commits and pass status
        of every night: to see where exactly a level changed, whether it moved in steps, or whether it is noise.

        Args:
            case: Full case name, e.g. "humboldt-1-10km_cop_fea_np96".
            timer: Timer display name ("Total Fill Time", "MALI Total Time", "NOX Total Linear Solve", ...).
            around: Center date YYYY-MM-DD.
            site: Machine (default: the one that ran the case).
            days: Nights before and after `around` (default 15, max 45).
        """
        series = perf_state(state)
        c = date.fromisoformat(around[:10])
        days = max(1, min(days, 45))
        start, end = c - timedelta(days=days), c + timedelta(days=days)
        sites = [site] if site else series.sites_with(case, start, end)
        if not sites:
            return f"Data warning: {case} is in no machine's ali-perf-data timer files between {start} and {end}."
        out = []
        for s in sites:
            rows = series.series(s, case, timer, start, end)
            key = next((series.timer_key(s, timer, e) for _, e in series.runs(s, case, start, end)), None)
            out.append(f"{case} :: {timer} on {s} (json key {key!r}), {start}..{end}:")
            prev = None
            for r in rows:
                mark = " <- commits changed" if prev and (prev["albany"], prev["trilinos"]) != (r["albany"], r["trilinos"]) else ""
                val = "-" if r["value"] is None else f"{r['value']:.4g}"
                out.append(f"  {r['day']}  {val:>9} s  {'PASS' if r['passed'] else 'FAIL'}  "
                           f"albany {(r['albany'] or '?')[:9]} trilinos {(r['trilinos'] or '?')[:11]}{mark}")
                prev = r
            if any("inferred" in r["source"] for r in rows):
                out.append("  (commit ids inferred from other cases of the same night)")
        return clip("\n".join(out), 9000)

    return [perf_regressions, perf_series]
