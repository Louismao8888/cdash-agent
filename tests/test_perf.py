"""Performance regressions: detector events -> alignment -> perf incidents -> tools. Offline, synthetic series."""

import json
from datetime import date, timedelta

import pytest

import perfevents
import perfregress
import tools_perf
from perfevents import PerfEvent
from perfseries import PerfSeries

CASE, MALI = "humboldt-1-10km_cop_fea_np96", "mali-ais4km_cpu_np96"


class FakeSeries(PerfSeries):
    """PerfSeries over in-memory nights: {site: {YYYY-MM-DD: ctest json}}."""

    def __init__(self, nights: dict):
        super().__init__(repo=None)
        self.nights = nights

    def tree(self, site):
        return {d: f"{site}:{d}" for d in self.nights.get(site, {})}

    def prefetch(self, site, start, end):
        pass

    def day(self, site, d):
        return self.nights.get(site, {}).get(d.isoformat())

    def timer_map(self, site):
        from perfseries import OLD_TIMERS
        return {**OLD_TIMERS, "MALI Total Time": "1 total time", "Albany Total Time": "Albany Total Time:"}


def nights(start=date(2026, 5, 1), end=date(2026, 6, 30), step_day=date(2026, 6, 1), before=10.0, after=10.5,
           sites=("blake.sandia.gov",)):
    """Total Fill Time `before` until step_day, `after` from it; Trilinos commit changes on step_day."""
    out = {}
    for site in sites:
        out[site] = {}
        d = start
        while d <= end:
            fill = before if d < step_day else after
            tri = "aaaaaaaaaaa" if d < step_day else "bbbbbbbbbbb"
            out[site][d.isoformat()] = {
                CASE: {"passed": True, "Albany git commit id": "06013c7e4", "Trilinos git commit id": tri,
                       "Albany cxx compiler": "GNU 12.2.0",
                       "timers": {"Albany: Total Fill Time:": fill, "Albany Total Time:": fill + 1.0,
                                  "NOX Total Linear Solve:": 0.1}},
                MALI: {"passed": True, "timers": {"1 total time": 300.0 if d < step_day else 290.0}},
            }
            d += timedelta(days=1)
    return out


def event(case=CASE, timer="Total Fill Time", day="2026-06-01", label="shift", direction="slower", **kw):
    d = date.fromisoformat(day)
    return PerfEvent(event_id=f"{case}|{timer}|{day}", case=case, timer=timer, date=day, label=label,
                     direction=direction, window_start=(d - timedelta(days=5)).isoformat(),
                     window_end=(d + timedelta(days=5)).isoformat(), timer_group="fill",
                     suspect_packages=["Albany", "Tpetra", "Kokkos"], review={"labeler": "tianji", "reviewed": True},
                     **kw)


# ---- events -----------------------------------------------------------------------------------------------------

def test_csv_conversion_keeps_shifts_and_transients(tmp_path):
    csv_path = tmp_path / "labels.csv"
    head = ("event_id,case,timer,idx,date,label,direction,note,labeler,end_idx,data_hash,criteria_json,series_id,"
            "end_to_end,timer_group,suspect_packages,solver,problem\n")
    rows = [
        f'x,{CASE},Total Fill Time,10,2026-06-01T00:00:00,shift,slower,"filled: -> shift; pct +4.16%, p 9.07e-06, '
        f'run 11, lasts 118.0",claude-auto filled (unreviewed),,h,"{{""window"": 15}}",3,false,fill,Albany;Tpetra,,cop',
        f"y,{CASE},Total Fill Time,11,2026-06-10T00:00:00,no,,no,tianji,,h,,3,false,fill,any,,cop",
        f"z,{MALI},MALI Total Time,12,2026-07-27T00:00:00,transient,slower,blip,sarah+tianji,12,h,,9,true,total,any,,vel",
    ]
    csv_path.write_text(head + "\n".join(rows) + "\n")
    evs = perfevents.from_label_csv(csv_path)
    assert [e.label for e in evs] == ["shift", "transient"]                     # "no" rows are negatives
    s, t = evs
    assert (s.window_start, s.window_end) == ("2026-05-27", "2026-06-06")        # CI = date +- 5 days
    assert s.stats == {"pct": 4.16, "p": 9.07e-06, "run": 11, "lasts_days": 118.0}
    assert s.review == {"labeler": "claude-auto filled (unreviewed)", "reviewed": False}
    assert s.suspect_packages == ["Albany", "Tpetra"] and t.suspect_packages == [] and t.end_to_end is True
    out = tmp_path / "ev.jsonl"
    perfevents.write_jsonl(evs, out)
    back, problems = perfevents.load(out)
    assert problems == [] and [e.event_id for e in back] == [e.event_id for e in evs]


def test_bad_event_lines_are_reported(tmp_path):
    p = tmp_path / "ev.jsonl"
    good = event().to_json()
    p.write_text(json.dumps(good) + "\n" + json.dumps({**good, "event_id": "b", "label": "maybe"}) + "\n{oops\n")
    evs, problems = perfevents.load(p)
    assert len(evs) == 1 and len(problems) == 2 and "label" in problems[0]


def test_converted_label_master_is_valid():
    evs, problems = perfevents.load(perfevents.DEFAULT_DIR)
    assert problems == [] and len(evs) >= 100
    assert {e.label for e in evs} == {"shift", "transient"}


# ---- alignment --------------------------------------------------------------------------------------------------

def test_align_finds_machine_values_runs_and_commits():
    a = perfregress.align(event(), FakeSeries(nights()))
    assert a["ok"] and a["site"] == "blake.sandia.gov" and a["timer_key"] == "Albany: Total Fill Time:"
    assert a["last_good"]["day"] == "2026-05-27" and a["first_bad"]["day"] == "2026-06-06"   # window ends
    assert a["before"]["median"] == 10.0 and a["after"]["median"] == 10.5
    assert a["pct"] == pytest.approx(5.0) and a["agrees"]
    assert (a["last_good"]["trilinos"], a["first_bad"]["trilinos"]) == ("aaaaaaaaaaa", "bbbbbbbbbbb")
    assert a["commit_changes"] == ["2026-06-01"]
    st = a["step"]
    assert (st["prev_night"], st["night"]) == ("2026-05-31", "2026-06-01") and st["commits_changed"]
    assert st["trilinos"] == ["aaaaaaaaaaa", "bbbbbbbbbbb"] and st["pct"] == pytest.approx(5.0)
    prof = {p["timer"]: p["pct"] for p in a["profile"]}
    assert prof["Total Fill Time"] == pytest.approx(5.0) and abs(prof["NOX Total Linear Solve"]) < 1e-9


def test_align_flags_events_the_data_does_not_confirm():
    a = perfregress.align(event(direction="faster"), FakeSeries(nights()))
    assert a["ok"] and not a["agrees"] and a["measured_direction"] == "slower"
    flat = perfregress.align(event(), FakeSeries(nights(after=10.05)))
    assert flat["ok"] and not flat["agrees"]                                   # +0.5% < AGREE_MIN_PCT


def test_mali_commits_are_inferred_from_the_same_night():
    a = perfregress.align(event(case=MALI, timer="MALI Total Time", direction="faster"), FakeSeries(nights()))
    assert a["ok"] and a["timer_key"] == "1 total time" and a["agrees"]
    assert a["first_bad"]["trilinos"] == "bbbbbbbbbbb" and "inferred" in a["first_bad"]["commit_source"]


def test_align_reports_gaps():
    s = FakeSeries(nights(sites=("blake.sandia.gov", "frontier")))
    amb = perfregress.align(event(), s)
    assert not amb["ok"] and "several machines" in amb["gaps"][0] and amb["candidates"] == ["blake.sandia.gov", "frontier"]
    assert perfregress.align(event(site="frontier"), s)["ok"]
    assert "no machine" in perfregress.align(event(case="nope_np1"), s)["gaps"][0]
    assert "not found" in perfregress.align(event(timer="Bogus Timer", site="frontier"), s)["gaps"][0]


def test_baselines_stop_at_the_neighbouring_shift():
    # The level goes 10 -> 10.5 on 06-01 and back to 10 on 06-12: without bounds the after-median of the first
    # event would mix both levels.
    n = nights()
    for d, e in n["blake.sandia.gov"].items():
        if d >= "2026-06-12":
            e[CASE]["timers"]["Albany: Total Fill Time:"] = 10.0
    up, down = event(), event(day="2026-06-14", direction="faster")
    assert perfregress.neighbours(up, [up, down]) == (None, "2026-06-09")
    a = perfregress.align(up, FakeSeries(n), bounds=perfregress.neighbours(up, [up, down]))
    assert a["after"]["median"] == 10.5 and a["after"]["to"] == "2026-06-09" and a["agrees"]
    unbounded = perfregress.align(up, FakeSeries(n))
    assert unbounded["after"]["median"] < 10.5


def test_transient_compares_the_blip_with_the_baseline():
    n = nights(after=10.0)
    n["blake.sandia.gov"]["2026-06-01"][CASE]["timers"]["Albany: Total Fill Time:"] = 12.0
    a = perfregress.align(event(label="transient"), FakeSeries(n))
    assert a["ok"] and a["first_bad"]["day"] == "2026-06-01" and a["pct"] == pytest.approx(20.0)
    assert a["after_blip"]["median"] == 10.0


# ---- incidents, investigation, tools ----------------------------------------------------------------------------

def test_events_with_one_commit_range_form_one_incident():
    s = FakeSeries(nights())
    aligned = [perfregress.align(event(), s), perfregress.align(event(timer="Albany Total Time"), s),
               perfregress.align(event(case=MALI, timer="MALI Total Time", direction="faster"), s)]
    incs = perfregress.group(aligned)
    assert sorted(i["kind"] for i in incs) == ["perf_faster", "perf_slower"]
    slow = next(i for i in incs if i["kind"] == "perf_slower")
    assert slow["id"].startswith("P260601-") and slow["n_tests"] == 2 and slow["code_changed"] is True
    assert slow["ranges"]["trilinos"] == {"from": "aaaaaaaaaaa", "to": "bbbbbbbbbbb", "changed": True}
    assert slow["perf"]["window"] == ["2026-05-27", "2026-06-06"]
    text = perfregress.render_incident(slow)
    assert "measured +5.0%" in text and "last good 2026-05-27" in text


def test_perf_investigation_offline(store, repos):
    inc = perfregress.group([perfregress.align(event(), FakeSeries(nights()))])[0]
    ev = perfregress.investigate(inc, repos, store)
    assert ev["perf"]["area"][0] == "src/landIce/" and ev["perf"]["trilinos_dirs"] == ["kokkos", "tpetra"]
    joined = " ".join(ev["summary"])
    assert "measured change" in joined and "every commit in the range is a candidate" in joined
    assert "between nights 2026-05-31 and 2026-06-01" in joined and "cannot explain this step" in joined
    assert "Timing evidence per event" in perfregress.render_investigation(ev)


def test_no_code_change_points_to_the_environment(store, repos):
    n = nights()
    for d in n["blake.sandia.gov"].values():
        d[CASE]["Trilinos git commit id"] = "aaaaaaaaaaa"
    inc = perfregress.group([perfregress.align(event(), FakeSeries(n))])[0]
    assert inc["code_changed"] is False
    assert any("cannot explain" in s for s in perfregress.investigate(inc, repos, store)["summary"])


def test_tools_store_perf_incidents_and_route_them(ds, store, repos, fake_llm, tmp_path):
    from datetime import date as _d

    from agent import Agent
    from llm import ModelRouter

    path = tmp_path / "ev.jsonl"
    perfevents.write_jsonl([event(), event(day="2026-06-20", label="transient")], path)
    r = ModelRouter("free", client=fake_llm([]), store=store)
    a = Agent(ds, _d(2026, 10, 7), r, store, repos, perf_events_path=path)
    a.state["perf_series"] = FakeSeries(nights())
    out = a.tools["perf_regressions"].fn()
    assert "1 perf incident" in out and "P260601-" in out
    pid = next(i["id"] for i in store.incidents("all") if i["id"].startswith("P"))
    assert "Total Fill Time" in a.tools["get_incident"].fn(incident_id=pid)
    assert "Timing evidence" in a.tools["investigate"].fn(incident_id=pid)
    assert a.state["display"]["kind"] == "investigation"
    assert "transient" in a.tools["perf_regressions"].fn(label="transient")
    assert "No detector events match" in a.tools["perf_regressions"].fn(since="2030-01-01")
    series = a.tools["perf_series"].fn(case=CASE, timer="Total Fill Time", around="2026-06-01", days=2)
    assert "10.5 s" in series and "<- commits changed" in series
    stored = a.tools["final_answer"].fn(answer="x", cause="Trilinos change on blake", incident_id=pid)
    assert "Stored the proposed cause" in stored
    assert "NOT stored" in a.tools["final_answer"].fn(answer="x", cause="frontier issue", incident_id=pid)
    # an incident stored by an older alignment version is re-aligned when it is read
    old = store.incident(pid)
    for t in old["transitions"]:
        t["perf"]["version"] = 0
        t["perf"].pop("step", None)
    store.upsert_incident({**old, "day": old["first_day"]})
    assert "largest step" in a.tools["get_incident"].fn(incident_id=pid)


def test_scan_reports_missing_event_file(ds, store, repos, fake_llm, tmp_path):
    from datetime import date as _d

    from agent import Agent
    from llm import ModelRouter

    a = Agent(ds, _d(2026, 10, 7), ModelRouter("free", client=fake_llm([]), store=store), store, repos,
              perf_events_path=tmp_path)
    assert a.tools["perf_regressions"].fn().startswith("Data warning: no detector events")
    assert tools_perf.MAX_ALIGN == 25


# ---- PELT candidates (model/ flag-performance-changes) -> events ------------------------------------------------

def _pelt_files(tmp_path, boundaries=(30, 33)):
    """Observations of one series on consecutive days (2026-01-01..), and PELT candidates at `boundaries`."""
    obs = tmp_path / "observations.csv"
    days = [date(2026, 1, 1) + timedelta(days=k) for k in range(60)]
    obs.write_text("series_id,case,timer,date,value\n" + "".join(
        f"5,{CASE},NOX Total Linear Solve,{d.isoformat()},1.0\n" for d in days))
    cuts = [0, *boundaries, len(days)]
    lines = []
    for j, b in enumerate(boundaries, 1):
        lines.append(json.dumps({
            "schema_version": 1, "series_id": "5", "case": CASE, "timer": "NOX Total Linear Solve",
            "boundary_index": b, "estimated_change_date": f"{days[b].isoformat()}T00:00:00",
            "previous_observation_date": f"{days[b - 1].isoformat()}T00:00:00", "analysis_as_of": days[-1].isoformat(),
            "direction": "faster" if j == 1 else "slower", "median_before": 0.3, "median_after": 0.27,
            "change_percent": -9.0 if j == 1 else 4.0, "before_segment_start_index": cuts[j - 1],
            "after_segment_end_index_exclusive": cuts[j + 1], "observations_before": b - cuts[j - 1],
            "observations_after": cuts[j + 1] - b, "detector": "pelt",
            "parameters": {"model": "l1", "c": 1.0, "min_size": 7, "sigma_floor": 0.001}, "status": "candidate",
            "mode": "offline"}))
    ev = tmp_path / "events.jsonl"
    ev.write_text("\n".join(lines) + "\n")
    plan = tmp_path / "plan.csv"
    plan.write_text("series_id,case,timer,raw_timer,end_to_end,timer_group,suspect_packages,solver,problem\n"
                    f"5,{CASE},NOX Total Linear Solve,NOX Total Linear Solve:,False,solve,MueLu;Belos,,cop\n")
    return ev, obs, plan, days


def test_pelt_candidates_get_the_team_window_policy(tmp_path):
    ev, obs, plan, days = _pelt_files(tmp_path)
    events, problems = perfevents.from_pelt(ev, obs, plan)
    assert problems == [] and len(events) == 2
    a, b = events
    assert a.label == "candidate" and a.window_source == "tested-runs" and a.site == "blake.sandia.gov"
    # tight window: last observation of the old segment .. first of the new one
    assert (a.window_start, a.window_end, a.date) == (days[29].isoformat(), days[30].isoformat(), days[30].isoformat())
    # expanded: a true boundary up to 3 runs either side of 30 means observations 26..33, but the next detected change
    # is between 32 and 33 (b's boundary), so a's window stops at 32 ...
    assert (a.expanded_start, a.expanded_end) == (days[26].isoformat(), days[32].isoformat())
    # ... and b's window starts at 30 (a's boundary) instead of 29; on its other side it has room: 33+3 = 36
    assert (b.expanded_start, b.expanded_end) == (days[30].isoformat(), days[36].isoformat())
    # detector direction and change_percent are kept
    assert (a.direction, a.stats["pct"], b.direction, b.stats["pct"]) == ("faster", -9.0, "slower", 4.0)
    assert a.timer_group == "solve" and a.suspect_packages == ["MueLu", "Belos"] and not a.reviewed
    out = tmp_path / "perf.jsonl"
    perfevents.write_jsonl(events, out)
    back, probs = perfevents.load(out)
    assert probs == [] and back[0].expanded_start == a.expanded_start and back[0].window_source == "tested-runs"


def test_pelt_candidate_on_other_observations_is_rejected(tmp_path):
    ev, obs, plan, days = _pelt_files(tmp_path)
    rows = obs.read_text().splitlines()
    obs.write_text("\n".join(rows[:10] + rows[11:]) + "\n")       # drop one night: every index now points elsewhere
    events, problems = perfevents.from_pelt(ev, obs, plan)
    assert events == [] and len(problems) == 2 and "different observation snapshot" in problems[0]


def pelt_event(case=CASE, timer="Total Fill Time", old="2026-05-31", new="2026-06-01", xs="2026-05-29", xe="2026-06-03",
               direction="slower"):
    return PerfEvent(event_id=f"{case}|{timer}|{new}|pelt", case=case, timer=timer, date=new, label="candidate",
                     direction=direction, window_start=old, window_end=new, window_source="tested-runs",
                     expanded_start=xs, expanded_end=xe, site="blake.sandia.gov", timer_group="fill",
                     stats={"pct": 5.0}, review={"labeler": "pelt", "reviewed": False})


def test_tight_window_uses_the_two_tested_runs():
    a = perfregress.align(pelt_event(), FakeSeries(nights()))
    assert a["ok"] and a["gaps"] == []
    assert (a["last_good"]["day"], a["first_bad"]["day"]) == ("2026-05-31", "2026-06-01")
    assert (a["last_good"]["trilinos"], a["first_bad"]["trilinos"]) == ("aaaaaaaaaaa", "bbbbbbbbbbb")
    assert a["range"] == {"window": "tested-runs", "quality": "tested", "approximate": False}
    assert (a["expanded"]["last_good"]["day"], a["expanded"]["first_bad"]["day"]) == ("2026-05-29", "2026-06-03")
    assert "step" not in a                                     # the detector boundary is the step
    assert a["pct"] == pytest.approx(5.0) and a["agrees"]
    assert "two tested runs" in perfregress.render_event(a) and "expanded 2026-05-29..2026-06-03" in perfregress.render_event(a)


def test_failed_runs_are_not_part_of_the_series():
    n = nights()
    bad = n["blake.sandia.gov"]["2026-05-31"][CASE]
    bad["passed"] = False
    bad["timers"]["Albany: Total Fill Time:"] = 99.0          # a failed run's timer must not move the medians
    a = perfregress.align(event(), FakeSeries(n))
    assert a["ok"] and a["before"]["median"] == 10.0 and "2026-05-31" in a["failed_nights"]
    # a detector window whose old-side run failed in our data is a snapshot mismatch, reported as a gap
    m = perfregress.align(pelt_event(), FakeSeries(n))
    assert m["last_good"]["day"] == "2026-05-30" and "snapshots differ" in " ".join(m["gaps"])


def test_range_quality_for_mali_and_missing_commits():
    mali = perfregress.align(pelt_event(case=MALI, timer="MALI Total Time", direction="faster"), FakeSeries(nights()))
    assert mali["range"]["quality"] == "inferred" and mali["range"]["approximate"]
    n = nights()
    for d in n["blake.sandia.gov"].values():                   # no case logs commits that season
        for e in d.values():
            e.pop("Albany git commit id", None)
            e.pop("Trilinos git commit id", None)
    miss = perfregress.align(pelt_event(), FakeSeries(n))
    assert miss["range"]["quality"] == "missing" and miss["range"]["approximate"]
    assert miss["range"]["fallback"] == {"start": "2026-05-27", "end": "2026-06-06"}   # +-5 calendar days
    lab = perfregress.align(event(), FakeSeries(nights()))
    assert lab["range"]["quality"] == "calendar" and lab["range"]["approximate"] and "step" in lab


# ---- step 3: investigation windows (tight / expanded / calendar fallback) ------------------------------------------

def test_incident_carries_the_windows_and_detector_numbers():
    inc = perfregress.group([perfregress.align(pelt_event(), FakeSeries(nights()))])[0]
    p = inc["perf"]
    assert (p["window_source"], p["quality"], p["approximate"]) == ("tested-runs", "tested", False)
    assert p["window"] == ["2026-05-31", "2026-06-01"] and p["expanded"]["nights"] == ["2026-05-29", "2026-06-03"]
    assert p["expanded"]["trilinos"] == {"from": "aaaaaaaaaaa", "to": "bbbbbbbbbbb", "changed": True}
    assert p["detector"] == [{"event_id": f"{CASE}|Total Fill Time|2026-06-01|pelt", "direction": "slower",
                              "change_percent": 5.0}]
    text = perfregress.render_incident(inc)
    assert "two runs that bracket the detector's boundary" in text and "window='expanded'" in text
    assert "candidate that needs evidence" in text


def test_tight_and_expanded_investigation_offline(store, repos):
    inc = perfregress.group([perfregress.align(pelt_event(), FakeSeries(nights()))])[0]
    tight = perfregress.investigate(inc, repos, store)
    joined = " ".join(tight["summary"])
    assert tight["window"]["kind"] == "tight" and not tight["window"]["approximate"]
    assert "Detector candidates (each needs evidence" in joined and "slower +5.0%" in joined
    assert "Investigation window (tight): nights 2026-05-31..2026-06-01" in joined and "window='expanded'" in joined
    wide = perfregress.investigate(inc, repos, store, window="expanded")
    assert wide["window"]["kind"] == "expanded" and wide["window"]["nights"] == ["2026-05-29", "2026-06-03"]
    assert "Investigation window (expanded): nights 2026-05-29..2026-06-03" in " ".join(wide["summary"])
    # a calendar-window incident has no expanded window: investigate says so and keeps its own window
    cal = perfregress.group([perfregress.align(event(), FakeSeries(nights()))])[0]
    ev = perfregress.investigate(cal, repos, store, window="expanded")
    assert ev["window"]["kind"] == "calendar" and "no expanded window" in ev["window"]["note"]


class StubRepo:
    """Linear history c0..c9; rev() is the identity, log(a, b) the commits after a up to b, rev_before by date."""

    def __init__(self, name):
        self.name, self.order = name, [f"{name[0]}{k}" for k in range(10)]

    def rev(self, x):
        return x if x in self.order else None

    def log(self, a, b):
        i, j = self.order.index(a), self.order.index(b)
        return [type("C", (), {"short": s})() for s in self.order[i + 1:j + 1]]

    def rev_before(self, when):
        return f"{self.name}@{when[:10]}"


class StubRepos(dict):
    def __missing__(self, name):
        self[name] = StubRepo(name)
        return self[name]


def test_calendar_fallback_when_tested_commits_are_missing():
    n = nights()
    for d in n["blake.sandia.gov"].values():
        for e in d.values():
            e.pop("Albany git commit id", None)
            e.pop("Trilinos git commit id", None)
    inc = perfregress.group([perfregress.align(pelt_event(), FakeSeries(n))])[0]
    assert inc["perf"]["quality"] == "missing" and inc["perf"]["fallback"] == {"start": "2026-05-27", "end": "2026-06-06"}
    ranges, info = perfregress._window_ranges(inc, StubRepos(), "tight")
    assert info["kind"] == "fallback" and info["approximate"] and info["nights"] == ["2026-05-27", "2026-06-06"]
    assert ranges["albany"]["from"] == "albany@2026-05-27" and ranges["trilinos"]["to"] == "trilinos@2026-06-06"
    assert "fallback" in perfregress.window_line(inc) and "APPROXIMATE" in perfregress.window_line(inc)


def failing_nights(values: dict, albany_change: str = "2026-06-05"):
    """nights() where the test FAILED from 05-31 to 06-10 (passed runs 05-30 and 06-11 bracket a long window);
    `values` overrides the failed runs' Total Fill Time (None removes it); Albany also changes on albany_change."""
    n = nights()
    for day, d in n["blake.sandia.gov"].items():
        e = d[CASE]
        if day >= albany_change:
            e["Albany git commit id"] = "06013c7e5"
        if "2026-05-31" <= day <= "2026-06-10":
            e["passed"] = False
            if day in values:
                if values[day] is None:
                    del e["timers"]["Albany: Total Fill Time:"]
                else:
                    e["timers"]["Albany: Total Fill Time:"] = values[day]
    return n


LONG = dict(old="2026-05-30", new="2026-06-11", xs="2026-05-27", xe="2026-06-14")


def test_failed_runs_locate_the_step_inside_a_long_window(store, repos):
    a = perfregress.align(pelt_event(**LONG), FakeSeries(failing_nights({})))
    assert (a["last_good"]["day"], a["first_bad"]["day"]) == ("2026-05-30", "2026-06-11") and a["gaps"] == []
    fs = a["failed_step"]
    assert (fs["prev_night"], fs["night"]) == ("2026-05-31", "2026-06-01") and not fs["prev_passed"]
    assert fs["trilinos"] == ["aaaaaaaaaaa", "bbbbbbbbbbb"] and fs["albany"] == ["06013c7e4", "06013c7e4"]
    assert fs["failed_after"] == {"n": 10, "median": 10.5} and fs["n_failed_nights"] == 11
    assert perfregress.locates(fs) and a["before"]["median"] == 10.0      # the medians still use passed runs only
    inc = perfregress.group([a])[0]
    loc = inc["perf"]["located"]
    assert loc["nights"] == ["2026-05-31", "2026-06-01"]
    assert loc["trilinos"]["changed"] and not loc["albany"]["changed"]    # the 06-05 Albany change is not in it
    assert inc["ranges"]["albany"]["changed"]                             # ... but in the passed-run window
    assert "the test FAILED in between" in perfregress.window_line(inc)
    assert "failed runs still recorded the timer (11 of 11" in perfregress.render_event(a)
    ev = perfregress.investigate(inc, repos, store)
    joined = " ".join(ev["summary"])
    assert ev["window"]["kind"] == "located" and ev["window"]["passed_nights"] == ["2026-05-30", "2026-06-11"]
    assert "Investigation window (located): nights 2026-05-31..2026-06-01" in joined
    assert "failed runs' timings" in joined and "the same level" in joined
    wide = perfregress.investigate(inc, repos, store, window="expanded")
    assert wide["window"]["kind"] == "expanded"


@pytest.mark.parametrize("values, why", [
    # back and forth: new level from 06-01, old level again from 06-06 (aborted runs?), new again at 06-11
    ({f"2026-06-{d:02d}": 2.0 for d in range(6, 11)}, "values go back and forth"),
    # the failed runs after the step are far above the new level: not complete runs
    ({f"2026-06-{d:02d}": 99.0 for d in range(1, 11)}, "failed runs not at the new level"),
])
def test_failed_runs_that_do_not_show_a_clean_step_do_not_narrow(values, why):
    a = perfregress.align(pelt_event(**LONG), FakeSeries(failing_nights(values)))
    assert a["failed_step"] and not perfregress.locates(a["failed_step"])
    assert why in perfregress.render_event(a) and "NOT used to narrow" in perfregress.render_event(a)
    assert "located" not in perfregress.group([a])[0]["perf"]


def test_failed_runs_without_timers_leave_the_window_as_it_is():
    gone = {f"2026-{m}": None for m in ["05-31"] + [f"06-{d:02d}" for d in range(1, 11)]}
    a = perfregress.align(pelt_event(**LONG), FakeSeries(failing_nights(gone)))
    assert a["failed_nights"] and a.get("failed_step") is None
    assert "located" not in perfregress.group([a])[0]["perf"]


def test_units_after_the_flagged_date_are_context_only():
    inc = {"ranges": {"albany": {"from": "a3", "to": "a5"}, "trilinos": {"from": "t3", "to": "t5"}}}
    expanded = {"albany": {"from": "a1", "to": "a8"}, "trilinos": {"from": "t3", "to": "t5"}}

    def unit(shas, score):
        return {"commits": [{"sha": s} for s in shas], "score": score, "title": "PR"}
    code = {"albany": {"status": "changed", "units": [unit(["a7"], 9.0), unit(["a4"], 2.0), unit(["a2"], 1.0)]},
            "trilinos": {"status": "unchanged"}}
    perfregress._mark_positions(code, StubRepos(), inc, expanded)
    units = code["albany"]["units"]
    assert [u["window_position"] for u in units] == ["tight", "before", "after"]   # highest score, but after: last
    assert units[2]["title"].startswith("[AFTER THE FLAGGED DATE: context")
    assert units[1]["title"].startswith("[before the tight window]")


def test_investigate_tool_takes_the_window(ds, store, repos, fake_llm, tmp_path):
    from datetime import date as _d

    from agent import Agent
    from llm import ModelRouter

    path = tmp_path / "ev.jsonl"
    perfevents.write_jsonl([pelt_event()], path)
    a = Agent(ds, _d(2026, 10, 7), ModelRouter("free", client=fake_llm([]), store=store), store, repos,
              perf_events_path=path)
    a.state["perf_series"] = FakeSeries(nights())
    a.tools["perf_regressions"].fn(label="all")
    pid = next(i["id"] for i in store.incidents("all") if i["id"].startswith("P"))
    assert "Investigation window (tight)" in a.tools["investigate"].fn(incident_id=pid)
    assert "Investigation window (expanded)" in a.tools["investigate"].fn(incident_id=pid, window="expanded")


# ---- step 4: runner (perfdetect.py) and default input -----------------------------------------------------------

def test_runner_produces_agent_events_and_provenance(tmp_path, monkeypatch):
    from pathlib import Path

    import perfdetect

    (tmp_path / "fixture").mkdir()
    ev, obs, plan, days = _pelt_files(tmp_path / "fixture", boundaries=(30,))
    calls = []

    def fake_run(python, module, args, log):          # stands in for model/'s two programs
        calls.append(module)
        out = Path(args[args.index("--output") + 1])
        if module == "performance_model.sandia_data":
            out.write_text(obs.read_text())
            Path(str(out) + ".source.json").write_text(json.dumps({"revision": "e55b5c791b7f", "observations": 60,
                                                                   "series": 1}))
        else:
            out.write_text(ev.read_text())

    monkeypatch.setattr(perfdetect, "_run", fake_run)
    monkeypatch.setattr(perfdetect, "MODEL", tmp_path / "model")
    (tmp_path / "model/config").mkdir(parents=True)
    (tmp_path / "model/data").mkdir()
    (tmp_path / "model/config/pelt.json").write_text('{"model": "l1", "c": 1.0, "min_size": 7, "sigma_floor": 0.001}')
    (tmp_path / "model/data/series_selection.csv").write_text(plan.read_text())
    py = tmp_path / "python"
    py.write_text("")
    out_dir = tmp_path / "data/perf"
    monkeypatch.setattr(perfevents, "DETECTOR_OUTPUT", out_dir / "pelt-latest.jsonl")
    prov = perfdetect.run(py, out_dir=out_dir, log=lambda *_: None)
    assert calls == ["performance_model.sandia_data", "performance_model.cli"]
    assert prov["candidates"] == 1 and prov["ali_perf_data_revision"] == "e55b5c791b7f"
    events, problems = perfevents.load()                  # the default input is now the detector output
    assert problems == [] and events[0].label == "candidate" and events[0].timer_group == "solve"
    assert perfevents.default_paths() == [out_dir / "pelt-latest.jsonl"]
    assert "PELT detector output" in perfevents.describe_source() and "e55b5c791" in perfevents.describe_source()
    assert not list(out_dir.glob("sandia-*")) and not list(out_dir.glob("*.tmp"))   # temp cache and file cleaned up


def test_runner_needs_the_model_environment(tmp_path):
    import perfdetect

    with pytest.raises(perfdetect.DetectorError, match="pip install -e ./model"):
        perfdetect.run(tmp_path / "missing/python", out_dir=tmp_path / "out", log=lambda *_: None)


def test_default_input_falls_back_to_the_simulated_events(tmp_path, monkeypatch):
    monkeypatch.setattr(perfevents, "DETECTOR_OUTPUT", tmp_path / "absent.jsonl")
    assert perfevents.default_paths() == sorted(perfevents.DEFAULT_DIR.glob("*.jsonl"))
    assert "simulated detector input" in perfevents.describe_source()


def test_default_filter_includes_candidates_not_transients(ds, store, repos, fake_llm, tmp_path):
    from datetime import date as _d

    from agent import Agent
    from llm import ModelRouter

    path = tmp_path / "ev.jsonl"
    perfevents.write_jsonl([pelt_event(), event(day="2026-06-20", label="transient")], path)
    a = Agent(ds, _d(2026, 10, 7), ModelRouter("free", client=fake_llm([]), store=store), store, repos,
              perf_events_path=path)
    a.state["perf_series"] = FakeSeries(nights())
    out = a.tools["perf_regressions"].fn()
    assert "1 detector event(s) -> 1 perf incident" in out and "Event source: ev.jsonl" in out
    assert "transient" in a.tools["perf_regressions"].fn(label="transient")


def test_events_newer_than_the_local_data_trigger_a_refresh():
    class Repo:
        offline, fetches = False, 0

        def fetch(self, max_age_s):
            Repo.fetches += 1
            return True

    old = nights(end=date(2026, 6, 2))                 # local data stops right after the change
    s = FakeSeries(old)
    s.repo = Repo()
    newer = nights()

    def fetch(max_age_s):                              # the fetch brings the later nights
        Repo.fetches += 1
        s.nights = newer
        return True
    s.repo.fetch = fetch
    a = perfregress.align(pelt_event(old="2026-06-01", new="2026-06-05", xs="2026-05-30", xe="2026-06-08"), s)
    assert Repo.fetches == 1 and a["ok"]
    s2 = FakeSeries(nights(end=date(2026, 6, 2)))     # offline: nothing to fetch, a clear gap instead
    gap = perfregress.align(pelt_event(old="2026-06-01", new="2026-06-05", xs="2026-05-30", xe="2026-06-08"), s2)
    assert not gap["ok"] and "end at 2026-06-02" in gap["gaps"][0] and "offline" in gap["gaps"][0]
