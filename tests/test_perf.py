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
    evs, problems = perfevents.load()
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
