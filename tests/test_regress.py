from datetime import date

import pytest

import regress
from conftest import needs_repos
from history import TestKey

BLAKE_PERF = "AlbanyPerfTests-gcc-12.2.0-Release-sfad"
GT = TestKey("blake.sandia.gov", BLAKE_PERF, "humboldt-1-10km_cop_fea_np96")


def test_runs_versions_and_duplicates(ds):
    runs = ds.runs(date(2026, 10, 7))
    r = runs[GT]
    assert (r.status, r.kind, r.albany, r.trilinos, r.version_source) == (
        "FAILED", "numerical", "b4846c149", "ffd857b7afe", "test banner")
    # pm-gpu build with two submissions: NOT_RUN first, FAILED second -> the real result wins
    d = runs[TestKey("pm-gpu", "Albany-gcc-cuda", "corePDEs_SteadyHeat2DSS")]
    assert d.status == "FAILED" and d.attempt_statuses == ["NOT_RUN", "FAILED"]


def test_ground_truth_transition(ds):
    scan = regress.detect(ds, date(2026, 10, 7))
    t = next(t for t in scan.transitions if t.key == GT)
    assert t.id == "2026-10-07:520334455"
    assert (t.last_pass.day, t.last_pass.test_id, t.last_pass.albany, t.last_pass.trilinos) == (
        "2026-10-06", "518181694", "d0b0c46dd", "04d6352f9e5")
    assert t.albany_changed and t.trilinos_changed and t.code_changed
    assert t.first_fail.comparisons[0]["expected_text"] == "-0.686230941085"
    # passing output is truncated on CDash and no perf-data source was given
    assert t.previous_values[0]["value"] is None and "truncated" in t.previous_values[0]["reason"]
    st = regress.stability(t)
    assert st["same_values"] == ["2026-10-08", "2026-10-09"]
    assert "points to the Albany change" in st["inference"]


def test_incidents(ds):
    scan = regress.detect(ds, date(2026, 10, 7))
    incs = regress.group(scan)
    blake = next(i for i in incs if i["site"] == "blake.sandia.gov" and i["kind"] == "numerical")
    assert blake["n_tests"] == 3 and blake["code_changed"] is True
    assert blake["ranges"]["albany"] == {"from": "d0b0c46dd", "to": "b4846c149", "changed": True}
    frontier = [i for i in incs if i["site"] == "frontier"]
    assert frontier and all(i["code_changed"] is False for i in frontier)
    text = regress.render_incident(blake)
    assert "6.64x abs tol" in text and "https://my.cdash.org/tests/520334455" in text


def test_build_broken_mass_event(ds):
    incs = regress.group(regress.detect(ds, date(2026, 10, 10)))
    broken = [i for i in incs if i["kind"] == "build_broken"]
    assert broken and broken[0]["site"] == "blake.sandia.gov"
    assert broken[0]["ranges"]["albany"]["to"] == "73268aa3c"  # from the configure log: no banner in a broken build
    launch = [i for i in incs if i["kind"] == "launch_env" and i["site"] == "blake.sandia.gov"]
    assert all(i.get("related") == broken[0]["id"] for i in launch)


@needs_repos
def test_previous_value_from_perf_data(ds, repos):
    from perfdata import PerfData

    scan = regress.detect(ds, date(2026, 10, 7), perf=PerfData(repos["ali-perf-data"]))
    t = next(t for t in scan.transitions if t.key == GT)
    assert t.previous_values[0]["text"] == "-0.686230941085"
    assert "LastTest_20261006-0100" in t.previous_values[0]["source"]


@needs_repos
def test_perf_data_rejects_mismatched_commits(ds, repos):
    from perfdata import PerfData

    run = ds.runs(date(2026, 10, 6))[GT]
    run.albany = "deadbeef0"
    res = PerfData(repos["ali-perf-data"]).run_values(run)
    assert not res["ok"] and "do not match" in res["reason"]
