import copy
from datetime import date

import regress
from daydata import OFFLINE_ERROR, DayData

D10 = date(2026, 10, 10)
BROKEN = "4278627"  # blake Albany-gcc-12.2.0-Release, 50 compile errors on 2026-10-10


class NoNetwork:
    def query(self, *a, **kw):
        raise AssertionError("network used")

    get_test_history = get_build_errors = query


class LiveErrors(NoNetwork):
    def get_build_errors(self, build_id, first=50):
        return [{"type": "ERROR", "sourceFile": "src/X.cpp", "sourceLine": "7", "stdError": "X.cpp:7: error: boom"}]


def day(ds, d=D10, client=None, offline=True, edit=None):
    snap = copy.deepcopy(ds.snapshot(d))
    if edit:
        edit(snap)
    return DayData(snap, ds.outputs(d), client=client or NoNetwork(), offline=offline)


def test_build_triage_in_one_call(ds):
    dd = day(ds)
    text = dd.build_triage(BROKEN, ds.previous_build(D10, dd.builds_by_id[BROKEN]))
    assert "Compile errors: 50 reported; 10 shown (source: local cache)" in text
    assert "Albany_KokkosTypes.hpp" in text and "WARNING" not in text
    assert "Since build" in text and "build errors 0 -> 50" in text
    assert "build_broken: 3, e.g. 525856049 LandIce_FO_Dome_Ascii" in text  # fixtures keep 3 of the 217
    assert "No build 999" in dd.build_triage("999")


def test_minus_one_tests_is_not_called_a_failure(ds):
    def no_tests(snap):
        for b in snap["builds"]:
            if b["site"] == "blake.sandia.gov":
                b.update(tests_passed=-1, tests_failed=-1, tests_not_run=-1)

    dd = day(ds, edit=no_tests)
    text = dd.build_triage(BROKEN)
    assert "did not run" not in text and "does not mean it failed" in text
    assert "other build(s) report -1 today" in text


def test_triage_tool_is_registered(ds, store, repos, fake_llm):
    from test_agent import make_agent

    agent = make_agent(ds, store, repos, fake_llm([]))
    agent.state["day"] = ds.day(D10)
    assert agent.tools["build_triage"].level == "fetch"
    assert "Compile errors: 50 reported" in agent.tools["build_triage"].call({"build_id": BROKEN})


def _warnings_only(snap):
    b = next(b for b in snap["builds"] if b["id"] == BROKEN)
    b["build_error_samples"] = [{"type": "WARNING", "sourceFile": "", "stdError": "CMake Warning (dev)"}] * 20


def test_compile_errors_missing_from_cache_are_said_or_fetched(ds):
    offline = day(ds, edit=_warnings_only)
    text = offline.build_triage(BROKEN)
    assert "only 0 of 50 compile errors are in the local cache (offline mode" in text
    assert "CMake Warning" not in text
    assert "50 of 50 compile errors are not in the local cache" in offline.build_details(BROKEN)

    live = day(ds, client=LiveErrors(), offline=False, edit=_warnings_only)
    text = live.build_triage(BROKEN)
    assert "source: CDash (live)" in text and "X.cpp:7: error: boom" in text


def test_incomplete_or_empty_day_is_a_data_gap(ds):
    early = day(ds, edit=lambda s: s.update(complete=False))
    for text in (early.list_builds(), early.find_tests(status="FAILED"), early.failure_summary(site="nowhere")):
        assert text.startswith("Data warning") and "before its results were final" in text

    empty = day(ds, edit=lambda s: s.update(builds=[], tests=[]))
    assert "missing data, not a day without failures" in empty.failure_summary()
    assert day(ds).data_warning() is None


def test_offline_never_queries_cdash(ds):
    dd = day(ds)
    assert dd.test_history("t", "b") == OFFLINE_ERROR
    assert dd.graphql("{ build(id: 1) { id } }") == OFFLINE_ERROR


def test_missing_output_is_not_an_empty_output(ds):
    dd = day(ds)
    tid = next(t["id"] for t in dd.tests if t["build_id"] == BROKEN)
    del dd.outputs[tid]
    assert "not in the local cache" in dd.test_details(tid)
    assert "were not searched" in dd.search_outputs("error", build_id=BROKEN)


def test_scan_of_a_day_without_data(ds):
    text = regress.render_scan(regress.detect(ds, date(2026, 10, 25)), [])
    assert text.startswith("Error:") and "not a day without new failures" in text
