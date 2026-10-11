from datetime import date

import investigate
import regress
import testdefs
from conftest import needs_repos
from history import TestKey

YAML = """ANONYMOUS:
  Problem:
    Response Functions:
      Number Of Responses: 1
  Regression For Response 0:
    Test Value: -0.686230941085   # updated by hand
    Relative Tolerance: 1.0e-05
    Absolute Tolerance: 1.0e-03
    Sensitivity For Parameter 0:
      Test Value: 3.406703872784e-01
  Regression For Response 1:
    Piro Analysis Test Values: [1.0, 2.0]
    Relative Tolerance: 1.0e-06
  Discretization:
    Method: STKExtruded
"""


def test_parse_regression_yaml():
    es = testdefs.parse_regression_yaml(YAML)
    assert [(e.kind, e.response, e.parameter, e.value_text, e.line) for e in es] == [
        ("response", 0, None, "-0.686230941085", 6),
        ("sensitivity", 0, 0, "3.406703872784e-01", 10),
        ("piro", None, None, "[1.0, 2.0]", 12),
    ]
    assert es[0].rel_tol == "1.0e-05" and es[0].abs_tol == "1.0e-03" and es[2].rel_tol == "1.0e-06"


@needs_repos
def test_locate_perf_test_definition(ds, repos):
    run = ds.runs(date(2026, 10, 7))[TestKey("blake.sandia.gov", "AlbanyPerfTests-gcc-12.2.0-Release-sfad",
                                            "humboldt-1-10km_cop_fea_np96")]
    td = testdefs.locate(run, repos)
    assert (td.repo, td.path) == ("ali-perf-tests", "perf_tests/humboldt-1-10km/input_cop_fea.yaml")
    assert td.rev.startswith("e1d1b5774")
    assert td.entry(0).value_text == "-0.686230941085"
    assert "humboldt-1-10km_cop_fea_np16 @ frontier" in testdefs.shared_users(run, [ds.runs(date(2026, 10, 7))])


@needs_repos
def test_locate_albany_test_definition(ds, repos):
    run = ds.runs(date(2026, 10, 7))[TestKey("blake.sandia.gov", "Albany-gcc-12.2.0-Release",
                                            "landIce_EllipticMockModel_fwd")]
    td = testdefs.locate(run, repos)
    assert td.path == "tests/landIce/EllipticMockModel/input_slab_mockmodel_fwd.yaml"
    assert td.entry(0, "sensitivity", 0) is not None


@needs_repos
def test_investigate_ground_truth_offline(ds, repos, store):
    incs = regress.group(regress.detect(ds, date(2026, 10, 7)))
    inc = next(i for i in incs if i["site"] == "blake.sandia.gov" and i["kind"] == "numerical")
    ev = investigate.investigate(inc, ds, repos, store, use_api=False)
    alb = ev["code"]["albany"]
    assert alb["status"] == "changed" and alb["n_commits"] == 3
    top = alb["units"][0]
    assert top["pr"] == 1222 and top["pr_source"] == "PR head match"
    assert top["signals"]["changes_test_values"]  # PR #1222 also updates other tests' reference values
    tri = {u["pr"]: u for u in ev["code"]["trilinos"]["units"]}
    assert set(tri) == {15757, 15759} and tri[15759]["signals"]["source_files"] == 0
    pt = ev["perf_tests"]
    assert pt["to"].startswith("e1d1b5774")
    assert "perf_tests/humboldt-1-10km/input_cop_fea.yaml" in pt["touches_failing_definitions"]
    text = investigate.render(ev)
    assert "PR #1222" in text and "points to the Albany change" in text
    # evidence built offline (no PR titles/descriptions) is never cached
    assert store._q("SELECT range_key FROM investigations") == []


@needs_repos
def test_perf_tests_window_checked_without_code_change(ds, repos, store):
    incs = regress.group(regress.detect(ds, date(2026, 10, 7)))
    inc = next(i for i in incs if i["site"] == "frontier" and i["code_changed"] is False)
    ev = investigate.investigate(inc, ds, repos, store, use_api=False)
    assert ev["code"]["albany"]["status"] == "unchanged" and ev["code"]["trilinos"]["status"] == "unchanged"
    assert ev["perf_tests"]["status"] in ("changed", "unchanged")
    assert "ali-perf-tests" in ev["summary"][0]


@needs_repos
def test_investigation_contains_code_and_is_versioned(ds, repos, store):
    incs = regress.group(regress.detect(ds, date(2026, 10, 7)))
    inc = next(i for i in incs if i["site"] == "blake.sandia.gov" and i["kind"] == "numerical")
    ev = investigate.investigate(inc, ds, repos, store, use_api=False)
    dx = ev["code"]["albany"]["units"][0]["diff_excerpt"]
    assert dx["files"] and all(f.startswith("src/landIce/") for f in dx["files"])
    assert "@@" in dx["text"]
    # cache keys carry the logic version: put a complete result under an old version and check it is not used
    store.put_investigation("v1|stale", {"albany": {"status": "changed", "units": []}})
    assert investigate.investigate(inc, ds, repos, store, use_api=False)["code"]["albany"]["n_commits"] == 3
    assert "code diff excerpt of the top suspect" in investigate.render(ev)


@needs_repos
def test_config_relevance_resolves_parameters_for_the_failing_inputs(ds, repos, store):
    incs = regress.group(regress.detect(ds, date(2026, 10, 7)))
    inc = next(i for i in incs if i["site"] == "blake.sandia.gov" and i["kind"] == "numerical")
    ev = investigate.investigate(inc, ds, repos, store, use_api=False)
    cfg = {r["param"]: r for r in ev["config"]}
    up = cfg["Upwind Integration From Bed"]       # set from !depthIntegratedModel -> input key, default false
    assert up["key"] == "Depth Integrated Model" and up["default"] == "false"
    assert all(v.startswith("not set (default false)") for v in up["values"].values())
    nd = cfg["Needs Dissipation"]                 # old default true: removing the yaml line changes nothing
    assert nd["how"].startswith("no longer read") and nd["default"] == "true"
    td = cfg["Number Of Time Derivatives"]["values"]
    assert set(td) == {"input_cop_fea.yaml", "input_cop_fro_slu.yaml", "input_cop_if2_slu.yaml"}
    assert all(v.startswith("0 (line") for v in td.values())


def test_comparison_lines_show_response_names(ds):
    incs = regress.group(regress.detect(ds, date(2026, 10, 7)))
    inc = next(i for i in incs if i["site"] == "blake.sandia.gov" and i["kind"] == "numerical")
    text = regress.render_incident(inc)
    assert "Response Test 0 (Solution Average)" in text
    assert "Response Test 1 (Squared L2 Difference Side Source ST Target RT)" in text



@needs_repos
def test_shared_definition_warning(ds, repos, store):
    incs = regress.group(regress.detect(ds, date(2026, 10, 7)))
    inc = next(i for i in incs if i["site"] == "blake.sandia.gov" and i["kind"] == "numerical")
    ev = investigate.investigate(inc, ds, repos, store, use_api=False)
    msg = next(x for x in ev["summary"] if x.startswith("Updating the reference values"))
    assert "humboldt-1-10km_cop_fea_np16 @ frontier" in msg and "a different Albany (94618f897" in msg
