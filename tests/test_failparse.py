import math

import failparse

GROUND_TRUTH = """Response 0: Solution Average

                    -0.679586610861
Response Test 0: -0.679586610861 != -0.686230941085 (rel 1e-05 abs 0.001)

Main_Solve: MeanValue of final solution -0.679586610861

Number of Comparisons Attempted: 1
Number of Failed Comparisons: 1
"""


def test_ground_truth_comparison():
    (c,) = failparse.parse_comparisons(GROUND_TRUTH)
    assert c.kind == "response" and c.response == 0
    assert c.computed_text == "-0.679586610861" and c.expected_text == "-0.686230941085"
    assert c.rel_tol == 1e-05 and c.abs_tol == 0.001
    assert math.isclose(c.abs_diff, 0.006644330224, rel_tol=1e-9)
    # Albany's measure: |a-b| / ((|a|+|b|)/2)
    assert math.isclose(c.rel_diff, 0.006644330224 / 0.682908775973, rel_tol=1e-9)
    assert c.abs_excess > 1 and c.rel_excess > 1
    assert failparse.comparison_counts(GROUND_TRUTH) == (1, 1)
    assert failparse.parse_responses(GROUND_TRUTH)[0]["text"] == "-0.679586610861"


def test_other_comparison_labels():
    text = ("Sensitivity (0,0), Test 0,0: 0 != 0.0313230310325 (rel 0.0001 abs 0.0001)\n"
            "Piro Analysis Test 2: 1.5 != 1.25 (rel 1e-06 abs 1e-06)\n"
            "Piro Analysis Test Two Norm: nan != 3.0 (rel 1e-06 abs 1e-06)\n"
            "Response Test 1: 1.391500527843e+00 != -4.200000000000e+01 (rel 1.000000000000e-03 abs 1.000000000000e-08)\n")
    cs = failparse.parse_comparisons(text)
    assert [c.kind for c in cs] == ["sensitivity", "piro", "piro", "response"]
    assert cs[0].index == "0,0" and cs[1].index == "2" and cs[2].index == "two_norm"
    assert math.isnan(cs[2].computed)
    assert cs[3].expected == -42.0


def test_will_fail_test_is_not_a_failure():
    test = {"status": "PASSED", "details": "Completed"}
    assert failparse.classify(test, "Response Test 0: 1 != -42 (rel 0.001 abs 1e-08)") == (None, "")


def test_classify_priority():
    failed = {"status": "FAILED", "details": "Completed (Failed)", "measurements": {"Exit Value": "1"}}
    # a numerical failure followed by the usual MPI abort is still numerical
    out = GROUND_TRUTH + "\nsrun: error: nid001: task 0: Exited with exit code 1\nmpirun detected that one or more processes exited"
    assert failparse.classify(failed, out)[0] == "numerical"
    assert failparse.classify({**failed, "details": "Completed (Timeout)"}, "x")[0] == "timeout"
    broken = {"id": "1", "build_errors": 50}
    kind, ev = failparse.classify(failed, "mpiexec was unable to launch ... could not access or execute", broken)
    assert kind == "build_broken" and "50 build errors" in ev
    assert failparse.classify(failed, "ModuleNotFoundError: No module named 'PyAlbany.AlbanyInterface'", broken)[0] == "build_broken"
    assert failparse.classify(failed, "Memory access fault by GPU node-6")[0] == "gpu_fault"
    assert failparse.classify(failed, "Kokkos::View ERROR: attempt to access inaccessible memory space")[0] == "kokkos_error"
    assert failparse.classify(failed, "ERROR: Could not open file '/x/mesh.exo.16.02'")[0] == "missing_input"
    assert failparse.classify({**failed, "measurements": {"Exit Value": "143"}}, "nothing")[0] == "terminated"
    assert failparse.classify(failed, "nothing useful")[0] == "other"


def test_versions():
    banner = "** Trilinos git commit id - ffd857b7afe\n** Albany git branch ------ master\n** Albany git commit id --- b4846c149\n"
    assert failparse.banner_versions(banner) == {"trilinos_commit": "ffd857b7afe", "albany_commit": "b4846c149",
                                                 "albany_branch": "master"}
    cfg = "|  ALBANY_GIT_COMMIT_ID = 73268aa3c\n|  Trilinos_GIT_COMMIT_ID: 50a6cbe9bd4\n"
    assert failparse.configure_versions(cfg) == {"albany_commit": "73268aa3c", "trilinos_commit": "50a6cbe9bd4"}
    tri = "*** Base Git Repo: Trilinos\nffd857b7afe [Tue Oct 6 15:58:04 2026 -0600] <a@b>\nMerge pull request #15757\n"
    assert failparse.configure_versions(tri) == {"trilinos_commit": "ffd857b7afe"}
