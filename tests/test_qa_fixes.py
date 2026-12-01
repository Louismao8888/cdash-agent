"""Regression tests for the QA report of 2026-10-17 (reports/test-report-2026-10-17.md). All offline."""

import subprocess
from dataclasses import replace
from datetime import date

import pytest

import agent as agent_mod
import investigate as inv
from daydata import short_build_name
from agent import _answer_length, _complete_answer, _diff_read
from llm import ChatResult, EmptyResponse, LLMClient, ModelRouter, ModelSpec
from repos import LocalRepo, RepoSpec
from test_agent import make_agent


# ---- P0: local clones must follow the branch -------------------------------------------------

def _git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def _commit(work, name):
    (work / name).write_text(name)
    _git(work, "add", name)
    _git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", name)
    return _git(work, "rev-parse", "HEAD")


@pytest.fixture
def upstream(tmp_path):
    work = tmp_path / "upstream"
    work.mkdir()
    _git(work, "init", "-q", "-b", "master")
    _commit(work, "a")
    return work


def _old_style_clone(upstream, root, name, depth=None):
    """A clone as the agent made it before the fix: bare, single branch, no fetch refspec for the branch."""
    root.mkdir(exist_ok=True)
    args = ["git", "clone", "-q", "--bare", "--single-branch", "--branch", "master"]
    if depth:
        args += ["--depth", str(depth)]
    subprocess.run(args + [f"file://{upstream}", str(root / f"{name}.git")], check=True, capture_output=True)
    return root / f"{name}.git"


@pytest.mark.parametrize("depth,pr_refs", [(None, True), (1, False)])
def test_fetch_moves_branch_ref_and_migrates_old_clone(upstream, tmp_path, depth, pr_refs):
    root = tmp_path / "repos"
    path = _old_style_clone(upstream, root, "r", depth)
    new = _commit(upstream, "b")
    _git(upstream, "update-ref", "refs/pull/7/head", new)
    (path / "agent_last_fetch").write_text("9999999999")   # a recent stamp must not block the migration

    repo = LocalRepo(RepoSpec("r", "x/r", "master", None, depth=depth, pr_refs=pr_refs), root=root)
    assert repo.fetch() is True
    assert _git(path, "rev-parse", "refs/heads/master") == new
    specs = subprocess.run(["git", "--git-dir", str(path), "config", "--get-all", "remote.origin.fetch"],
                           capture_output=True, text=True).stdout.split()
    assert "+refs/heads/master:refs/heads/master" in specs
    assert ("+refs/pull/*/head:refs/pull/*/head" in specs) == pr_refs
    if pr_refs:
        assert _git(path, "rev-parse", "refs/pull/7/head") == new
    if depth:
        assert (path / "shallow").exists()

    # Once migrated, the stamp is respected again; a later upstream commit arrives with the next fetch.
    assert repo.fetch() is False
    newer = _commit(upstream, "c")
    assert repo.fetch(max_age_s=0) is True
    assert _git(path, "rev-parse", "refs/heads/master") == newer


def test_range_evidence_same_commit_is_unchanged_without_lookup():
    class Boom:
        spec = RepoSpec("albany", "sandialabs/Albany", "master", None)

        def ensure(self):
            raise AssertionError("must not touch the repository")

        rev = ensure

    class FakeRepos(dict):
        pass

    ev = inv._range_evidence(FakeRepos(albany=Boom()), "albany", "389cc068e", "389cc068e1234", [], None, False)
    assert ev["status"] == "unchanged"


# ---- P1-a / P1-b: timeouts and empty responses ----------------------------------------------------

def test_openai_client_has_short_timeout():
    c = LLMClient(api_key="test-not-a-key")
    assert c.client.timeout == 60 and c.client.max_retries == 0   # retries are done by ModelRouter


class FlakyLLM:
    def __init__(self, failures):
        self.failures, self.calls = failures, []

    def chat(self, model, messages, tools=None, tool_choice=None, max_tokens=0, extra_body=None, response_format=None,
             timeout_s=None):
        self.calls.append({"model": model, "extra_body": extra_body})
        if len(self.calls) <= self.failures:
            raise EmptyResponse("OpenRouter returned no choices")
        return ChatResult('{"x": 1}', [], {"role": "assistant", "content": "ok"}, "stop", model, {})


def test_empty_choices_retries_on_fallback_model():
    spec = ModelSpec("m/primary:free", ["m/fb1:free", "m/fb2:free"], free=True)
    client = FlakyLLM(failures=1)
    router = ModelRouter("free", client=client, overrides={"orchestrator": spec})
    res = router.chat("orchestrator", [{"role": "user", "content": "q"}])
    assert res.text == '{"x": 1}'
    assert [c["model"] for c in client.calls] == ["m/primary:free", "m/fb1:free"]
    assert client.calls[0]["extra_body"]["models"] == ["m/fb1:free", "m/fb2:free"]
    assert client.calls[1]["extra_body"]["models"] == ["m/fb2:free"]


def test_empty_choices_twice_still_raises():
    client = FlakyLLM(failures=5)
    router = ModelRouter("free", client=client, overrides={"orchestrator": ModelSpec("m/only:free", free=True)})
    with pytest.raises(EmptyResponse):
        router.chat("orchestrator", [{"role": "user", "content": "q"}])
    assert [c["model"] for c in client.calls] == ["m/only:free", "m/only:free"]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_question_deadline_forces_final_answer(ds, store, repos, fake_llm, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(agent_mod.time, "monotonic", clock)
    monkeypatch.setattr(agent_mod, "QUESTION_DEADLINE_S", 150)

    def slow_tool(**kw):
        clock.t = 1000.0          # the tool round runs past the deadline
        return "10 builds"

    client = fake_llm([("tools", [("list_builds", {})]), ("text", "10 builds.")])
    agent = make_agent(ds, store, repos, client)
    agent.tools["list_builds"] = replace(agent.tools["list_builds"], fn=slow_tool)
    out = agent.ask("how many builds?")
    assert out == "10 builds."
    assert client.calls[0]["tool_choice"] == "auto" and client.calls[0]["timeout_s"] == pytest.approx(90)
    assert client.calls[1]["tool_choice"] == "none"
    assert client.calls[1]["timeout_s"] == pytest.approx(agent_mod.FINAL_ROUND_S)   # final round: grace only
    assert "used up" in client.calls[1]["messages"][-1]["content"]


# ---- P1-c / P2-c: code mode ---------------------------------------------------------------------

def test_code_mode_answers_non_code_question(ds, store, repos, fake_llm):
    client = fake_llm([("text", "There are 10 builds on blake."), ("text", "There are 10 builds on blake.")])
    out = make_agent(ds, store, repos, client).ask("how many builds on blake?", require_code=True)
    assert out.startswith("There are 10 builds on blake.")
    assert len(client.calls) == 2 and client.calls[1]["tool_choice"] == "auto"   # reminded, never forced
    assert "No code diff read" in out and "WARNING" not in out


def _stub_investigate(agent):
    def fn(incident_id, refresh=False, judge=False, window="tight"):
        agent.state["code_ranges_found"] = True
        return f"investigated {incident_id}: albany range has 3 commits"
    agent.tools["investigate"] = replace(agent.tools["investigate"], fn=fn)


def test_code_mode_forces_diff_after_investigation_with_code_changes(ds, store, repos, fake_llm):
    client = fake_llm([("tools", [("investigate", {"incident_id": "I261007-151b58"})]),
                       ("text", "It is PR #1222."), ("text", "x"), ("text", "y")])
    agent = make_agent(ds, store, repos, client)
    _stub_investigate(agent)
    agent.ask("why?", require_code=True)
    assert client.calls[2]["tool_choice"] == {"type": "function", "function": {"name": "show_diff"}}


WHOLE_RANGE = ("diff d0b0c46dd12..b4846c14912 in sandialabs/Albany\n(base defaulted to the start of the "
               "investigated incident range, d0b0c46dd12: ...)\nM src/landIce/evaluators/LandIce_w_Resid_Def.hpp\n"
               "M tests/landIce/FO_GIS/input.yaml\n\ndiff --git a/x b/x\n")


def test_diff_read_labels_and_files():
    label, files = _diff_read('{"repo": "albany", "commit": "b4846c149"}', WHOLE_RANGE)
    assert label == " (whole investigated range, all files)"
    assert files == ["src/landIce/evaluators/LandIce_w_Resid_Def.hpp", "tests/landIce/FO_GIS/input.yaml"]
    assert _diff_read('{"commit": "b", "base": "a"}', WHOLE_RANGE.replace("(base defaulted", "(x"))[0] \
        == " (range, all files)"
    assert _diff_read('{"commit": "b"}', "diff a..b in x\n(no investigated range ...)\nM f.cpp\n")[0] == " (whole commit)"
    assert _diff_read('{"commit": "b", "path": "src/a.cpp"}', "diff a..b in x\nM src/a.cpp\n") \
        == (" src/a.cpp", ["src/a.cpp"])


def test_complete_answer_whole_range_and_chinese():
    _, files = _diff_read('{"commit": "b4846c149"}', WHOLE_RANGE)
    english = "In LandIce_w_Resid_Def.hpp the residual now adds an upwind term. " + "Detail. " * 80
    assert _complete_answer(english, files)
    assert not _complete_answer("Recorded.", files)
    chinese = "根因：Albany PR #1222 修改了 LandIce_w_Resid_Def.hpp 中的残差项，" + "这改变了数值结果。" * 38
    assert len(chinese) < 400 and _answer_length(chinese) >= 600
    assert _complete_answer(chinese, files)
    assert not _complete_answer("已记录结论。", files)


# ---- P1-d: test_history with short build names ---------------------------------------------------

class HistoryClient:
    def __init__(self):
        self.names = []

    def get_test_history(self, project_id, build_name, test_name, start, end):
        self.names.append(build_name)
        return []


def test_test_history_maps_short_build_name(ds):
    day = ds.day(date(2026, 10, 7))
    full = next(b["name"] for b in day.builds if "-Linux-" in b["name"])
    day.client = HistoryClient()
    day.offline = False          # the fake client stands in for CDash
    day.test_history("some_test", short_build_name(full))
    assert day.client.names == [full]
    day.test_history("some_test", full)
    assert day.client.names == [full, full]


def test_test_history_unknown_build_lists_names(ds):
    day = ds.day(date(2026, 10, 7))
    day.client = HistoryClient()
    day.offline = False          # the fake client stands in for CDash
    out = day.test_history("some_test", "NoSuchBuild")
    assert day.client.names == [] and "No build named 'NoSuchBuild'" in out
    assert day.builds[0]["name"] in out
