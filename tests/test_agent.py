import json
from dataclasses import replace
from datetime import date

import pytest

from agent import Agent
from events import Answer, Notice, ToolResult, ToolStart
from llm import PROFILES, BudgetExceeded, ModelRouter, _with_cache_control
from memory import SessionMemory, estimate_tokens
from tools import tool


def make_agent(ds, store, repos, client, profile="free", **kw):
    sid = store.start_session(profile)
    router = ModelRouter(profile, client=client, store=store, session_id=sid, **kw)
    return Agent(ds, date(2026, 10, 7), router, store, repos)


def test_tool_specs_are_valid(ds, store, repos, fake_llm):
    agent = make_agent(ds, store, repos, fake_llm([]))
    names = [s["function"]["name"] for s in agent.tool_specs]
    assert len(names) == len(set(names))
    for t in agent.tools.values():
        assert t.parameters["type"] == "object" and t.parameters["additionalProperties"] is False
        assert t.level in ("read", "fetch", "memory", "write")
    assert agent.tools["investigate"].level == "fetch" and agent.tools["remember"].level == "memory"
    with pytest.raises(Exception):
        agent.tools["get_test"].parse('{"test_id": "1", "bogus": 1}')


def test_loop_runs_tools_and_records_usage(ds, store, repos, fake_llm):
    client = fake_llm([("tools", [("new_failures", {"day": "2026-10-07"})]), ("text", "3 humboldt tests broke.")])
    agent = make_agent(ds, store, repos, client)
    assert agent.ask("what broke?") == "3 humboldt tests broke."
    tool_msg = next(m for m in agent.messages if m["role"] == "tool")
    assert "I261007-" in tool_msg["content"] and "numerical" in tool_msg["content"]
    assert len(store.incidents()) >= 1            # the scan persisted incidents
    assert store.usage_by_role(agent.router.session_id)[0]["calls"] == 2
    sys_prompt = client.calls[0]["messages"][0]["content"]
    assert "Current day: 2026-10-07" in sys_prompt


def test_repeated_call_is_not_rerun(ds, store, repos, fake_llm):
    call = ("tools", [("list_builds", {"site": "blake"})])
    agent = make_agent(ds, store, repos, fake_llm([call, call, ("text", "done")]))
    agent.ask("builds?")
    tool_msgs = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert "already made this exact call" in tool_msgs[1]


def test_final_round_never_executes_tools(ds, store, repos, fake_llm, monkeypatch):
    import agent as agent_mod

    monkeypatch.setattr(agent_mod, "MAX_STEPS", 2)
    client = fake_llm([("tools", [("list_builds", {})]), ("tools", [("list_incidents", {})])])
    a = make_agent(ds, store, repos, client)
    a.ask("q")
    assert client.calls[-1]["tool_choice"] == "none"
    assert sum(1 for m in a.messages if m["role"] == "tool") == 1
    assert "tool_calls" not in a.messages[-1]   # history stays valid for the next question


def test_write_tools_need_approval(ds, store, repos, fake_llm):
    done = []

    @tool(level="write", preview=lambda path: f"would edit {path}")
    def edit_file(path: str) -> str:
        """Pretend to edit a file.

        Args:
            path: File path.
        """
        done.append(path)
        return f"edited {path}"

    client = fake_llm([("tools", [("edit_file", {"path": "x.yaml"})]), ("text", "proposed")])
    agent = make_agent(ds, store, repos, client)
    agent.tools["edit_file"] = edit_file
    agent.tool_specs.append(edit_file.spec())
    agent.ask("edit it")
    assert done == []                                      # not executed by the model
    (a,) = store.pending()
    assert a["tool"] == "edit_file" and a["preview"] == "would edit x.yaml"
    assert "edited x.yaml" in agent.approve(a["id"])       # a human approval runs it
    assert done == ["x.yaml"] and store.pending() == []


def test_budget_caps_paid_profiles(ds, store, repos, fake_llm):
    client = fake_llm([("text", "a")] * 3, usage={"prompt": 10, "completion": 1, "cached": 0, "cost": 1.5})
    agent = make_agent(ds, store, repos, client, profile="paid", session_budget=2.0, daily_budget=10.0)
    agent.ask("one")
    agent.ask("two")                                       # 3.0 spent now, over the 2.0 session cap
    with pytest.raises(BudgetExceeded):
        agent.ask("three")
    assert len(client.calls) == 2


def test_free_profile_has_no_cost_cap(store, fake_llm):
    r = ModelRouter("free", client=fake_llm([("text", "a")]), store=store, session_id=1, session_budget=0.0)
    r.chat("orchestrator", [{"role": "user", "content": "hi"}])
    assert all(s.free for s in PROFILES["free"].values())


def test_cache_control_only_for_anthropic(store, fake_llm):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]
    out = _with_cache_control(msgs)
    assert out[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert out[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    client = fake_llm([("text", "a"), ("text", "b")])
    ModelRouter("paid", client=client, store=store).chat("orchestrator", msgs)
    ModelRouter("free", client=client, store=store).chat("orchestrator", msgs)
    assert isinstance(client.calls[0]["messages"][0]["content"], list)
    assert client.calls[1]["messages"][0]["content"] == "S"


def test_call_json_validates_and_repairs(store, fake_llm):
    import pydantic

    class Out(pydantic.BaseModel):
        relevance: str

    client = fake_llm([("text", "not json"), ("text", '```json\n{"relevance": "high"}\n```')])
    r = ModelRouter("free", client=client, store=store)
    assert r.call_json("subcall", "sys", "user", Out).relevance == "high"
    assert client.calls[0]["response_format"]["type"] == "json_schema"   # free sub-call model supports it
    assert len(client.calls[0]["messages"]) == 2                          # stateless: system + user only


def test_memory_digest_and_compaction(store, fake_llm):
    store.add_note("frontier perf tests use a stale weekly Albany install", ref="frontier")
    store.upsert_incident({"id": "I261007-x", "day": "2026-10-07", "site": "s", "build": "b", "kind": "numerical",
                           "ranges": {}, "n_tests": 1, "title": "t", "transitions": []})
    store.set_incident_status("I261007-x", "explained", "caused by albany#1222")
    mem = SessionMemory(store, None, None, max_tokens=500, keep_turns=1)
    d = mem.digest()
    assert "stale weekly Albany install" in d and "albany#1222" in d
    msgs = []
    for i in range(3):
        msgs += [{"role": "user", "content": f"q{i}"},
                 {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function",
                                                                        "function": {"name": "x", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": "R" * 3000},
                 {"role": "assistant", "content": f"a{i}"}]
    out = mem.compact(msgs)
    assert estimate_tokens(out) < estimate_tokens(msgs)
    assert out[0]["role"] == "user"                       # never starts with an orphan tool result
    assert mem.summary                                    # dropped turns are summarised into the system prompt


def test_session_summary_persists(store, fake_llm):
    client = fake_llm([("text", "- looked at incident I261007-151b58")])
    router = ModelRouter("free", client=client, store=store, session_id=store.start_session("free"))
    mem = SessionMemory(store, router, router.session_id)
    mem.end_session([{"role": "user", "content": "what broke on 10-07?"}])
    nxt = SessionMemory(store, None, store.start_session("free"))
    assert "I261007-151b58" in nxt.digest()


# ---- code mode ------------------------------------------------------------------------

from conftest import needs_repos  # noqa: E402

DIFF_ARGS = {"repo": "albany", "commit": "b4846c149", "base": "d0b0c46dd",
             "path": "src/landIce/evaluators/LandIce_w_Resid_Def.hpp"}


@needs_repos
def test_code_mode_forces_show_diff(ds, store, repos, fake_llm):
    long_answer = ("Proposed cause: Albany PR #1222. In LandIce_w_Resid_Def.hpp the residual now adds "
                   "tau*divU*wGradBF (upwind from the bed). " + "Evidence and interpretation follow. " * 20)
    client = fake_llm([("tools", [("investigate", {"incident_id": "I261007-151b58"})]),  # range with code changes
                       ("text", "It is PR #1222."),                 # answers without code: rejected
                       ("tools", [("show_diff", DIFF_ARGS)]),        # forced show_diff round
                       ("text", "Recorded."),                        # too short after reading code: rejected
                       ("text", long_answer)])
    agent = make_agent(ds, store, repos, client)
    agent.tools["investigate"] = replace(agent.tools["investigate"],
                                         fn=lambda **kw: (agent.state.update(code_ranges_found=True), "ok")[1])
    out = agent.ask("why?", require_code=True)
    assert any(m["role"] == "user" and "not a complete answer" in (m["content"] or "") for m in agent.messages)
    assert client.calls[2]["tool_choice"] == {"type": "function", "function": {"name": "show_diff"}}
    assert "CODE MODE" in client.calls[0]["messages"][0]["content"]
    assert "[code mode] Code read for this answer:" in out and "LandIce_w_Resid_Def.hpp" in out
    assert any(m["role"] == "tool" and m["content"].startswith("diff ") for m in agent.messages)


def test_code_mode_warns_when_model_never_reads_code(ds, store, repos, fake_llm):
    client = fake_llm([("tools", [("investigate", {"incident_id": "I261007-151b58"})]),
                       ("text", "a"), ("text", "b"), ("text", "c")])
    agent = make_agent(ds, store, repos, client)
    agent.tools["investigate"] = replace(agent.tools["investigate"],
                                         fn=lambda **kw: (agent.state.update(code_ranges_found=True), "ok")[1])
    out = agent.ask("why?", require_code=True)
    assert len(client.calls) == 4 and "did not read any code diff" in out


def test_normal_mode_does_not_nudge(ds, store, repos, fake_llm):
    client = fake_llm([("text", "a")])
    assert make_agent(ds, store, repos, client).ask("why?") == "a"
    assert "CODE MODE" not in client.calls[0]["messages"][0]["content"]


# ---- stale evidence ---------------------------------------------------------------------

def test_tool_results_expire_when_evidence_version_changes(ds, store, repos, fake_llm):
    client = fake_llm([("tools", [("list_incidents", {})]), ("text", "x"), ("text", "y")])
    agent = make_agent(ds, store, repos, client)
    agent.ask("q1")
    agent.version = "p99.i99"                                # e.g. parser/investigate logic changed
    agent.ask("q2")
    tool_msg = next(m for m in agent.messages if m["role"] == "tool")
    assert tool_msg["content"].startswith("[expired") and "p99.i99" in tool_msg["content"]


def test_repeated_call_in_a_later_question_supersedes_the_old_result(ds, store, repos, fake_llm):
    call = ("tools", [("list_builds", {"site": "blake"})])
    agent = make_agent(ds, store, repos, fake_llm([call, ("text", "x"), call, ("text", "y")]))
    agent.ask("q1")
    agent.ask("q2")
    tools = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert tools[0].startswith("[superseded") and not tools[1].startswith("[superseded")


def test_persistent_memory_marks_stale_and_unverified(store):
    old = store.start_session("free")
    store.save_session_summary(old, "- test 520334456 Response 1 Flux", version="p1.i1")
    store.upsert_incident({"id": "I261007-y", "day": "2026-10-07", "site": "s", "build": "b", "kind": "numerical",
                           "ranges": {}, "n_tests": 1, "title": "t", "transitions": []})
    store.set_incident_status("I261007-y", "explained", "PR #1222", version="p1.i1")
    d = SessionMemory(store, None, store.start_session("free"), version="p2.i2").digest()
    assert "unverified" in d and "STALE" in d and "re-check them with tools" in d
    assert "STALE conclusion" in d
    fresh = SessionMemory(store, None, store.start_session("free"), version="p1.i1").digest()
    assert "STALE" not in fresh and "unverified" in fresh


@needs_repos
def test_show_diff_defaults_to_the_investigated_range(ds, store, repos, fake_llm):
    agent = make_agent(ds, store, repos, fake_llm([]))
    agent.tools["investigate"].fn(incident_id=_blake_incident(ds, store))
    path = "src/landIce/evaluators/LandIce_EnthalpyResid_Def.hpp"
    whole = agent.tools["show_diff"].fn(repo="albany", commit="b4846c149", path=path, max_chars=11000)
    assert whole.startswith("diff d0b0c46dd6b..b4846c1497f") and "base defaulted" in whole
    assert "Water-content diffusion" in whole           # the sign fix lives in an earlier commit of the PR
    one = agent.tools["show_diff"].fn(repo="albany", commit="b4846c149", path=path, single_commit=True)
    assert one.startswith("diff 0d7f33ea21a..b4846c1497f") and "Water-content diffusion" not in one


def _blake_incident(ds, store):
    import regress
    incs = regress.group(regress.detect(ds, date(2026, 10, 7)))
    inc = next(i for i in incs if i["site"] == "blake.sandia.gov" and i["kind"] == "numerical")
    store.upsert_incident(inc)
    return inc["id"]



def test_final_answer_ends_the_question_and_stores_the_cause(ds, store, repos, fake_llm):
    iid = _blake_incident(ds, store)
    fa = {"answer": "PR #1222 changed the residual.", "summary": "Albany PR #1222", "cause": "albany#1222",
          "confidence": "medium", "incident_id": iid, "evidence": ["pr:albany#1222"]}
    agent = make_agent(ds, store, repos, fake_llm([("tools", [("final_answer", fa)])]))
    events = []
    out = agent.ask("why?", on_event=events.append)
    ans = events[-1]
    assert isinstance(ans, Answer) and ans.final.confidence == "medium" and ans.text == fa["answer"]
    assert "Stored the proposed cause" in ans.recorded and "[proposed cause, confidence medium]" in out
    assert store.incident(iid)["status"] == "needs-human" and store.incident(iid)["conclusion"] == "albany#1222"
    assert agent.messages[-1] == {"role": "assistant", "content": fa["answer"]}   # history: call, result, text
    assert agent.messages[-2]["role"] == "tool" and agent.messages[-2]["content"].startswith("Answer delivered")
    assert not any(isinstance(e, ToolStart) for e in events)                     # not shown as a tool step


def test_final_answer_never_overrides_the_user(ds, store, repos, fake_llm):
    agent = make_agent(ds, store, repos, fake_llm([]))
    iid = _blake_incident(ds, store)
    agent.resolve(iid, "user's cause")
    out = agent.tools["final_answer"].fn(answer="a", cause="model's cause", incident_id=iid)
    assert "already explained" in out and store.incident(iid)["conclusion"] == "user's cause"
    with pytest.raises(Exception):
        agent.tools["final_answer"].parse('{"answer": "a", "confidence": "certain"}')


def test_final_answer_does_not_store_a_cause_about_another_build(ds, store, repos, fake_llm):
    agent = make_agent(ds, store, repos, fake_llm([]))
    iid = _blake_incident(ds, store)   # blake.sandia.gov AlbanyPerfTests-gcc-12.2.0-Release-sfad
    fa = agent.tools["final_answer"].fn
    # the 2026-10-14 mistake: a frontier build's cause stored on a blake incident
    out = fa(answer="a", cause="The frontier build failed because the Albany install was missing.", incident_id=iid)
    assert "NOT stored" in out and "site frontier" in out and store.incident(iid)["conclusion"] is None
    out = fa(answer="a", cause="Build Albany-gcc-cuda broke after Trilinos changed.", incident_id=iid)
    assert "build Albany-gcc-cuda" in out and store.incident(iid)["conclusion"] is None
    # naming the incident's own build or site (also next to another one) is fine
    for cause in ("Albany PR #1222 changed the enthalpy residual.",
                  "On blake, AlbanyPerfTests-gcc-12.2.0-Release-sfad changed with PR #1222; frontier is unaffected."):
        assert "Stored the proposed cause" in fa(answer="a", cause=cause, incident_id=iid)


def test_code_mode_rejects_final_answer_without_diff(ds, store, repos, fake_llm):
    # No investigated range with code changes: the first final_answer is rejected with a soft reminder (show_diff is
    # not forced; forcing after investigate is covered in test_qa_fixes), and the second answer is accepted.
    client = fake_llm([("tools", [("final_answer", {"answer": "PR #1222"})]), ("text", "b"), ("text", "c")])
    agent = make_agent(ds, store, repos, client)
    events = []
    out = agent.ask("why?", require_code=True, on_event=events.append)
    rejected = next(m for m in agent.messages if m["role"] == "tool")
    assert rejected["content"].startswith("Not delivered") and "No code diff read" in out
    assert client.calls[1]["tool_choice"] == "auto"
    assert any(isinstance(e, Notice) and e.level == "warning" for e in events)


def test_tool_events_carry_display_data(ds, store, repos, fake_llm):
    client = fake_llm([("tools", [("new_failures", {"day": "2026-10-07"}), ("bogus_tool", {})]), ("text", "x")])
    events = []
    make_agent(ds, store, repos, client).ask("what broke?", on_event=events.append)
    starts = [e for e in events if isinstance(e, ToolStart)]
    results = {e.name: e for e in events if isinstance(e, ToolResult)}
    assert [e.name for e in starts] == ["new_failures", "bogus_tool"] and starts[0].args == {"day": "2026-10-07"}
    disp = results["new_failures"].display
    assert disp["kind"] == "incidents" and disp["items"][0]["id"].startswith("I261007-")
    assert results["bogus_tool"].error and results["bogus_tool"].display is None
    assert isinstance(events[-1], Answer) and events[-1].final is None and events[-1].text == "x"


def test_judgements_are_shown_under_the_answer(ds, store, repos, fake_llm):
    client = fake_llm([("tools", [("list_incidents", {})]), ("text", "done")])
    agent = make_agent(ds, store, repos, client)
    orig = agent.tools["list_incidents"].fn

    def fake_tool(**kw):  # stands in for investigate(judge=True)
        agent.state["judgements"].append({"repo": "albany", "pr": 1222, "title": "t",
                                          "judgement": {"relevance": "high", "intended_numerical_change": True,
                                                        "mechanism": "m", "evidence": []}})
        return orig(**kw)
    agent.tools["list_incidents"].fn = fake_tool
    out = agent.ask("q")
    assert "[sub-call judgements" in out and "PR #1222" in out and "relevance high" in out
