"""Providers (OpenRouter / Stanford gateway) and user-driven model switching, all offline."""

import argparse

import pytest

import agent as agent_mod
from llm import PROFILES, BudgetExceeded, MissingKey, ModelRouter, parse_model_ref, stanford_cost


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or")
    monkeypatch.setenv("STANFORD_AI_API_KEY", "test-su")


def test_parse_model_ref():
    s = parse_model_ref("stanford:claude-opus-5-5")
    assert (s.provider, s.id, s.free, s.effort) == ("stanford", "claude-opus-5-5", False, None)
    o = parse_model_ref("openrouter:anthropic/claude-sonnet-5.5")
    assert (o.provider, o.id, o.free, o.effort) == ("openrouter", "anthropic/claude-sonnet-5.5", False, "medium")
    f = parse_model_ref("nvidia/nemotron-3-super-120b-a12b:free")      # bare: guessed by shape
    assert (f.provider, f.free) == ("openrouter", True)
    assert parse_model_ref("gpt-5.5").provider == "stanford"
    assert parse_model_ref("stanford:gpt-5.5", effort="high").effort == "high"
    with pytest.raises(ValueError):
        parse_model_ref("stanford:")


def test_stanford_request_options_and_estimated_cost(store, fake_llm):
    client = fake_llm([("text", "a"), ("text", "b")], usage={"prompt": 1_000_000, "completion": 100_000,
                                                              "cached": 0, "cost": 0.0})
    r = ModelRouter("stanford", client=client, store=store, session_id=store.start_session("stanford"))
    msgs = [{"role": "system", "content": "s"}, {"role": "assistant", "content": "x", "reasoning_details": [1]},
            {"role": "user", "content": "q"}]
    r.chat("orchestrator", msgs)
    call = client.calls[0]
    assert call["model"] == "claude-sonnet-5"
    assert all("reasoning_details" not in m for m in call["messages"])        # OpenRouter-only field dropped
    assert isinstance(call["messages"][0]["content"], list)                   # Claude via gateway: cache breakpoints
    # Sonnet estimate: 1M in * $3 + 0.1M out * $15 = $4.50, recorded so the budget cap applies
    assert store.spent(session_id=r.session_id) == pytest.approx(4.5)
    assert "estimated" in r.usage_line()
    with pytest.raises(BudgetExceeded):
        r.chat("orchestrator", msgs)                                          # default $2 session cap


def test_stanford_extra_body_has_no_openrouter_fields(store, fake_llm, monkeypatch):
    seen = {}

    class Spy(fake_llm):
        def chat(self, model, messages, extra_body=None, **kw):
            seen.update(extra_body or {})
            return super().chat(model, messages, **kw)

    r = ModelRouter("free", client=Spy([("text", "a"), ("text", "b")]), store=store)
    r.chat("orchestrator", [{"role": "user", "content": "q"}])
    assert "models" in seen and "reasoning" in seen                           # OpenRouter: fallbacks + reasoning
    seen.clear()
    r.set_model("orchestrator", parse_model_ref("stanford:gpt-5.5", effort="low"))
    r.chat("orchestrator", [{"role": "user", "content": "q"}])
    assert seen == {"reasoning_effort": "low"}


def test_unknown_stanford_model_priced_high():
    u = {"prompt": 1_000_000, "completion": 0}
    assert stanford_cost("gpt-6-sol", u) == pytest.approx(5.0)                 # UNKNOWN_PRICE, on purpose high
    assert stanford_cost("gpt-5-mini", u) == pytest.approx(0.25)
    assert stanford_cost("claude-haiku-4-5", {"prompt": 1_000_000, "cached": 1_000_000}) == pytest.approx(0.1)


def test_set_model_needs_the_key(store, monkeypatch):
    monkeypatch.delenv("STANFORD_AI_API_KEY", raising=False)
    r = ModelRouter("free", store=store)
    with pytest.raises(MissingKey, match="STANFORD_AI_API_KEY"):
        r.set_model("orchestrator", parse_model_ref("stanford:claude-haiku-4-5"))
    assert r.spec("orchestrator").free                                        # unchanged


def test_model_command_asks_before_paid(store, fake_llm, keys):
    r = ModelRouter("free", client=fake_llm([]), store=store)
    asked = []
    out = agent_mod.model_command(r, "stanford:claude-opus-5-5", ask=lambda q: asked.append(q) or False)
    assert "Kept" in out and r.spec("orchestrator").free and "paid" in asked[0]
    out = agent_mod.model_command(r, "stanford:claude-opus-5-5", ask=lambda q: True)
    assert r.spec("orchestrator").ref == "stanford:claude-opus-5-5" and "conversation kept" in out
    # back to a free model: no question
    out = agent_mod.model_command(r, "openrouter:nvidia/nemotron-3-super-120b-a12b:free",
                                  ask=lambda q: pytest.fail("free models need no confirmation"))
    assert r.spec("orchestrator").free
    out = agent_mod.model_command(r, "subcall stanford:claude-haiku-4-5", ask=lambda q: True)
    assert r.spec("subcall").ref == "stanford:claude-haiku-4-5"
    assert "Unknown role" in agent_mod.model_command(r, "boss gpt-5")
    assert "orchestrator" in agent_mod.model_command(r, "")


def test_switch_keeps_conversation(ds, store, repos, fake_llm, keys):
    client = fake_llm([("text", "first"), ("text", "second")])
    r = ModelRouter("free", client=client, store=store, session_id=store.start_session("free"))
    a = agent_mod.Agent(ds, __import__("datetime").date(2026, 10, 7), r, store, repos)
    a.ask("one")
    r.set_model("orchestrator", parse_model_ref("stanford:claude-haiku-4-5"))
    a.ask("two")
    assert client.calls[1]["model"] == "claude-haiku-4-5"
    assert any(m.get("content") == "one" for m in client.calls[1]["messages"])


def test_make_router_and_missing_keys(store, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.delenv("STANFORD_AI_API_KEY", raising=False)
    args = argparse.Namespace(profile=None, model="stanford:gpt-5.5", effort=None, session_budget=None,
                              daily_budget=None)
    r = agent_mod.make_router(args, store, None)
    assert args.profile == "free" and r.spec("orchestrator").ref == "stanford:gpt-5.5"
    assert agent_mod.missing_keys(r) == ["STANFORD_AI_API_KEY"]
    assert agent_mod.missing_keys(r, ["subcall"]) == []
    assert set(PROFILES["stanford"]) == {"orchestrator", "subcall", "summarizer"}


def test_costs_recorded_per_provider_and_question(ds, store, repos, fake_llm, keys):
    import datetime as _dt
    client = fake_llm([("text", "a"), ("text", "b"), ("text", "c")],
                      usage={"prompt": 100_000, "completion": 10_000, "cached": 0, "cost": 0.01})
    r = ModelRouter("free", client=client, store=store, session_id=store.start_session("free"))
    a = agent_mod.Agent(ds, _dt.date(2026, 10, 7), r, store, repos)
    a.ask("one")                                                              # openrouter, reported cost
    r.set_model("orchestrator", parse_model_ref("stanford:claude-haiku-4-5"))
    a.ask("two")
    a.ask("three")
    rows = {x["provider"]: x for x in store.usage_by_provider(session_id=r.session_id, by_model=False)}
    assert rows["openrouter"]["questions"] == 1 and rows["openrouter"]["estimated"] == 0
    assert rows["openrouter"]["cost"] == pytest.approx(0.01)                  # OpenRouter's own number is kept
    assert rows["stanford"]["questions"] == 2
    # the fake reports a cost, and a reported cost wins over the estimate (so not marked estimated)
    assert rows["stanford"]["cost"] == pytest.approx(0.02) and rows["stanford"]["estimated"] == 0
    assert r.question is None                                                 # cleared after each question
    report = agent_mod.cost_report(store, session_id=r.session_id)
    assert "stanford" in report and "claude-haiku-4-5" in report and "2 questions" in report
    assert "$0.0100" in report                                                # $0.02 / 2 questions


def test_old_usage_rows_get_a_provider(tmp_path):
    import sqlite3
    from store import Store
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE llm_usage (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, session_id INTEGER, "
                "role TEXT, model TEXT, prompt INTEGER, completion INTEGER, cached INTEGER, cache_write INTEGER, "
                "reasoning INTEGER, cost REAL)")
    con.execute("INSERT INTO llm_usage (model, cost) VALUES ('anthropic/claude-haiku-4.5', 0.1), "
                "('claude-opus-5-5', 0.9)")
    con.commit()
    con.close()
    rows = {r["provider"]: r for r in Store(db).usage_by_provider(by_model=False)}
    assert rows["openrouter"]["estimated"] == 0 and rows["stanford"]["estimated"] == 1
