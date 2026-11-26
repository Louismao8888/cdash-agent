"""Regression tests for the re-test of db6728a (R1-R4 in reports/test-report-2026-10-17.md). All offline: the
OpenRouter side is a local HTTP server or a fake client."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import agent as agent_mod
import investigate as inv
import regress
from llm import ChatResult, EmptyResponse, LLMClient, LLMTimeout, ModelRouter, ModelSpec, RateLimited
from memory import SessionMemory
from test_agent import make_agent

COMPLETION = {"id": "x", "object": "chat.completion", "created": 0, "model": "m/a:free",
              "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
              "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}


# ---- R1: a request has a total wall-clock limit, even while OpenRouter sends keep-alive whitespace --------

class KeepAliveHandler(BaseHTTPRequestHandler):
    """Like OpenRouter while a free model is queued: 200, then whitespace every 0.1 s; `mode` decides the end."""
    mode = "forever"

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.mode == "429":
            body = b'{"error": {"message": "free-models-per-min", "code": 429}}'
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-RateLimit-Reset", str(int((time.time() + 3) * 1000)))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            for i in range(200):
                self.wfile.write(b"\n         \n")
                self.wfile.flush()
                time.sleep(0.1)
                if self.mode == "answer" and i == 3:
                    self.wfile.write(json.dumps(COMPLETION).encode())
                    return
                if self.mode == "empty" and i == 1:
                    self.wfile.write(b'{"id": "x", "choices": null}')
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def _client(server, mode):
    KeepAliveHandler.mode = mode
    return LLMClient(api_key="test-not-a-key", base_url=f"http://127.0.0.1:{server.server_address[1]}/api/v1")


def test_keepalive_whitespace_cannot_hang_a_request(server):
    c = _client(server, "forever")
    t0 = time.monotonic()
    with pytest.raises(LLMTimeout):
        c.chat("m/a:free", [{"role": "user", "content": "q"}], timeout_s=1.0)
    assert time.monotonic() - t0 < 3


def test_body_after_keepalive_is_parsed(server):
    res = _client(server, "answer").chat("m/a:free", [{"role": "user", "content": "q"}], timeout_s=10)
    assert res.text == "hi" and res.finish_reason == "stop" and res.usage["prompt"] == 3


def test_null_choices_after_keepalive_is_empty_response(server):
    with pytest.raises(EmptyResponse):
        _client(server, "empty").chat("m/a:free", [{"role": "user", "content": "q"}], timeout_s=10)


def test_http_429_carries_reset_header(server):
    import openai

    with pytest.raises(openai.RateLimitError) as exc:
        _client(server, "429").chat("m/a:free", [{"role": "user", "content": "q"}], timeout_s=10)
    from llm import _reset_in_s

    assert 1 < _reset_in_s(exc.value.response.headers) <= 3


def test_request_limit_follows_router_deadline():
    seen = []

    class C:
        def chat(self, model, messages, timeout_s=None, **kw):
            seen.append(timeout_s)
            return ChatResult("ok", [], {"role": "assistant", "content": "ok"}, "stop", model, {})

    router = ModelRouter("free", client=C(), overrides={"orchestrator": ModelSpec("m/a:free", free=True)})
    router.chat("orchestrator", [], deadline=time.monotonic() + 12)
    assert 10 < seen[0] <= 12
    with pytest.raises(LLMTimeout):
        router.chat("orchestrator", [], deadline=time.monotonic() + 0.5)   # no time left: no request at all
    assert len(seen) == 1


def test_agent_answers_from_final_round_when_a_request_times_out(ds, store, repos, fake_llm):
    client = fake_llm([("raise", LLMTimeout("slow")), ("raise", LLMTimeout("slow")), ("text", "partial answer")])
    out = make_agent(ds, store, repos, client).ask("q")
    assert out == "partial answer"
    assert client.calls[-1]["tool_choice"] == "none"          # the timeout led straight to the final round


def test_agent_survives_final_round_timeout(ds, store, repos, fake_llm, monkeypatch):
    monkeypatch.setattr(agent_mod, "MAX_STEPS", 1)
    client = fake_llm([("raise", LLMTimeout("slow")), ("raise", LLMTimeout("slow"))])
    agent = make_agent(ds, store, repos, client)
    assert agent.ask("q").startswith("(No answer: the model did not respond in time")
    assert agent.messages[-1]["role"] == "user"               # history stays valid for the next question


def test_session_summary_has_short_limit(store, fake_llm):
    client = fake_llm([("text", "- summary")])
    router = ModelRouter("free", client=client, store=store, session_id=store.start_session("free"))
    SessionMemory(store, router, router.session_id).end_session([{"role": "user", "content": "q"}])
    assert client.calls[0]["timeout_s"] <= 20


# ---- R2: a model that keeps failing is skipped for the rest of the session ------------------------------

class ScriptedModels:
    """Per-model behaviour: "empty", "ok" or a list consumed per call."""

    def __init__(self, behaviour):
        self.behaviour, self.calls = behaviour, []

    def chat(self, model, messages, timeout_s=None, **kw):
        self.calls.append(model)
        b = self.behaviour[model]
        b = b.pop(0) if isinstance(b, list) else b
        if isinstance(b, Exception):
            raise b
        if b == "empty":
            raise EmptyResponse("no choices")
        return ChatResult("ok", [], {"role": "assistant", "content": "ok"}, "stop", model, {})


def test_model_failing_twice_is_skipped_for_the_session():
    spec = ModelSpec("m/ultra:free", ["m/super:free"], free=True)
    client = ScriptedModels({"m/ultra:free": "empty", "m/super:free": "ok"})
    router = ModelRouter("free", client=client, overrides={"orchestrator": spec})
    for _ in range(4):
        assert router.chat("orchestrator", []).text == "ok"
    assert client.calls == ["m/ultra:free", "m/super:free", "m/ultra:free", "m/super:free",
                            "m/super:free", "m/super:free"]


def test_success_resets_the_failure_count():
    spec = ModelSpec("m/ultra:free", ["m/super:free"], free=True)
    client = ScriptedModels({"m/ultra:free": ["empty", "ok", "empty", "ok"], "m/super:free": "ok"})
    router = ModelRouter("free", client=client, overrides={"orchestrator": spec})
    for _ in range(3):
        router.chat("orchestrator", [])
    assert client.calls == ["m/ultra:free", "m/super:free", "m/ultra:free", "m/ultra:free", "m/super:free"]


# ---- R3: 429 waits for the reset (within the deadline), else moves to a fallback --------------------------

def _router(behaviour, spec):
    client = ScriptedModels(behaviour)
    router = ModelRouter("free", client=client, overrides={"orchestrator": spec})
    router._sleep = lambda s: router.__dict__.setdefault("slept", []).append(s)
    return router, client


def test_rate_limit_waits_for_reset_and_retries():
    spec = ModelSpec("m/a:free", ["m/b:free"], free=True)
    router, client = _router({"m/a:free": [RateLimited("per-min", 4.0), "ok"], "m/b:free": "ok"}, spec)
    assert router.chat("orchestrator", [], deadline=time.monotonic() + 100).text == "ok"
    assert client.calls == ["m/a:free", "m/a:free"] and router.slept == [5.0]


def test_rate_limit_past_deadline_tries_fallback():
    spec = ModelSpec("m/a:free", ["m/b:free"], free=True)
    router, client = _router({"m/a:free": RateLimited("per-min", 50.0), "m/b:free": "ok"}, spec)
    assert router.chat("orchestrator", [], deadline=time.monotonic() + 30).text == "ok"
    assert client.calls == ["m/a:free", "m/b:free"] and not hasattr(router, "slept")


def test_rate_limit_without_fallback_or_time_raises():
    router, client = _router({"m/a:free": RateLimited("per-min", 50.0)}, ModelSpec("m/a:free", free=True))
    with pytest.raises(RateLimited):
        router.chat("orchestrator", [], deadline=time.monotonic() + 30)


# ---- R4: intermittent non-numerical failures ------------------------------------------------------------

def _run(day, status, albany="389cc068e", trilinos="aaaa111"):
    return SimpleNamespace(day=day, status=status, albany=albany, trilinos=trilinos, comparisons=[])


def _transition(later):
    return SimpleNamespace(first_fail=_run("2026-10-14", "FAILED"), later=later)


def test_pass_then_fail_again_is_intermittent():
    t = _transition([_run("2026-10-15", "PASSED", trilinos="bbbb222"), _run("2026-10-16", "FAILED", trilinos="bbbb222")])
    st = regress.stability(t)
    assert st["intermittent"] and "unlikely to be the cause" in st["inference"]


def test_pass_with_same_code_is_intermittent():
    st = regress.stability(_transition([_run("2026-10-15", "PASSED")]))
    assert st["intermittent"] and "same Albany and Trilinos" in st["inference"]


def test_pass_with_newer_code_is_ambiguous():
    st = regress.stability(_transition([_run("2026-10-15", "PASSED", albany="999ffff")]))
    assert not st.get("intermittent") and "fixed by a later change" in st["inference"]


def test_still_failing_has_no_pass_again_inference():
    st = regress.stability(_transition([_run("2026-10-15", "FAILED")]))
    assert "passed_again" not in st and "intermittent" not in st


def test_summary_reports_intermittent_incident():
    flaky = {"test": "t1", "statuses": ["2026-10-15:PASSED", "2026-10-16:FAILED"], "intermittent": True,
             "inference": "x: intermittent"}
    ev = {"code_changed": True, "build_errors": {}, "stability": flaky,
          "stability_tests": [flaky, {"test": "t2", "statuses": ["2026-10-15:PASSED"], "passed_again": ["2026-10-15"]}],
          "code": {"albany": {"status": "unchanged"}, "trilinos": {"status": "unchanged"}}}
    lines = [ln for ln in inv.summarize(ev) if ln.startswith("Stability")]
    assert len(lines) == 1 and "1 of 2 failing tests" in lines[0] and "unlikely to be the cause" in lines[0]


def test_code_mode_prompt_warns_about_intermittent_failures():
    assert "intermittent" in agent_mod.CODE_MODE and "do not attribute it to a diff" in agent_mod.CODE_MODE
