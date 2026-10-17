"""LLM access by role, through OpenRouter's OpenAI-compatible API.

Roles
    orchestrator  the REPL session: multi-turn conversation with tools. Its "memory" is the history we
                  send (with prompt caching and compaction, see memory.py) plus a digest of the store.
    subcall       stateless, cheap: [system, user] in, JSON out, no tools, no history
                  (e.g. classify an unrecognised failure, judge one PR against one failure).
    summarizer    stateless, cheap: compacts old conversation turns into a summary.
Everything deterministic (detection, parsing, commit ranges, PR lookup) never calls a model.

Profiles pick a model per role. "free" is the default (no credits used); "paid" and "opus" use credits
and are capped per session and per day (UsageLedger, persisted in the store).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pydantic

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class ModelSpec:
    id: str
    fallbacks: list[str] = field(default_factory=list)
    max_tokens: int = 16000
    effort: str | None = "medium"
    json_mode: str = "prompt"   # "json_schema" when the model supports structured outputs, else "prompt"
    free: bool = False

    @property
    def cache_control(self) -> bool:
        # Anthropic and Gemini need explicit breakpoints; OpenAI/DeepSeek/etc. cache automatically.
        return self.id.startswith(("anthropic/", "google/gemini"))


FREE_ORCH = ModelSpec("nvidia/nemotron-3-ultra-550b-a55b:free",
                      ["nvidia/nemotron-3-super-120b-a12b:free", "nvidia/nemotron-3.5-lightning:free"], free=True)
FREE_SUB = ModelSpec("nvidia/nemotron-3-super-120b-a12b:free", ["google/gemma-4-31b-it:free"], max_tokens=4000,
                     effort="low", json_mode="json_schema", free=True)
SONNET = ModelSpec("anthropic/claude-sonnet-5.5", max_tokens=16000)
OPUS = ModelSpec("anthropic/claude-opus-5.5", max_tokens=16000)
HAIKU = ModelSpec("anthropic/claude-haiku-4.5", max_tokens=4000, effort="low", json_mode="json_schema")

PROFILES: dict[str, dict[str, ModelSpec]] = {
    "free": {"orchestrator": FREE_ORCH, "subcall": FREE_SUB, "summarizer": FREE_SUB},
    "paid": {"orchestrator": SONNET, "subcall": HAIKU, "summarizer": HAIKU},
    "opus": {"orchestrator": OPUS, "subcall": HAIKU, "summarizer": HAIKU},
}


class BudgetExceeded(RuntimeError):
    pass


class EmptyResponse(RuntimeError):
    """The provider answered without any choices (OpenRouter does this when an upstream model fails)."""


class LLMTimeout(RuntimeError):
    """A request ran past its total wall-clock limit (or no time was left for it)."""


LLM_TIMEOUT_S = float(os.environ.get("AGENT_LLM_TIMEOUT_S", "60"))          # silence between bytes
LLM_REQUEST_LIMIT_S = float(os.environ.get("AGENT_LLM_REQUEST_LIMIT_S", "90"))  # total per request
MAX_CONSECUTIVE_FAILURES = 2   # empty responses / timeouts before a model is skipped for the rest of the session
MAX_RATE_LIMIT_WAIT_S = 30.0


@dataclass
class ChatResult:
    text: str | None
    tool_calls: list[dict]          # [{"id", "type": "function", "function": {"name", "arguments"}}]
    message: dict                   # assistant message to append to the history
    finish_reason: str | None
    model: str | None
    usage: dict


class LLMClient:
    """Thin wrapper over the OpenAI SDK pointed at OpenRouter. Tests inject a fake with the same `chat`."""

    def __init__(self, api_key: str | None = None, base_url: str = OPENROUTER_BASE_URL):
        from openai import OpenAI

        # The SDK default (600 s, 2 retries) lets one stuck free-model request hang for ~30 minutes. Retries
        # (timeouts, empty responses, 429) are done by ModelRouter, within the question's deadline.
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENROUTER_API_KEY"), base_url=base_url,
                             timeout=LLM_TIMEOUT_S, max_retries=0)

    def chat(self, model: str, messages: list[dict], tools: list[dict] | None = None, tool_choice: str | None = None,
             max_tokens: int = 16000, extra_body: dict | None = None, response_format: dict | None = None,
             timeout_s: float | None = None) -> ChatResult:
        kw: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens,
                              "extra_body": extra_body or {}}
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = tool_choice or "auto"
        if response_format:
            kw["response_format"] = response_format
        resp = self._create(kw, timeout_s or LLM_REQUEST_LIMIT_S)
        choice = resp.choices[0]
        msg = choice.message
        assistant: dict = {"role": "assistant", "content": msg.content}
        calls = [tc.model_dump(exclude_none=True) for tc in (msg.tool_calls or [])]
        if calls:
            assistant["tool_calls"] = calls
        # Reasoning models need their reasoning blocks passed back unchanged across tool calls.
        rd = getattr(msg, "reasoning_details", None)
        if rd:
            assistant["reasoning_details"] = rd
        return ChatResult(msg.content, calls, assistant, choice.finish_reason, resp.model, _usage(resp.usage))


    def _create(self, kw: dict, limit: float):
        """chat.completions.create with a total wall-clock limit. The httpx timeout only bounds the silence
        between bytes, and OpenRouter sends whitespace every few seconds while a model is queued or thinking, so
        the body is read in chunks and the connection is dropped once `limit` seconds have passed."""
        import httpx
        from openai.types.chat import ChatCompletion

        start = time.monotonic()
        timeout = httpx.Timeout(min(LLM_TIMEOUT_S, limit), connect=min(10.0, limit))
        chunks: list[bytes] = []
        with self.client.chat.completions.with_streaming_response.create(**kw, timeout=timeout) as raw:
            for chunk in raw.iter_bytes():
                chunks.append(chunk)
                if time.monotonic() - start > limit:
                    raise LLMTimeout(f"{kw['model']}: no complete response within {limit:.0f}s")
        body = b"".join(chunks).strip()
        try:
            data = json.loads(body) if body else {}
        except json.JSONDecodeError as exc:
            raise EmptyResponse(f"OpenRouter returned a body that is not JSON: {body[:200]!r}") from exc
        err = data.get("error") if isinstance(data, dict) else None
        if err and int(err.get("code") or 0) == 429:
            raise RateLimited(str(err.get("message"))[:300], None)
        if not isinstance(data, dict) or not data.get("choices"):
            raise EmptyResponse(f"OpenRouter returned no choices: {body[:500]!r}")
        return ChatCompletion.model_validate(data)


class RateLimited(RuntimeError):
    """429 from OpenRouter, raised as an HTTP error or as an error object in a 200 body."""

    def __init__(self, message: str, reset_in_s: float | None):
        super().__init__(message)
        self.reset_in_s = reset_in_s


def _reset_in_s(headers) -> float | None:
    """Seconds until a rate limit resets: X-RateLimit-Reset (epoch ms on OpenRouter, or s), else Retry-After."""
    if headers is None:
        return None
    reset = headers.get("x-ratelimit-reset")
    try:
        if reset is not None:
            r = float(reset)
            r = r / 1000 if r > 1e11 else r
            return max(0.0, r - time.time())
        if headers.get("retry-after") is not None:
            return max(0.0, float(headers["retry-after"]))
    except ValueError:
        pass
    return None


def _usage(u) -> dict:
    if u is None:
        return {}
    pd = getattr(u, "prompt_tokens_details", None)
    cd = getattr(u, "completion_tokens_details", None)
    return {"prompt": u.prompt_tokens or 0, "completion": u.completion_tokens or 0,
            "cached": (getattr(pd, "cached_tokens", 0) or 0) if pd else 0,
            "cache_write": (getattr(pd, "cache_write_tokens", 0) or 0) if pd else 0,
            "reasoning": (getattr(cd, "reasoning_tokens", 0) or 0) if cd else 0,
            "cost": float(getattr(u, "cost", 0) or 0)}


def _with_cache_control(messages: list[dict]) -> list[dict]:
    """Breakpoints on the system prompt and on the latest user message (rolling), Anthropic-style."""
    out = [dict(m) for m in messages]
    for m in out:
        if m["role"] == "system" and isinstance(m["content"], str):
            m["content"] = [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}]
    for m in reversed(out):
        if m["role"] == "user" and isinstance(m.get("content"), str):
            m["content"] = [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}]
            break
    return out


class ModelRouter:
    def __init__(self, profile: str = "free", client: LLMClient | None = None, store=None,
                 session_id: int | None = None, session_budget: float | None = None,
                 daily_budget: float | None = None, overrides: dict[str, ModelSpec] | None = None):
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}; choose from {', '.join(PROFILES)}")
        self.profile = profile
        self.specs = {**PROFILES[profile], **(overrides or {})}
        self._client = client
        self.store, self.session_id = store, session_id
        self.session_budget = session_budget if session_budget is not None else float(
            os.environ.get("AGENT_SESSION_BUDGET_USD", "2"))
        self.daily_budget = daily_budget if daily_budget is not None else float(
            os.environ.get("AGENT_DAILY_BUDGET_USD", "5"))
        self.last_model: str | None = None
        self.totals: dict[str, dict] = {}
        self.failures: dict[str, int] = {}   # consecutive empty responses / timeouts per model
        self._sleep = time.sleep

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = LLMClient()
        return self._client

    def spec(self, role: str) -> ModelSpec:
        return self.specs[role]

    def _check_budget(self, spec: ModelSpec) -> None:
        if spec.free or self.store is None:
            return
        today = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00")
        s_spent = self.store.spent(session_id=self.session_id) if self.session_id else 0.0
        d_spent = self.store.spent(since_iso=today)
        if s_spent >= self.session_budget:
            raise BudgetExceeded(f"session budget ${self.session_budget:.2f} used up (${s_spent:.4f}); "
                                 "raise --session-budget or switch to --profile free")
        if d_spent >= self.daily_budget:
            raise BudgetExceeded(f"daily budget ${self.daily_budget:.2f} used up (${d_spent:.4f} since 00:00 UTC); "
                                 "raise --daily-budget or switch to --profile free")

    def _record(self, role: str, model: str | None, usage: dict) -> None:
        t = self.totals.setdefault(role, {"calls": 0, "prompt": 0, "completion": 0, "cached": 0, "cost": 0.0})
        t["calls"] += 1
        for k in ("prompt", "completion", "cached"):
            t[k] += usage.get(k, 0)
        t["cost"] += usage.get("cost", 0.0)
        if self.store is not None:
            self.store.record_usage(self.session_id, role, model or "?", usage)

    def chat(self, role: str, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: str | None = None, deadline: float | None = None) -> ChatResult:
        """`deadline` is a time.monotonic() value; the call (with its retries) does not run past it."""
        spec = self.spec(role)
        self._check_budget(spec)
        extra: dict = {}
        if spec.effort:
            extra["reasoning"] = {"effort": spec.effort}
        msgs = _with_cache_control(messages) if spec.cache_control else messages
        res = self._chat_retry(spec, msgs, extra, deadline, tools=tools, tool_choice=tool_choice)
        self.last_model = res.model or spec.id
        self._record(role, self.last_model, res.usage)
        return res

    def _chat_retry(self, spec: ModelSpec, messages: list[dict], extra: dict, deadline: float | None,
                    **kw) -> ChatResult:
        """One chat call, robust to flaky free models, within `deadline`:
        - an empty response or a timeout is retried once, on the next model of the chain if there is one;
        - a model that failed MAX_CONSECUTIVE_FAILURES times in a row is skipped for the rest of the session;
        - a 429 waits for the rate-limit reset (if it fits before the deadline) and retries once, else moves on
          to the next model."""
        from openai import APIConnectionError, APITimeoutError, RateLimitError

        chain = [spec.id] + [m for m in spec.fallbacks if m != spec.id]
        live = [m for m in chain if self.failures.get(m, 0) < MAX_CONSECUTIVE_FAILURES] or chain[-1:]
        i, failed, waited = 0, 0, False
        while True:
            model, rest = live[i], live[i + 1:]
            limit = LLM_REQUEST_LIMIT_S if deadline is None else min(LLM_REQUEST_LIMIT_S, deadline - time.monotonic())
            if limit < 1:
                raise LLMTimeout("no time left for another model request")
            body = {k: v for k, v in extra.items() if k != "models"}
            if rest:
                body["models"] = rest
            try:
                res = self.client.chat(model, messages, max_tokens=spec.max_tokens, extra_body=body, timeout_s=limit,
                                       **kw)
                self.failures[model] = 0
                return res
            except (RateLimitError, RateLimited) as exc:
                wait = exc.reset_in_s if isinstance(exc, RateLimited) else _reset_in_s(exc.response.headers)
                wait = min(MAX_RATE_LIMIT_WAIT_S, 10.0 if wait is None else wait + 1)
                room = LLM_REQUEST_LIMIT_S if deadline is None else deadline - time.monotonic() - 10
                if not waited and wait <= room:
                    waited = True
                    _note(f"{model}: rate limited; waiting {wait:.0f}s")
                    self._sleep(wait)
                elif i + 1 < len(live):
                    i += 1
                    _note(f"{model}: rate limited; trying {live[i]}")
                else:
                    raise
            except (EmptyResponse, LLMTimeout, APITimeoutError, APIConnectionError) as exc:
                self.failures[model] = self.failures.get(model, 0) + 1
                failed += 1
                if failed >= 2:
                    raise
                if self.failures[model] >= MAX_CONSECUTIVE_FAILURES and model != live[-1]:
                    _note(f"{model} failed {self.failures[model]} times in a row; using fallbacks this session")
                i = min(i + 1, len(live) - 1)
                _note(f"{model}: {type(exc).__name__}; retrying with {live[i]}")

    def call_json(self, role: str, system: str, user: str, schema: type[pydantic.BaseModel],
                  retries: int = 1) -> pydantic.BaseModel:
        """One stateless call that must return JSON matching `schema` (validated; one repair retry)."""
        spec = self.spec(role)
        self._check_budget(spec)
        json_schema = schema.model_json_schema()
        sys_msg = system
        response_format = None
        if spec.json_mode == "json_schema":
            response_format = {"type": "json_schema",
                               "json_schema": {"name": schema.__name__, "strict": False, "schema": json_schema}}
        else:
            sys_msg += ("\n\nAnswer with one JSON object only, no prose, matching this JSON schema:\n"
                        + json.dumps(json_schema))
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
        extra: dict = {"reasoning": {"effort": spec.effort}} if spec.effort else {}
        last_err = None
        for _ in range(retries + 1):
            res = self._chat_retry(spec, messages, extra, None, response_format=response_format)
            self._record(role, res.model or spec.id, res.usage)
            try:
                return schema.model_validate(_extract_json(res.text or ""))
            except (ValueError, pydantic.ValidationError) as exc:
                last_err = exc
                messages = messages + [res.message, {"role": "user", "content":
                                       f"That was not valid JSON for the schema ({str(exc)[:300]}). "
                                       "Reply with the corrected JSON object only."}]
        raise ValueError(f"{spec.id} did not return valid JSON: {last_err}")

    def usage_line(self, before: dict[str, dict] | None = None) -> str:
        parts = []
        for role, t in self.totals.items():
            b = (before or {}).get(role, {})
            calls = t["calls"] - b.get("calls", 0)
            if not calls:
                continue
            parts.append(f"{role}: {calls} calls, in {t['prompt'] - b.get('prompt', 0)} "
                         f"(cached {t['cached'] - b.get('cached', 0)}), out {t['completion'] - b.get('completion', 0)}, "
                         f"${t['cost'] - b.get('cost', 0.0):.4f}")
        total = sum(t["cost"] for t in self.totals.values())
        return "; ".join(parts) + f" | session ${total:.4f}" if parts else f"no LLM calls | session ${total:.4f}"

    def snapshot_totals(self) -> dict[str, dict]:
        return json.loads(json.dumps(self.totals))


def _note(text: str) -> None:
    print(f"  \033[2m[{text}]\033[0m", file=sys.stderr)


def _extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("no JSON object in the reply")
        return json.loads(m.group(0))
