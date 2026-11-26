"""LLM access by role, through OpenAI-compatible APIs: OpenRouter and the Stanford AI API Gateway.

Roles
    orchestrator  the REPL session: multi-turn conversation with tools. Its "memory" is the history we
                  send (with prompt caching and compaction, see memory.py) plus a digest of the store.
    subcall       stateless, cheap: [system, user] in, JSON out, no tools, no history
                  (e.g. classify an unrecognised failure, judge one PR against one failure).
    summarizer    stateless, cheap: compacts old conversation turns into a summary.
Everything deterministic (detection, parsing, commit ranges, PR lookup) never calls a model.

Profiles pick a model per role. "free" is the default (no credits used); "paid" and "opus" use OpenRouter
credits, "stanford" uses the Stanford gateway. All paid models are capped per session and per day (costs are
persisted in the store). The user can switch a role's model during a session (ModelRouter.set_model); the
model itself never can.

Providers
    openrouter  ids like "anthropic/claude-sonnet-5.5" or "...:free"; reports the cost of each call.
    stanford    ids like "claude-opus-5-5" (no vendor prefix); reports tokens only, so the cost is estimated
                from STANFORD_PRICES (unknown models use a deliberately high default price).
A model reference in user input is "provider:id" (e.g. "stanford:gpt-5.5"); a bare id is guessed by its shape.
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
STANFORD_BASE_URL = "https://aiapi-prod.stanford.edu/v1"

# provider -> (base URL, environment variable holding the key, display name)
PROVIDERS: dict[str, tuple[str, str, str]] = {
    "openrouter": (OPENROUTER_BASE_URL, "OPENROUTER_API_KEY", "OpenRouter"),
    "stanford": (STANFORD_BASE_URL, "STANFORD_AI_API_KEY", "Stanford AI API Gateway"),
}

# Estimated USD per million tokens (input, output) for Stanford gateway models, which report no cost.
# Exact ids first, then the Claude family prefixes. List-price estimates, used only for the budget cap.
STANFORD_PRICES: dict[str, tuple[float, float]] = {
    "gpt-5-mini": (0.25, 2.0), "gpt-5.4-mini": (0.25, 2.0), "gpt-4.omini": (0.15, 0.6),
    "gpt-5": (1.25, 10.0), "gpt-4.1": (2.0, 8.0), "gpt-4o": (2.5, 10.0),
    "gemini-2.5-flash-lite": (0.1, 0.4), "gemini-2.5-flash": (0.3, 2.5), "gemini-2.5-pro": (1.25, 10.0),
    "DeepSeek-V3.2": (0.3, 1.2),
}
CLAUDE_FAMILY_PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku": (1.0, 5.0), "claude-sonnet": (3.0, 15.0), "claude-4-5-sonnet": (3.0, 15.0),
    "claude-opus": (5.0, 25.0),
}
UNKNOWN_PRICE = (5.0, 25.0)   # on purpose Opus-level, so an unknown model hits the budget early rather than late

# Shown by /model and in the GUI picker; any other id can still be typed.
MODEL_CHOICES: list[str] = [
    "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter:nvidia/nemotron-3.5-super-vl:free",
    "stanford:claude-haiku-4-5",
    "stanford:claude-sonnet-5",
    "stanford:claude-opus-5-5",
    "stanford:gpt-5-mini",
    "stanford:gpt-5.5",
    "stanford:gemini-3.7-flash",
    "stanford:gemini-2.5-pro",
    "openrouter:anthropic/claude-sonnet-5.5",
    "openrouter:anthropic/claude-opus-5.5",
]


@dataclass
class ModelSpec:
    id: str
    fallbacks: list[str] = field(default_factory=list)
    max_tokens: int = 16000
    effort: str | None = "medium"
    json_mode: str = "prompt"   # "json_schema" when the model supports structured outputs, else "prompt"
    free: bool = False
    provider: str = "openrouter"

    @property
    def ref(self) -> str:
        return f"{self.provider}:{self.id}"

    @property
    def cache_control(self) -> bool:
        # Anthropic and Gemini need explicit breakpoints; OpenAI/DeepSeek/etc. cache automatically.
        if self.provider == "stanford":
            return self.id.startswith("claude")
        return self.id.startswith(("anthropic/", "google/gemini"))


def stanford_cost(model: str, usage: dict) -> float:
    """Estimated cost of one Stanford gateway call (cached input billed at 10%, cache writes at 125%)."""
    family = next((p for k, p in CLAUDE_FAMILY_PRICES.items() if model.startswith(k)), None)
    p_in, p_out = STANFORD_PRICES.get(model) or family or UNKNOWN_PRICE
    cached, written = usage.get("cached", 0), usage.get("cache_write", 0)
    fresh = max(usage.get("prompt", 0) - cached - written, 0)
    return (fresh * p_in + cached * p_in * 0.1 + written * p_in * 1.25 + usage.get("completion", 0) * p_out) / 1e6


def parse_model_ref(ref: str, effort: str | None = None) -> ModelSpec:
    """'stanford:gpt-5.5', 'openrouter:anthropic/claude-opus-5.5' or a bare id -> an orchestrator ModelSpec."""
    ref = ref.strip()
    provider, sep, rest = ref.partition(":")
    if sep and provider in PROVIDERS:
        mid = rest
    else:
        provider, mid = ("openrouter" if "/" in ref or ref.endswith(":free") else "stanford"), ref
    if not mid:
        raise ValueError(f"empty model id in {ref!r}")
    free = provider == "openrouter" and mid.endswith(":free")
    # Stanford: no reasoning effort unless asked (for Claude it turns on extended thinking, which costs more).
    default_effort = "medium" if provider == "openrouter" else None
    return ModelSpec(mid, provider=provider, free=free, effort=effort or default_effort)


FREE_ORCH = ModelSpec("nvidia/nemotron-3-ultra-550b-a55b:free",
                      ["nvidia/nemotron-3.5-super-vl:free", "nvidia/nemotron-3.5-lightning:free"], free=True)
FREE_SUB = ModelSpec("nvidia/nemotron-3.5-super-vl:free", ["google/gemma-4-31b-it:free"], max_tokens=4000,
                     effort="low", json_mode="json_schema", free=True)
SONNET = ModelSpec("anthropic/claude-sonnet-5.5", max_tokens=16000)
OPUS = ModelSpec("anthropic/claude-opus-5.5", max_tokens=16000)
HAIKU = ModelSpec("anthropic/claude-haiku-4.5", max_tokens=4000, effort="low", json_mode="json_schema")
SU_SONNET = ModelSpec("claude-sonnet-5", provider="stanford", effort=None)
SU_HAIKU = ModelSpec("claude-haiku-4-5", provider="stanford", max_tokens=4000, effort=None)

PROFILES: dict[str, dict[str, ModelSpec]] = {
    "free": {"orchestrator": FREE_ORCH, "subcall": FREE_SUB, "summarizer": FREE_SUB},
    "paid": {"orchestrator": SONNET, "subcall": HAIKU, "summarizer": HAIKU},
    "opus": {"orchestrator": OPUS, "subcall": HAIKU, "summarizer": HAIKU},
    "stanford": {"orchestrator": SU_SONNET, "subcall": SU_HAIKU, "summarizer": SU_HAIKU},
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


class MissingKey(RuntimeError):
    pass


def provider_key(provider: str) -> str | None:
    return os.environ.get(PROVIDERS[provider][1]) or None


class LLMClient:
    """Thin wrapper over the OpenAI SDK pointed at one provider. Tests inject a fake with the same `chat`."""

    def __init__(self, api_key: str | None = None, base_url: str = OPENROUTER_BASE_URL):
        from openai import OpenAI

        # The SDK default (600 s, 2 retries) lets one stuck free-model request hang for ~30 minutes. Retries
        # (timeouts, empty responses, 429) are done by ModelRouter, within the question's deadline.
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENROUTER_API_KEY"), base_url=base_url,
                             timeout=LLM_TIMEOUT_S, max_retries=0)

    @classmethod
    def for_provider(cls, provider: str) -> "LLMClient":
        base_url, env, name = PROVIDERS[provider]
        key = provider_key(provider)
        if not key:
            raise MissingKey(f"{name} needs {env} (put it in .env)")
        return cls(api_key=key, base_url=base_url)

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self.client.models.list())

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
        # Keep only the standard fields: providers add extras (index, caller) that others may reject when the
        # user switches models mid-conversation.
        calls = [{"id": tc.id, "type": "function",
                  "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                 for tc in (msg.tool_calls or [])]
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
        self._client = client          # injected (tests): used for every provider
        self._clients: dict[str, LLMClient] = {}
        self.store, self.session_id = store, session_id
        self.session_budget = session_budget if session_budget is not None else float(
            os.environ.get("AGENT_SESSION_BUDGET_USD", "2"))
        self.daily_budget = daily_budget if daily_budget is not None else float(
            os.environ.get("AGENT_DAILY_BUDGET_USD", "5"))
        self.last_model: str | None = None
        self.last_provider: str | None = None
        self.question: str | None = None   # tag of the question being answered (set by Agent.ask), for cost reports
        self.totals: dict[str, dict] = {}
        self.failures: dict[str, int] = {}   # consecutive empty responses / timeouts per model
        self._sleep = time.sleep

    def client_for(self, provider: str) -> LLMClient:
        if self._client is not None:
            return self._client
        if provider not in self._clients:
            self._clients[provider] = LLMClient.for_provider(provider)
        return self._clients[provider]

    @property
    def client(self) -> LLMClient:
        return self.client_for("openrouter")

    def spec(self, role: str) -> ModelSpec:
        return self.specs[role]

    def set_model(self, role: str, spec: ModelSpec) -> ModelSpec:
        """Switch one role to another model (the caller asks the user first). Returns the previous spec."""
        if role not in self.specs:
            raise ValueError(f"unknown role {role!r}; choose from {', '.join(self.specs)}")
        if self._client is None and not provider_key(spec.provider):
            _, env, name = PROVIDERS[spec.provider]
            raise MissingKey(f"{name} needs {env} (put it in .env)")
        old, self.specs[role] = self.specs[role], spec
        return old

    def budget_line(self) -> str:
        return f"${self.session_budget:.2f} per session, ${self.daily_budget:.2f} per UTC day"

    def _request(self, spec: ModelSpec, messages: list[dict]) -> tuple[list[dict], dict]:
        """Provider-specific request options: OpenRouter takes fallbacks and `reasoning`; Stanford takes
        `reasoning_effort` and no fallbacks, and must not see OpenRouter's reasoning blocks."""
        extra: dict = {}
        if spec.provider == "openrouter":
            if spec.effort:
                extra["reasoning"] = {"effort": spec.effort}
            fallbacks = [m for m in spec.fallbacks if m != spec.id]
            if fallbacks:
                extra["models"] = fallbacks
        else:
            if spec.effort:
                extra["reasoning_effort"] = spec.effort
            messages = [{k: v for k, v in m.items() if k != "reasoning_details"} for m in messages]
        if spec.cache_control:
            messages = _with_cache_control(messages)
        return messages, extra

    def _priced(self, spec: ModelSpec, usage: dict) -> dict:
        if spec.provider == "stanford" and not usage.get("cost"):
            usage = {**usage, "cost": stanford_cost(spec.id, usage), "estimated": True}
        return usage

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

    def _record(self, role: str, model: str | None, usage: dict, provider: str = "openrouter") -> None:
        t = self.totals.setdefault(role, {"calls": 0, "prompt": 0, "completion": 0, "cached": 0, "cost": 0.0})
        t["calls"] += 1
        for k in ("prompt", "completion", "cached"):
            t[k] += usage.get(k, 0)
        t["cost"] += usage.get("cost", 0.0)
        t["estimated"] = t.get("estimated", False) or bool(usage.get("estimated"))
        if self.store is not None:
            self.store.record_usage(self.session_id, role, model or "?", usage, provider=provider,
                                    question=self.question)

    def chat(self, role: str, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: str | None = None, deadline: float | None = None) -> ChatResult:
        """`deadline` is a time.monotonic() value; the call (with its retries) does not run past it."""
        spec = self.spec(role)
        self._check_budget(spec)
        msgs, extra = self._request(spec, messages)
        res = self._chat_retry(spec, msgs, extra, deadline, tools=tools, tool_choice=tool_choice)
        res.usage = self._priced(spec, res.usage)
        self.last_model = res.model or spec.id
        self.last_provider = spec.provider
        self._record(role, self.last_model, res.usage, spec.provider)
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
            if rest and spec.provider == "openrouter":   # only OpenRouter takes a fallback list
                body["models"] = rest
            try:
                res = self.client_for(spec.provider).chat(model, messages, max_tokens=spec.max_tokens,
                                                          extra_body=body, timeout_s=limit, **kw)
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
        _, extra = self._request(spec, [])
        last_err = None
        for _ in range(retries + 1):
            res = self._chat_retry(spec, messages, extra, None, response_format=response_format)
            self._record(role, res.model or spec.id, self._priced(spec, res.usage), spec.provider)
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
        est = " (Stanford costs estimated)" if any(t.get("estimated") for t in self.totals.values()) else ""
        return ("; ".join(parts) + f" | session ${total:.4f}{est}") if parts else f"no LLM calls | session ${total:.4f}{est}"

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
