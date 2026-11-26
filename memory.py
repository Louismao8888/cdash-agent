"""Agent memory, implemented in the app (the LLM APIs are stateless; OpenRouter keeps nothing between calls).

Three layers:
1. Session memory: the conversation history we resend each step. When it grows past a budget, old tool
   results are replaced by short stubs (free, no LLM), and if that is not enough the oldest turns are
   summarised by the cheap `summarizer` role and dropped from the history; the summary moves into the
   system prompt.
2. Persistent memory (store.py): incidents with their status/conclusions, human decisions, notes the user
   or the agent asked to remember, and the summary of the previous session. `digest()` puts a short view of
   it in the system prompt, so a new session starts knowing what was already found and decided.
3. Explicit notes: the `remember` / `recall` tools write and search the notes table.
"""

from __future__ import annotations

import json
import os
import time

from store import Store

# Wall-clock limits for summary calls: compaction runs before a question, the session summary when the user quits.
COMPACT_LIMIT_S = float(os.environ.get("AGENT_COMPACT_LIMIT_S", "40"))
SUMMARY_LIMIT_S = float(os.environ.get("AGENT_SUMMARY_LIMIT_S", "20"))

SUMMARY_SYSTEM = (
    "You compress a conversation between a user and a CDash/Albany test-triage assistant into notes for the "
    "assistant's future self. Keep: questions asked, incident/test/build ids, commit ids, PR numbers, numbers "
    "(values, tolerances), conclusions reached, and open questions. Drop pleasantries and raw tool output. "
    "Write at most 250 words of plain bullet points.")


def estimate_tokens(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False, default=str)) for m in messages) // 4


def _user_turn_starts(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m["role"] == "user"]


class SessionMemory:
    def __init__(self, store: Store, router=None, session_id: int | None = None, max_tokens: int = 60000,
                 keep_turns: int = 3, version: str | None = None):
        self.store, self.router, self.session_id = store, router, session_id
        self.version = version
        self.max_tokens, self.keep_turns = max_tokens, keep_turns
        self.summary = ""  # summary of turns dropped from this session's history

    # ---- system-prompt digest ------------------------------------------------------------

    def digest(self, max_incidents: int = 8) -> str:
        lines = []
        prev = self.store.last_session_summary(before_id=self.session_id)
        if prev:
            tag = "written by the summarizer model, unverified"
            if self.version and prev.get("evidence_version") != self.version:
                tag += (f"; STALE: produced with evidence version {prev.get('evidence_version') or 'unknown'}, "
                        f"current is {self.version}")
            lines.append(f"Previous session ({prev['started_at'][:16]} UTC) summary ({tag}). Use it only to know what "
                         f"was discussed; ids, numbers and file counts in it may be wrong, re-check them with tools:\n"
                         f"{prev['summary']}")
        incs = [i for i in self.store.incidents(limit=40) if i["status"] != "dismissed"][:max_incidents]
        if incs:
            lines.append("Known incidents (from earlier scans; status / conclusion):")
            for i in incs:
                c = f" -- {i['conclusion'][:200]}" if i.get("conclusion") else ""
                if c and self.version and i.get("conclusion_version") != self.version:
                    c += " [STALE conclusion: recorded under an older evidence version; re-investigate]"
                lines.append(f"- {i['id']} [{i['status']}] {i['title']}{c}")
        notes = self.store.notes(limit=10)
        if notes:
            lines.append("Notes to remember:")
            lines += [f"- (#{n['id']}, {n['author']}{', ' + n['ref'] if n['ref'] else ''}) {n['text'][:300]}"
                      for n in notes]
        dec = self.store.decisions(limit=5)
        if dec:
            lines.append("Recent human/agent decisions:")
            lines += [f"- {d['at'][:16]} {d['by']}: {d['decision']} {d['incident_id'] or ('action #' + str(d['action_id']))}"
                      f"{': ' + d['reason'][:150] if d['reason'] else ''}" for d in dec]
        if self.summary:
            lines.append(f"Earlier in this session (summarised):\n{self.summary}")
        return "\n".join(lines)

    # ---- compaction ------------------------------------------------------------------------

    def compact(self, messages: list[dict]) -> list[dict]:
        """Return a history that fits the budget. Never splits a tool call from its result."""
        if estimate_tokens(messages) <= self.max_tokens:
            return messages
        starts = _user_turn_starts(messages)
        keep_from = starts[-self.keep_turns] if len(starts) > self.keep_turns else 0
        out = []
        for i, m in enumerate(messages):
            if i < keep_from and m["role"] == "tool" and len(m.get("content") or "") > 300:
                m = {**m, "content": f"[elided {len(m['content'])} chars of an earlier tool result; call the tool "
                                    f"again if you need it]"}
            out.append(m)
        if estimate_tokens(out) <= self.max_tokens or keep_from == 0:
            return out
        old, recent = out[:keep_from], out[keep_from:]
        self.summary = (self.summary + "\n" if self.summary else "") + self._summarize(old)
        return recent

    def _summarize(self, messages: list[dict], limit_s: float = COMPACT_LIMIT_S) -> str:
        transcript = []
        for m in messages:
            if m["role"] == "user":
                transcript.append(f"USER: {m['content']}")
            elif m["role"] == "assistant":
                if m.get("content"):
                    transcript.append(f"ASSISTANT: {m['content']}")
                for tc in m.get("tool_calls", []):
                    transcript.append(f"TOOL CALL: {tc['function']['name']}({tc['function'].get('arguments', '')[:200]})")
            elif m["role"] == "tool":
                transcript.append(f"TOOL RESULT: {(m.get('content') or '')[:600]}")
        text = "\n".join(transcript)[-40000:]
        if self.router is None:
            return "(earlier turns dropped: " + "; ".join(t[:120] for t in transcript if t.startswith("USER"))[:1500] + ")"
        try:
            res = self.router.chat("summarizer", [{"role": "system", "content": SUMMARY_SYSTEM},
                                                  {"role": "user", "content": text}],
                                   deadline=time.monotonic() + limit_s)
            return (res.text or "").strip()
        except Exception as exc:  # summarisation must never break the session
            return f"(earlier turns dropped; summary failed: {type(exc).__name__})"

    def end_session(self, messages: list[dict]) -> str | None:
        """Summarise the whole session into the store so the next session can see it."""
        if self.session_id is None or not any(m["role"] == "user" for m in messages):
            return None
        summary = self._summarize(messages, SUMMARY_LIMIT_S)
        if self.summary:
            summary = self.summary + "\n" + summary
        self.store.save_session_summary(self.session_id, summary, self.version)
        return summary
