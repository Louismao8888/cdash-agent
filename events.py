"""Events the agent emits while it answers one question (Agent.ask(on_event=...)).

Front ends (the REPL in agent.py, the GUI in gui.py) render these instead of parsing the model's text:
tool calls and their structured results come from deterministic code, and the final answer comes from the
model's final_answer tool call when it makes one (plain text otherwise).

    ToolStart   a tool call is about to run
    ToolResult  its result: `text` is what the model sees, `display` is structured data for a GUI card
    Notice      something the user should know about the loop (e.g. code mode rejected an answer)
    Answer      the final answer; always the last event of a question
"""

from __future__ import annotations

from typing import Any, Literal, Union

from pydantic import BaseModel


class ToolStart(BaseModel):
    type: Literal["tool_start"] = "tool_start"
    call_id: str
    name: str
    args: dict[str, Any]


class ToolResult(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    name: str
    text: str
    display: dict[str, Any] | None = None   # {"kind": "diff" | "investigation" | "incident" | ...}; None: show text
    repeated: bool = False                   # the model repeated an earlier call; it was not run again
    error: bool = False


class Notice(BaseModel):
    type: Literal["notice"] = "notice"
    text: str
    level: Literal["info", "warning"] = "info"


class FinalAnswer(BaseModel):
    """Arguments of the final_answer tool (see tools_triage.final_answer for the field descriptions)."""
    answer: str
    summary: str | None = None
    cause: str | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    incident_id: str | None = None
    evidence: list[str] | None = None
    human_decision: str | None = None


class Answer(BaseModel):
    type: Literal["answer"] = "answer"
    text: str                                # Markdown from final_answer.answer, or the model's plain text
    final: FinalAnswer | None = None         # None when the model answered with plain text
    recorded: str | None = None              # what final_answer stored (proposed conclusion), if anything
    code_mode: bool = False
    code_reads: list[str] = []               # show_diff calls that returned a diff, "<range> in <repo> <path>"
    code_relevant: bool = True               # an investigated range had code changes (else reading code is optional)
    judgements: list[dict[str, Any]] = []    # sub-call ratings of suspect PRs (investigate(judge=True))

    def as_text(self) -> str:
        """Plain-text form for the REPL and for callers that only want a string."""
        out = self.text or "(no text in response)"
        f = self.final
        if f and (f.cause or f.human_decision):
            if f.cause:
                out += f"\n\n[proposed cause{', confidence ' + f.confidence if f.confidence else ''}] {f.cause}"
            if f.human_decision:
                out += f"\n[for a human to decide] {f.human_decision}"
        if self.recorded:
            out += f"\n[{self.recorded}]"
        if self.code_mode:
            if self.code_reads:
                out += "\n\n[code mode] Code read for this answer: " + "; ".join(self.code_reads)
            elif self.code_relevant:
                out += ("\n\n[code mode] WARNING: the model did not read any code diff; treat the cause as "
                        "inferred from PR descriptions only.")
            else:
                out += ("\n\n[code mode] No code diff read: no investigated range with code changes was "
                        "involved in this question.")
        if self.judgements:
            out += "\n\n[sub-call judgements, cheap model, verify against the evidence]\n" + "\n".join(
                f"- {j['repo']} PR #{j['pr']} {j.get('title') or ''}: "
                + (f"relevance {j['judgement'].get('relevance')}, intended numerical change "
                   f"{j['judgement'].get('intended_numerical_change')}; {j['judgement'].get('mechanism', '')}"
                   if "error" not in j["judgement"] else f"failed ({j['judgement']['error']})")
                for j in self.judgements)
        return out


Event = Union[ToolStart, ToolResult, Notice, Answer]
