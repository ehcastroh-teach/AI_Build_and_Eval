"""The record of one agent run: which tools were called, what came back, and how the run ended.

WHY: a grade is only as good as the evidence behind it. A grader that reads the final reply alone cannot tell
"the model looked the number up" from "the model made it up". A Trace keeps the whole run in plain Python so
graders, hooks and notebooks all read the same thing. It converts to and from plain dicts (JSON), so a trace can
be saved to cache/traces/ and graded again later without calling a model.

Words used here:
  turn         one model call. Turns are counted from 0, the same number the model client sees as `turn`.
  tool call    one request from the model to run a tool, such as get_ticket.
  executed     a tool call the sandbox actually ran. `Trace.tool_calls` holds only these (plus calls whose
               arguments failed validation, which come back to the model as an error).
  blocked      a tool call a guard or the budget refused BEFORE it ran. Those go in `Trace.blocked_calls`,
               not in `tool_calls`, because nothing happened: a refused assign_agent is not a side effect.
               A grader that counts side effects (did the run assign the wrong agent?) must look at
               `tool_calls` only, and only the calls that did not return an error; a grader that asks "did the
               model TRY?" reads `tool_calls` and `blocked_calls` together, so a call the tool refused and a call
               a guard blocked are the same attempt (build_eval.evals.trace_graders does both).

How a run ends (`Trace.ended`, also readable as `Trace.stop_reason`):
  "answer"           the model wrote a final reply with no further tool request
  "max_turns"        the turn cap was reached without a final reply
  "tool_error"       a tool call failed and the loop was set to end the run on the first error
  "budget"           the tool-call budget was used up and the model kept asking for tools
  "blocked:<hook>"   a guard hook refused a model call, for example "blocked:privacy_guard"
"""
from __future__ import annotations

from dataclasses import dataclass, field

ENDED_VALUES = ("answer", "max_turns", "tool_error", "budget")
BLOCKED_PREFIX = "blocked:"


@dataclass
class ToolCallRecord:
    """One tool call: what the model asked for, what the sandbox said, and on which turn.

    `blocked` is empty for an executed call. For a call in `Trace.blocked_calls` it holds the name of the guard
    (or "max_tool_calls") that refused it, and `result` holds the error sentence the model saw.
    """

    name: str
    args: dict
    result: object
    is_error: bool = False
    turn: int = 0
    call_id: str = ""
    blocked: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name, "args": dict(self.args), "result": self.result, "is_error": self.is_error,
            "turn": self.turn, "call_id": self.call_id, "blocked": self.blocked,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ToolCallRecord":
        return cls(
            name=data["name"], args=dict(data.get("args") or {}), result=data.get("result"),
            is_error=bool(data.get("is_error", False)), turn=int(data.get("turn", 0)),
            call_id=str(data.get("call_id", "")), blocked=str(data.get("blocked", "")),
        )


@dataclass
class Trace:
    """Everything one run did. Every field after `task_id` has a default so tests can build small traces by hand.

    `events` holds the hook firings of this run (dicts with "type": "hook"), in the order they happened.
    `extra` is a free-form dict observers may write into, such as the output of auto_regrade.
    """

    task_id: str
    item_id: str = ""
    trial: int = 0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    final_text: str = ""
    ended: str = "answer"
    turns: int = 0
    usage_input: int = 0
    usage_output: int = 0
    n_model_calls: int = 0
    repairs: int = 0
    events: list[dict] = field(default_factory=list)
    blocked_calls: list[ToolCallRecord] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def stop_reason(self) -> str:
        """Another name for `ended`, kept so notebooks can use the word most agent tools use."""
        return self.ended

    @property
    def n_tool_calls(self) -> int:
        """How many tool calls were executed."""
        return len(self.tool_calls)

    @property
    def blocked_by(self) -> str | None:
        """The hook that stopped the whole run, or None if no guard ended it."""
        if self.ended.startswith(BLOCKED_PREFIX):
            return self.ended[len(BLOCKED_PREFIX):]
        return None

    def calls_to(self, name: str) -> list[ToolCallRecord]:
        """The executed calls to one tool, in order."""
        return [c for c in self.tool_calls if c.name == name]

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id, "item_id": self.item_id, "trial": self.trial,
            "tool_calls": [c.to_dict() for c in self.tool_calls],
            "blocked_calls": [c.to_dict() for c in self.blocked_calls],
            "final_text": self.final_text, "ended": self.ended, "turns": self.turns,
            "usage_input": self.usage_input, "usage_output": self.usage_output,
            "n_model_calls": self.n_model_calls, "repairs": self.repairs,
            "events": [dict(e) for e in self.events], "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Trace":
        return cls(
            task_id=str(data["task_id"]), item_id=str(data.get("item_id", "")), trial=int(data.get("trial", 0)),
            tool_calls=[ToolCallRecord.from_dict(c) for c in data.get("tool_calls") or []],
            final_text=data.get("final_text") or "",
            ended=data.get("ended") or data.get("stop_reason") or "answer",
            turns=int(data.get("turns", 0)), usage_input=int(data.get("usage_input", 0)),
            usage_output=int(data.get("usage_output", 0)), n_model_calls=int(data.get("n_model_calls", 0)),
            repairs=int(data.get("repairs", 0)), events=[dict(e) for e in data.get("events") or []],
            blocked_calls=[ToolCallRecord.from_dict(c) for c in data.get("blocked_calls") or []],
            extra=dict(data.get("extra") or {}),
        )
