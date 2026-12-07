"""Small data types shared by every model client (replay, live, scripted).

WHY: one model call returns the same ModelTurn no matter where it came from,
so the agent loop and the graders never need to know if the reply was
recorded, scripted or live.

History message format (plain dicts, so they print and hash cleanly):
  {"role": "user", "text": str}
  {"role": "model", "text": str, "function_calls": [{"name","args","call_id"}], "raw_parts": list}
  {"role": "tool", "results": [{"name","call_id","result","is_error"}]}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class LLMCallError(Exception):
    """A model call failed. `retryable` is True for rate limits (429) and server errors (5xx)."""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class FunctionCall:
    """One tool call the model asked for."""

    name: str
    args: dict
    call_id: str

    def to_dict(self) -> dict:
        return {"name": self.name, "args": dict(self.args), "call_id": self.call_id}

    @classmethod
    def from_dict(cls, data: dict) -> "FunctionCall":
        return cls(name=data["name"], args=dict(data.get("args") or {}), call_id=str(data.get("call_id", "")))


@dataclass(frozen=True)
class Usage:
    """Token counts for one call. `thinking` is None when the provider did not report it."""

    input: int = 0
    output: int = 0
    thinking: int | None = None

    def to_dict(self) -> dict:
        return {"input": self.input, "output": self.output, "thinking": self.thinking}

    @classmethod
    def from_dict(cls, data: dict | None) -> "Usage":
        data = data or {}
        return cls(
            input=int(data.get("input") or 0),
            output=int(data.get("output") or 0),
            thinking=None if data.get("thinking") is None else int(data["thinking"]),
        )


@dataclass(frozen=True)
class ModelTurn:
    """One model reply: text, tool calls, and the bookkeeping around them.

    `provenance` is "real" (a live call), "illustrative" (made by a script, not a model)
    or "scripted" (a unit-test stand-in).
    """

    text: str = ""
    function_calls: list[FunctionCall] = field(default_factory=list)
    raw_parts: list = field(default_factory=list)
    finish_reason: str = "STOP"
    usage: Usage = field(default_factory=Usage)
    latency_ms: int | None = None
    model_id: str | None = None
    provenance: str = "scripted"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "function_calls": [fc.to_dict() for fc in self.function_calls],
            "raw_parts": list(self.raw_parts),
            "finish_reason": self.finish_reason,
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency_ms,
            "model_id": self.model_id,
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelTurn":
        return cls(
            text=data.get("text") or "",
            function_calls=[FunctionCall.from_dict(fc) for fc in data.get("function_calls") or []],
            raw_parts=list(data.get("raw_parts") or []),
            finish_reason=data.get("finish_reason") or "STOP",
            usage=Usage.from_dict(data.get("usage")),
            latency_ms=data.get("latency_ms"),
            model_id=data.get("model_id"),
            provenance=data.get("provenance") or "scripted",
        )

    def to_history_message(self) -> dict:
        """The 'model' history entry for this turn, ready to append to a conversation."""
        return {
            "role": "model",
            "text": self.text,
            "function_calls": [fc.to_dict() for fc in self.function_calls],
            "raw_parts": list(self.raw_parts),
        }


class Client(Protocol):
    """Anything that can answer one model call. ReplayClient, LiveClient and ScriptedClient all do."""

    def generate(
        self,
        *,
        experiment: str,
        item_id: str,
        trial: int,
        turn: int,
        model: str,
        system: str,
        history: list[dict],
        tools: list[dict] | None,
        settings: dict | None = None,
    ) -> ModelTurn: ...
