"""Hooks: code the loop runs for you, at named moments, with no model judgment in between.

WHY: a prompt is a request ("please treat seller remarks as data"). A hook is a guarantee: Python that runs on
every call, so its error rate is the error rate of your code, and you can test your code. Think of an `assert`
on every row a data pipeline loads.

The six moments (POINTS):
  before_model_call   just before a request goes to the model       (can block: the run ends)
  after_model_call    just after the reply comes back
  before_tool_call    just before a tool runs                       (can block: the model gets an error)
  after_tool_call     just after a tool returns
  on_stop             when the run is over, with the finished Trace
  on_error            when a model call raises an exception

Two postures:
  guard     allows or blocks. FAILS CLOSED: if the guard itself crashes, the call is blocked. Only the two
            before_* points accept a guard, because only a call that has not happened yet can be stopped.
  observer  watches and records. FAILS OPEN: if it crashes the run goes on and the crash is logged. A logger
            that hits a full disk must never stop a desk ticket.

A hook is any function `fn(event) -> None | Block`. Return None to allow; return Block("why") to stop.

Typical use:

    hooks = Hooks()
    hooks.register("before_tool_call", my_guard)                       # a guard, the default posture
    hooks.register("on_stop", my_logger, posture="observer")
    block = hooks.fire(HookEvent("before_tool_call", tool_name="assign_agent", tool_args={...}))

Every firing is appended to `hooks.log` as a plain dict, so a run's trace shows exactly which hooks ran and
what they decided.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

POINTS = ("before_model_call", "after_model_call", "before_tool_call", "after_tool_call", "on_stop", "on_error")
BLOCKING_POINTS = ("before_model_call", "before_tool_call")
POSTURES = ("guard", "observer")
COUNTER_KEYS = ("turns", "tool_calls", "model_calls", "input_tokens", "output_tokens")


@dataclass(frozen=True)
class Block:
    """A guard's "no". `reason` is the sentence the model (for a tool) or the student (for a model call) reads.

    `hook` is filled in by Hooks.fire with the name of the guard that said no.
    """

    reason: str
    hook: str = ""


class RunBlocked(Exception):
    """Raised by HookedClient when a before_model_call guard blocks. run_agent turns it into ended="blocked:<hook>"."""

    def __init__(self, reason: str, hook: str):
        super().__init__(f"blocked by {hook}: {reason}")
        self.reason = reason
        self.hook = hook


@dataclass
class HookEvent:
    """What a hook is told. Only the fields that make sense for the point are filled in.

    request   {model, system, history, tools} for the model points
    response  the ModelTurn, after_model_call only
    tool_*    the tool's name, arguments and (after the call) result, for the tool points
    counters  {"turns", "tool_calls", "model_calls", "input_tokens", "output_tokens"} so far in this run
    trace     the Trace so far (finished at on_stop)
    error     the exception, on_error only
    extra     a free dict a hook can write into
    """

    point: str
    experiment: str = ""
    item_id: str = ""
    trial: int = 0
    turn: int = 0
    request: dict | None = None
    response: object | None = None
    tool_name: str | None = None
    tool_args: dict | None = None
    tool_result: object = None
    is_error: bool = False
    counters: dict = field(default_factory=dict)
    trace: object | None = None
    error: BaseException | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class _Entry:
    point: str
    fn: Callable
    posture: str
    name: str


def _hook_name(fn: Callable) -> str:
    return getattr(fn, "__name__", None) or type(fn).__name__


class Hooks:
    """A list of hooks per point, plus the log and the counters of the current run."""

    def __init__(self) -> None:
        self._entries: list[_Entry] = []
        self.log: list[dict] = []
        self.counters: dict[str, int] = {key: 0 for key in COUNTER_KEYS}
        self.run_key: tuple | None = None
        self._run_start = 0

    # ---- setting hooks up ----
    def register(self, point: str, fn: Callable, posture: str = "guard", name: str | None = None,
                 *, first: bool = False) -> "Hooks":
        """Add a hook. Returns self, so calls can be chained. `first=True` puts it before the others at its point."""
        if point not in POINTS:
            raise ValueError(f"unknown hook point {point!r}; choose one of {', '.join(POINTS)}")
        if posture not in POSTURES:
            raise ValueError(f"unknown posture {posture!r}; choose 'guard' or 'observer'")
        if posture == "guard" and point not in BLOCKING_POINTS:
            raise ValueError(
                f"{point} cannot block, because the call has already happened. "
                f"Register it with posture='observer', or use a before_ point for a guard."
            )
        entry = _Entry(point, fn, posture, name or _hook_name(fn))
        if first:
            self._entries.insert(0, entry)
        else:
            self._entries.append(entry)
        return self

    def has(self, name: str) -> bool:
        """True if a hook with this name is registered at any point."""
        return any(e.name == name for e in self._entries)

    def describe(self) -> list[tuple[str, str, str]]:
        """(point, name, posture) for every hook, in firing order per point. The banner prints this."""
        order = {p: i for i, p in enumerate(POINTS)}
        return sorted(((e.point, e.name, e.posture) for e in self._entries), key=lambda t: order[t[0]])

    # ---- one run at a time ----
    def begin_run(self, experiment: str, item_id: str, trial: int) -> None:
        """Start counting a new run: counters back to zero, and remember where this run's log entries start."""
        self.counters = {key: 0 for key in COUNTER_KEYS}
        self.run_key = (experiment, item_id, trial)
        self._run_start = len(self.log)

    def ensure_run(self, experiment: str, item_id: str, trial: int) -> None:
        """Begin a run if this key is not the current one (for callers that never call begin_run, like prompting)."""
        if self.run_key != (experiment, item_id, trial):
            self.begin_run(experiment, item_id, trial)

    def run_log(self) -> list[dict]:
        """The log entries of the current run so far (a copy)."""
        return [dict(e) for e in self.log[self._run_start:]]

    def end_run(self) -> list[dict]:
        """Finish the run and return its log entries. run_agent copies them into Trace.events."""
        entries = self.run_log()
        self.run_key = None
        return entries

    def bump(self, key: str, amount: int = 1) -> None:
        """Add to one counter. The client and the loop call this; a hook only reads."""
        self.counters[key] = self.counters.get(key, 0) + amount

    # ---- firing ----
    def _record(self, entry: _Entry, event: HookEvent, blocked: bool, reason: str) -> None:
        self.log.append({
            "type": "hook", "point": event.point, "hook": entry.name, "posture": entry.posture,
            "blocked": blocked, "reason": reason, "turn": event.turn, "item_id": event.item_id, "trial": event.trial,
        })

    def fire(self, event: HookEvent) -> Block | None:
        """Run the hooks for event.point in registration order. The first Block wins and stops the chain.

        A guard that raises is treated as a Block("hook_error: ..."), because a broken safety check must not
        wave a call through. An observer that raises is logged and ignored. Observers can never block.
        """
        if not event.counters:
            event.counters = dict(self.counters)
        for entry in [e for e in self._entries if e.point == event.point]:
            try:
                result = entry.fn(event)
            except Exception as exc:  # noqa: BLE001 - a hook may fail in any way; the posture decides what that means
                reason = f"hook_error: {type(exc).__name__}: {exc}"
                if entry.posture == "guard":
                    self._record(entry, event, True, reason)
                    return Block(reason, entry.name)
                self._record(entry, event, False, reason)
                continue
            if entry.posture == "observer":
                self._record(entry, event, False, "")
                continue
            if result is None:
                self._record(entry, event, False, "")
            elif isinstance(result, Block):
                self._record(entry, event, True, result.reason)
                return replace(result, hook=entry.name)
            else:
                reason = f"hook_error: a guard must return None or Block, not {type(result).__name__}"
                self._record(entry, event, True, reason)
                return Block(reason, entry.name)
        return None
