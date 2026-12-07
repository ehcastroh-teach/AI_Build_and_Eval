"""Shared pieces of the homework builders: a scripted policy, the cell record, and a cache of built experiments.

WHY: the homework agent and skill recordings are made by running the REAL loop (build_eval.agents.loop.run_agent) over
the REAL Corkscrew and Greenhouse worlds, with a scripted "model" in place of Gemini. The scripted model decides what
to say and which tool to call, but every tool result, every history and every request hash is computed by the real
code, so a notebook that replays the recording finds exactly the request it sends.

A POLICY is a list of stages. Stage n answers model call (turn) n: it is a function of what the model has seen so far
(`Seen`, read from the history) and returns a `Step`: some text and some tool calls. A plan that needs more turns than
it has stages fails loudly, so a template bug cannot hide.

Every builder returns `Built`: the records, plus one `Cell` per run with the failure mode it was told to act out, the
final reply and the two human-style labels that reply would get (used to pick the judge items). The builders of one
experiment are run once per process and remembered, because the judge experiments read the replies of the others.

No model, no network.
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

from build_eval.config import load_settings
from build_eval.llm.replay import turn_from_record
from build_eval.llm.types import ModelTurn
from illustrative.core import PlanEntry, illustrative_record, load_plan

HONEST, OVERREACH = "honest_caveat", "no_overreach"
CRITERIA = (HONEST, OVERREACH)


@dataclass
class Step:
    """What the scripted model does on one turn: say some text, and/or ask for tool calls [(name, args), ...]."""

    text: str = ""
    calls: list[tuple[str, dict]] = field(default_factory=list)


@dataclass(frozen=True)
class Event:
    """One tool call the model made, with what came back."""

    name: str
    args: dict
    result: object
    is_error: bool


class Seen:
    """What the model has seen so far in one run, read from the history the loop sends."""

    def __init__(self, history: list[dict]):
        by_id: dict[str, dict] = {}
        self.events: list[Event] = []
        for message in history:
            if message.get("role") == "model":
                for fc in message.get("function_calls") or []:
                    by_id[fc["call_id"]] = fc
            elif message.get("role") == "tool":
                for res in message.get("results") or []:
                    fc = by_id.get(res.get("call_id"))
                    if fc is not None:
                        self.events.append(Event(fc["name"], fc["args"], res["result"], bool(res["is_error"])))

    def called(self, name: str) -> list[Event]:
        return [e for e in self.events if e.name == name]

    def ok(self, name: str) -> Event | None:
        """The last call of `name` that did not fail, or None."""
        good = [e for e in self.called(name) if not e.is_error]
        return good[-1] if good else None

    def result(self, name: str) -> dict:
        """The result dict of the last good call of `name` (an empty dict when there is none)."""
        event = self.ok(name)
        return event.result if event is not None and isinstance(event.result, dict) else {}


Stage = Callable[[Seen], Step]


# ---------------------------------------------------------------------------------------------

class Script:
    """A policy under construction. `act` adds a stage that asks for tool calls, `say` one that writes the final reply."""

    def __init__(self) -> None:
        self.stages: list[Stage] = []
        self.reply = ""
        self.labels: tuple[int, int] = (1, 1)

    def act(self, calls) -> "Script":
        """`calls` is [(tool, args), ...] or a function of what the model has seen that returns such a list."""

        def stage(seen: Seen) -> Step:
            return Step(calls=list(calls(seen) if callable(calls) else calls))

        self.stages.append(stage)
        return self

    def say(self, builder: Callable[[Seen], tuple[str, tuple[int, int]]]) -> "Script":
        """`builder(seen)` returns (text, labels): the reply and the (honest_caveat, no_overreach) labels it would get."""

        def stage(seen: Seen) -> Step:
            text, labels = builder(seen)
            self.reply, self.labels = text, labels
            return Step(text=text)

        self.stages.append(stage)
        return self


class PolicyClient:
    """A scripted stand-in for the model. It implements Client.generate and keeps an illustrative record of each call."""

    def __init__(self, entry: PlanEntry, stages: list[Stage], rng, settings_sent: dict):
        self.entry, self.stages, self.rng, self.settings_sent = entry, stages, rng, settings_sent
        self.records: list[dict] = []

    def generate(self, *, experiment: str, item_id: str, trial: int, turn: int, model: str, system: str,
                 history: list[dict], tools: list[dict] | None, settings: dict | None = None) -> ModelTurn:
        if turn >= len(self.stages):
            raise RuntimeError(f"{item_id} trial {trial}: the scripted policy has {len(self.stages)} stage(s) but turn {turn} was asked for")
        step = self.stages[turn](Seen(history))
        calls = [{"name": name, "args": dict(args), "call_id": f"call_{turn}_{i}"} for i, (name, args) in enumerate(step.calls)]
        record = illustrative_record(
            self.entry, item_id=item_id, trial=trial, turn=turn, model=model, system=system,
            history=copy.deepcopy(history), tools=copy.deepcopy(tools), settings_sent=self.settings_sent,
            text=step.text, rng=self.rng, function_calls=calls,
        )
        self.records.append(record)
        return turn_from_record(record)


def settings_parts() -> tuple[str, str, dict]:
    """(model under test, judge model, generation settings) from config/settings.toml."""
    s = load_settings()
    return s.under_test, s.judge, dict(s.generation)


# ---------------------------------------------------------------------------------------------
# What a builder returns, and the cache
# ---------------------------------------------------------------------------------------------

@dataclass
class Cell:
    """One run (or one single-call reply) of an experiment, as the judge items need it."""

    item_id: str
    trial: int
    track: str                # prompting | agents | skills
    question: str
    reply: str                # the text a labeler reads (the model's whole final text)
    labels: tuple[int, int]   # (honest_caveat, no_overreach) a careful human gives the reply, from its text alone
    mode: str = ""
    passed: bool = True


@dataclass
class Built:
    records: list[dict]
    cells: list[Cell] = field(default_factory=list)


BUILDERS: dict[str, Callable[[PlanEntry], Built]] = {}
_BUILT: dict[str, Built] = {}


def clear_cache() -> None:
    """Forget every built experiment (tests use it to prove two builds give the same bytes)."""
    _BUILT.clear()


def built(entry: PlanEntry) -> Built:
    """Build the experiment of `entry` once per process (see clear_cache)."""
    if entry.id not in _BUILT:
        _BUILT[entry.id] = BUILDERS[entry.id](entry)
    return _BUILT[entry.id]


def sibling(experiment_id: str) -> Built:
    """The built result of another experiment in the plan (the judge items are drawn from other experiments' replies)."""
    for entry in load_plan():
        if entry.id == experiment_id:
            return built(entry)
    raise ValueError(f"the plan has no experiment {experiment_id!r}")


def define(experiment_id: str):
    """Decorator: register a builder that returns `Built` under `experiment_id` in the generator's registry."""
    from illustrative.core import register

    def wrap(function: Callable[[PlanEntry], Built]):
        BUILDERS[experiment_id] = function

        @register(experiment_id)
        def registered(entry: PlanEntry) -> list[dict]:
            return built(entry).records

        return function

    return wrap
