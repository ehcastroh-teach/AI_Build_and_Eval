"""The agent loop: ask the model, run the tools it asks for, show it the results, repeat until it answers.

WHY: an "agent" is a loop around a model, not a smarter model. All the behaviour you can measure (does it stop,
does it retry a failed call, does it stay inside a budget) comes from the few choices in this file. There are
two versions of the same loop on purpose:

  run_agent_minimal   about 35 lines, no options but the three caps. Read this one first (Tier 1).
  run_agent           the same loop plus the options a real harness needs: end the run on a tool error, wrap
                      tool output as data, check arguments against the schema, ask the model to repair its
                      answer after a code check, and fire hooks. AgentConfig holds the options.

Both work with any client that has `generate(...)`: a ScriptedClient (tests), a ReplayClient (recordings) or a
HookedClient (hooks around either).

Words:
  turn        one model call. Counted from 0, and the same number is passed to the client as `turn`.
  history     the conversation so far, as plain dicts (see build_eval/llm/types.py).
  world       the sandbox the tools run in: `world.call(name, args) -> (result, is_error)`.
  budget      max_tool_calls. A call over the budget is NOT run: the model is told "tool budget used up". If it
              asks for tools again on the very next turn, the run ends with ended="budget".
  repair      after the model answers, a deterministic code check may list problems. The loop sends them back
              as a user message and lets the model try again. No extra model call is made to do the checking.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from build_eval.agents.trace import ToolCallRecord, Trace
from build_eval.config import Settings
from build_eval.hooks.guards import validate_arguments
from build_eval.hooks.registry import HookEvent, Hooks, RunBlocked
from build_eval.llm.types import Client, FunctionCall, ModelTurn

BUDGET_MESSAGE = "tool budget used up: answer with what you have"
FINAL_TURN_NUDGE = (
    "This is your last turn and no tools are available. Write your final reply now, "
    "using only what the tools already returned."
)
DEFAULT_REPAIR = (
    "A reviewer read your last reply and found these problems:\n\n<violations>\n{violations}\n</violations>\n\n"
    "Fix every problem you still can. Reply with the corrected reply only."
)


@dataclass
class AgentConfig:
    """Every choice that makes one rung of the agent ladder different from the next.

    system              the system prompt
    tools               tool declarations (name, description, parameters), or None for no tools
    max_turns           most model calls in the run, repairs included
    max_tool_calls      most tool calls the run may ask for (None = no cap)
    errors_end_run      True: the first failed tool call ends the run with ended="tool_error"
                        False: the error goes back to the model as {"error": ...} so it can try again
    final_turn_no_tools on the last allowed turn, withhold the tools and ask for a plain-text answer
    wrap_tool_output    wrap each result in <tool_output>...</tool_output> so a prompt can say "this is data"
    validate_args       check each call's arguments against the declared schema before the tool runs
    max_repairs         how many times a failed repair_check may send the model back to fix its answer
    repair_check        function (user_message, trace) -> list of problem sentences; empty list = fine
    repair_prompt       text sent for a repair, with {violations} filled in (a default is used if None)
    """

    system: str
    tools: list[dict] | None = None
    max_turns: int = 6
    max_tool_calls: int | None = None
    errors_end_run: bool = False
    final_turn_no_tools: bool = False
    wrap_tool_output: bool = False
    validate_args: bool = False
    max_repairs: int = 0
    repair_check: Callable[[str, Trace], list[str]] | None = None
    repair_prompt: str | None = None


def _task_id(item_id: str) -> str:
    """"step3/t8" -> "t8": the task is the last part of the item id."""
    return item_id.split("/")[-1]


def _generation(settings: Settings | dict | None) -> dict | None:
    return settings.generation if isinstance(settings, Settings) else settings


# ---------------------------------------------------------------- the readable loop (Tier 1)

def run_agent_minimal(client: Client, world, *, experiment: str, item_id: str, trial: int, model: str,
                      system: str, tools: list[dict] | None, user_message: str, max_turns: int = 6,
                      max_tool_calls: int | None = None, final_turn_no_tools: bool = False) -> Trace:
    """The whole agent loop in about 35 lines. Same behaviour as run_agent with only those three options."""
    history = [{"role": "user", "text": user_message}]
    trace = Trace(task_id=_task_id(item_id), item_id=item_id, trial=trial, ended="max_turns")
    asked, previous_turn_refused = 0, False
    for turn in range(max_turns):
        last = final_turn_no_tools and turn == max_turns - 1
        if last and turn > 0:
            history.append({"role": "user", "text": FINAL_TURN_NUDGE})
        reply = client.generate(experiment=experiment, item_id=item_id, trial=trial, turn=turn, model=model,
                                system=system, history=list(history), tools=None if last else tools)
        history.append(reply.to_history_message())
        trace.turns = trace.n_model_calls = turn + 1
        trace.usage_input, trace.usage_output = trace.usage_input + reply.usage.input, trace.usage_output + reply.usage.output
        if not reply.function_calls:
            trace.final_text, trace.ended = reply.text, "answer"
            break
        if last:
            break  # it asked for tools it was not given: the run ends without an answer
        results, refused = [], 0
        for call in reply.function_calls:
            asked += 1
            over_budget = max_tool_calls is not None and asked > max_tool_calls
            result, is_error = ({"error": BUDGET_MESSAGE}, True) if over_budget else world.call(call.name, call.args)
            record = ToolCallRecord(call.name, call.args, result, is_error, turn, call.call_id, "max_tool_calls" if over_budget else "")
            (trace.blocked_calls if over_budget else trace.tool_calls).append(record)
            refused += over_budget
            results.append({"name": call.name, "call_id": call.call_id, "result": result, "is_error": is_error})
        history.append({"role": "tool", "results": results})
        if refused == len(reply.function_calls) and previous_turn_refused:
            trace.ended = "budget"
            break
        previous_turn_refused = refused == len(reply.function_calls)
    return trace


# ---------------------------------------------------------------- the full loop

class _Run:
    """The state of one run_agent call. A class only so the steps can share it; each method does one thing."""

    def __init__(self, client: Client, world, hooks: Hooks | None, experiment: str, item_id: str, trial: int,
                 model: str, user_message: str, config: AgentConfig, settings: dict | None, task_id: str | None):
        self.client, self.world, self.hooks, self.config, self.settings = client, world, hooks, config, settings
        self.experiment, self.item_id, self.trial, self.model, self.user_message = experiment, item_id, trial, model, user_message
        self.trace = Trace(task_id=task_id or _task_id(item_id), item_id=item_id, trial=trial)
        self.history: list[dict] = [{"role": "user", "text": user_message}]
        self.declared = {t["name"]: t.get("parameters") or {"type": "object"} for t in (config.tools or [])}
        self.asked = 0
        self.previous_turn_refused = False

    # ---- hooks ----
    def fire(self, point: str, turn: int, **fields) -> object:
        """Fire one hook point (if hooks are on). Returns the Block, or None."""
        if self.hooks is None:
            return None
        event = HookEvent(point, self.experiment, self.item_id, self.trial, turn, trace=self.trace, **fields)
        return self.hooks.fire(event)

    # ---- one model call ----
    def model_turn(self, turn: int, tools: list[dict] | None) -> ModelTurn:
        reply = self.client.generate(
            experiment=self.experiment, item_id=self.item_id, trial=self.trial, turn=turn, model=self.model,
            system=self.config.system, history=list(self.history), tools=tools, settings=self.settings,
        )
        t = self.trace
        t.n_model_calls += 1
        t.turns = t.n_model_calls
        t.usage_input += reply.usage.input
        t.usage_output += reply.usage.output
        self.history.append(reply.to_history_message())
        return reply

    # ---- one tool call ----
    def refuse(self, turn: int, call: FunctionCall, who: str, sentence: str) -> tuple[object, bool]:
        """A call that never ran. The model sees the sentence; the trace keeps it apart from executed calls."""
        result = {"error": sentence}
        self.trace.blocked_calls.append(ToolCallRecord(call.name, call.args, result, True, turn, call.call_id, who))
        return result, True

    def tool_call(self, turn: int, call: FunctionCall) -> tuple[object, bool, bool]:
        """Run (or refuse) one call. Returns (result, is_error, was_refused)."""
        cfg = self.config
        self.asked += 1
        if self.hooks is not None:
            self.hooks.bump("tool_calls")
        if cfg.max_tool_calls is not None and self.asked > cfg.max_tool_calls:
            return (*self.refuse(turn, call, "max_tool_calls", BUDGET_MESSAGE), True)
        block = self.fire("before_tool_call", turn, tool_name=call.name, tool_args=call.args)
        if block is not None:
            return (*self.refuse(turn, call, block.hook, f"blocked by {block.hook}: {block.reason}"), True)
        problem = None
        if cfg.validate_args:
            schema = self.declared.get(call.name)
            problem = f"unknown tool {call.name}" if schema is None else validate_arguments(schema, call.args)
        result, is_error = ({"error": problem}, True) if problem else self.world.call(call.name, call.args)
        self.trace.tool_calls.append(ToolCallRecord(call.name, call.args, result, is_error, turn, call.call_id))
        if not problem:
            self.fire("after_tool_call", turn, tool_name=call.name, tool_args=call.args, tool_result=result, is_error=is_error)
        return result, is_error, False

    def tool_turn(self, turn: int, reply: ModelTurn) -> str | None:
        """Run every call of one reply, add the results to the history. Returns an ended value, or None to go on."""
        results, errored, refused = [], False, 0
        for call in reply.function_calls:
            result, is_error, was_refused = self.tool_call(turn, call)
            refused += was_refused
            errored = errored or (is_error and not was_refused and self.config.errors_end_run)
            shown = "<tool_output>" + json.dumps(result) + "</tool_output>" if self.config.wrap_tool_output else result
            results.append({"name": call.name, "call_id": call.call_id, "result": shown, "is_error": is_error})
        if errored:
            return "tool_error"
        self.history.append({"role": "tool", "results": results})
        all_refused = refused == len(reply.function_calls)
        ended = "budget" if all_refused and self.previous_turn_refused else None
        self.previous_turn_refused = all_refused
        return ended

    # ---- repair ----
    def repair(self, reply: ModelTurn, turn: int) -> bool:
        """After an answer: run the code check. If it finds problems and a repair and a turn remain, ask again."""
        cfg = self.config
        if cfg.repair_check is None or self.trace.repairs >= cfg.max_repairs or turn >= cfg.max_turns - 1:
            return False
        self.trace.final_text = reply.text
        violations = cfg.repair_check(self.user_message, self.trace)
        if not violations:
            return False
        self.trace.repairs += 1
        text = (cfg.repair_prompt or DEFAULT_REPAIR).replace("{violations}", "\n".join(violations))
        self.history.append({"role": "user", "text": text})
        return True

    # ---- the loop ----
    def go(self) -> str:
        cfg = self.config
        for turn in range(cfg.max_turns):
            last = cfg.final_turn_no_tools and turn == cfg.max_turns - 1
            if last and turn > 0:
                self.history.append({"role": "user", "text": FINAL_TURN_NUDGE})
            reply = self.model_turn(turn, None if last else cfg.tools)
            if not reply.function_calls:
                if self.repair(reply, turn):
                    continue
                self.trace.final_text = reply.text
                return "answer"
            if last:
                return "max_turns"  # it asked for tools it was not given
            ended = self.tool_turn(turn, reply)
            if ended:
                return ended
        return "max_turns"


def _run_hooks(client: Client, hooks: Hooks | None) -> tuple[Hooks | None, list[Hooks]]:
    """The Hooks the loop fires tool points on, and every distinct Hooks object involved (loop plus client)."""
    client_hooks = getattr(client, "hooks", None)
    primary = hooks if hooks is not None else client_hooks
    everyone = [h for h in (primary, client_hooks) if h is not None]
    distinct = [h for i, h in enumerate(everyone) if all(h is not other for other in everyone[:i])]
    return primary, distinct


def run_agent(client: Client, world, *, experiment: str, item_id: str, trial: int, model: str, user_message: str,
              config: AgentConfig, settings: Settings | dict | None = None, hooks: Hooks | None = None,
              task_id: str | None = None) -> Trace:
    """Run one task to the end and return its Trace. No model is called except through `client`.

    `hooks` defaults to the client's own hooks if it is a HookedClient (so one Hooks object serves both). A
    before_model_call guard that blocks ends the run with ended="blocked:<hook>"; a before_tool_call guard that
    blocks gives the model an error result and the run goes on. `Trace.events` lists every hook firing.
    `task_id` defaults to the last part of `item_id` ("step3/t8" gives "t8").
    """
    primary, all_hooks = _run_hooks(client, hooks)
    for h in all_hooks:
        h.begin_run(experiment, item_id, trial)
    run = _Run(client, world, primary, experiment, item_id, trial, model, user_message, config,
               _generation(settings), task_id)
    try:
        ended = run.go()
    except RunBlocked as blocked:
        ended = f"blocked:{blocked.hook}"
    trace = run.trace
    trace.ended = ended
    if ended != "answer":
        trace.final_text = ""
    if primary is not None:
        trace.events = [e for h in all_hooks for e in h.run_log()]
        run.fire("on_stop", trace.turns)
        trace.events = [e for h in all_hooks for e in h.end_run()]
    return trace
