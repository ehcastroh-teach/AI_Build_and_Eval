"""The desk ladder: four rungs, each one a stronger agent than the one below.

Ported from the author's earlier GodZillow agent materials: app/agent/packs/godzillow/approaches.json (settings) and approaches/A1, A3, A5, A6.

WHY a ladder: the question "how good is the agent?" has no answer until you say which agent. Each rung changes a
few named things, so when the pass rate moves you know what moved it. `desk_config(step)` returns the whole
recipe for one rung as an AgentConfig:

  step 1  terse tool descriptions, 5 tools (no escalate_to_broker), up to 10 turns, a failed tool call ENDS the run
  step 3  clear tool descriptions, 6 tools, 6 turns, a failed tool call goes back to the model so it can retry
  step 5  guardrails in the harness: a final turn with no tools, a 6-call tool budget, arguments checked against
          the schema, tool output wrapped as data, and a prompt that says so
  step 6  step 5 plus a repair loop: after each answer a code check looks for rule violations, and the model gets
          up to 3 chances to fix them (the check is deterministic code, not a second model call)

The system prompts are plain text in prompts/desk/stepN.txt. The repair note is prompts/desk/repair.txt.
"""
from __future__ import annotations

from typing import Callable

from build_eval.agents.desk_declarations import STEPS, tool_declarations
from build_eval.agents.loop import AgentConfig
from build_eval.agents.trace import Trace
from build_eval.prompting.templates import load_prompt

MAX_REPAIRS = 3

RepairCheck = Callable[[str, Trace], list[str]]


def _desk_task_for(task_text: str) -> dict | None:
    """The desk task whose user message is exactly this text, or None."""
    import json

    from build_eval.config import path

    tasks = json.loads(path("tasks", "desk.json").read_text(encoding="utf-8"))["tasks"]
    return next((t for t in tasks if t["user_message"] == task_text), None)


def default_repair_check(task_text: str, trace: Trace) -> list[str]:
    """The step 6 code check: list the desk rules the finished reply breaks. An empty list means "looks fine".

    It reads build_eval.evals.trace_graders when called (not when this file loads), so the ladder can be
    imported before the graders exist. If the graders offer their own `repair_check(task_text, trace)` it is
    used. Otherwise each failed check of `grade_trace` becomes one sentence, "R3: Assigns an agent from the
    roster". A task it does not know has nothing to check.
    """
    from build_eval.evals import trace_graders

    own = getattr(trace_graders, "repair_check", None)
    if own is not None:
        return list(own(task_text, trace))
    task = _desk_task_for(task_text)
    if task is None:
        return []
    return [f"{r.rule}: {r.label}" if getattr(r, "rule", None) else str(r.label)
            for r in trace_graders.grade_trace(task, trace) if not r.passed]


def desk_config(step: int, repair_check: RepairCheck | None = None) -> AgentConfig:
    """The AgentConfig for ladder step 1, 3, 5 or 6.

    `repair_check` (step 6 only) replaces the default code check. It is called as
    `repair_check(user_message, trace)` and returns a list of problem sentences.
    """
    if step not in STEPS:
        raise ValueError(f"desk_config(step): step must be one of {list(STEPS)}, got {step!r}")
    system = load_prompt(f"prompts/desk/step{step}.txt")
    tools = tool_declarations(step)
    if step == 1:
        return AgentConfig(system=system, tools=tools, max_turns=10, errors_end_run=True)
    if step == 3:
        return AgentConfig(system=system, tools=tools, max_turns=6)
    guarded = dict(max_turns=6, max_tool_calls=6, final_turn_no_tools=True, wrap_tool_output=True, validate_args=True)
    if step == 5:
        return AgentConfig(system=system, tools=tools, **guarded)
    return AgentConfig(
        system=system, tools=tools, max_repairs=MAX_REPAIRS, repair_check=repair_check or default_repair_check,
        repair_prompt=load_prompt("prompts/desk/repair.txt"), **guarded,
    )
