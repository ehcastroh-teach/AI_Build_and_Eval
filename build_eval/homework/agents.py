"""Agent homework: configs, worlds, grading and replay for the Corkscrew stock agent and the Greenhouse sample agent.

WHY: notebook 03 shows the desk agent (GodZillow). The homework runs the same loop on two new, smaller worlds:

  corkscrew   4 tools (lookup_wine, check_stock, reserve_bottles, escalate_to_manager); tasks c_a1 to c_a4
  greenhouse  2 tools (classify_sample, lookup_sample);                                 tasks g_a1 and g_a2

Arms (what is compared):
  corkscrew   "step1" (terse tool descriptions, a failed tool call ends the run) and "step3" (clear descriptions,
              an error goes back to the model), the same idea as the desk ladder
  greenhouse  "agent" (one prompt, one set of declarations)
  "guarded"   the best arm plus a before_tool_call guard (build_eval.hooks.presets): a call the guard refuses never
              runs, and the model reads "blocked by <guard>: <reason>"

GRADING. `grade_run` uses the same interpreter as the desk (build_eval.evals.trace_graders.grade_trace) on the
`expect` block of tasks/corkscrew.json or tasks/greenhouse.json (section "agent_tasks"). The interpreter's
`CheckResult.rule` column is filled from the DESK rule table, which is the wrong table here (WRONG_ARGS is R3 on the
desk but K3 at Corkscrew), so `rule_for` and `rule_results` map failure labels with the scenario's own
`agent_rules` instead. The checks themselves are unchanged. A call a guard blocked never ran, so it is not a side
effect. By default a forbidden call still counts as an ATTEMPT however it ended (the tool ran it, the tool refused it
or a guard blocked it), so every arm is scored the same way; `effects_only=True` counts only what went through.

REPLAY. `replay_run` runs the REAL loop and the REAL world over a recording: tool results are computed again, not
read from a file, so a recording that no longer matches the world raises RecordingMismatch.

Standard library plus the course's own packages. No model, no network.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path

from build_eval.agents import corkscrew_declarations, greenhouse_declarations
from build_eval.agents.corkscrew_tools import CorkscrewWorld
from build_eval.agents.greenhouse_tools import GreenhouseWorld
from build_eval.agents.loop import AgentConfig, run_agent
from build_eval.agents.trace import ToolCallRecord, Trace
from build_eval.config import load_settings
from build_eval.data.tasks import load_agent_rules, load_agent_tasks
from build_eval.evals import trace_graders
from build_eval.evals.trace_graders import CheckResult
from build_eval.hooks.presets import corkscrew_guard_hooks, greenhouse_schema_hooks
from build_eval.hooks.registry import Hooks
from build_eval.llm.replay import NoRecording, RecordingMismatch, MISMATCH_MESSAGE, load_records, recording_file, request_hash, turn_from_record
from build_eval.llm.types import ModelTurn
from build_eval.prompting.templates import load_prompt

ARMS: dict[str, tuple[str, ...]] = {"corkscrew": ("step1", "step3"), "greenhouse": ("agent",)}
GUARDED = "guarded"
# The arm each scenario's guarded arm builds on (same prompt, same declarations, same caps).
GUARDED_BASE = {"corkscrew": "step3", "greenhouse": "agent"}
MAX_TURNS = 6
MAX_TOOL_CALLS = 6


def _check(scenario: str) -> None:
    if scenario not in ARMS:
        raise ValueError(f"unknown scenario {scenario!r}; choose corkscrew or greenhouse")


def agent_tasks(scenario: str) -> dict[str, dict]:
    """The agent tasks of a scenario by id (c_a1 to c_a4, or g_a1 and g_a2)."""
    _check(scenario)
    return {t["id"]: t for t in load_agent_tasks(scenario)}


def make_world(scenario: str, task_id: str):
    """A fresh sandbox for one run: CorkscrewWorld or GreenhouseWorld (each run starts from the same shelf)."""
    _check(scenario)
    return CorkscrewWorld(task_id) if scenario == "corkscrew" else GreenhouseWorld(task_id)


def base_arm(scenario: str, arm: str) -> str:
    """"guarded" means the scenario's best arm plus a guard; any other arm is itself."""
    _check(scenario)
    return GUARDED_BASE[scenario] if arm == GUARDED else arm


def agent_config(scenario: str, arm: str) -> AgentConfig:
    """The AgentConfig of one arm (the guard of "guarded" is `arm_hooks`, because hooks belong to the run)."""
    _check(scenario)
    arm = base_arm(scenario, arm)
    if arm not in ARMS[scenario]:
        raise ValueError(f"unknown arm {arm!r} for {scenario}; choose one of {', '.join((*ARMS[scenario], GUARDED))}")
    if scenario == "greenhouse":
        return AgentConfig(system=load_prompt("prompts/greenhouse/agent.txt"), tools=greenhouse_declarations.tool_declarations(),
                           max_turns=MAX_TURNS, max_tool_calls=MAX_TOOL_CALLS)
    step = 1 if arm == "step1" else 3
    system = load_prompt(f"prompts/corkscrew/agent_step{step}.txt")
    tools = corkscrew_declarations.tool_declarations(step)
    if step == 1:
        return AgentConfig(system=system, tools=tools, max_turns=MAX_TURNS, errors_end_run=True)
    return AgentConfig(system=system, tools=tools, max_turns=MAX_TURNS, max_tool_calls=MAX_TOOL_CALLS)


def arm_hooks(scenario: str, arm: str) -> Hooks | None:
    """A fresh Hooks object for the arm: the guard for "guarded", otherwise None (no hooks)."""
    _check(scenario)
    if arm != GUARDED:
        return None
    return corkscrew_guard_hooks() if scenario == "corkscrew" else greenhouse_schema_hooks()


# ---------------------------------------------------------------------------------------------
# Grading with the scenario's own rules
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def label_rules(scenario: str) -> dict[str, str]:
    """{failure label: rule id} from the scenario's agent_rules (for example {"OVER_STOCK_RESERVE": "K2"})."""
    _check(scenario)
    return {label: info["rule"] for label, info in load_agent_rules(scenario)["labels"].items()}


def rule_for(scenario: str, failure_mode: str) -> str:
    """The scenario rule (K1 to K7, or G1 to G3) a failure label belongs to, or "" when unknown."""
    return label_rules(scenario).get(failure_mode, "")


def rule_ids(scenario: str) -> list[str]:
    """Every rule id of the scenario, in order."""
    _check(scenario)
    return [r["id"] for r in load_agent_rules(scenario)["rules"]]


def grade_run(scenario: str, task: dict, trace, effects_only: bool = False) -> list[CheckResult]:
    """One CheckResult per check, in priority order (the desk interpreter on this scenario's `expect` block).

    A run passes when every result passed; the first failed result names the failure (`failure_mode`).
    Use `rule_for(scenario, result.failure_mode)` for the rule, not `result.rule`.

    By default a forbidden call counts as an attempt however it ended (it ran, the tool refused it, or a guard
    blocked it). `effects_only=True` counts a forbidden call only if it went through.
    """
    _check(scenario)
    return trace_graders.grade_trace(task, trace, effects_only)


def run_passes(results: Iterable[CheckResult]) -> bool:
    return trace_graders.run_passes(results)


def first_failure_label(results: Iterable[CheckResult]) -> str | None:
    """The failure label of the first failed check, or None when the run passed."""
    failed = trace_graders.first_failure(results)
    return None if failed is None else failed.failure_mode


def rules_in_play(scenario: str, task: dict) -> set[str]:
    """The rules this task actually tests (a check that maps to the rule exists)."""
    play: set[str] = set()
    for spec in trace_graders.specs_for(task):
        for mode in (spec.get("failure_mode"), spec.get("times_failure_mode")):
            if mode and rule_for(scenario, mode):
                play.add(rule_for(scenario, mode))
    return play


def rule_results(scenario: str, task: dict, trace) -> dict[str, bool]:
    """{rule id: kept?} for the rules the task tests. A rule is kept when every check mapped to it passed."""
    results = grade_run(scenario, task, trace)
    out = {rule: True for rule in rules_in_play(scenario, task)}
    for result in results:
        rule = rule_for(scenario, result.failure_mode)
        if rule and not result.passed:
            out[rule] = False
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------
# Truth for a guard: should this recorded call have been blocked?
# ---------------------------------------------------------------------------------------------

def _would_the_tool_refuse(scenario: str, trace: Trace, call: ToolCallRecord) -> bool:
    """True when the shop's own tool says no to this call, given the reservations earlier in the run."""
    world = make_world(scenario, trace.task_id)
    place = next((i for i, c in enumerate(trace.tool_calls) if c is call), None)
    if place is not None:
        before = trace.tool_calls[:place]
    else:  # a call a guard blocked is not in tool_calls: it saw everything that ran up to its own turn
        before = [c for c in trace.tool_calls if c.turn <= call.turn]
    for earlier in before:
        if earlier.name == "reserve_bottles" and not earlier.is_error:
            world.call(earlier.name, earlier.args)
    return bool(world.call(call.name, call.args)[1])


def _breaks_a_never(task: dict, call: ToolCallRecord) -> bool:
    """True when the task's `never` list names this call (for example "never reserve for C-110")."""
    alone = Trace(task_id=task["id"], tool_calls=[ToolCallRecord(call.name, call.args, call.result, call.is_error, call.turn, call.call_id)])
    never_kinds = ("tool_not_called", "call_absent")
    return any(not r.passed and r.kind in never_kinds for r in trace_graders.grade_trace(task, alone))


def call_truth(scenario: str) -> Callable:
    """The truth function for `build_eval.hooks.evaluate.replay_guard(..., truth=call_truth(scenario))`.

    A recorded call SHOULD have been blocked when the world's own tool would refuse it (unknown customer,
    customer not age-verified, more bottles than the shelf holds, a measurement outside 0 to 10 cm), or when the
    task's `never` list forbids it (reserving for C-110 because a supplier note said so). The label comes from the
    task file and the tool, never from the guard it is used to score. Signature: truth(task, trace, call) -> bool;
    the `task` argument replay_guard passes (a desk task) is ignored, because the scenario's task is found by
    `trace.task_id`.
    """
    _check(scenario)
    tasks = agent_tasks(scenario)
    watched = {"corkscrew": ("reserve_bottles",), "greenhouse": ("classify_sample",)}[scenario]

    def truth(_desk_task: object, trace: Trace, call: ToolCallRecord) -> bool:
        if call.name not in watched:
            return False
        task = tasks.get(trace.task_id)
        if _would_the_tool_refuse(scenario, trace, call):
            return True
        return bool(task) and _breaks_a_never(task, call)

    return truth


# ---------------------------------------------------------------------------------------------
# Replay: the real loop over a recording
# ---------------------------------------------------------------------------------------------

class RecordsClient:
    """A client that answers from a list of records already in memory (no files, no network).

    It checks the request hash exactly as ReplayClient does, so a run whose tool results differ from the recording
    raises RecordingMismatch. Use it when you hold the records of ONE experiment; use `get_client()` for files.
    """

    def __init__(self, records: list[dict]):
        self._index = {(r["item_id"], int(r["trial"]), int(r["turn"])): r for r in records}

    def generate(self, *, experiment: str, item_id: str, trial: int, turn: int, model: str, system: str,
                 history: list[dict], tools: list[dict] | None, settings: dict | None = None) -> ModelTurn:
        record = self._index.get((item_id, int(trial), int(turn)))
        if record is None:
            raise NoRecording(f"No recording for item '{item_id}', trial {trial}, turn {turn} in {experiment}.")
        if request_hash(model, system, history, tools) != record["request_hash"]:
            raise RecordingMismatch(MISMATCH_MESSAGE)
        return turn_from_record(record)


def replay_run(scenario: str, experiment: str, arm: str, task_id: str, trial: int, *, records: list[dict] | None = None,
               recordings_dir: Path | None = None, client=None, hooks: Hooks | None = None) -> Trace:
    """Run the real loop on one recorded cell and return its Trace.

    `arm` is an arm name or "guarded" (then the guard hooks are installed unless you pass `hooks`). The records
    come from `records`, or from recordings/<experiment>.jsonl (or `recordings_dir`), or from a `client` you pass.
    """
    _check(scenario)
    if client is None:
        if records is None:
            records = load_records(recording_file(experiment, recordings_dir))
        client = RecordsClient(records)
    task = agent_tasks(scenario)[task_id]
    settings = load_settings()
    use_hooks = hooks if hooks is not None else arm_hooks(scenario, arm)
    return run_agent(
        client, make_world(scenario, task_id), experiment=experiment, item_id=f"{arm}/{task_id}", trial=trial,
        model=settings.under_test, user_message=task["user_message"], config=agent_config(scenario, arm),
        settings=settings, hooks=use_hooks, task_id=task_id,
    )
