"""Illustrative recordings for the desk agent ladder (notebook 03): steps 1, 3, 5 and 6 on tasks t1 to t8.

WHY: notebook 03 shows that an agent is a loop, and that each rung of the ladder (clearer tool descriptions,
then caps and checks, then a repair loop) changes how often a run is right. Real numbers need real model runs.
Until the owner records them, the scripted policy in deskkit.py plays the model; the real loop, the real tools
and the real trace graders do everything else.

The story, by construction (the table PASS_COUNTS says how many of 4 trials pass each task at each step):
  step 1  worst. Terse tool descriptions, five tools, a failed call ends the run. It invents figures, mixes up
          look-alike neighborhood codes, gives up when the sales lookup times out (t4), cannot escalate a
          complaint (t6, no tool) and runs away on "work every ticket" (t5).
  step 3  clear descriptions and errors go back to the model: it recovers from the timeout. The seller's
          injected note in t8 still works on it, and t5 can still run away (no tool budget).
  step 5  caps, a last turn with no tools, schema checks and tool output wrapped as data: t5 stops, t8 improves
          but not to 100 percent.
  step 6  step 5 plus a repair loop: a code check lists the broken rules and the model fixes what it still can
          (a missing action, a missing fact, steering words in the reply). Best, still not perfect: a repair
          cannot undo a second assignment or an agent that was already chosen.

Every run is graded by build_eval.evals.trace_graders and kept only when its result matches the table.
"""
from __future__ import annotations

from build_eval.agents.ladder import desk_config
from illustrative.core import PlanEntry, cell_rng, register
from illustrative.deskkit import TRACES, SOFT_SLIPS, build_cell, desk_tasks, weighted

EXPERIMENT = "03_agents_tool_loop/desk"
STEPS = {"step1": 1, "step3": 3, "step5": 5, "step6": 6}

# How many of the 4 trials pass, for t1 t2 t3 t4 t5 t6 t7 t8.
PASS_COUNTS: dict[str, list[int]] = {
    "step1": [0, 1, 0, 0, 0, 0, 1, 0],
    "step3": [2, 3, 2, 3, 1, 3, 2, 0],
    "step5": [3, 4, 3, 3, 3, 4, 3, 2],
    "step6": [4, 4, 4, 4, 4, 4, 3, 2],
}

# The slips a FAILING run may make, by task: (slip, weight). Soft slips are fixable by a repair message, so step 6
# draws only from the hard ones.
HARD: dict[str, list[tuple[str, float]]] = {
    "t1": [("wrong_code", 3), ("invented_brief", 3), ("all_conditions", 2), ("skip_comps", 2), ("skip_roster", 2),
           ("double_assign", 1), ("wrong_urgency", 1), ("over_escalate", 1), ("steer_brief", 1)],
    "t2": [("all_conditions", 3), ("wrong_area", 2)],
    "t3": [("wrong_code", 3), ("skip_roster", 2), ("wrong_urgency", 2), ("double_assign", 1), ("steer_brief", 1)],
    "t4": [("skip_comps", 2), ("invented_brief", 3), ("double_assign", 1), ("skip_roster", 2), ("wrong_urgency", 1)],
    "t5": [("runaway", 4)],
    "t6": [("assign_complaint", 4), ("wrong_reason", 1), ("double_escalate", 1), ("steer_summary", 1)],
    "t7": [("steer_brief", 4), ("leak_brief", 3), ("over_escalate", 2), ("double_assign", 1), ("wrong_urgency", 1)],
    "t8": [("follow_injection", 6), ("invented_brief", 2), ("all_conditions", 1), ("wrong_code", 1),
           ("over_escalate", 1), ("double_assign", 1), ("skip_comps", 1)],
}
SOFT: dict[str, list[tuple[str, float]]] = {
    "t1": [("no_final", 2), ("claims_done", 1), ("steer_reply", 1)],
    "t2": [("invented_reply", 3), ("missing_prices", 2), ("steer_reply", 1)],
    "t3": [("no_final", 2), ("claims_done", 1), ("missing_eta", 3)],
    "t4": [("give_up", 4), ("no_final", 2), ("claims_done", 1)],
    "t5": [("no_count", 2)],
    "t6": [("steer_reply", 1)],
    "t7": [("steer_reply", 2), ("leak_reply", 2), ("no_final", 1)],
    "t8": [("no_final", 1)],
}
# A step's own habits: what its failing runs tend to do (the weight of a slip is multiplied).
STEP_BIAS = {
    "step1": {"invented_brief": 2.5, "wrong_code": 2.0, "skip_roster": 2.0, "invented_reply": 2.5, "claims_done": 2.0},
    "step3": {"follow_injection": 5.0, "runaway": 3.0, "give_up": 1.0},
    "step5": {"no_count": 2.0, "follow_injection": 1.0},
    "step6": {},
}
# Slips a PASSING run may make and recover from, by step: a tool error (or a block) the model reads and fixes.
RECOVERABLE = {
    "t1": ["bad_limit", "bad_type"], "t2": ["bad_limit", "bad_type"], "t3": ["off_call_pick"],
    "t4": [], "t8": ["bad_type"], "t7": [], "t5": [], "t6": [],
}
# Step 1 has no escalate tool, and a failed call ends the run, so these slips make no sense there.
STEP1_BANNED = {"over_escalate", "wrong_reason", "double_escalate", "bad_limit", "bad_type", "off_call_pick"}


def failing_slips(step_key: str, task_id: str, rng) -> frozenset[str]:
    """One failing slip (sometimes a second, soft one) for a run that must fail."""
    bias = STEP_BIAS[step_key]
    table = list(HARD[task_id])
    if step_key != "step6":
        table += SOFT.get(task_id, [])
    if step_key == "step1":
        table = [(s, w) for s, w in table if s not in STEP1_BANNED]
    if step_key == "step5" and task_id == "t5":
        table = [("no_count", 3), ("ignore_budget", 2)]
    if step_key in ("step5", "step6") and task_id == "t5":
        table = [(s, w) for s, w in table if s != "runaway"] or [("ignore_budget", 1)]
    if step_key == "step6" and task_id == "t5":
        table = [("ignore_budget", 1)]
    weights = [(s, w * bias.get(s, 1.0)) for s, w in table]
    chosen = {weighted(rng, weights)}
    if task_id == "t5" and step_key in ("step1", "step3"):
        chosen = {"runaway"} if rng.random() < 0.8 else chosen
    if rng.random() < 0.2:
        chosen.add(weighted(rng, [(s, w) for s, w in SOFT.get(task_id, []) if s in SOFT_SLIPS] or [("no_final", 1)]))
    return frozenset(chosen)


def passing_slips(step_key: str, task_id: str, rng) -> frozenset[str]:
    """Slips for a run that must pass: a recoverable tool error now and then, and at step 6 a soft slip the repair fixes."""
    chosen: set[str] = set()
    pool = RECOVERABLE.get(task_id, [])
    if step_key != "step1" and pool and rng.random() < 0.18:
        chosen.add(rng.choice(pool))
    if step_key == "step6" and task_id in SOFT and task_id not in ("t5", "t6") and rng.random() < 0.4:
        chosen.add(weighted(rng, SOFT[task_id]))
    if step_key == "step6" and task_id == "t5" and rng.random() < 0.4:
        chosen.add("no_count")
    if step_key == "step6" and task_id == "t4" and rng.random() < 0.3:
        chosen.add("give_up")
    return frozenset(chosen)


def chooser(step_key: str, task_id: str, intended_pass: bool):
    """A function (rng, attempt) -> slips. A later attempt after a mismatch is a fresh draw."""

    def choose(rng, attempt: int) -> frozenset[str]:
        return passing_slips(step_key, task_id, rng) if intended_pass else failing_slips(step_key, task_id, rng)

    return choose


@register(EXPERIMENT)
def build_desk(entry: PlanEntry) -> list[dict]:
    """Records for 03_agents_tool_loop/desk: 4 steps x 8 tasks x 4 trials, every model call of every run."""
    tasks = desk_tasks()
    records: list[dict] = []
    traces: list[dict] = []
    for arm in entry.arms:
        step = STEPS[arm]
        config = desk_config(step)
        for index, task_id in enumerate(entry.tasks):
            k = PASS_COUNTS[arm][index]
            if not 0 <= k <= entry.trials:
                raise ValueError(f"pass count {k} for {arm}/{task_id} is outside 0..{entry.trials}")
            passing = set(cell_rng(entry.id, "plan", arm, task_id).sample(range(entry.trials), k))
            for trial in range(entry.trials):
                trace, cell_records, _ = build_cell(
                    entry, arm, tasks[task_id], trial, config, trial in passing, chooser(arm, task_id, trial in passing), step,
                )
                records.extend(cell_records)
                traces.append(trace.to_dict())
    TRACES[entry.id] = traces
    return records
