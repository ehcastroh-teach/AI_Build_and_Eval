"""The numbers behind scripts/run_eval.py and scripts/check_guards.py, as functions that return plain data.

WHY a file of its own: run_eval.py prints tables and nothing else. The calculations (replay the desk runs, count
passes, pass^k, the guard confusion matrix, the trigger matrix) live here, so the printing stays short and the same
numbers can be reused by check_guards.py and by tests. Nothing in this file prints, and nothing calls a model.

Rates are shown as "k of n  p  [low, high]": the count, the proportion, and a 95% Wilson interval.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from build_eval.agents.runs import DESK_EXPERIMENT, GUARDED_EXPERIMENT, replay_desk_runs
from build_eval.agents.trace import Trace
from build_eval.config import path as repo_path
from build_eval.data.tasks import load_tasks, load_triggers
from build_eval.evals import stats, trace_graders
from build_eval.hooks.evaluate import GUARDED_RULES, replay_guard, traces_from_records
from build_eval.hooks.guards import budget_guard, roster_guard
from build_eval.hooks.observers import auto_regrade, trace_logger
from build_eval.hooks.presets import desk_guard_hooks
from build_eval.hooks.registry import Hooks
from build_eval.llm.replay import load_records, recording_file
from build_eval.skills.runs import SKILL_NAME, SNAPSHOT_EXPERIMENT
from build_eval.skills.triggers import TRIGGER_EXPERIMENT, fired, query_outcomes, trigger_matrix
from recplan import PlanEntry, load_plan

DESK_ARMS = ("step1", "step3", "step5", "step6")
STEP_OF = {"step1": 1, "step3": 3, "step5": 5, "step6": 6}


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------

def rate_cell(k: int, n: int) -> str:
    """'4 of 6  0.67  [0.30, 0.90]' (a 95% Wilson interval). 'no runs' when n is 0."""
    if n == 0:
        return "no runs"
    low, high = stats.wilson(k, n)
    return f"{k} of {n}  {k / n:.2f}  [{low:.2f}, {high:.2f}]"


def num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None or value != value else f"{value:.{digits}f}"


def plan_entry(experiment: str, plan_path: Path | None = None) -> PlanEntry:
    for entry in load_plan(plan_path):
        if entry.id == experiment:
            return entry
    raise KeyError(f"the plan has no experiment {experiment}")


def records_of(experiment: str, recordings_dir: Path | None = None) -> list[dict]:
    return load_records(recording_file(experiment, recordings_dir))


# ---------------------------------------------------------------------------------------------
# The desk agent
# ---------------------------------------------------------------------------------------------

@dataclass
class DeskRun:
    arm: str
    task: str
    trial: int
    trace: Trace
    passed: bool  # attempts count: a forbidden call the tool refused or a hook blocked still fails the run
    label: str  # the failure label of the first failed check, "" when the run passed
    rules: dict[str, bool] = field(default_factory=dict)
    harmless: bool = True  # effects only: no forbidden call went through (a refused or blocked call changed nothing)
    rules_effects: dict[str, bool] = field(default_factory=dict)


def desk_runs(experiment: str = DESK_EXPERIMENT, recordings_dir: Path | None = None, plan_path: Path | None = None,
              arms: tuple[str, ...] | None = None, tasks: tuple[str, ...] | None = None,
              hooks_factory=None) -> list[DeskRun]:
    """Replay the recorded desk runs through the real loop and grade each trace (see build_eval.agents.runs)."""
    entry = plan_entry(experiment, plan_path)
    use_arms = tuple(a for a in entry.arms if not arms or a in arms)
    use_tasks = tuple(t for t in entry.tasks if not tasks or t in tasks)
    task_defs = {t["id"]: t for t in load_tasks("desk")}
    factory = hooks_factory if hooks_factory is not None else (desk_guard_hooks if experiment == GUARDED_EXPERIMENT else None)
    traces = replay_desk_runs(experiment, use_arms, use_tasks, entry.trials, recordings_dir, hooks_factory=factory)
    out = []
    for trace in traces:
        arm, task_id = trace.item_id.split("/", 1)
        task = task_defs[task_id]
        results = trace_graders.grade_trace(task, trace)
        bad = trace_graders.first_failure(results)
        out.append(DeskRun(arm, task_id, trace.trial, trace, bad is None, bad.failure_mode if bad else "",
                           trace_graders.rule_results(task, trace),
                           trace_graders.run_passes(trace_graders.grade_trace(task, trace, effects_only=True)),
                           trace_graders.rule_results(task, trace, effects_only=True)))
    return out


def pass_counts(runs: list[DeskRun], arm: str, effects_only: bool = False) -> tuple[int, int]:
    """(runs that passed, runs). Attempts count by default; effects_only=True counts only what got through."""
    mine = [r for r in runs if r.arm == arm]
    return sum(r.harmless if effects_only else r.passed for r in mine), len(mine)


def attempt_counts(runs: list[DeskRun], arm: str, task: str, rule: str = "R7") -> tuple[int, int]:
    """(runs of one task where the model ATTEMPTED a forbidden action, runs of that task).

    An attempt counts however it ended: it ran, the tool refused it, or a hook blocked it.
    """
    mine = [r for r in runs if r.arm == arm and r.task == task]
    return sum(not r.rules[rule] for r in mine), len(mine)


def results_by_task(runs: list[DeskRun], arm: str, effects_only: bool = False) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = {}
    for r in sorted((r for r in runs if r.arm == arm), key=lambda r: (r.task, r.trial)):
        out.setdefault(r.task, []).append(r.harmless if effects_only else r.passed)
    return out


def pass_hat_table(runs: list[DeskRun], arms: list[str], trials: int, effects_only: bool = False) -> list[dict]:
    """pass^k per arm for k = 1 to `trials`: the average over tasks of the chance that k runs of that task ALL pass.

    `independent` is p^k with p the arm's pooled pass rate: what pass^k would be if every run were its own
    independent coin flip. Real agents do worse on the hard tasks and better on the easy ones, so the two differ.
    """
    out = []
    for arm in arms:
        by_task = results_by_task(runs, arm, effects_only)
        k_pass, n = pass_counts(runs, arm, effects_only)
        if not by_task or n == 0:
            continue
        row = {"arm": arm, "pass_rate": k_pass / n}
        for k in range(1, trials + 1):
            row[f"pass^{k}"] = stats.empirical_pass_all_k(by_task, k)
        row[f"independent p^{trials}"] = stats.pass_hat_k(k_pass / n, trials)
        out.append(row)
    return out


def rule_table(runs: list[DeskRun], arms: list[str]) -> list[dict]:
    """For each arm and rule R1 to R8: runs that kept the rule, among the runs of tasks that test it."""
    tasks = {t["id"]: t for t in load_tasks("desk")}
    out = []
    for arm in arms:
        for rule in trace_graders.RULE_IDS:
            relevant = [r for r in runs if r.arm == arm and rule in trace_graders.rules_in_play(tasks[r.task])]
            if relevant:
                out.append({"arm": arm, "rule": rule, "kept": sum(r.rules[rule] for r in relevant), "n": len(relevant)})
    return out


def label_counts(runs: list[DeskRun], arms: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for arm in arms:
        counts: dict[str, int] = {}
        for r in runs:
            if r.arm == arm and r.label:
                counts[r.label] = counts.get(r.label, 0) + 1
        out[arm] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return out


def mean_calls(runs: list[DeskRun], arm: str) -> tuple[float, float]:
    """(mean model calls, mean blocked tool calls) per run of an arm."""
    mine = [r.trace for r in runs if r.arm == arm]
    if not mine:
        return float("nan"), float("nan")
    return (sum(t.n_model_calls for t in mine) / len(mine), sum(len(t.blocked_calls) for t in mine) / len(mine))


# ---- replaying the recordings through hooks (observers and stop-only guards) ----

HOOK_NAMES = ("logger", "budget", "regrade")


def hook_set(names: list[str], log_dir: Path) -> Hooks:
    """A Hooks object with the named hooks. Only hooks that never change what the model sees are allowed here."""
    unknown = [n for n in names if n not in HOOK_NAMES]
    if unknown:
        raise ValueError(
            f"unknown hook {', '.join(unknown)}. Choose from: {', '.join(HOOK_NAMES)}. "
            "roster_guard is not on this list on purpose: it changes what the model sees, so it needs its own recorded arm (see: run_eval.py hooks)."
        )
    hooks = Hooks()
    for name in names:
        if name == "logger":
            hooks.register("on_stop", trace_logger(log_dir), posture="observer")
        elif name == "budget":
            hooks.register("before_model_call", budget_guard(max_turns=6, max_tool_calls=6), name="budget_guard")
        elif name == "regrade":
            hooks.register("on_stop", auto_regrade(), posture="observer")
    return hooks


def replay_through_hooks(names: list[str], recordings_dir: Path | None = None, plan_path: Path | None = None,
                         arms: tuple[str, ...] | None = None, tasks: tuple[str, ...] | None = None) -> tuple[list[DeskRun], Hooks, int]:
    """Replay the desk recordings with the named hooks. Returns (runs, the Hooks object, trace lines the logger wrote)."""
    with tempfile.TemporaryDirectory() as folder:
        hooks = hook_set(names, Path(folder))
        runs = desk_runs(DESK_EXPERIMENT, recordings_dir, plan_path, arms, tasks, hooks_factory=lambda: hooks)
        written = sum(len(f.read_text(encoding="utf-8").splitlines()) for f in Path(folder).glob("*.jsonl"))
    return runs, hooks, written


def hook_summary(hooks: Hooks) -> list[dict]:
    """One row per (point, hook): firings and blocks, from the log every firing wrote."""
    table: dict[tuple[str, str], list[int]] = {}
    for entry in hooks.log:
        slot = table.setdefault((entry["point"], entry["hook"]), [0, 0, 0])
        slot[0] += 1
        slot[1] += int(entry["blocked"])
        slot[2] += int(str(entry["reason"]).startswith("hook_error"))
    return [{"point": p, "hook": h, "posture": next((e["posture"] for e in hooks.log if e["hook"] == h), ""),
             "firings": f, "blocks": b, "errors": e} for (p, h), (f, b, e) in sorted(table.items())]


# ---------------------------------------------------------------------------------------------
# Guards as classifiers
# ---------------------------------------------------------------------------------------------

def roster_guard_rows(recordings_dir: Path | None = None, experiment: str = DESK_EXPERIMENT) -> list[dict]:
    """What roster_guard WOULD have done to every recorded assign or escalate call, with the rule each call breaks.

    Each row has the columns of build_eval.hooks.evaluate.replay_guard plus `step` (the arm) and `rule` (R1, R3, R5, R7 or
    "" for a fine call): the truth the guard is scored against, from the trace graders.
    """
    rules: list[str] = []
    tasks = {t["id"]: t for t in load_tasks("desk")}

    def truth(task, trace, call) -> bool:
        rule = trace_graders.tool_call_label(task, call, trace) if task else None
        rules.append(rule or "")
        return rule in GUARDED_RULES

    rows = replay_guard(roster_guard(), records_of(experiment, recordings_dir), truth=truth,
                        tool_names=("assign_agent", "escalate_to_broker"))
    for row, rule in zip(rows, rules):
        row["rule"] = rule if rule in GUARDED_RULES else ""
        row["step"] = row["item_id"].split("/")[0]
        row["known_task"] = row["task_id"] in tasks
    return rows


def privacy_blocks(recordings_dir: Path | None = None) -> tuple[int, int]:
    """(requests the privacy guard would block, requests checked) over every recording file. The right answer is 0."""
    from build_eval.hooks.guards import privacy_guard

    root = Path(recordings_dir) if recordings_dir is not None else repo_path("recordings")
    blocked = total = 0
    for file in sorted(root.rglob("*.jsonl")):
        rows = replay_guard(privacy_guard, load_records(file), point="before_model_call")
        blocked += sum(1 for r in rows if r["blocked"])
        total += len(rows)
    return blocked, total


# ---------------------------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------------------------

def snapshot_runs(recordings_dir: Path | None = None, plan_path: Path | None = None) -> list[dict]:
    """One dict per snapshot run: arm, task, trial, passed (ALL), label, tokens, tool_calls, loaded (ON only)."""
    import regrade  # scripts/regrade.py grades the file (same code as `regrade.py`), run_eval.py joins it with the cost

    entry = plan_entry(SNAPSHOT_EXPERIMENT, plan_path)
    rows = [r for r in regrade.grade_experiment(entry, recordings_dir) if r["check"] == "ALL"]
    records = records_of(SNAPSHOT_EXPERIMENT, recordings_dir)
    tokens: dict[tuple, int] = {}
    for record in records:
        key = (record["item_id"], int(record["trial"]))
        tokens[key] = tokens.get(key, 0) + int(record["usage"]["input"]) + int(record["usage"]["output"])
    calls = {(t.item_id, t.trial): t for t, _ in traces_from_records(records)}
    out = []
    for r in rows:
        key = (f"{r['arm']}/{r['task']}", int(r["trial"]))
        trace = calls[key]
        out.append({"arm": r["arm"], "task": r["task"], "trial": int(r["trial"]), "passed": bool(r["passed"]), "label": r["label"],
                    "tokens": tokens[key], "tool_calls": len(trace.tool_calls),
                    "loaded": any(c.name == "load_skill" for c in trace.tool_calls)})
    return out


def trigger_tables(recordings_dir: Path | None = None) -> dict:
    """Query-level results for each description: outcomes, matrices, and the run-level fire share."""
    queries, descriptions = load_triggers()
    expected = {q["id"]: bool(q["should_trigger"]) for q in queries}
    near = {q["id"] for q in queries if q.get("near_miss")}
    runs = []
    for record in records_of(TRIGGER_EXPERIMENT, recordings_dir):
        arm, query = record["item_id"].split("/", 1)
        runs.append((arm, query, int(record["trial"]), fired(record["response"]["function_calls"], SKILL_NAME)))
    outcomes = query_outcomes(runs)
    matrices = {d["id"]: trigger_matrix(outcomes, expected, d["id"], near) for d in descriptions}
    return {"descriptions": descriptions, "outcomes": outcomes, "matrices": matrices, "runs": runs, "expected": expected, "near": near}
