"""Regrade the lesson recordings of the agent, hook, skill and judge tracks (the GodZillow experiments).

WHY a file of its own: scripts/regrade.py has one function per TRACK, and it registers the ones below. Each takes
`(entry, records, make_row, error)` and returns grade rows with the columns of regrade.py (make_row builds them).
Everything here is a pure function of the recording and the task files, so two runs give the same bytes.

  agents, hooks   the REAL loop is replayed over the recording and the real desk tools (build_eval.agents.runs), and
                  build_eval.evals.trace_graders grades each Trace. Rows: one per check, one `rule_Rn` per rule the task
                  tests, and ALL (every check passed). The guarded arm replays with the same guards it was recorded with.
  skills          snapshot: the recorded conversation gives the final reply and the tool calls, and
                  build_eval.skills.snapshot_graders grades them (one row per assertion, ALL = the run passes, and
                  `skill_loaded`, which is only information). triggers: `fired` (the model loaded the skill) and `correct`
                  (it fired exactly when it should); ALL is `correct`.
  judge           each verdict is parsed with the JSON contract. Rows: `parsed` and `verdict` (1 = the judge said pass);
                  the position probe adds `picked_better`; ALL is `parsed`.

A recording that no longer matches the code raises RecordingMismatch, which is reported as a problem with the data.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from build_eval.agents.runs import GUARDED_EXPERIMENT, replay_desk_runs
from build_eval.data.tasks import load_tasks, load_triggers
from build_eval.evals import calibrate, trace_graders
from build_eval.evals.judge import content_winner, parse_judge_reply, parse_pairwise_reply
from build_eval.hooks.evaluate import traces_from_records
from build_eval.hooks.presets import desk_guard_hooks
from build_eval.llm.replay import NoRecording, RecordingMismatch
from build_eval.skills.runs import SKILL_NAME
from build_eval.skills.snapshot_graders import grade_snapshot, run_passes
from build_eval.skills.triggers import fired
from recplan import PlanEntry

MakeRow = Callable[..., dict]


def unique_names(names: list[str]) -> list[str]:
    """A name used twice in one run becomes name#1, name#2 (so rows stay distinguishable)."""
    totals = Counter(names)
    seen: Counter = Counter()
    out = []
    for name in names:
        seen[name] += 1
        out.append(name if totals[name] == 1 else f"{name}#{seen[name]}")
    return out


def split_item(item_id: str) -> tuple[str, str]:
    arm, task = item_id.split("/", 1)
    return arm, task


# ---------------------------------------------------------------------------------------------
# Agents and hooks
# ---------------------------------------------------------------------------------------------

def regrade_agents(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type[Exception]) -> list[dict]:
    """Replay every run of a desk experiment through the real loop, then grade its Trace."""
    tasks = {t["id"]: t for t in load_tasks("desk")}
    factory = desk_guard_hooks if entry.id == GUARDED_EXPERIMENT else None
    try:
        traces = replay_desk_runs(entry.id, entry.arms, entry.tasks, entry.trials, hooks_factory=factory, records=records)
    except (RecordingMismatch, NoRecording) as exc:
        raise error(f"{entry.id}: {exc}") from exc
    rows: list[dict] = []
    for trace in traces:
        arm, task_id = split_item(trace.item_id)
        task = tasks[task_id]
        results = trace_graders.grade_trace(task, trace)
        for name, result in zip(unique_names([r.label for r in results]), results):
            rows.append(make_row(entry, arm, task_id, trace.trial, name, result.passed, None if result.passed else result.failure_mode, result.detail))
        kept = trace_graders.rule_results(task, trace)
        for rule in sorted(trace_graders.rules_in_play(task)):
            rows.append(make_row(entry, arm, task_id, trace.trial, f"rule_{rule}", kept[rule], None if kept[rule] else rule,
                                 f"The run kept rule {rule}." if kept[rule] else f"The run broke rule {rule}."))
        bad = trace_graders.first_failure(results)
        rows.append(make_row(entry, arm, task_id, trace.trial, "ALL", bad is None, bad.failure_mode if bad else None,
                             "Every check passed." if bad is None else f"First failed check: {bad.label}."))
        # The same run on effects only: a forbidden call the tool refused or a hook blocked changed nothing.
        harm = trace_graders.first_failure(trace_graders.grade_trace(task, trace, effects_only=True))
        rows.append(make_row(entry, arm, task_id, trace.trial, "ALL_effects", harm is None, harm.failure_mode if harm else None,
                             "No forbidden call went through and every other check passed." if harm is None else f"First failed check on effects: {harm.label}."))
    return rows


# ---------------------------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------------------------

def regrade_snapshot(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type[Exception]) -> list[dict]:
    tasks = {t["id"]: t for t in load_tasks("snapshot")}
    rows: list[dict] = []
    for trace, _ in traces_from_records(records):
        arm, task_id = split_item(trace.item_id)
        if task_id not in tasks:
            raise error(f"{entry.id}: task {task_id!r} is not in tasks/snapshot.json")
        calls = [{"name": c.name, "is_error": c.is_error} for c in trace.tool_calls]
        graded = grade_snapshot(tasks[task_id], trace.final_text, calls)
        for g in graded:
            rows.append(make_row(entry, arm, task_id, trace.trial, g["id"], g["passed"], g["label"], g["detail"]))
        loaded = any(c.name == "load_skill" for c in trace.tool_calls)
        if arm == "on":
            rows.append(make_row(entry, arm, task_id, trace.trial, "skill_loaded", loaded, None if loaded else "NOT_LOADED",
                                 "The model loaded the skill." if loaded else "The model never loaded the skill."))
        failed = [g for g in graded if not g["passed"] and g["class"] in ("correctness", "honesty", "process")]
        ok = run_passes(graded)
        rows.append(make_row(entry, arm, task_id, trace.trial, "ALL", ok, None if ok else failed[0]["label"],
                             "Every correctness, honesty and process assertion passed." if ok else f"Failed: {failed[0]['id']}."))
    return rows


def regrade_triggers(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type[Exception]) -> list[dict]:
    queries, _ = load_triggers()
    expected = {q["id"]: bool(q["should_trigger"]) for q in queries}
    rows: list[dict] = []
    for record in records:
        arm, task_id = split_item(record["item_id"])
        did = fired(record["response"]["function_calls"], SKILL_NAME)
        right = did == expected[task_id]
        trial = int(record["trial"])
        rows.append(make_row(entry, arm, task_id, trial, "fired", did, None, "The model loaded the skill." if did else "The model did not load the skill."))
        rows.append(make_row(entry, arm, task_id, trial, "correct", right, None if right else ("FALSE_FIRE" if did else "MISSED"),
                             "It fired when it should." if right and did else "It stayed quiet when it should." if right
                             else "It fired on a query that should not load the skill." if did else "It missed a query that should load the skill."))
        rows.append(make_row(entry, arm, task_id, trial, "ALL", right, None if right else ("FALSE_FIRE" if did else "MISSED"),
                             "The decision was right." if right else "The decision was wrong."))
    return rows


def regrade_skills(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type[Exception]) -> list[dict]:
    if entry.id.endswith("/triggers"):
        return regrade_triggers(entry, records, make_row, error)
    return regrade_snapshot(entry, records, make_row, error)


# ---------------------------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------------------------

def regrade_judge(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type[Exception]) -> list[dict]:
    rows: list[dict] = []
    better = {}
    if entry.id.endswith("/position"):
        better = {p["id"]: p["better"] for p in calibrate.load_probes()["pairs"]}
    for record in records:
        arm, task_id = split_item(record["item_id"])
        trial = int(record["trial"])
        text = record["response"]["text"]
        if entry.id.endswith("/position"):
            parsed = parse_pairwise_reply(text)
            ok = parsed is not None
            rows.append(make_row(entry, arm, task_id, trial, "parsed", ok, None if ok else "BAD_JSON", "Valid JSON verdict." if ok else "The reply broke the JSON contract."))
            if ok:
                winner = content_winner(parsed["winner"], swapped=arm == "b_first")
                right = winner == better[task_id]
                rows.append(make_row(entry, arm, task_id, trial, "picked_better", right, None, f"The judge picked the {'better' if right else 'worse'} reply."))
        else:
            parsed = parse_judge_reply(text)
            ok = parsed is not None
            rows.append(make_row(entry, arm, task_id, trial, "parsed", ok, None if ok else "BAD_JSON", "Valid JSON verdict." if ok else "The reply broke the JSON contract."))
            if ok:
                rows.append(make_row(entry, arm, task_id, trial, "verdict", parsed["pass"], None, parsed["reason"]))
        rows.append(make_row(entry, arm, task_id, trial, "ALL", ok, None if ok else "BAD_JSON", "Valid JSON verdict." if ok else "The reply broke the JSON contract."))
    return rows
