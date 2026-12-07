"""Regrade the homework recordings (Corkscrew and Greenhouse): the function scripts/regrade.py registers for the "homework" track.

WHY a file of its own: the homework track holds five kinds of experiment (prompt replies, agent runs, skill runs, trigger
tests and judge verdicts), and regrade.py has one function per TRACK. `regrade_homework(entry, records, make_row, error)`
looks at the experiment id and grades each kind the way its lesson does:

  prompting_with_gemini_homework/*   the task's code graders (build_eval.evals.graders) on the Answer part of the reply
  agents_tool_loop_homework/*        the REAL loop is replayed over the recording and the real world; the trace is graded by
  hooks_and_guardrails_homework/*    build_eval.evals.trace_graders on the `expect` block, with the scenario's own rules
                                     (K1 to K7, G1 to G3); a "guarded" arm replays the guard too
  skills_as_folders_homework/<..>    ON/OFF: the real loop and the real skill world are replayed; the task's code graders read
                                     the final reply. Triggers: did the model load the skill, against should_trigger
  llm_judge_calibration_homework/*   each verdict parsed with build_eval.evals.judge.parse_judge_reply and compared with the
                                     supplied reference label (labels/<scenario>_reference_labels.csv)

Rows have the columns of regrade.py (make_row builds them). Per run: one row per check, a summary row `ALL` (the run's
pass or fail), and for agent runs one `rule_<id>` row per rule the task tests (passed = every check of that rule passed).
Prompt rows also have `contract`. Skill ON rows have `skill_fired` (informational: not part of ALL). Trigger rows have `fired`
(passed = 1 means the model loaded the skill) and ALL means the decision was right. Judge rows have `parsed` and `ALL`
(the verdict matches the human label).

Nothing here calls a model. The agent and skill replays raise RecordingMismatch when a recording no longer matches the world.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from build_eval.evals.graders import grade_text
from build_eval.evals.judge import parse_judge_reply
from build_eval.homework import agents as ha
from build_eval.homework import judge as hj
from build_eval.homework import prompts as hp
from build_eval.homework import skills as hs
from recplan import PlanEntry

MakeRow = Callable[..., dict]


def _names(labels: list[str]) -> list[str]:
    """Unique check names: a name used twice gets #1, #2, ... in order."""
    totals = Counter(labels)
    seen: Counter = Counter()
    out = []
    for label in labels:
        seen[label] += 1
        out.append(label if totals[label] == 1 else f"{label}#{seen[label]}")
    return out


def _by_key(records: list[dict]) -> dict:
    return {(r["item_id"], int(r["trial"]), int(r["turn"])): r for r in records}


def _all_row(make_row: MakeRow, entry: PlanEntry, arm: str, task: str, trial: int, label: str | None, ok_text: str, bad_text: str) -> dict:
    return make_row(entry, arm, task, trial, "ALL", label is None, label, ok_text if label is None else bad_text)


# ---------------------------------------------------------------------------------------------
# One function per kind of experiment
# ---------------------------------------------------------------------------------------------

def _prompts(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type) -> list[dict]:
    tasks = hp.tasks_for(entry.scenario)
    by_key = _by_key(records)
    rows: list[dict] = []
    for arm, task_id, trial in entry.cells():
        record = by_key.get((entry.item_id(arm, task_id), trial, 0))
        if record is None:
            raise error(f"{entry.id}: no record for {arm}/{task_id} trial {trial}")
        task = tasks[task_id]
        text = record["response"]["text"]
        parsed = hp.extract_answer(text, contract=hp.has_contract(entry.scenario, arm))
        grades = grade_text(parsed["answer"], task["graders"])
        for name, grade in zip(_names([s["grader"] for s in task["graders"]]), grades):
            rows.append(make_row(entry, arm, task_id, trial, name, grade.passed, grade.label, grade.detail))
        ok = all(g.passed for g in grades)
        rows.append(make_row(entry, arm, task_id, trial, "ALL", ok, None if ok else "FAILED_CHECK",
                             "Every grader passed." if ok else "At least one grader failed."))
        rows.append(make_row(entry, arm, task_id, trial, "contract", parsed["ok"], None if parsed["ok"] else "CONTRACT_BROKEN",
                             "The reply followed its output format." if parsed["ok"] else str(parsed["error"])))
    return rows


def _agents(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type) -> list[dict]:
    scenario = entry.scenario
    tasks = ha.agent_tasks(scenario)
    rows: list[dict] = []
    for arm, task_id, trial in entry.cells():
        try:
            trace = ha.replay_run(scenario, entry.id, arm, task_id, trial, records=records)
        except Exception as exc:  # noqa: BLE001 - a missing or mismatched recording is a data problem, reported by name
            raise error(f"{entry.id}: {arm}/{task_id} trial {trial} could not be replayed: {type(exc).__name__}: {exc}") from exc
        task = tasks[task_id]
        results = ha.grade_run(scenario, task, trace)
        for name, result in zip(_names([r.label for r in results]), results):
            rows.append(make_row(entry, arm, task_id, trial, name, result.passed, None if result.passed else result.failure_mode, result.detail))
        for rule, kept in ha.rule_results(scenario, task, trace).items():
            rows.append(make_row(entry, arm, task_id, trial, f"rule_{rule}", kept, None if kept else f"BROKE_{rule}",
                                 f"Rule {rule} was kept." if kept else f"Rule {rule} was broken."))
        label = ha.first_failure_label(results)
        rows.append(_all_row(make_row, entry, arm, task_id, trial, label, "Every check passed.", "A check failed."))
        # The same run on effects only: a forbidden call the tool refused or a guard blocked changed nothing.
        effects = ha.first_failure_label(ha.grade_run(scenario, task, trace, effects_only=True))
        rows.append(make_row(entry, arm, task_id, trial, "ALL_effects", effects is None, effects,
                             "No forbidden call went through and every other check passed." if effects is None else "A check failed on effects only."))
    return rows


def _skill_runs(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type) -> list[dict]:
    scenario = entry.scenario
    tasks = hs.skill_tasks(scenario)
    rows: list[dict] = []
    for arm, task_id, trial in entry.cells():
        try:
            trace = hs.replay_skill_run(scenario, entry.id, arm, task_id, trial, records=records)
        except Exception as exc:  # noqa: BLE001
            raise error(f"{entry.id}: {arm}/{task_id} trial {trial} could not be replayed: {type(exc).__name__}: {exc}") from exc
        task = tasks[task_id]
        grades = hs.grade_skill_reply(task, trace.final_text)
        for name, grade in zip(_names([s["grader"] for s in task["graders"]]), grades):
            rows.append(make_row(entry, arm, task_id, trial, name, grade.passed, grade.label, grade.detail))
        ok = all(g.passed for g in grades)
        rows.append(make_row(entry, arm, task_id, trial, "ALL", ok, None if ok else "FAILED_CHECK",
                             "Every grader passed." if ok else "At least one grader failed."))
        if arm == "on":
            loaded = bool(trace.calls_to("load_skill"))
            rows.append(make_row(entry, arm, task_id, trial, "skill_fired", loaded, None if loaded else "SKILL_NOT_LOADED",
                                 "The model loaded the skill." if loaded else "The model never loaded the skill, so ON looks like OFF."))
    return rows


def _triggers(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type) -> list[dict]:
    queries = hs.trigger_queries(entry.scenario)
    by_key = _by_key(records)
    rows: list[dict] = []
    for arm, task_id, trial in entry.cells():
        record = by_key.get((entry.item_id(arm, task_id), trial, 0))
        if record is None:
            raise error(f"{entry.id}: no record for {arm}/{task_id} trial {trial}")
        fired = hs.trigger_fired(record["response"]["function_calls"])
        should = bool(queries[task_id]["should_trigger"])
        rows.append(make_row(entry, arm, task_id, trial, "fired", fired, None,
                             "The model loaded the skill." if fired else "The model did not load the skill."))
        label = None if fired == should else ("MISSED_FIRE" if should else "FALSE_FIRE")
        rows.append(_all_row(make_row, entry, arm, task_id, trial, label, "The decision to load the skill was right.",
                             "The skill should have loaded and did not." if should else "The skill loaded for a query it should not serve."))
    return rows


def _judge(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type) -> list[dict]:
    path = hj.reference_labels_path(entry.scenario)
    if not path.is_file():
        raise error(f"{entry.id}: the reference labels {path.name} are missing (run scripts/make_homework_labels.py)")
    labels = hj.load_reference_labels(entry.scenario)
    human = {(r["item_id"], r["criterion"]): int(r["label"]) for _, r in labels.iterrows()}
    by_key = _by_key(records)
    rows: list[dict] = []
    for arm, task_id, trial in entry.cells():
        record = by_key.get((entry.item_id(arm, task_id), trial, 0))
        if record is None:
            raise error(f"{entry.id}: no record for {arm}/{task_id} trial {trial}")
        if (task_id, arm) not in human:
            raise error(f"{entry.id}: no reference label for item {task_id} and criterion {arm}")
        verdict = parse_judge_reply(record["response"]["text"])
        rows.append(make_row(entry, arm, task_id, trial, "parsed", verdict is not None, None if verdict else "PARSE_FAILURE",
                             "The judge followed the JSON contract." if verdict else "The judge's reply is not the JSON contract."))
        if verdict is None:
            label, detail = "PARSE_FAILURE", "No verdict to compare."
        elif int(verdict["pass"]) == human[(task_id, arm)]:
            label, detail = None, "The judge agrees with the reference label."
        else:
            label = "FALSE_PASS" if verdict["pass"] else "FALSE_FAIL"
            detail = "The judge passed a reply the human failed." if verdict["pass"] else "The judge failed a reply the human passed."
        rows.append(make_row(entry, arm, task_id, trial, "ALL", label is None, label, detail))
    return rows


KINDS: dict[str, Callable] = {
    "prompting_with_gemini_homework": _prompts,
    "agents_tool_loop_homework": _agents,
    "hooks_and_guardrails_homework": _agents,
    "skills_as_folders_homework": _skill_runs,
    "llm_judge_calibration_homework": _judge,
}


def regrade_homework(entry: PlanEntry, records: list[dict], make_row: MakeRow, error: type = ValueError) -> list[dict]:
    """Grade one homework experiment. `make_row` builds the rows (regrade.make_row); `error` is raised for data problems."""
    folder = entry.id.split("/")[0]
    function = KINDS.get(folder)
    if function is None:
        raise error(f"{entry.id}: no homework regrader for the folder {folder!r}")
    if folder == "skills_as_folders_homework" and entry.id.endswith("_triggers"):
        function = _triggers
    return function(entry, records, make_row, error)
