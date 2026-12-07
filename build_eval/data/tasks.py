"""Read the task files in tasks/. One place, so no notebook or script opens a task file by hand.

WHY: every task file is a JSON object with a few notes at the top and the real list under "tasks"
(for triggers, under "queries"). These helpers hide that shape and always read UTF-8.

    load_tasks("prompting")   the 7 prompting tasks
    load_tasks("desk")        the 8 handoff desk tasks, t1 to t8
    load_tasks("snapshot")    the 3 Monday snapshot tasks, T1 to T3
    load_triggers()           (queries, descriptions) for the skill trigger test
    load_desk_rules()         the eight desk rules R1 to R8

The homework scenarios have one file each, with four kinds of task in sections:

    load_tasks("corkscrew")                the 6 Corkscrew prompting tasks, c1 to c6 (c6 is held out)
    load_agent_tasks("corkscrew")          the 4 stock-lookup agent tasks, c_a1 to c_a4 (the desk `expect` language)
    load_skill_tasks("corkscrew")          the cellar card skill section (a dict: skill, arms, notes, tasks)
    load_homework_triggers("corkscrew")    (queries, descriptions) for the cellar card skill
    load_agent_rules("corkscrew")          the agent rules K1 to K7 and their failure labels
    the same five calls for "greenhouse" (g1 to g3, g_a1 and g_a2, g_s1 and g_s2, six trigger queries)
"""
from __future__ import annotations

import json

from build_eval.config import path

HOMEWORK_FILES = ("corkscrew", "greenhouse")
TASK_FILES = ("prompting", "desk", "snapshot") + HOMEWORK_FILES


def load_task_file(name: str) -> dict:
    """The whole JSON object of tasks/<name>.json, including its label and notes."""
    target = path("tasks", f"{name}.json")
    if not target.is_file():
        raise FileNotFoundError(f"tasks/{name}.json not found. Fix: run Python from inside the course folder.")
    return json.loads(target.read_text(encoding="utf-8"))


def load_tasks(name: str) -> list[dict]:
    """The list of tasks in tasks/<name>.json (name is prompting, desk, snapshot, corkscrew or greenhouse).

    For corkscrew and greenhouse these are the prompting tasks; the other sections have their own helpers below.
    """
    if name not in TASK_FILES:
        raise ValueError(f"unknown task file {name!r}; choose one of {', '.join(TASK_FILES)}")
    return load_task_file(name)["tasks"]


def get_task(name: str, task_id: str) -> dict:
    """One task by id, e.g. get_task("desk", "t4") or get_task("corkscrew", "c_a3") (any section of a homework file)."""
    pools = [load_tasks(name)]
    if name in HOMEWORK_FILES:
        pools += [load_agent_tasks(name), load_skill_tasks(name)["tasks"]]
    for pool in pools:
        for task in pool:
            if task["id"] == task_id:
                return task
    raise KeyError(f"no task {task_id!r} in tasks/{name}.json")


def load_triggers() -> tuple[list[dict], list[dict]]:
    """(queries, descriptions) from tasks/triggers.json. Each query has id, should_trigger and text."""
    doc = load_task_file("triggers")
    return doc["queries"], doc["descriptions"]


def load_desk_rules() -> dict:
    """tasks/desk_rules.json: {"rules": [R1..R8], "labels": {failure label: {"rule", "class"}}}."""
    return load_task_file("desk_rules")


# ---- the homework scenarios (Corkscrew and Greenhouse) ----
def _homework(name: str) -> dict:
    if name not in HOMEWORK_FILES:
        raise ValueError(f"unknown homework scenario {name!r}; choose one of {', '.join(HOMEWORK_FILES)}")
    return load_task_file(name)


def load_agent_tasks(name: str) -> list[dict]:
    """The agent tasks of a homework scenario (c_a1.. or g_a1..), each with a desk-style `expect` block."""
    return _homework(name)["agent_tasks"]


def load_agent_rules(name: str) -> dict:
    """{"rules": [...], "labels": {failure label: {"rule": id}}} for a homework scenario's agent tasks."""
    return _homework(name)["agent_rules"]


def load_skill_tasks(name: str) -> dict:
    """The skill section of a homework scenario: {"skill", "arms", "notes", "tasks"}. Each task has text graders."""
    return _homework(name)["skill_tasks"]


def load_homework_triggers(name: str) -> tuple[list[dict], list[dict]]:
    """(queries, descriptions) for a homework scenario's skill trigger test."""
    section = _homework(name)["triggers"]
    return section["queries"], section["descriptions"]
