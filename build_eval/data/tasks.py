"""Read the task files in tasks/. One place, so no notebook or script opens a task file by hand.

WHY: every task file is a JSON object with a few notes at the top and the real list under "tasks"
(for triggers, under "queries"). These helpers hide that shape and always read UTF-8.

    load_tasks("prompting")   the 7 prompting tasks
    load_tasks("desk")        the 8 handoff desk tasks, t1 to t8
    load_tasks("snapshot")    the 3 Monday snapshot tasks, T1 to T3
    load_triggers()           (queries, descriptions) for the skill trigger test
    load_desk_rules()         the eight desk rules R1 to R8
"""
from __future__ import annotations

import json

from build_eval.config import path

TASK_FILES = ("prompting", "desk", "snapshot")


def load_task_file(name: str) -> dict:
    """The whole JSON object of tasks/<name>.json, including its label and notes."""
    target = path("tasks", f"{name}.json")
    if not target.is_file():
        raise FileNotFoundError(f"tasks/{name}.json not found. Fix: run Python from inside the course folder.")
    return json.loads(target.read_text(encoding="utf-8"))


def load_tasks(name: str) -> list[dict]:
    """The list of tasks in tasks/<name>.json (name is prompting, desk or snapshot)."""
    if name not in TASK_FILES:
        raise ValueError(f"unknown task file {name!r}; choose one of {', '.join(TASK_FILES)}")
    return load_task_file(name)["tasks"]


def get_task(name: str, task_id: str) -> dict:
    """One task by id, e.g. get_task("desk", "t4")."""
    for task in load_tasks(name):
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
