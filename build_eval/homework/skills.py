"""Skill homework: the ON and OFF worlds, the trigger request, and the code graders for the Corkscrew and Greenhouse skills.

WHY: notebook 05 measures a skill (the Monday snapshot) two ways: does it HELP (ON against OFF) and does it FIRE (does
the description make the model load it). The homework repeats both on two small skills:

  corkscrew   skills/corkscrew_cellar_card/    tasks c_s1 to c_s3, trigger queries CQ01 to CQ04 and CN01 to CN04
  greenhouse  skills/greenhouse_sample_note/   tasks g_s1 and g_s2, trigger queries GQ01 to GQ03 and GN01 to GN03

THE TWO ARMS (a bundled treatment, as in notebook 05: skill text and script together against a generic tool).
  on   the assistant sees the skill's name and description and can load_skill, read_skill_file and run_skill_script.
       Only THIS scenario's skill is listed (the repo's other skills are left out, so the homework cannot load the wrong one).
  off  corkscrew: one generic tool, `aggregate(column, stat, filters, group_by)`, over the wine table (the 13 chemistry
       columns, the cultivar, and `bottles`, the shelf count). It can compute what the card shows, in several calls.
       greenhouse: `lookup_sample` only (the measurements, no species, no ranges).

TRIGGERS. A trigger test is ONE model call: the request carries the skill's description (D2 vague or D3 specific, from
tasks/<scenario>.json) in the system prompt and the three skill tools, then the user's query. The skill "fired" when
the model answers with a skill tool call (`trigger_fired`).

`HomeworkSkillWorld.call(name, args)` follows the world protocol run_agent expects. A skill script gives the same
output every time (same arguments, same data), so its result is remembered for the length of the process: a replay
that runs a hundred loops does not start a hundred subprocesses. The first call of each really runs the script.
"""
from __future__ import annotations

import copy
import json
import statistics
from collections.abc import Sequence
from pathlib import Path

from build_eval.agents.corkscrew_tools import STOCK, WINES
from build_eval.agents.greenhouse_declarations import tool_declarations as greenhouse_tool_declarations
from build_eval.agents.greenhouse_tools import GreenhouseWorld
from build_eval.agents.loop import AgentConfig, run_agent
from build_eval.agents.trace import Trace
from build_eval.config import load_settings
from build_eval.data.homework_facts import FICTION_SHOP, REAL_WINE
from build_eval.data.tasks import load_homework_triggers, load_skill_tasks
from build_eval.evals.graders import Grade, grade_text
from build_eval.homework.agents import RecordsClient
from build_eval.llm.replay import load_records, recording_file
from build_eval.skills.loader import SKILL_TOOLS, SkillSet, SkillWorld, skill_tool_declarations

SKILLS = {"corkscrew": "corkscrew_cellar_card", "greenhouse": "greenhouse_sample_note"}
ARMS = ("on", "off")
MAX_TURNS = 6
MAX_TOOL_CALLS = 6
STATS = ("count", "mean", "median", "min", "max", "sum")

BASE_PROMPT = {
    "corkscrew": (
        "You are Cork, the assistant of Corkscrew, a wine shop. Answer the customer's request with the tools you have. "
        "Quote numbers only from tool output. The shop data has no prices: never state one, and offer to ask the shop manager. "
        "Reply in two or three sentences."
    ),
    "greenhouse": (
        "You are Sprout, the assistant of Greenhouse, a plant nursery. Answer the request with the tools you have. "
        "Quote numbers only from tool output. The data has no prices and no growing advice: never give any. "
        "Reply in two or three sentences."
    ),
}

_SCRIPT_RESULTS: dict[str, tuple[object, bool]] = {}


def _check(scenario: str) -> None:
    if scenario not in SKILLS:
        raise ValueError(f"unknown scenario {scenario!r}; choose corkscrew or greenhouse")


# ---------------------------------------------------------------------------------------------
# The skill set and the system prompt
# ---------------------------------------------------------------------------------------------

def skill_set(scenario: str) -> SkillSet:
    """A SkillSet that lists only this scenario's skill (the loader reads every folder under skills/)."""
    _check(scenario)
    found = SkillSet()
    found.skills = {name: info for name, info in found.skills.items() if name == SKILLS[scenario]}
    return found


def skills_block(name: str, description: str) -> str:
    """The skill list of the system prompt for one skill with the description you choose (same text SkillSet makes)."""
    one = SkillSet()
    one.skills = {name: {"name": name, "description": description, "path": None}}
    return one.system_block()


def system_prompt(scenario: str, arm: str) -> str:
    """The system prompt of an arm: the base text, plus the skill list for ON."""
    _check(scenario)
    if arm not in ARMS:
        raise ValueError("arm must be 'on' or 'off'")
    return BASE_PROMPT[scenario] if arm == "off" else BASE_PROMPT[scenario] + "\n\n" + skill_set(scenario).system_block()


# ---------------------------------------------------------------------------------------------
# The OFF arm's generic tool over the wine table
# ---------------------------------------------------------------------------------------------

def wine_table() -> list[dict]:
    """One row per wine: wine_id, label, cultivar, the 13 measurements and `bottles` (the shelf count)."""
    return [{**w, "bottles": STOCK[w["wine_id"]]["quantity"]} for w in WINES.values()]


def _number(value: object) -> float | None:
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def _row_matches(row: dict, filters: dict) -> bool:
    for column, wanted in filters.items():
        cell = row[column]
        if isinstance(wanted, dict):  # {"min": a, "max": b}
            value = _number(cell)
            low, high = _number(wanted.get("min", "-inf")), _number(wanted.get("max", "inf"))
            if value is None or (low is not None and value < low) or (high is not None and value > high):
                return False
            continue
        options = wanted if isinstance(wanted, list) else [wanted]
        if not any(str(o).strip().lower() == str(cell).strip().lower() for o in options):
            return False
    return True


def _clean(value: float) -> float | int:
    return int(value) if float(value).is_integer() else round(value, 4)


def _summarize(rows: list[dict], column: str, stat: str) -> float | int | None:
    if stat == "count":
        return len(rows)
    values = [v for v in (_number(r[column]) for r in rows) if v is not None]
    if not values:
        return None
    pick = {"mean": statistics.mean, "median": statistics.median, "min": min, "max": max, "sum": sum}[stat]
    return _clean(pick(values))


def wine_aggregate(column=None, stat=None, filters=None, group_by=None) -> tuple[object, bool]:
    """A plain statistic over the wine table. Returns (result, is_error) like every tool in this course.

    Deliberately generic: it knows nothing about cellar cards, ranks or supplier notes. The OFF arm has only this.
    """
    table = wine_table()
    header = list(table[0])
    if column not in header:
        return {"error": f"unknown column {column!r}. Columns: {', '.join(header)}"}, True
    if stat not in STATS:
        return {"error": "stat must be one of: " + ", ".join(STATS)}, True
    if filters is not None and not isinstance(filters, dict):
        return {"error": "filters must be an object mapping a column to a value"}, True
    for key in filters or {}:
        if key not in header:
            return {"error": f"unknown filter column {key!r}. Columns: {', '.join(header)}"}, True
    if group_by is not None and group_by not in header:
        return {"error": f"unknown group_by column {group_by!r}"}, True
    chosen = [r for r in table if _row_matches(r, filters or {})]
    out: dict = {"column": column, "stat": stat, "filters": filters or {}, "n": len(chosen),
                 "source": FICTION_SHOP if column == "bottles" else REAL_WINE}
    if group_by is None:
        out["value"] = _summarize(chosen, column, stat)
    else:
        groups: dict[str, list[dict]] = {}
        for row in chosen:
            groups.setdefault(str(row[group_by]), []).append(row)
        out["group_by"] = group_by
        out["groups"] = {k: {"n": len(v), "value": _summarize(v, column, stat)} for k, v in sorted(groups.items())}
    return out, False


def wine_aggregate_declaration() -> dict:
    """The generic tool the Corkscrew OFF arm gets instead of a skill."""
    return {
        "name": "aggregate",
        "description": "Computes one statistic over the Corkscrew wine table (178 wines). stat is one of count, mean, median, "
                       "min, max, sum. column is one of wine_id, label, cultivar (A, B or C), alcohol_pct, malic_acid, ash, "
                       "ash_alkalinity, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, "
                       "color_intensity, hue, dilution_score, proline, or bottles (bottles on the shelf). filters maps a column "
                       "to a value, a list of values, or {\"min\": a, \"max\": b}, for example {\"wine_id\": \"CK-014\"} or "
                       "{\"cultivar\": \"B\"}. group_by splits the answer by one column. The result states n, the rows used. "
                       "There is no price column.",
        "parameters": {"type": "object", "properties": {
            "column": {"type": "string", "description": "The column to summarize."},
            "stat": {"type": "string", "enum": list(STATS), "description": "Which statistic."},
            "filters": {"type": "object", "description": "Optional row filters, column to value."},
            "group_by": {"type": "string", "description": "Optional column to group by."},
        }, "required": ["column", "stat"]},
    }


# ---------------------------------------------------------------------------------------------
# The world
# ---------------------------------------------------------------------------------------------

class HomeworkSkillWorld:
    """The tools of one arm, in the shape run_agent expects: `world.call(name, args) -> (result, is_error)`.

    `tool_declarations()` and `system_block()` give the matching tool list and skill list. The ON arm wraps the
    course's SkillWorld over this scenario's skill only.
    """

    def __init__(self, scenario: str, arm: str):
        _check(scenario)
        if arm not in ARMS:
            raise ValueError("arm must be 'on' or 'off'")
        self.scenario, self.arm = scenario, arm
        self._skills = skill_set(scenario) if arm == "on" else None
        self._on = SkillWorld(self._skills, "on") if arm == "on" else None
        self._greenhouse = GreenhouseWorld("skills") if scenario == "greenhouse" else None

    def tool_declarations(self) -> list[dict]:
        if self.arm == "on":
            return skill_tool_declarations()
        if self.scenario == "corkscrew":
            return [wine_aggregate_declaration()]
        return [d for d in greenhouse_tool_declarations() if d["name"] == "lookup_sample"]

    def system_block(self) -> str:
        return self._skills.system_block() if self._skills is not None else ""

    def call(self, name: str, tool_input: dict) -> tuple[object, bool]:
        if not isinstance(tool_input, dict):
            return {"error": "the arguments must be a JSON object"}, True
        if self.arm == "on":
            if name != "run_skill_script":
                return self._on.call(name, tool_input)
            key = json.dumps([self.scenario, tool_input], sort_keys=True, ensure_ascii=True)
            if key not in _SCRIPT_RESULTS:
                _SCRIPT_RESULTS[key] = self._on.call(name, tool_input)
            return copy.deepcopy(_SCRIPT_RESULTS[key])
        if self.scenario == "corkscrew" and name == "aggregate":
            return wine_aggregate(**{k: tool_input.get(k) for k in ("column", "stat", "filters", "group_by")})
        if self.scenario == "greenhouse" and name == "lookup_sample":
            return self._greenhouse.call(name, tool_input)
        return {"error": f"unknown tool {name}"}, True


def skill_setup(scenario: str, arm: str) -> tuple[HomeworkSkillWorld, AgentConfig]:
    """(a fresh world, the AgentConfig) for one arm. The config's system prompt and tools match the world."""
    world = HomeworkSkillWorld(scenario, arm)
    config = AgentConfig(system=system_prompt(scenario, arm), tools=world.tool_declarations(),
                         max_turns=MAX_TURNS, max_tool_calls=MAX_TOOL_CALLS)
    return world, config


def replay_skill_run(scenario: str, experiment: str, arm: str, task_id: str, trial: int, *, records: list[dict] | None = None,
                     recordings_dir: Path | None = None, client=None) -> Trace:
    """Run the real loop and the real skill world over one recorded cell and return its Trace.

    The scripts of the ON arm really run (their result is remembered per process), so a recording that no longer
    matches the skill folder raises RecordingMismatch. Records come from `records`, the recordings folder, or `client`.
    """
    if client is None:
        client = RecordsClient(records if records is not None else load_records(recording_file(experiment, recordings_dir)))
    world, config = skill_setup(scenario, arm)
    settings = load_settings()
    return run_agent(client, world, experiment=experiment, item_id=f"{arm}/{task_id}", trial=trial, model=settings.under_test,
                     user_message=skill_tasks(scenario)[task_id]["prompt"], config=config, settings=settings, task_id=task_id)


# ---------------------------------------------------------------------------------------------
# Tasks, grading, triggers
# ---------------------------------------------------------------------------------------------

def skill_tasks(scenario: str) -> dict[str, dict]:
    """The skill tasks by id (c_s1 to c_s3, or g_s1 and g_s2). Each has `prompt` and text `graders`."""
    _check(scenario)
    return {t["id"]: t for t in load_skill_tasks(scenario)["tasks"]}


def grade_skill_reply(task: dict, text: str) -> list[Grade]:
    """Run the task's graders on the final reply (graders from build_eval.evals.graders; no model judges anything)."""
    return grade_text(text, task["graders"])


def trigger_queries(scenario: str) -> dict[str, dict]:
    """The trigger queries by id: CQ01..CQ04 (should fire) and CN01..CN04 (should not), or the GQ and GN ones."""
    _check(scenario)
    queries, _ = load_homework_triggers(scenario)
    return {q["id"]: q for q in queries}


def trigger_descriptions(scenario: str) -> dict[str, str]:
    """{"D2": vague description, "D3": specific description} (D3 is the skill's own SKILL.md description)."""
    _check(scenario)
    _, descriptions = load_homework_triggers(scenario)
    return {d["id"]: d["text"] for d in descriptions}


def trigger_request(scenario: str, description_id: str, query_text: str) -> dict:
    """The request of one trigger test: `{"system", "history", "tools"}` (one user message, the three skill tools)."""
    description = trigger_descriptions(scenario)[description_id]
    system = BASE_PROMPT[scenario] + "\n\n" + skills_block(SKILLS[scenario], description)
    return {"system": system, "history": [{"role": "user", "text": query_text}], "tools": skill_tool_declarations()}


def trigger_fired(function_calls: Sequence[dict]) -> bool:
    """True when the reply used a skill tool (load_skill, read_skill_file or run_skill_script)."""
    return any(fc.get("name") in SKILL_TOOLS for fc in function_calls)


__all__ = [
    "HomeworkSkillWorld", "SKILLS", "grade_skill_reply", "skill_set", "skill_setup", "skill_tasks",
    "replay_skill_run", "skills_block", "system_prompt", "trigger_descriptions", "trigger_fired", "trigger_queries", "trigger_request",
    "wine_aggregate", "wine_aggregate_declaration", "wine_table",
]
