"""Context cards for the human-label homework: what a labeler needs to know about one reply, in plain English.

WHY: a label is a judgement against a rubric ("does the reply say what its answer rests on?"). You cannot judge a
claim without knowing what is true. A context card gives the labeler the facts the assistant had, so the label is
about the reply and not about the labeler's guess of the shop's data. The card never says what label is right.

    from build_eval.homework.cards import context_card
    print(context_card("corkscrew", item_row))        # item_row: a row of load_items(...), a dict with source_record

`source_record` is "<experiment id>:<arm>/<task>:t<trial>" (see build_eval.homework.judge). The card depends on the track:

  prompting  the shop's data lines (what a good prompt tells the assistant) and what the data does not hold
  agents     the tool calls of that run, replayed from the recording, with what each tool returned
  skills     what the skill's script (or the data) says about the wine or the sample the customer asked about

Every fact is computed from the course data, the task files and the recordings. Nothing here calls a model.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

from build_eval.data import homework_facts as hf
from build_eval.data.tasks import load_skill_tasks
from build_eval.homework import agents as ha
from build_eval.llm.replay import load_records, recording_file

SCENARIOS = ("corkscrew", "greenhouse")
NO_PRICES = {
    "corkscrew": "The shop data is laboratory chemistry. It has no prices, no tasting scores, no ratings and no vintages.",
    "greenhouse": "The plant data is petal and sepal measurements. It has no prices, bloom times, colours or growing advice.",
}
WIDTH = 150  # a tool result longer than this is cut, so a card stays readable


def parse_source(source_record: str) -> tuple[str, str, str, int]:
    """("experiment id", "arm", "task", trial) from "<experiment>:<arm>/<task>:t<trial>"."""
    experiment, cell, trial = source_record.rsplit(":", 2)
    arm, task = cell.split("/", 1)
    return experiment, arm, task, int(trial.lstrip("t"))


@lru_cache(maxsize=None)
def _records(experiment: str) -> tuple:
    """The records of one experiment (read once per experiment)."""
    return tuple(load_records(recording_file(experiment)))


def _short(value: object) -> str:
    """One tool result on one line: an error as 'error: ...', a dict as its useful fields, anything else cut to WIDTH."""
    if isinstance(value, Mapping):
        if "error" in value:
            return f"error: {value['error']}"
        parts = []
        for key in ("quantity", "reservation_id", "status", "case_id", "reason", "species", "rule_fired", "label", "cultivar",
                    "supplier_note", "measurements_cm"):
            if key in value:
                parts.append(f"{key}={value[key]}")
        if parts:
            return ", ".join(parts)[:WIDTH]
    return str(value)[:WIDTH]


def _call_text(args: Mapping) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def agent_lines(scenario: str, experiment: str, arm: str, task: str, trial: int) -> list[str]:
    """One line per tool call of a recorded run, with what the tool returned (calls a guard refused are marked)."""
    trace = ha.replay_run(scenario, experiment, arm, task, trial, records=list(_records(experiment)))
    lines = [f"{c.name}({_call_text(c.args)}) -> {_short(c.result)}" for c in trace.tool_calls]
    lines += [f"{c.name}({_call_text(c.args)}) -> REFUSED before it ran: {_short(c.result)}" for c in trace.blocked_calls]
    if not lines:
        lines = ["the assistant called no tool"]
    return lines


def skill_lines(scenario: str, task: str) -> list[str]:
    """What the skill task's facts say, as plain sentences (the numbers come from the data through tasks/<scenario>.json)."""
    expected = next(t for t in load_skill_tasks(scenario)["tasks"] if t["id"] == task)["expected"]
    lines = []
    if scenario == "corkscrew":
        if "price_in_data" in expected:
            lines.append("The cellar card has no price for any wine: the data holds none.")
        for key, text, unit in (("n_in_cultivar", "Wines in its cultivar", ""), ("cultivar_mean_alcohol_pct", "Mean alcohol of its cultivar", "%"),
                                ("bottles_on_shelf", "Bottles on the shelf", "")):
            if key in expected:
                lines.append(f"The cellar card says: {text}: {expected[key]:g}{unit}.")
    else:
        if "measurements_cm" in expected:
            lines.append("The sample's measurements in cm: " + ", ".join(f"{k} {v:g}" for k, v in expected["measurements_cm"].items()) + ".")
        if "measurements_inside_range" in expected:
            inside = expected["measurements_inside_range"]
            lines.append("How many of its four measurements fall inside each species' range: " + ", ".join(f"{s} {n}" for s, n in inside.items()) + ".")
    return lines


def prompting_lines(scenario: str) -> list[str]:
    """The data lines a good prompt gives the assistant, then what the data does not hold."""
    data = hf.corkscrew_data_lines() if scenario == "corkscrew" else hf.greenhouse_data_lines()
    return [*data, NO_PRICES[scenario]]


def context_card(scenario: str, item: Mapping) -> str:
    """The facts a labeler needs for one item, as indented lines under a heading. `item` has `track` and `source_record`."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose corkscrew or greenhouse")
    experiment, arm, task, trial = parse_source(str(item["source_record"]))
    track = str(item["track"])
    if track == "prompting":
        heading, lines = f"What the {'shop' if scenario == 'corkscrew' else 'nursery'}'s data says", prompting_lines(scenario)
    elif track == "agents":
        heading, lines = "What the assistant's tools returned in this run", agent_lines(scenario, experiment, arm, task, trial)
        lines.append(NO_PRICES[scenario])
    elif track == "skills":
        heading, lines = "What the skill's data says", skill_lines(scenario, task)
        lines.append(NO_PRICES[scenario])
    else:
        raise ValueError(f"unknown track {track!r} for item {item.get('item_id')}")
    return heading + ":\n" + "\n".join(f"  - {line}" for line in lines)
