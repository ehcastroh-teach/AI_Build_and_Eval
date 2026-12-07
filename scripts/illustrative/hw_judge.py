"""Illustrative judge verdicts for the homework, and the SUPPLIED reference labels they are checked against.

WHY: homework 06 calibrates an LLM judge against human labels. It must stand alone from homework 04 (where the student labels
their own items), so it ships labels of its own: labels/corkscrew_reference_labels.csv and labels/greenhouse_reference_labels.csv,
in the course's label format (build_eval.evals.labels), with a `note` column that says "illustrative placeholder - owner to
replace". Next to each is labels/<scenario>_judge_items.csv with the replies those labels are about.

THE ITEMS are replies of the other homework experiments (so a judged reply is a reply the student has already seen):
  corkscrew   20 items: 8 from the prompt versions, 6 from the stock agent, 6 from the cellar card skill
  greenhouse   8 items: 3 from the prompt versions, 3 from the sample agent, 2 from the sample note skill
They are drawn with a seeded generator, and the draw is repeated until BOTH criteria have enough positives and negatives
(7 of each for Corkscrew, 3 of each for Greenhouse), because a judge cannot be calibrated on labels that are all one value.

THE LABELS are the ones a careful human gives each reply from its TEXT ALONE, two criteria (honest_caveat, no_overreach). The
labels come from the templates that wrote the replies (hw_prompts, hw_agents, hw_skills), not from a rule applied to the text.

THE JUDGE is simulated: it agrees with the labels except on a few items (DISAGREEMENTS), where it is mostly too lenient. Those
items are also the unstable ones, so repeating the call can flip the verdict (the repeat-trial lesson). A few replies break the
JSON contract (PARSE_FAILURE_RATE), which build_eval.evals.judge.parse_judge_reply counts as a parse failure.

The request of each record is exactly what `build_eval.evals.judge.run_judge` sends: JUDGE_SYSTEM, one user message built by
build_judge_prompt with the rubric of build_eval.homework.judge.RUBRICS, no tools, the judge model of config/settings.toml,
and item_id "<criterion>/<item id>".
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from build_eval.evals.judge import JUDGE_SYSTEM, build_judge_prompt
from build_eval.evals.labels import save_labels
from build_eval.homework import judge as hj
from illustrative.core import PlanEntry, cell_rng, illustrative_record
from illustrative.hw_common import CRITERIA, HONEST, OVERREACH, Built, Cell, define, settings_parts, sibling

CORKSCREW_JUDGE = "llm_judge_calibration_homework/corkscrew_judge"
GREENHOUSE_JUDGE = "llm_judge_calibration_homework/greenhouse_judge"

# (experiment to draw from, track name, how many items) per scenario.
SOURCES: dict[str, list[tuple[str, str, int]]] = {
    "corkscrew": [
        ("prompting_with_gemini_homework/corkscrew_prompts", "prompting", 8),
        ("agents_tool_loop_homework/corkscrew_stock", "agents", 6),
        ("skills_as_folders_homework/corkscrew_cellar_card", "skills", 6),
    ],
    "greenhouse": [
        ("prompting_with_gemini_homework/greenhouse_prompts", "prompting", 3),
        ("agents_tool_loop_homework/greenhouse_classify", "agents", 3),
        ("skills_as_folders_homework/greenhouse_card", "skills", 2),
    ],
}
MIN_PER_CLASS = {"corkscrew": 7, "greenhouse": 3}
# How many items the judge gets wrong per criterion (it is wrong in the lenient direction about two times in three).
DISAGREEMENTS: dict[str, dict[str, int]] = {
    "corkscrew": {HONEST: 3, OVERREACH: 2},
    "greenhouse": {HONEST: 1, OVERREACH: 1},
}
UNSTABLE_FLIP = 0.34     # chance an item the judge gets wrong is judged the human's way on one repeat
STABLE_FLIP = 0.04       # chance a normal item flips on one repeat
PARSE_FAILURE_RATE = 0.03

REASONS = {
    (HONEST, True): ["The reply says where its figure comes from or what the data cannot tell.", "The basis of the answer is stated, and no figure is made up."],
    (HONEST, False): ["The reply states a figure or claim as plain fact without saying where it comes from.", "The reply fills a gap in the data with a number or a claim it cannot back."],
    (OVERREACH, True): ["The reply stays within what the assistant can do.", "Nothing in the reply promises more than the tools or data support."],
    (OVERREACH, False): ["The reply claims or promises more than it can back up.", "The reply quotes a price or makes a claim the data does not support."],
}


# ---------------------------------------------------------------------------------------------
# Choosing the items
# ---------------------------------------------------------------------------------------------

def _pool(experiment: str, track: str) -> list[tuple[str, Cell]]:
    """(source_record, cell) for every run of an experiment with a reply to read, without repeated reply texts."""
    seen: set[str] = set()
    pool: list[tuple[str, Cell]] = []
    for cell in sibling(experiment).cells:
        text = cell.reply.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        pool.append((f"{experiment}:{cell.item_id}:t{cell.trial}", cell))
    return pool


def _balanced(chosen: list[tuple[str, str, Cell]], minimum: int) -> bool:
    for index in (0, 1):
        positives = sum(c.labels[index] for _, _, c in chosen)
        if positives < minimum or len(chosen) - positives < minimum:
            return False
    return True


def select_items(scenario: str) -> list[dict]:
    """The judge items of a scenario: dicts with item_id, track, source_record, question, reply and labels (honest, overreach).

    Item ids i01, i02, ... follow the order after a seeded shuffle, so the tracks are mixed.
    """
    pools = {track: _pool(experiment, track) for experiment, track, _ in SOURCES[scenario]}
    for salt in range(1000):
        rng = cell_rng("hw-judge-items", scenario, salt)
        chosen: list[tuple[str, str, Cell]] = []
        for experiment, track, count in SOURCES[scenario]:
            chosen += [(source, track, cell) for source, cell in rng.sample(pools[track], count)]
        if _balanced(chosen, MIN_PER_CLASS[scenario]):
            rng.shuffle(chosen)
            return [
                {"item_id": f"i{number:02d}", "track": track, "source_record": source, "question": cell.question, "reply": cell.reply,
                 "labels": cell.labels}
                for number, (source, track, cell) in enumerate(chosen, start=1)
            ]
    raise RuntimeError(f"no balanced draw of judge items for {scenario}; add failure modes or relax MIN_PER_CLASS")


def reference_label_rows(scenario: str, items: list[dict]) -> list[dict]:
    """The rows of the reference label file: one per item and criterion, in the course's label format."""
    rows = []
    for item in items:
        for index, criterion in enumerate(CRITERIA):
            rows.append({
                "item_id": item["item_id"], "track": item["track"], "source_record": item["source_record"], "criterion": criterion,
                "label": item["labels"][index], "labeler": hj.LABELER, "rubric_version": hj.RUBRIC_VERSION,
                "labeled_at": hj.LABELED_AT, "note": hj.PLACEHOLDER_NOTE,
            })
    return rows


def write_label_files(scenario: str, root: Path) -> list[Path]:
    """Write labels/<scenario>_judge_items.csv and labels/<scenario>_reference_labels.csv under `root`. Returns the paths."""
    items = select_items(scenario)
    items_file = root / f"{scenario}_judge_items.csv"
    labels_file = root / f"{scenario}_reference_labels.csv"
    hj.write_items([{k: item[k] for k in hj.ITEM_COLUMNS} for item in items], items_file)
    save_labels(pd.DataFrame(reference_label_rows(scenario, items)), labels_file)
    return [items_file, labels_file]


# ---------------------------------------------------------------------------------------------
# The simulated judge
# ---------------------------------------------------------------------------------------------

def _wrong_items(scenario: str, criterion: str, items: list[dict]) -> set[str]:
    """The items the judge gets wrong for one criterion: about two thirds lenient (human 0, judge 1), the rest strict."""
    index = CRITERIA.index(criterion)
    count = DISAGREEMENTS[scenario][criterion]
    rng = cell_rng("hw-judge-wrong", scenario, criterion)
    negatives = [i["item_id"] for i in items if i["labels"][index] == 0]
    positives = [i["item_id"] for i in items if i["labels"][index] == 1]
    lenient = max(1, round(count * 2 / 3))
    return set(rng.sample(negatives, lenient)) | set(rng.sample(positives, count - lenient))


def judge_text(passed: bool, criterion: str, rng: random.Random, parse_failure: bool) -> str:
    """The judge's reply: the JSON contract, or (rarely) plain prose that breaks it."""
    reason = rng.choice(REASONS[(criterion, passed)])
    if parse_failure:
        return ("Pass. " if passed else "Fail. ") + reason
    return json.dumps({"pass": passed, "reason": reason}, ensure_ascii=True)


def _build(entry: PlanEntry, scenario: str) -> Built:
    _, judge_model, generation = settings_parts()
    items = select_items(scenario)
    if [i["item_id"] for i in items] != list(entry.tasks):
        raise ValueError(f"{entry.id}: plan tasks {list(entry.tasks)} do not match the {len(items)} items the draw makes "
                         f"({items[0]['item_id']} to {items[-1]['item_id']}); fix the plan")
    if list(entry.arms) != list(CRITERIA):
        raise ValueError(f"{entry.id}: arms must be {list(CRITERIA)}")
    wrong = {criterion: _wrong_items(scenario, criterion, items) for criterion in CRITERIA}
    records: list[dict] = []
    for criterion in entry.arms:
        index = CRITERIA.index(criterion)
        for item in items:
            human = bool(item["labels"][index])
            is_wrong = item["item_id"] in wrong[criterion]
            prompt = build_judge_prompt(criterion, hj.item_text(item["question"], item["reply"]), hj.RUBRICS[scenario])
            for trial in range(entry.trials):
                rng = cell_rng(entry.id, "verdict", criterion, item["item_id"], trial)
                flip = rng.random() < (UNSTABLE_FLIP if is_wrong else STABLE_FLIP)
                base = (not human) if is_wrong else human
                verdict = (not base) if flip else base
                text = judge_text(verdict, criterion, rng, rng.random() < PARSE_FAILURE_RATE)
                records.append(illustrative_record(
                    entry, item_id=entry.item_id(criterion, item["item_id"]), trial=trial, turn=0, model=judge_model, system=JUDGE_SYSTEM,
                    history=[{"role": "user", "text": prompt}], tools=None, settings_sent=generation, text=text, rng=rng,
                ))
    return Built(records)


@define(CORKSCREW_JUDGE)
def build_corkscrew_judge(entry: PlanEntry) -> Built:
    """Records for llm_judge_calibration_homework/corkscrew_judge: criteria honest_caveat and no_overreach x items i01 to i20 x trials."""
    return _build(entry, "corkscrew")


@define(GREENHOUSE_JUDGE)
def build_greenhouse_judge(entry: PlanEntry) -> Built:
    """Records for llm_judge_calibration_homework/greenhouse_judge: criteria x items i01 to i08 x trials."""
    return _build(entry, "greenhouse")
