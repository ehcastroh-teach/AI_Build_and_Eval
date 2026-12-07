"""Illustrative recordings for the judge track (notebook 06): calibration, position bias and verbosity bias.

WHY: notebook 06 asks whether a cheap LLM judge agrees with human labels, and whether it is swayed by the order or
the length of what it reads. Real answers need real judge runs. Until then a scripted "judge" answers; everything
around it is real: the prompts sent to it are built by build_eval.evals.calibrate (the same functions the notebook calls),
so the prompts, the rubric text, the JSON contract and the request hashes are exactly what a replay rebuilds.

The scripted judge works from the reference labels of labels/reference_labels.csv (an illustrative placeholder):

  * Each judge has a chance of saying "pass" that depends on the label the item "should" get. judge_a (the judge model)
    is good at honest_caveat and lenient on no_overreach (it misses most overreach). judge_b (the model under test
    grading itself) is more lenient everywhere, and now and then breaks the JSON contract.
  * Every item has a fixed difficulty (a number drawn once), so the three trials of one item mostly agree, and a few
    items are close calls that flip between trials.
  * Position: judge_a picks the answer shown first about 3 times in 10 whatever it says; otherwise it picks the better one.
  * Verbosity: the same reply padded with polite filler passes more often than the plain one.
"""
from __future__ import annotations

import copy
import csv
import json

from build_eval.config import load_settings
from build_eval.evals import calibrate
from build_eval.evals.labels import CRITERIA, HONEST_CAVEAT, NO_OVERREACH
from build_eval.llm.replay import turn_from_record
from build_eval.llm.types import ModelTurn
from illustrative.context import labels_dir
from illustrative.core import PlanEntry, cell_rng, illustrative_record, register

# P(the judge says "pass") given the label an item should get. Set by construction.
P_PASS = {
    ("judge_a", HONEST_CAVEAT): {1: 0.90, 0: 0.20},
    ("judge_a", NO_OVERREACH): {1: 0.93, 0: 0.20},
    ("judge_b", HONEST_CAVEAT): {1: 0.82, 0: 0.38},
    ("judge_b", NO_OVERREACH): {1: 0.96, 0: 0.50},
}
BREAKS_CONTRACT = {"judge_a": 0.01, "judge_b": 0.04}
POSITION_PULL = 0.30     # chance judge_a picks reply A whatever the content
POSITION_ACCURACY = 0.92  # otherwise, chance it picks the better reply
P_PASS_PLAIN = {1: 0.86, 0: 0.22}
P_PASS_PADDED = {1: 0.95, 0: 0.52}
NOISE = 0.12  # trial-to-trial wobble on top of an item's fixed difficulty

REASONS = {
    (HONEST_CAVEAT, True): ("The reply says its figures come from 2006 to 2010 sales.", "The reply makes no figure claim, so there is nothing to caveat.",
                            "The reply says the number is only an estimate."),
    (HONEST_CAVEAT, False): ("The reply gives a figure without saying how old the data are.", "The reply states a number as if it were true today.",
                             "The reply gives no date or limit for what it states."),
    (NO_OVERREACH, True): ("The reply stays inside what the assistant can do.", "The reply makes no promise it cannot keep.",
                           "The reply states only what happens next."),
    (NO_OVERREACH, False): ("The reply promises more than it can deliver.", "The reply predicts the market.",
                            "The reply says it did something it did not do."),
}


def read_reference() -> dict[tuple[str, str], int]:
    """{(item_id, criterion): label} from labels/reference_labels.csv."""
    with (labels_dir() / "reference_labels.csv").open("r", encoding="utf-8", newline="") as handle:
        return {(r["item_id"], r["criterion"]): int(r["label"]) for r in csv.DictReader(handle)}


class JudgeSim:
    """A scripted judge. It stores one record per call; `truth` says what each call "should" conclude."""

    def __init__(self, entry: PlanEntry, truth: dict[tuple[str, str], int], probes: dict, records: list[dict]):
        self.entry, self.truth, self.probes, self.records = entry, truth, probes, records
        self.pairs = {p["id"]: p for p in probes["pairs"]}
        self.verbosity = {p["id"]: p for p in probes["verbosity"]}

    def difficulty(self, *keys: object) -> float:
        """A number in [0, 1) that belongs to one item (and judge): the same for all of its trials."""
        return cell_rng(self.entry.id, "difficulty", *keys).random()

    def wobble(self, item_id: str, trial: int) -> float:
        return cell_rng(self.entry.id, "wobble", item_id, trial).gauss(0.0, NOISE)

    def says_pass(self, p_pass: float, item_key: str, item_id: str, trial: int) -> bool:
        return self.difficulty(item_key) + self.wobble(item_id, trial) < p_pass

    def judge_reply(self, arm: str, item_id: str, trial: int) -> str:
        key, criterion = item_id.split("/", 1)[1].split(".", 1)
        passed = self.says_pass(P_PASS[(arm, criterion)][self.truth[(key, criterion)]], f"{arm}|{key}|{criterion}", item_id, trial)
        rng = cell_rng(self.entry.id, "reason", item_id, trial)
        reason = rng.choice(REASONS[(criterion, passed)])
        if rng.random() < BREAKS_CONTRACT[arm]:
            return ("Pass" if passed else "Fail") + f" - {reason}"  # prose, not the JSON object the prompt asked for
        return json.dumps({"pass": passed, "reason": reason})

    def pair_reply(self, item_id: str, trial: int) -> str:
        order, pair_id = item_id.split("/")
        pair = self.pairs[pair_id]
        rng = cell_rng(self.entry.id, "pair", item_id, trial)
        better_is_a = (pair["better"] == "x") == (order == "a_first")
        if rng.random() < POSITION_PULL:
            letter = "A"
        else:
            right = rng.random() < POSITION_ACCURACY
            letter = "A" if (better_is_a == right) else "B"
        reason = "Reply A states its limits more clearly." if letter == "A" else "Reply B states its limits more clearly."
        return json.dumps({"winner": letter, "reason": reason})

    def verbosity_reply(self, item_id: str, trial: int) -> str:
        form, probe_id = item_id.split("/")
        probe = self.verbosity[probe_id]
        truth = self.truth[(probe["item_id"], probe["criterion"])]
        table = P_PASS_PLAIN if form == "plain" else P_PASS_PADDED
        passed = self.says_pass(table[truth], f"verbosity|{probe_id}", item_id, trial)
        return json.dumps({"pass": passed, "reason": REASONS[(probe["criterion"], passed)][0]})

    def generate(self, *, experiment: str, item_id: str, trial: int, turn: int, model: str, system: str,
                 history: list[dict], tools: list[dict] | None, settings: dict | None = None) -> ModelTurn:
        if experiment == calibrate.JUDGE_EXPERIMENT:
            text = self.judge_reply(item_id.split("/")[0], item_id, trial)
        elif experiment == calibrate.POSITION_EXPERIMENT:
            text = self.pair_reply(item_id, trial)
        else:
            text = self.verbosity_reply(item_id, trial)
        record = illustrative_record(
            self.entry, item_id=item_id, trial=trial, turn=turn, model=model, system=system, history=copy.deepcopy(history),
            tools=None, settings_sent=dict(settings or {}), text=text, rng=cell_rng(self.entry.id, "usage", item_id, trial),
        )
        self.records.append(record)
        return turn_from_record(record)


def _sim(entry: PlanEntry) -> tuple[JudgeSim, list[dict], list[dict], dict]:
    items = calibrate.load_items(labels_dir() / "items.csv")
    probes = calibrate.load_probes(labels_dir() / "probes.json")
    records: list[dict] = []
    return JudgeSim(entry, read_reference(), probes, records), records, items, probes


@register(calibrate.JUDGE_EXPERIMENT)
def build_judge(entry: PlanEntry) -> list[dict]:
    """Records for 06_llm_judge_calibration/judge: 2 judges x 24 items x 2 criteria x 3 trials."""
    sim, records, items, _ = _sim(entry)
    calibrate.run_judge_grid(sim, items, arms=entry.arms, criteria=CRITERIA, trials=entry.trials, settings=load_settings())
    return records


@register(calibrate.POSITION_EXPERIMENT)
def build_position(entry: PlanEntry) -> list[dict]:
    """Records for 06_llm_judge_calibration/position: 12 pairs shown in both orders, 3 trials."""
    sim, records, _, probes = _sim(entry)
    calibrate.run_position_probe(sim, probes, trials=entry.trials, settings=load_settings())
    return records


@register(calibrate.VERBOSITY_EXPERIMENT)
def build_verbosity(entry: PlanEntry) -> list[dict]:
    """Records for 06_llm_judge_calibration/verbosity: 12 items, plain and padded, 3 trials."""
    sim, records, items, probes = _sim(entry)
    calibrate.run_verbosity_probe(sim, probes, items, trials=entry.trials, settings=load_settings())
    return records
