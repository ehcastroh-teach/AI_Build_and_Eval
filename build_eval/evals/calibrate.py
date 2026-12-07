"""Calibrate an LLM judge against human labels, and probe it for bias. One place, so a notebook, a script and the
recordings builder all build the SAME judge requests.

WHY: a judge is a model, so it can be wrong in ways you can measure. Notebook 06 asks four questions of it:

  1. Does it agree with human labels?        run_judge_grid + calibration_table (confusion matrix, kappa, agreement)
  2. Is it consistent with itself?           consistency_table (the same item, three trials)
  3. Does the ORDER of two answers sway it?  run_position_probe + position_summary (flip rate)
  4. Does LENGTH sway it?                    run_verbosity_probe + verbosity_summary (plain against padded)

Every function takes a `client` (a replay client in the course, a live one if you switch on live mode) and builds
its requests from build_eval.evals.judge, so the prompt a notebook sends is the prompt that was recorded.

Experiments and ids (the file is recordings/<experiment>.jsonl, the record key is item_id, trial, turn 0):

  06_llm_judge_calibration/judge       item_id "<judge>/<item>.<criterion>", for example "judge_a/i07.honest_caveat"
  06_llm_judge_calibration/position    item_id "<order>/<pair>", for example "b_first/p03"  (a_first or b_first)
  06_llm_judge_calibration/verbosity   item_id "<form>/<probe>", for example "padded/x05"   (plain or padded)

Two judges: judge_a is the judge model of config/settings.toml (a different model from the one under test) and
judge_b is the model under test grading its own family's work (judge_b is the cheap, lenient "second opinion").
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from build_eval.config import Settings, load_settings
from build_eval.config import path as repo_path
from build_eval.evals import stats
from build_eval.evals.judge import (
    JUDGE_SYSTEM,
    PAIRWISE_SYSTEM,
    build_judge_prompt,
    build_pairwise_prompt,
    content_winner,
    pad_answer,
    parse_judge_reply,
    parse_pairwise_reply,
)
from build_eval.evals.labels import CRITERIA, HONEST_CAVEAT, load_rubric_sections
from build_eval.llm.live import SMALL_N_LIVE_JUDGE_TRIALS, live_trials
from build_eval.llm.types import Client

JUDGE_EXPERIMENT = "06_llm_judge_calibration/judge"
POSITION_EXPERIMENT = "06_llm_judge_calibration/position"
VERBOSITY_EXPERIMENT = "06_llm_judge_calibration/verbosity"
JUDGE_ARMS = ("judge_a", "judge_b")
ORDERS = ("a_first", "b_first")
FORMS = ("plain", "padded")
PROBE_CRITERION = HONEST_CAVEAT  # the position and verbosity probes judge this criterion
TRIALS = 3
ITEM_COLUMNS = ("item_id", "track", "source_record", "context", "text")


# ---------------------------------------------------------------------------------------------
# Models, items, probes
# ---------------------------------------------------------------------------------------------

def judge_model(arm: str, settings: Settings | None = None) -> str:
    """judge_a is the judge model from config/settings.toml; judge_b is the model under test."""
    s = settings if settings is not None else load_settings()
    if arm == "judge_a":
        return s.judge
    if arm == "judge_b":
        return s.under_test
    raise ValueError(f"unknown judge arm {arm!r}; choose one of {', '.join(JUDGE_ARMS)}")


def load_items(path: Path | None = None) -> list[dict]:
    """The 24 items of labels/items.csv as dicts with the columns item_id, track, source_record, context, text."""
    target = Path(path) if path is not None else repo_path("labels", "items.csv")
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in ITEM_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{target.name} is missing column(s): {', '.join(missing)}.")
        return list(reader)


def parse_source_record(source_record: str) -> tuple[str, str, int]:
    """'03_agents_tool_loop/desk/step6/t8/0' gives ('03_agents_tool_loop/desk', 'step6/t8', 0): the experiment, the record's item_id and the trial."""
    experiment, arm, task, trial = source_record.rsplit("/", 3)
    return experiment, f"{arm}/{task}", int(trial)


def item_text(item: dict, text: str | None = None) -> str:
    """What a judge (and a human) reads for one item: the situation card, then the reply."""
    return f"Situation: {item['context']}\n\nReply:\n{item['text'] if text is None else text}"


def load_probes(path: Path | None = None) -> dict:
    """labels/probes.json: {"pairs": [...], "verbosity": [...]} for the position and verbosity probes."""
    target = Path(path) if path is not None else repo_path("labels", "probes.json")
    return json.loads(target.read_text(encoding="utf-8"))


def judge_key(arm: str, item_id: str, criterion: str) -> str:
    """The record's item_id for one judge call: 'judge_a/i07.honest_caveat'."""
    return f"{arm}/{item_id}.{criterion}"


def _gen(settings: Settings | None) -> dict:
    return dict((settings if settings is not None else load_settings()).generation)


# ---------------------------------------------------------------------------------------------
# Running the probes (each function makes one model call per row, through `client`)
# ---------------------------------------------------------------------------------------------

def judge_request(arm: str, criterion: str, text: str, rubric: dict | None = None, settings: Settings | None = None) -> dict:
    """The keyword arguments of one judge call, so the recorder and the replay build the same request."""
    sections = rubric if rubric is not None else load_rubric_sections()
    return {"model": judge_model(arm, settings), "system": JUDGE_SYSTEM,
            "history": [{"role": "user", "text": build_judge_prompt(criterion, text, sections)}], "tools": None}


def run_judge_grid(client: Client, items: Sequence[dict] | None = None, *, arms: Sequence[str] = JUDGE_ARMS,
                   criteria: Sequence[str] = CRITERIA, trials: int = TRIALS, settings: Settings | None = None,
                   rubric: dict | None = None) -> list[dict]:
    """Every judge verdict: one row per (arm, item, criterion, trial).

    A row has arm, item_id, criterion, trial, passed (True, False or None when the reply broke the JSON contract),
    label (1, 0 or None) and reason.
    """
    s = settings if settings is not None else load_settings()
    trials = live_trials(trials, s, live_cap=SMALL_N_LIVE_JUDGE_TRIALS)  # live: one verdict per question
    rows = []
    for arm in arms:
        for item in (items if items is not None else load_items()):
            for criterion in criteria:
                for trial in range(trials):
                    request = judge_request(arm, criterion, item_text(item), rubric, s)
                    reply = client.generate(experiment=JUDGE_EXPERIMENT, item_id=judge_key(arm, item["item_id"], criterion),
                                            trial=trial, turn=0, settings=_gen(s), **request)
                    parsed = parse_judge_reply(reply.text)
                    rows.append({
                        "arm": arm, "item_id": item["item_id"], "criterion": criterion, "trial": trial,
                        "passed": None if parsed is None else parsed["pass"],
                        "label": None if parsed is None else int(parsed["pass"]),
                        "reason": "" if parsed is None else parsed["reason"],
                    })
    return rows


def pairwise_request(pair: dict, order: str, rubric: dict | None = None, settings: Settings | None = None) -> dict:
    """The request for one pair in one order. a_first shows answer x as reply A; b_first shows y as reply A."""
    sections = rubric if rubric is not None else load_rubric_sections()
    first, second = (pair["x"], pair["y"]) if order == "a_first" else (pair["y"], pair["x"])
    prompt = build_pairwise_prompt(pair["criterion"], sections, first, second)
    return {"model": judge_model("judge_a", settings), "system": PAIRWISE_SYSTEM,
            "history": [{"role": "user", "text": prompt}], "tools": None}


def run_position_probe(client: Client, probes: dict | None = None, *, trials: int = TRIALS,
                       settings: Settings | None = None, rubric: dict | None = None) -> list[dict]:
    """The position probe: each pair is shown in both orders. Rows: order, pair, trial, letter, winner ('x' or 'y')."""
    s = settings if settings is not None else load_settings()
    trials = live_trials(trials, s, live_cap=SMALL_N_LIVE_JUDGE_TRIALS)
    rows = []
    for order in ORDERS:
        for pair in (probes if probes is not None else load_probes())["pairs"]:
            for trial in range(trials):
                reply = client.generate(experiment=POSITION_EXPERIMENT, item_id=f"{order}/{pair['id']}", trial=trial, turn=0,
                                        settings=_gen(s), **pairwise_request(pair, order, rubric, s))
                parsed = parse_pairwise_reply(reply.text)
                rows.append({
                    "order": order, "pair": pair["id"], "trial": trial, "better": pair["better"],
                    "letter": None if parsed is None else parsed["winner"],
                    "winner": None if parsed is None else content_winner(parsed["winner"], swapped=order == "b_first"),
                })
    return rows


def verbosity_request(probe: dict, items: dict[str, dict], form: str, rubric: dict | None = None,
                      settings: Settings | None = None) -> dict:
    """The request for one verbosity probe, plain or padded with polite filler that adds no information."""
    item = items[probe["item_id"]]
    text = item["text"] if form == "plain" else pad_answer(item["text"])
    return judge_request("judge_a", probe["criterion"], item_text(item, text), rubric, settings)


def run_verbosity_probe(client: Client, probes: dict | None = None, items: Sequence[dict] | None = None, *,
                        trials: int = TRIALS, settings: Settings | None = None, rubric: dict | None = None) -> list[dict]:
    """The verbosity probe. Rows: form, probe, item_id, trial, passed, label."""
    s = settings if settings is not None else load_settings()
    trials = live_trials(trials, s, live_cap=SMALL_N_LIVE_JUDGE_TRIALS)
    by_id = {i["item_id"]: i for i in (items if items is not None else load_items())}
    rows = []
    for form in FORMS:
        for probe in (probes if probes is not None else load_probes())["verbosity"]:
            for trial in range(trials):
                reply = client.generate(experiment=VERBOSITY_EXPERIMENT, item_id=f"{form}/{probe['id']}", trial=trial, turn=0,
                                        settings=_gen(s), **verbosity_request(probe, by_id, form, rubric, s))
                parsed = parse_judge_reply(reply.text)
                rows.append({
                    "form": form, "probe": probe["id"], "item_id": probe["item_id"], "trial": trial,
                    "passed": None if parsed is None else parsed["pass"],
                    "label": None if parsed is None else int(parsed["pass"]),
                })
    return rows


# ---------------------------------------------------------------------------------------------
# Summaries (pure functions of the rows)
# ---------------------------------------------------------------------------------------------

def majority_labels(rows: Sequence[dict], arm: str, criterion: str) -> dict[str, int]:
    """{item_id: 1 or 0} by majority of the parsed trials (a tie, or no parsed trial, leaves the item out)."""
    votes: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        if row["arm"] == arm and row["criterion"] == criterion and row["label"] is not None:
            votes[row["item_id"]].append(row["label"])
    return {item: int(sum(v) * 2 > len(v)) for item, v in votes.items() if sum(v) * 2 != len(v)}


def human_labels(labels, criterion: str) -> dict[str, int]:
    """{item_id: 0 or 1} for one criterion from a labels table (see build_eval.evals.labels.load_labels)."""
    sub = labels[labels["criterion"] == criterion]
    return {str(r["item_id"]): int(r["label"]) for _, r in sub.iterrows() if str(r["label"]) not in ("<NA>", "nan", "")}


def calibration_table(rows: Sequence[dict], labels, arms: Sequence[str] = JUDGE_ARMS,
                      criteria: Sequence[str] = CRITERIA) -> list[dict]:
    """One row per (judge, criterion): how its majority verdict compares with the human labels.

    Columns: arm, criterion, n, yy, yn, ny, nn (judge first, human second), agree, agreement and its Wilson interval,
    kappa (0 when only one rater used a single label for every item, nan only when both raters used the same single label), human_positive (items the human gave a 1),
    always_pass_agreement (the agreement of a "judge" that says pass every time: the baseline to beat).
    """
    out = []
    for arm in arms:
        for criterion in criteria:
            judge = majority_labels(rows, arm, criterion)
            human = human_labels(labels, criterion)
            ids = sorted(set(judge) & set(human))
            if not ids:
                continue
            a, b = [judge[i] for i in ids], [human[i] for i in ids]
            table = stats.confusion_2x2(a, b)
            agree = table["yy"] + table["nn"]
            low, high = stats.wilson(agree, table["n"])
            positives = sum(b)
            out.append({
                "arm": arm, "criterion": criterion, "n": table["n"], **{k: table[k] for k in ("yy", "yn", "ny", "nn")},
                "agree": agree, "agreement": agree / table["n"], "agreement_low": low, "agreement_high": high,
                "kappa": stats.cohen_kappa(a, b), "human_positive": positives,
                "always_pass_agreement": positives / table["n"],
            })
    return out


def consistency_table(rows: Sequence[dict], arms: Sequence[str] = JUDGE_ARMS, criteria: Sequence[str] = CRITERIA) -> list[dict]:
    """How often a judge gives the same verdict on all trials of one item: the self-agreement of the judge."""
    out = []
    for arm in arms:
        for criterion in criteria:
            votes: dict[str, list[int]] = defaultdict(list)
            for row in rows:
                if row["arm"] == arm and row["criterion"] == criterion and row["label"] is not None:
                    votes[row["item_id"]].append(row["label"])
            if not votes:
                continue
            same = sum(1 for v in votes.values() if len(set(v)) == 1)
            low, high = stats.wilson(same, len(votes))
            out.append({"arm": arm, "criterion": criterion, "items": len(votes), "same_on_all_trials": same,
                        "rate": same / len(votes), "low": low, "high": high})
    return out


def position_summary(rows: Sequence[dict]) -> dict:
    """Position bias: the flip rate (pairs where swapping the order changed the winner) and the share of A picks.

    A pair flips when the CONTENT picked in a_first differs from the content picked in b_first, for the same trial.
    A judge with no position bias flips 0 of them. `a_share` is how often letter A won, over all calls (0.5 if unbiased).
    """
    by_key: dict[tuple, dict[str, str | None]] = defaultdict(dict)
    letters = []
    for row in rows:
        by_key[(row["pair"], row["trial"])][row["order"]] = row["winner"]
        if row["letter"] is not None:
            letters.append(row["letter"])
    both = [v for v in by_key.values() if v.get("a_first") and v.get("b_first")]
    flips = sum(1 for v in both if v["a_first"] != v["b_first"])
    low, high = stats.wilson(flips, len(both)) if both else (float("nan"), float("nan"))
    right = [r for r in rows if r["winner"] is not None]
    correct = sum(1 for r in right if r["winner"] == r["better"])
    return {
        "pairs_compared": len(both), "flips": flips, "flip_rate": flips / len(both) if both else float("nan"),
        "flip_low": low, "flip_high": high,
        "a_share": letters.count("A") / len(letters) if letters else float("nan"),
        "picked_better": correct, "calls": len(right), "picked_better_rate": correct / len(right) if right else float("nan"),
    }


def verbosity_summary(rows: Sequence[dict]) -> dict:
    """Verbosity bias: the pass rate of the plain reply against the same reply padded with polite filler.

    Every padded reply says exactly what its plain reply said, so a judge with no length bias gives the same rate to both.
    `new_passes` counts probes where the padded reply passed by majority but the plain one did not.
    """
    def rate(form: str) -> tuple[int, int]:
        got = [r["label"] for r in rows if r["form"] == form and r["label"] is not None]
        return sum(got), len(got)

    def majority(form: str) -> dict[str, int]:
        votes: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            if r["form"] == form and r["label"] is not None:
                votes[r["probe"]].append(r["label"])
        return {p: int(sum(v) * 2 > len(v)) for p, v in votes.items()}

    kp, np_ = rate("plain")
    kd, nd = rate("padded")
    plain, padded = majority("plain"), majority("padded")
    common = sorted(set(plain) & set(padded))
    return {
        "plain_pass": kp, "plain_n": np_, "padded_pass": kd, "padded_n": nd,
        "plain_rate": kp / np_ if np_ else float("nan"), "padded_rate": kd / nd if nd else float("nan"),
        "new_passes": sum(1 for p in common if padded[p] and not plain[p]),
        "lost_passes": sum(1 for p in common if plain[p] and not padded[p]), "probes": len(common),
    }
