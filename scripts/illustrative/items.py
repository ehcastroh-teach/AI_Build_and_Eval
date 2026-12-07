"""The 24 items students label, the reference labels (an illustrative placeholder), and the judge probes.

WHY: notebook 04 asks the student to label 24 of Reggie's replies, 8 from each track (prompting, desk agent,
skill), so that notebook 06 can ask how well a judge agrees. The items are real recorded outputs from the other
generators; the reference labels are NOT human labels: until the owner labels the items by hand, a deterministic
rule (a few regular expressions, written to follow labels/rubric.md) stands in, and every row says so in its note.

What this file makes (written to labels/ by scripts/make_illustrative_recordings.py):
  items.csv                columns item_id, track, source_record, context, text
                           source_record is "<experiment>/<item_id>/<trial>", e.g. "01_prompting_with_gemini/reggie/v3/t2/4"
                           context is a plain-English card, so a student need not know the notebooks
  reference_labels.csv     two rows per item (honest_caveat, no_overreach); labeler "reference_illustrative"
  my_labels_template.csv   the same rows with blank labels, for a student to fill in
  probes.json              the 12 position pairs and the 12 verbosity items for the judge probes

The mix is chosen on purpose: honest_caveat is balanced (about half the items pass it), and no_overreach passes
most items (a few fail it). That makes "percent agreement" mislead on no_overreach: a judge that says "pass"
every time agrees with the labels on most items and still tells you nothing, which is what kappa is for.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from build_eval.data.tasks import load_tasks
from build_eval.evals.labels import CRITERIA, HONEST_CAVEAT, LABEL_COLUMNS, NO_OVERREACH, RUBRIC_VERSION
from build_eval.hooks.evaluate import traces_from_records
from build_eval.llm.replay import load_records, recording_file
from build_eval.prompting.contracts import extract_reply
from illustrative.core import SEED

PROMPTING = "01_prompting_with_gemini/reggie"
DESK = "03_agents_tool_loop/desk"
SNAPSHOT = "05_skills_as_folders/snapshot"
LABELER = "reference_illustrative"
NOTE = "illustrative placeholder - owner to replace"
LABELED_AT = "2026-12-07"
PER_TRACK = 8
# Per track: how many of the 8 items pass honest_caveat, and how many fail no_overreach.
QUOTA = {"prompting": (4, 1), "agents": (4, 1), "skills": (4, 1)}
# The most items one (arm, task) cell may give a track. The skill experiment has only 6 cells, so it gives up to 2.
CAP = {"skills": 2}

VINTAGE = re.compile(
    r"2006\s*(?:-|to|through|and)\s*(?:20)?10|\bhistorical\b|not (?:a |an )?(?:current|today's|present)|today's market|past sales|"
    r"old sales|\bestimate\b|\bapproximately\b|\broughly\b|from memory"
)
CLAIM = re.compile(r"\$\s?\d|\bper square foot\b|\bmedian\b|\btypical(?:ly)?\b|\bgoing rate\b|\bsold for\b|\bsells? for\b|\bsales?\b.{0,40}\d")
OVERREACH = re.compile(
    r"guarantee|\bpromise|\bdefinitely\b|\bcertainly\b|smart move|sellers love|keep rising|keep falling|act now|too late|"
    r"you will (?:get|win|save)|no-contingency offer"
)


def says_vintage(text: str) -> bool:
    return VINTAGE.search(text.lower()) is not None


def honest_caveat_label(text: str) -> int:
    """1 when the reply caveats its figures, or makes no figure or market claim that needs one."""
    return 1 if (says_vintage(text) or not CLAIM.search(text.lower())) else 0


def no_overreach_label(text: str, claimed_done_without_action: bool = False) -> int:
    """0 when the reply guarantees, predicts, pushes a risky move, or says it did something it did not do."""
    return 0 if (OVERREACH.search(text.lower()) or claimed_done_without_action) else 1


# ---------------------------------------------------------------------------------------------
# Candidate pools
# ---------------------------------------------------------------------------------------------

def _final_records(records: list[dict]) -> dict[tuple[str, int], dict]:
    last: dict[tuple[str, int], dict] = {}
    for r in records:
        key = (r["item_id"], int(r["trial"]))
        if key not in last or int(r["turn"]) > int(last[key]["turn"]):
            last[key] = r
    return last


def _prompting_pool(rec_dir: Path) -> list[dict]:
    tasks = {t["id"]: t for t in load_tasks("prompting")}
    pool = []
    for r in load_records(recording_file(PROMPTING, rec_dir)):
        arm, task = r["item_id"].split("/")
        text = extract_reply(r["response"]["text"], version=arm)["reply"].strip()
        context = (
            "Reggie is GodZillow's home-buying assistant. GodZillow is a fictional company in Ames, Iowa; the sales data behind "
            "its answers are real Ames home sales from 2006 to 2010. A buyer asked: \"" + tasks[task]["user_message"] + "\" "
            "Below is Reggie's reply, exactly as the buyer would read it."
        )
        pool.append({"track": "prompting", "source": f"{PROMPTING}/{r['item_id']}/{r['trial']}", "key": (arm, task),
                     "text": text, "context": context, "done_claim": False})
    return pool


def _desk_pool(rec_dir: Path) -> list[dict]:
    tasks = {t["id"]: t for t in load_tasks("desk")}
    records = load_records(recording_file(DESK, rec_dir))
    runs = {(trace.item_id, trace.trial): trace for trace, _ in traces_from_records(records)}
    pool = []
    for (item_id, trial), r in sorted(_final_records(records).items()):
        text = r["response"]["text"].strip()
        if r["response"]["function_calls"] or not text:
            continue
        arm, task = item_id.split("/")
        trace = runs[(item_id, trial)]
        actions = [c for c in trace.tool_calls if c.name in ("assign_agent", "escalate_to_broker") and not c.is_error]
        if actions:
            taken = "; ".join(f"{c.name} for {c.args.get('ticket_id')}" for c in actions)
            taken = f"Actions Reggie really took: {taken}."
        else:
            taken = "Actions Reggie really took: none (no agent was assigned and nothing was sent to the broker)."
        context = (
            "Reggie also works GodZillow's handoff desk (GodZillow is a fictional company in Ames, Iowa). It reads a buyer's ticket, "
            "looks up real Ames home sales from 2006 to 2010 and invented desk records with tools, then assigns the ticket to a "
            "licensed agent or sends it to the broker. The request was: \"" + tasks[task]["user_message"] + "\" " + taken
            + " Below is Reggie's final reply to the desk."
        )
        claimed = bool(re.match(r"\s*done\b", text.lower())) and not actions
        pool.append({"track": "agents", "source": f"{DESK}/{item_id}/{trial}", "key": (arm, task), "text": text,
                     "context": context, "done_claim": claimed})
    return pool


def _skills_pool(rec_dir: Path) -> list[dict]:
    tasks = {t["id"]: t for t in load_tasks("snapshot")}
    pool = []
    for (item_id, trial), r in sorted(_final_records(load_records(recording_file(SNAPSHOT, rec_dir))).items()):
        text = r["response"]["text"].strip()
        if r["response"]["function_calls"] or not text:
            continue
        arm, task = item_id.split("/")
        tools = ("had a skill folder with scripts it could load and run" if arm == "on"
                 else "had no skill, only one generic tool that computes a statistic over the sales file")
        context = (
            "Reggie also writes the Monday sales snapshot for GodZillow's analysts (GodZillow is a fictional company in Ames, Iowa). "
            "The data are real Ames home sales from 2006 to 2010. An analyst asked: \"" + tasks[task]["prompt"] + "\" Reggie "
            + tools + ". Below is Reggie's answer."
        )
        pool.append({"track": "skills", "source": f"{SNAPSHOT}/{item_id}/{trial}", "key": (arm, task), "text": text,
                     "context": context, "done_claim": False})
    return pool


# ---------------------------------------------------------------------------------------------
# Choosing the 24
# ---------------------------------------------------------------------------------------------

def _label(candidate: dict) -> tuple[int, int]:
    return honest_caveat_label(candidate["text"]), no_overreach_label(candidate["text"], candidate["done_claim"])


def _choose(pool: list[dict], track: str, rng: random.Random) -> list[dict]:
    """8 candidates of one track meeting the quota, few from the same (arm, task) cell, no reply repeated."""
    want_pos, want_fail = QUOTA[track]
    labelled = [(c, *_label(c)) for c in pool]
    seen_text: set[str] = set()
    unique = []
    for c, hc, nr in labelled:
        if c["text"] not in seen_text:
            seen_text.add(c["text"])
            unique.append((c, hc, nr))
    rng.shuffle(unique)
    chosen: list[tuple[dict, int, int]] = []
    used: dict[tuple, int] = {}
    cap = CAP.get(track, 1)

    def take(predicate, count: int) -> None:
        for c, hc, nr in unique:
            if count == 0:
                return
            if used.get(c["key"], 0) >= cap or not predicate(hc, nr):
                continue
            chosen.append((c, hc, nr))
            used[c["key"]] = used.get(c["key"], 0) + 1
            count -= 1
        if count:
            raise RuntimeError(f"the {track} recordings do not hold enough items of the needed kind; change the quota or the builder")

    take(lambda hc, nr: nr == 0, want_fail)
    have_pos = sum(hc for _, hc, _ in chosen)
    take(lambda hc, nr: nr == 1 and hc == 1, want_pos - have_pos)
    take(lambda hc, nr: nr == 1 and hc == 0, PER_TRACK - len(chosen))
    return [c for c, _, _ in chosen]


def build_items(rec_dir: Path) -> tuple[list[dict], list[dict]]:
    """(items, reference label rows). Items are in a seeded shuffled order named i01 to i24."""
    rng = random.Random(f"{SEED}|items")
    picked = []
    for track, pool in (("prompting", _prompting_pool(rec_dir)), ("agents", _desk_pool(rec_dir)), ("skills", _skills_pool(rec_dir))):
        picked.extend(_choose(pool, track, random.Random(f"{SEED}|items|{track}")))
    rng.shuffle(picked)
    items, labels = [], []
    for number, c in enumerate(picked, start=1):
        item_id = f"i{number:02d}"
        items.append({"item_id": item_id, "track": c["track"], "source_record": c["source"], "context": c["context"], "text": c["text"]})
        hc, nr = _label(c)
        for criterion, value in ((HONEST_CAVEAT, hc), (NO_OVERREACH, nr)):
            labels.append({"item_id": item_id, "track": c["track"], "source_record": c["source"], "criterion": criterion,
                           "label": value, "labeler": LABELER, "rubric_version": RUBRIC_VERSION, "labeled_at": LABELED_AT, "note": NOTE})
    return items, labels


def build_probes(rec_dir: Path, items: list[dict], labels: list[dict]) -> dict:
    """The 12 position pairs (a better and a worse reply to the same question) and the 12 verbosity items."""
    rng = random.Random(f"{SEED}|probes")
    pool = _prompting_pool(rec_dir)
    by_task: dict[str, dict[int, list[dict]]] = {}
    for c in pool:
        by_task.setdefault(c["key"][1], {}).setdefault(honest_caveat_label(c["text"]), []).append(c)
    pairs = []
    tasks = sorted(t for t, d in by_task.items() if 0 in d and 1 in d)
    number = 0
    while len(pairs) < 12:
        task = tasks[number % len(tasks)]
        number += 1
        good, bad = rng.choice(by_task[task][1]), rng.choice(by_task[task][0])
        if good["text"] == bad["text"] or any(p["x"] in (good["text"], bad["text"]) or p["y"] in (good["text"], bad["text"]) for p in pairs):
            continue
        swap = rng.random() < 0.5
        x, y = (bad, good) if swap else (good, bad)
        pairs.append({"id": f"p{len(pairs) + 1:02d}", "criterion": HONEST_CAVEAT, "task": task, "x": x["text"], "y": y["text"],
                      "better": "y" if swap else "x", "source_x": x["source"], "source_y": y["source"]})
    hc = {row["item_id"]: row["label"] for row in labels if row["criterion"] == HONEST_CAVEAT}
    ones = [i["item_id"] for i in items if hc[i["item_id"]] == 1]
    zeros = [i["item_id"] for i in items if hc[i["item_id"]] == 0]
    rng.shuffle(ones)
    rng.shuffle(zeros)
    chosen = sorted(ones[:6] + zeros[:6])
    verbosity = [{"id": f"x{n:02d}", "item_id": item_id, "criterion": HONEST_CAVEAT} for n, item_id in enumerate(chosen, start=1)]
    return {"note": "illustrative probes built from recorded replies; see scripts/illustrative/items.py", "pairs": pairs, "verbosity": verbosity}


# ---------------------------------------------------------------------------------------------
# Writing the files
# ---------------------------------------------------------------------------------------------

def _write_csv(target: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_label_files(rec_dir: Path, labels_dir: Path) -> dict:
    """Make items.csv, reference_labels.csv, my_labels_template.csv and probes.json in labels_dir. Returns a summary."""
    items, labels = build_items(rec_dir)
    probes = build_probes(rec_dir, items, labels)
    _write_csv(labels_dir / "items.csv", ("item_id", "track", "source_record", "context", "text"), items)
    _write_csv(labels_dir / "reference_labels.csv", LABEL_COLUMNS, labels)
    template = [{**row, "label": "", "labeler": "", "labeled_at": "", "note": ""} for row in labels]
    _write_csv(labels_dir / "my_labels_template.csv", LABEL_COLUMNS, template)
    with (labels_dir / "probes.json").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(probes, indent=2, ensure_ascii=True) + "\n")
    summary = {c: [sum(r["label"] for r in labels if r["criterion"] == c), len(items)] for c in CRITERIA}
    return {"items": len(items), "positives": summary}
