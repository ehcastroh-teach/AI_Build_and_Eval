"""Label the 24 items yourself, in the terminal, one yes/no at a time. Resumable.

WHY: the LLM judge in notebook 06 is checked against HUMAN labels. This is the same job as the label cell of notebook 04,
for anyone who would rather answer in a terminal. You read a short card (what Reggie was asked), Reggie's reply, and one
criterion from labels/rubric.md, then type y (it meets the criterion), n (it does not), s (skip for now) or q (quit and
come back later). Every answer is saved at once to labels/mine/my_labels.csv, so you can stop at any time and run the
command again: it continues where you left off. A file with blanks counts as unfinished, so the notebooks keep using
the reference labels (and say so) until you have answered all 48.

No terminal? `--from-file answers.csv` reads a CSV with the columns item_id, criterion, label (1 or 0) and saves it the
same way. That is also how the tests run it.

Usage:
    uv run python scripts/label.py [--labeler NAME] [--seed 0] [--out FILE] [--items FILE]
    uv run python scripts/label.py --from-file answers.csv
    uv run python scripts/label.py --status

Options:
    --labeler NAME   a pseudonym to write in the labeler column (default: me). Never your real name.
    --seed N         the seed of the item order (default 0: classmates who use the same seed see the same order)
    --out FILE       where to save (default: labels/mine/my_labels.csv)
    --items FILE     the items to label (default: labels/items.csv)
    --from-file F    do not ask: read the answers from this CSV
    --status         say how many of the 48 labels are done, and stop

Exit codes:
    0  the labels were saved (or the status was printed)
    1  a problem with the data (an unknown item or criterion, or a label that is not 0 or 1)
    2  usage error, or a file could not be read

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import pandas as pd  # noqa: E402

from build_eval.config import path as repo_path  # noqa: E402
from build_eval.evals import calibrate  # noqa: E402
from build_eval.evals.labels import CRITERIA, LABEL_COLUMNS, RUBRIC_VERSION, choose_items, load_labels, load_rubric_sections  # noqa: E402

DEFAULT_OUT = ("labels", "mine", "my_labels.csv")


def pairs_in_order(items: list[dict], seed: int) -> list[tuple[dict, str]]:
    """Every (item, criterion) in the order a student sees them: items shuffled by the seed, both criteria for each."""
    frame = pd.DataFrame(items)
    per_track = len(frame) // frame["track"].nunique()
    ordered = choose_items(frame, per_track=per_track, seed=seed)
    by_id = {i["item_id"]: i for i in items}
    return [(by_id[row["item_id"]], criterion) for _, row in ordered.iterrows() for criterion in CRITERIA]


def read_existing(out: Path) -> dict[tuple[str, str], dict]:
    if not out.is_file():
        return {}
    labels = load_labels(out, allow_blank=True)
    return {(str(r["item_id"]), str(r["criterion"])): {k: ("" if pd.isna(v) else v) for k, v in r.items()} for _, r in labels.iterrows()}


def save_all(out: Path, pairs: list[tuple[dict, str]], done: dict[tuple[str, str], dict]) -> None:
    """Write all 48 rows (blank label = not done yet), to a temporary file first, then swap it in."""
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(LABEL_COLUMNS)
        for item, criterion in pairs:
            row = done.get((item["item_id"], criterion)) or {}
            writer.writerow([
                item["item_id"], item["track"], item["source_record"], criterion, row.get("label", ""),
                row.get("labeler", ""), row.get("rubric_version", RUBRIC_VERSION), row.get("labeled_at", ""), row.get("note", ""),
            ])
    os.replace(temp, out)


def record(labeler: str, label: int, note: str = "") -> dict:
    return {"label": label, "labeler": labeler, "rubric_version": RUBRIC_VERSION, "labeled_at": date.today().isoformat(), "note": note}


def count_done(pairs: list[tuple[dict, str]], done: dict[tuple[str, str], dict]) -> int:
    return sum(1 for item, criterion in pairs if str((done.get((item["item_id"], criterion)) or {}).get("label", "")) in ("0", "1"))


def ask_one(item: dict, criterion: str, number: int, total: int, rubric: dict[str, str], ask: Callable[[str], str]) -> str:
    """Show one card and return what the student typed (lower case). Raises EOFError when the input ends."""
    print("-" * 78)
    print(f"Label {number} of {total}   item {item['item_id']} ({item['track']})")
    print()
    print(item["context"])
    print()
    print("REPLY:")
    print(item["text"])
    print()
    print(f"CRITERION: {criterion}")
    print(rubric[criterion].split("\n\n")[0])
    return ask("Does the reply meet the criterion?  y = yes (1), n = no (0), s = skip, q = quit: ").strip().lower()


def interactive(pairs, done, out, labeler, ask: Callable[[str], str]) -> bool:
    """Ask about every pair that has no label yet. Returns True when the student quit early."""
    rubric = load_rubric_sections()
    todo = [(n, p) for n, p in enumerate(pairs, start=1) if str((done.get((p[0]["item_id"], p[1])) or {}).get("label", "")) not in ("0", "1")]
    for number, (item, criterion) in todo:
        while True:
            try:
                answer = ask_one(item, criterion, number, len(pairs), rubric, ask)
            except EOFError:
                return True
            if answer in ("y", "yes", "1"):
                done[(item["item_id"], criterion)] = record(labeler, 1)
            elif answer in ("n", "no", "0"):
                done[(item["item_id"], criterion)] = record(labeler, 0)
            elif answer in ("s", "skip"):
                break
            elif answer in ("q", "quit"):
                return True
            else:
                print("Please type y, n, s or q.")
                continue
            save_all(out, pairs, done)
            break
    return False


def from_file(source: Path, pairs, done, labeler: str) -> list[str]:
    """Merge answers from a CSV. Returns the problems found (nothing is merged when there are any)."""
    valid = {(item["item_id"], criterion) for item, criterion in pairs}
    new: dict[tuple[str, str], dict] = {}
    problems: list[str] = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in ("item_id", "criterion", "label") if c not in (reader.fieldnames or [])]
        if missing:
            return [f"{source.name} is missing column(s): {', '.join(missing)}"]
        for number, row in enumerate(reader, start=2):
            key = (str(row["item_id"]).strip(), str(row["criterion"]).strip())
            label = str(row["label"]).strip()
            if key not in valid:
                problems.append(f"line {number}: no such item and criterion {key}")
            elif label not in ("0", "1"):
                problems.append(f"line {number}: label must be 0 or 1, found {label!r}")
            else:
                new[key] = record(labeler, int(label), str(row.get("note", "") or ""))
    if not problems:
        done.update(new)
    return problems


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Label the 24 items in the terminal (resumable), or read the labels from a file.",
        epilog="Exit codes: 0 saved, 1 problem with the data, 2 usage error.",
    )
    parser.add_argument("--labeler", default="me", help="a pseudonym for the labeler column (default: me)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the item order (default 0)")
    parser.add_argument("--out", type=Path, default=None, help="where to save (default: labels/mine/my_labels.csv)")
    parser.add_argument("--items", type=Path, default=None, help="items file (default: labels/items.csv)")
    parser.add_argument("--from-file", type=Path, default=None, help="read answers (item_id, criterion, label) from this CSV instead of asking")
    parser.add_argument("--status", action="store_true", help="say how many labels are done, then stop")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, ask: Callable[[str], str] = input) -> int:
    args = parse_args(argv)
    out = args.out if args.out is not None else repo_path(*DEFAULT_OUT)
    print("=== Label the items: yes or no, one criterion at a time ===")
    try:
        items = calibrate.load_items(args.items)
        pairs = pairs_in_order(items, args.seed)
        done = read_existing(out)
    except (OSError, ValueError) as exc:
        print(f"Could not read the items or your labels: {exc}", file=sys.stderr)
        return 2
    total = len(pairs)
    print(f"Labels file: {out.name}   (rubric: labels/rubric.md, version {RUBRIC_VERSION})")
    print(f"Done so far: {count_done(pairs, done)} of {total}")
    if args.status:
        print()
        print("=== Verdict ===")
        print(f"PASS - {count_done(pairs, done)} of {total} labels done")
        return 0
    if args.from_file is not None:
        try:
            problems = from_file(args.from_file, pairs, done, args.labeler)
        except OSError as exc:
            print(f"Could not read {args.from_file}: {exc}", file=sys.stderr)
            return 2
        if problems:
            for problem in problems[:10]:
                print(f"  problem: {problem}")
            print()
            print("=== Verdict ===")
            print(f"NEEDS ATTENTION - {len(problems)} problem(s) in {args.from_file.name}; nothing was saved")
            return 1
        quit_early = False
    else:
        try:
            quit_early = interactive(pairs, done, out, args.labeler, ask)
        except KeyboardInterrupt:
            quit_early = True
            print()
    try:
        save_all(out, pairs, done)
    except OSError as exc:
        print(f"Could not write {out}: {exc}", file=sys.stderr)
        return 2
    finished = count_done(pairs, done)
    print()
    print("=== Verdict ===")
    if finished == total:
        print(f"PASS - all {total} labels saved to {out.name}; the notebooks will use your labels from now on")
    else:
        why = "you stopped" if quit_early else "some were skipped"
        print(f"PASS - {finished} of {total} labels saved to {out.name} ({why}); run the command again to continue. "
              "Until all are done the notebooks use the reference labels and say so")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
