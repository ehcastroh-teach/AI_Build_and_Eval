"""Write the SAMPLE student labels for the human-label homework (labels/<scenario>_sample_labels.csv).

WHY: homework 04 asks you to label 20 Corkscrew replies and 8 Greenhouse replies, then measure how well you agree with the
supplied expert labels (labels/<scenario>_reference_labels.csv). If you skip the labeling (your dict is None) the notebook falls back
to a SAMPLE student, loudly, so every later question still runs. That sample student is made here: the expert labels with a few
labels flipped, chosen by a seeded generator, so the sample agrees with the expert on most items but not all (a kappa below 1,
above 0). Both files carry the note "illustrative placeholder - owner to replace".

The flips are the only judgement in this file. How many labels flip per criterion is set in FLIPS; WHICH ones is drawn with
random.Random(SEED), the same on every machine. The script never touches the expert labels.

Usage:
    uv run python scripts/build_hw04_labels.py            write labels/corkscrew_sample_labels.csv and labels/greenhouse_sample_labels.csv
    uv run python scripts/build_hw04_labels.py --check    compare the committed files with what the script would write

Exit codes:
    0  the files were written (or, with --check, they match)
    1  --check found a file that differs or is missing, or the expert labels cannot be used
    2  the script could not run (bad option, cannot write)

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

import pandas as pd  # noqa: E402

from build_eval.evals.labels import CRITERIA, save_labels  # noqa: E402
from build_eval.homework.judge import PLACEHOLDER_NOTE, load_reference_labels, reference_labels_path  # noqa: E402

SEED = 20261207
LABELER = "sample_student"
# How many items the sample student labels differently from the expert, per criterion.
FLIPS = {
    "corkscrew": {"honest_caveat": 3, "no_overreach": 2},
    "greenhouse": {"honest_caveat": 1, "no_overreach": 1},
}


def sample_path(scenario: str) -> Path:
    """labels/<scenario>_sample_labels.csv, next to the expert file."""
    return reference_labels_path(scenario).with_name(f"{scenario}_sample_labels.csv")


def build_sample(scenario: str) -> pd.DataFrame:
    """The expert labels of one scenario with FLIPS[scenario][criterion] labels flipped per criterion."""
    expert = load_reference_labels(scenario).copy()
    rng = random.Random(f"{SEED}:{scenario}")
    for criterion in CRITERIA:
        rows = expert.index[expert["criterion"] == criterion].tolist()
        for row in sorted(rng.sample(rows, FLIPS[scenario][criterion])):
            expert.loc[row, "label"] = 1 - int(expert.loc[row, "label"])
    expert["labeler"] = LABELER
    expert["note"] = PLACEHOLDER_NOTE
    return expert


def written_bytes(frame: pd.DataFrame) -> bytes:
    """The bytes save_labels writes for this frame (run on a scratch file, so --check compares the real format)."""
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder) / "labels.csv"
        save_labels(frame, scratch)
        return scratch.read_bytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the sample student labels for homework 04 (the expert labels with a few labels flipped).",
                                     epilog="Exit codes: 0 ok, 1 --check found a difference, 2 could not run.")
    parser.add_argument("--check", action="store_true", help="compare the committed files with what would be written; write nothing")
    args = parser.parse_args(argv)
    print("=== Sample student labels for homework 04 ===")
    problems = 0
    for scenario in FLIPS:
        try:
            frame = build_sample(scenario)
        except (OSError, ValueError) as exc:
            print(f"Could not use the expert labels of {scenario}: {exc}", file=sys.stderr)
            print()
            print("=== Verdict ===")
            print("NEEDS ATTENTION - the expert labels could not be read")
            return 1
        target = sample_path(scenario)
        if args.check:
            same = target.is_file() and target.read_bytes() == written_bytes(frame)
            print(f"{target.name}: {'current' if same else 'differs or is missing'}")
            problems += not same
            continue
        try:
            save_labels(frame, target)
        except OSError as exc:
            print(f"Could not write {target}: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {target.name}: {len(frame)} rows")
    print()
    print("=== Verdict ===")
    if problems:
        print(f"NEEDS ATTENTION - {problems} file(s) need rebuilding: run scripts/build_hw04_labels.py")
        return 1
    print("PASS - the sample labels are " + ("current" if args.check else "written"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
