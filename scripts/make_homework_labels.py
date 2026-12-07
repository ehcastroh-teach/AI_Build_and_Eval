"""Write the homework judge items and the SUPPLIED reference labels (Corkscrew and Greenhouse).

WHY: homework 06 calibrates an LLM judge against human labels and must stand alone from homework 04, so it ships its own
labels. For each scenario this script writes two files in labels/:

    <scenario>_judge_items.csv        item_id, track, source_record, question, reply   (the replies to judge)
    <scenario>_reference_labels.csv   the course's label format (build_eval.evals.labels): one row per item and criterion

The items are replies of the other homework experiments, drawn with a seeded generator from the SAME builders that make
the illustrative recordings (scripts/illustrative/hw_*.py), and the labels are the ones a careful human gives each reply from
its text alone. The `note` column says "illustrative placeholder - owner to replace": when the owner re-records the homework,
this script must be rerun (or the labels replaced by hand) so that labels and replies match again. No model is called.

Usage:
    uv run python scripts/make_homework_labels.py [--out DIR] [--check]

Options:
    --out DIR   write the files to DIR instead of labels/
    --check     write nothing; exit 1 if the files in labels/ differ from what this script would write

Exit codes:
    0  the files were written (or, with --check, they are up to date)
    1  --check found a difference, or the items could not be drawn
    2  the script could not run (cannot write the files)

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):  # the repo root (for build_eval) and scripts/ (for illustrative)
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from build_eval.config import path as repo_path  # noqa: E402
from build_eval.evals.labels import load_labels  # noqa: E402
from build_eval.homework.judge import class_balance  # noqa: E402
from illustrative import load_builders  # noqa: E402
from illustrative.hw_judge import MIN_PER_CLASS, write_label_files  # noqa: E402

SCENARIOS = ("corkscrew", "greenhouse")


def build(root: Path) -> list[Path]:
    """Write every file under `root` and return the paths."""
    load_builders()
    written: list[Path] = []
    for scenario in SCENARIOS:
        written += write_label_files(scenario, root)
    return written


def differences(target: Path) -> list[str]:
    """Names of files in `target` that are missing or differ from what build() writes (compared as bytes)."""
    with tempfile.TemporaryDirectory() as tmp:
        fresh = build(Path(tmp))
        return [f.name for f in fresh if not (target / f.name).is_file() or (target / f.name).read_bytes() != f.read_bytes()]


def balance_problems(target: Path) -> list[str]:
    """Scenarios whose labels have fewer than the minimum positives or negatives for a criterion."""
    problems = []
    for scenario in SCENARIOS:
        labels = load_labels(target / f"{scenario}_reference_labels.csv")
        for criterion, counts in class_balance(labels).items():
            if min(counts.values()) < MIN_PER_CLASS[scenario]:
                problems.append(f"{scenario} {criterion}: {counts['positives']} positives and {counts['negatives']} negatives")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the homework judge items and reference labels.",
                                     epilog="Exit codes: 0 ok, 1 files differ or no draw, 2 could not run.")
    parser.add_argument("--out", type=Path, default=None, help="folder to write (default: labels/)")
    parser.add_argument("--check", action="store_true", help="write nothing; fail if labels/ is out of date")
    args = parser.parse_args(argv)
    target = args.out if args.out is not None else repo_path("labels")
    print("=== Homework labels (illustrative placeholders, never real human labels) ===")
    try:
        if args.check:
            stale = differences(target)
            problems = [f"{name} is missing or out of date" for name in stale]
        else:
            for file in build(target):
                print(f"wrote {file.name}")
            problems = balance_problems(target)
    except OSError as exc:
        print(f"Could not write the files: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"Could not draw the items: {exc}")
        problems = [str(exc)]
    for problem in problems:
        print(f"  problem: {problem}")
    print()
    print("=== Verdict ===")
    if problems:
        print(f"NEEDS ATTENTION - {len(problems)} problem(s)")
        return 1
    print("PASS - the homework labels are up to date" if args.check else "PASS - homework items and reference labels written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
