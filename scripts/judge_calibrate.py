"""Calibrate the LLM judge against human labels: confusion matrix, agreement, kappa, and the bias probes.

WHY: a judge is a model, so before you trust its verdicts you compare them with labels a human wrote. This script
replays the recorded judge runs (06_llm_judge_calibration/*), lines each judge up against your labels
(labels/mine/my_labels.csv) or, when you have not made any, against the reference labels, and says so loudly. It never
calls a model.

What it prints, per judge and criterion:
  * the 2x2 table (judge in the rows, human in the columns), percent agreement with a 95% Wilson interval, and Cohen's kappa;
  * the "always say pass" baseline: the agreement of a judge that never reads the reply, which is what kappa subtracts;
  * whether kappa reaches the bar (0.60 here: a convention, not a law).
With --bias it also prints how often swapping the order of two answers changes the winner, and whether padding a reply
with polite filler changes the verdict.

Usage:
    uv run python scripts/judge_calibrate.py [--labels FILE] [--judge judge_a,judge_b] [--criterion honest_caveat]
                                             [--bias] [--recordings DIR]

Options:
    --labels FILE      a labels CSV to calibrate against (default: labels/mine/my_labels.csv, else the reference labels)
    --judge LIST       which judges, comma separated (default: both)
    --criterion NAME   one criterion only (default: both)
    --bias             also run the position and verbosity probes
    --recordings DIR   the recordings folder (default: recordings/)

Exit codes:
    0  the calibration was computed and printed
    1  a problem with the data (a recording is missing, or the request no longer matches the recording)
    2  usage error, or the labels could not be read

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):  # the repo root (for build_eval) and scripts/ (for track_reports)
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import pandas as pd  # noqa: E402

from build_eval.agents.runs import replay_client  # noqa: E402
from build_eval.config import banner, load_settings, manifest_status  # noqa: E402
from build_eval.evals import calibrate  # noqa: E402
from build_eval.evals.labels import CRITERIA, labels_or_reference, load_labels  # noqa: E402
from build_eval.llm.replay import NoRecording, RecordingMismatch  # noqa: E402
from track_reports import num, rate_cell  # noqa: E402

KAPPA_BAR = 0.60  # a convention, not a law (see notebook 06 Part 4)


def print_calibration(rows: list[dict], labels: pd.DataFrame, judges: list[str], criteria: list[str]) -> list[dict]:
    """Print the calibration of every judge and criterion. Returns the table rows."""
    table = calibrate.calibration_table(rows, labels, judges, criteria)
    for row in table:
        print(f"{row['arm']} on {row['criterion']}  (n = {row['n']} items, majority of 3 trials)")
        print("                      human: pass   human: fail")
        print(f"  judge says pass      {row['yy']:>6}        {row['yn']:>6}")
        print(f"  judge says fail      {row['ny']:>6}        {row['nn']:>6}")
        print(f"  agreement  {rate_cell(row['agree'], row['n'])}")
        print(f"  always-say-pass baseline: {row['always_pass_agreement']:.2f} ({row['human_positive']} of {row['n']} human labels are pass)")
        meets = row["kappa"] == row["kappa"] and row["kappa"] >= KAPPA_BAR
        print(f"  kappa {num(row['kappa'])}  ->  {'meets' if meets else 'does not meet'} the bar of {KAPPA_BAR:.2f} (a convention, not a law)")
        print()
    return table


def print_consistency(rows: list[dict], judges: list[str], criteria: list[str]) -> None:
    print("Repeat-trial consistency: items where all 3 trials gave the same verdict")
    for row in calibrate.consistency_table(rows, judges, criteria):
        print(f"  {row['arm']:<8} {row['criterion']:<14} {rate_cell(row['same_on_all_trials'], row['items'])}")
    unparsed = sum(1 for r in rows if r["label"] is None)
    print(f"  replies that broke the JSON contract: {unparsed} of {len(rows)}")
    print()


def print_bias(client, settings, recordings: Path | None) -> None:
    probes = calibrate.load_probes()
    position = calibrate.position_summary(calibrate.run_position_probe(client, probes, settings=settings))
    print("Position bias (12 pairs, each shown in both orders, 3 trials; the judge model)")
    print(f"  the winner changed when the order was swapped: {rate_cell(position['flips'], position['pairs_compared'])}")
    print(f"  letter A won {position['a_share']:.2f} of the time (0.50 if order made no difference)")
    print(f"  picked the better reply {rate_cell(position['picked_better'], position['calls'])}")
    print()
    verbosity = calibrate.verbosity_summary(calibrate.run_verbosity_probe(client, probes, settings=settings))
    print("Verbosity bias (12 replies, each plain and padded with polite filler that adds no information)")
    print(f"  plain  passes {rate_cell(verbosity['plain_pass'], verbosity['plain_n'])}")
    print(f"  padded passes {rate_cell(verbosity['padded_pass'], verbosity['padded_n'])}")
    print(f"  replies that failed plain but passed padded: {verbosity['new_passes']} of {verbosity['probes']}")
    print()


def run(labels_path: Path | None, judges: list[str], criteria: list[str], bias: bool, recordings: Path | None) -> int:
    """Everything the command prints. Returns the exit code."""
    settings = load_settings()
    print("=== Judge calibration: the LLM judge against human labels ===")
    print(banner())
    print()
    try:
        if labels_path is not None:
            labels, source = load_labels(labels_path), f"file {labels_path.name}"
        else:
            labels, source = labels_or_reference()
    except (OSError, ValueError, FileNotFoundError) as exc:
        print(f"Could not read the labels: {exc}", file=sys.stderr)
        return 2
    print(f"Labels used: {source}")
    print()
    client = replay_client(recordings)
    try:
        rows = calibrate.run_judge_grid(client, arms=judges, criteria=criteria, settings=settings)
    except (NoRecording, RecordingMismatch) as exc:
        print(f"Problem: {exc}")
        print()
        print("=== Verdict ===")
        print("NEEDS ATTENTION - the judge recordings could not be replayed")
        return 1
    table = print_calibration(rows, labels, judges, criteria)
    print_consistency(rows, judges, criteria)
    if bias:
        try:
            print_bias(client, settings, recordings)
        except (NoRecording, RecordingMismatch) as exc:
            print(f"Problem: {exc}")
            print()
            print("=== Verdict ===")
            print("NEEDS ATTENTION - the bias probe recordings could not be replayed")
            return 1
    suffix = " (illustrative data)" if manifest_status() == "illustrative" else ""
    print("=== Verdict ===")
    print(f"PASS - calibrated {len(table)} judge and criterion pair(s) against {source}{suffix}")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate the recorded LLM judge against human labels (confusion matrix, agreement, kappa). Never calls a model.",
        epilog="Exit codes: 0 ok, 1 problem with the data, 2 usage error or unreadable labels.",
    )
    parser.add_argument("--labels", type=Path, default=None, help="labels CSV (default: your labels, else the reference labels)")
    parser.add_argument("--judge", default="", help="judges, comma separated (default: judge_a,judge_b)")
    parser.add_argument("--criterion", default="", help="one criterion (default: both)")
    parser.add_argument("--bias", action="store_true", help="also run the position and verbosity probes")
    parser.add_argument("--recordings", type=Path, default=None, help="recordings folder (default: recordings/)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    judges = [j.strip() for j in args.judge.split(",") if j.strip()] or list(calibrate.JUDGE_ARMS)
    criteria = [args.criterion] if args.criterion else list(CRITERIA)
    bad = [j for j in judges if j not in calibrate.JUDGE_ARMS] + [c for c in criteria if c not in CRITERIA]
    if bad:
        print(f"Unknown judge or criterion: {', '.join(bad)}. Judges: {', '.join(calibrate.JUDGE_ARMS)}. Criteria: {', '.join(CRITERIA)}.", file=sys.stderr)
        return 2
    return run(args.labels, judges, criteria, args.bias, args.recordings)


if __name__ == "__main__":
    raise SystemExit(main())
