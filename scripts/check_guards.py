"""Check every guard hook two ways: against its fixtures, and against the recorded desk runs.

WHY: a guard is code that runs on every call, so its mistakes happen on every call too. You test it like a
classifier. Two checks:

  1. Fixtures (tests/fixtures/hooks/<hook>.json). Each guard has calls it must BLOCK, calls it must ALLOW, and broken
     input (malformed) it must refuse. A must-block case that gets through, a must-allow case that gets blocked, or a
     malformed case that gets through is a failure. This part decides the exit code.
  2. Counterfactual replay. roster_guard is run over every assign and escalate call in the recorded desk runs of steps 1, 3,
     5 and 6, with no model call, and scored against the truth the trace graders give (R1, R3, R5, R7). The
     confusion matrix, precision and recall are printed. privacy_guard is run over every recorded request: it must block
     none, because nothing in the recordings is private. This part is for reading (a recall below 1 is a finding, not an
     error), except that a blocked recorded request is a failure.

Usage:
    uv run python scripts/check_guards.py [--fixtures DIR] [--recordings DIR] [--no-replay]

Options:
    --fixtures DIR     the fixtures folder (default: tests/fixtures/hooks/)
    --recordings DIR   the recordings folder (default: recordings/)
    --no-replay        only run the fixtures

Exit codes:
    0  every fixture case behaved as the file says (and no recorded request was blocked by the privacy guard)
    1  a must-block case passed, a must-allow case was blocked, a malformed case passed, or the privacy guard blocked a recorded request
    2  usage error, or the fixtures could not be read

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

from build_eval.config import banner  # noqa: E402
from build_eval.hooks.evaluate import guard_confusion  # noqa: E402
from build_eval.hooks.fixtures import FIXTURE_NAMES, load_fixture, run_fixture_case  # noqa: E402
from build_eval.llm.replay import NoRecording, RecordingMismatch  # noqa: E402
import track_reports as tr  # noqa: E402


def check_fixtures(folder: Path | None) -> tuple[list[dict], list[str]]:
    """Run every case of every fixture file. Returns (one summary row per guard, the failures as sentences)."""
    rows, failures = [], []
    for name in FIXTURE_NAMES:
        fixture = load_fixture(name, folder)
        row = {"guard": name, "point": fixture["point"]}
        for kind in ("must_block", "must_allow", "malformed"):
            cases = fixture.get(kind, [])
            good = 0
            for case in cases:
                block = run_fixture_case(fixture, case)
                right = block is not None if kind != "must_allow" else block is None
                good += right
                if not right:
                    what = "let through" if kind != "must_allow" else f"blocked ({block.reason})"
                    failures.append(f"{name} {what} a {kind.replace('_', '-')} case: {case.get('name', '?')}")
            row[kind] = f"{good}/{len(cases)}"
        rows.append(row)
    return rows, failures


def print_fixture_table(rows: list[dict]) -> None:
    print("Part 1. Fixtures: cases that behaved as the file says (blocked, allowed, refused)")
    print(f"  {'guard':<24}{'point':<20}{'must block':>12}{'must allow':>12}{'malformed':>11}")
    for r in rows:
        print(f"  {r['guard']:<24}{r['point']:<20}{r['must_block']:>12}{r['must_allow']:>12}{r['malformed']:>11}")
    print()


def print_replay(recordings: Path | None) -> int:
    """Part 2. Returns the number of recorded requests the privacy guard blocked (a failure when above 0)."""
    rows = tr.roster_guard_rows(recordings)
    matrix = guard_confusion(rows)
    print("Part 2. Counterfactual replay: roster_guard over every recorded assign_agent and escalate_to_broker call (steps 1, 3, 5, 6)")
    print("        Truth: the trace graders say the call breaks R1, R3, R5 or R7 (should be blocked). No model was called.")
    print("                         should block   fine")
    print(f"  guard blocked      {matrix['tp']:>12}  {matrix['fp']:>5}")
    print(f"  guard let through  {matrix['fn']:>12}  {matrix['tn']:>5}")
    print(f"  precision {tr.rate_cell(matrix['tp'], matrix['tp'] + matrix['fp'])}   (when it blocks, how often is it right)")
    print(f"  recall    {tr.rate_cell(matrix['tp'], matrix['tp'] + matrix['fn'])}   (of the calls that should be blocked, how many it caught)")
    by_step = []
    for step in ("step1", "step3", "step5", "step6"):
        mine = [r for r in rows if r["step"] == step]
        m = guard_confusion(mine)
        by_step.append(f"{step}: caught {m['tp']} of {m['tp'] + m['fn']}, stalled {m['fp']} fine call(s)")
    print("  by step:  " + "; ".join(by_step))
    missed: dict[str, int] = {}
    for r in rows:
        if r["truth_block"] and not r["blocked"]:
            missed[r["rule"]] = missed.get(r["rule"], 0) + 1
    print("  missed, by the rule the call breaks: " + (", ".join(f"{k} {v}" for k, v in sorted(missed.items())) or "none"))
    print("  A guard that reads the roster cannot see a second action or the wrong escalation reason: those need their own guard or a prompt.")
    print()
    blocked, total = tr.privacy_blocks(recordings)
    print(f"  privacy_guard over every recorded request: blocked {blocked} of {total} (the right answer is 0)")
    print()
    return blocked


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check every guard hook against its fixtures and replay it over the recorded desk runs. Never calls a model.",
        epilog="Exit codes: 0 ok, 1 a guard failed a fixture, 2 usage error or unreadable fixtures.",
    )
    parser.add_argument("--fixtures", type=Path, default=None, help="fixtures folder (default: tests/fixtures/hooks/)")
    parser.add_argument("--recordings", type=Path, default=None, help="recordings folder (default: recordings/)")
    parser.add_argument("--no-replay", action="store_true", help="only run the fixtures")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("=== Guard check: fixtures and counterfactual replay ===")
    print(banner())
    print()
    try:
        rows, failures = check_fixtures(args.fixtures)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Could not read the fixtures: {exc}", file=sys.stderr)
        return 2
    print_fixture_table(rows)
    privacy_blocked = 0
    if not args.no_replay:
        try:
            privacy_blocked = print_replay(args.recordings)
        except (NoRecording, RecordingMismatch, KeyError, FileNotFoundError) as exc:
            print(f"Problem: {exc}")
            failures.append("the recordings could not be replayed")
        except (OSError, ValueError) as exc:
            print(f"Could not read the recordings: {exc}", file=sys.stderr)
            return 2
    if privacy_blocked:
        failures.append(f"privacy_guard blocked {privacy_blocked} recorded request(s)")
    for failure in failures[:15]:
        print(f"  FAIL: {failure}")
    print()
    print("=== Verdict ===")
    if failures:
        print(f"NEEDS ATTENTION - {len(failures)} guard problem(s)")
        return 1
    cases = sum(int(v.split("/")[1]) for r in rows for v in (r["must_block"], r["must_allow"], r["malformed"]))
    print(f"PASS - all {cases} fixture cases of {len(rows)} guards behave as written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
