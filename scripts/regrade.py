"""Recompute every grade from the recordings, and write them to cache/results.csv.

WHY: a grade is never stored as the truth. It is a pure function of a recorded reply and a task, so
when you change a grader (a tolerance, a word list) you do not re-run the model: you regrade. This
script does that for every experiment in recordings/plan.toml marked status = "implemented". Run it
twice and the file is byte-identical, because the rows are sorted and nothing in them depends on the
clock.

Output: one CSV row per check of every run, with the columns
    experiment, track, arm, task, trial, check, passed, label, detail
where `check` is a grader name (a name used twice in one task becomes name#1, name#2), plus two
summary checks per run: `ALL` (every grader passed: this is the run's pass/fail) and `contract`
(the reply followed its prompt's output format; it is reported but is not part of ALL).
`passed` is 1 or 0. `label` is the failure label of a failed check, empty when it passed.

Usage:
    uv run python scripts/regrade.py [--out FILE] [--recordings DIR] [--plan FILE] [--only TEXT]

Options:
    --out FILE         where to write the CSV (default: cache/results.csv)
    --recordings DIR   the recordings folder (default: recordings/)
    --plan FILE        the plan file (default: recordings/plan.toml)
    --only TEXT        regrade only experiments whose id contains TEXT

Exit codes:
    0  every implemented experiment was graded and the CSV was written
    1  a problem with the data (missing recording or cell, unknown grader, no regrader for a track)
    2  the script could not run (unreadable plan or recording, cannot write the CSV)

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.

For people extending this file: each track has one function, registered with @regrader("<track>") or set in
REGRADERS. It takes (entry, records) and returns a list of row dicts. The prompting one is below; the agent, hook,
skill and judge tracks live in scripts/lesson_grade.py (agents and hooks replay the real loop over the recording
and grade the Trace; skills grade the final reply and the tool calls; judge parses each verdict), and the homework
track in scripts/homework_grade.py. A track that has no function yet raises RegradeError (exit 1).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):  # the repo root (for build_eval) and scripts/ (for recplan)
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from build_eval.config import path as repo_path  # noqa: E402
from build_eval.data.tasks import load_tasks  # noqa: E402
from build_eval.evals.graders import grade_text  # noqa: E402
from build_eval.llm.replay import load_records, recording_file  # noqa: E402
from build_eval.prompting.contracts import extract_reply  # noqa: E402
from homework_grade import regrade_homework  # noqa: E402
from lesson_grade import regrade_agents, regrade_judge, regrade_skills  # noqa: E402
from recplan import PlanEntry, load_plan  # noqa: E402

FIELDS = ["experiment", "track", "arm", "task", "trial", "check", "passed", "label", "detail"]
SUMMARY_CHECKS = ("ALL", "contract")


class RegradeError(Exception):
    """A problem with the data that makes a grade impossible (the message says what and where)."""


Regrader = Callable[[PlanEntry, list[dict]], list[dict]]
REGRADERS: dict[str, Regrader] = {}


def regrader(track: str) -> Callable[[Regrader], Regrader]:
    """Decorator: register the function that turns one experiment's records into grade rows."""

    def wrap(func: Regrader) -> Regrader:
        REGRADERS[track] = func
        return func

    return wrap


def make_row(entry: PlanEntry, arm: str, task: str, trial: int, check: str, passed: bool, label: str | None, detail: str) -> dict:
    """One CSV row. Every regrader builds its rows with this, so the columns never drift apart."""
    return {
        "experiment": entry.id, "track": entry.track, "arm": arm, "task": task, "trial": trial,
        "check": check, "passed": int(passed), "label": label or "", "detail": detail,
    }


def check_names(specs: list[dict]) -> list[str]:
    """Grader names for one task; a name used more than once gets #1, #2, ... in order."""
    totals = Counter(spec["grader"] for spec in specs)
    seen: Counter = Counter()
    names = []
    for spec in specs:
        name = spec["grader"]
        seen[name] += 1
        names.append(name if totals[name] == 1 else f"{name}#{seen[name]}")
    return names


# ---------------------------------------------------------------------------------------------
# Prompting: text graders on the reply the buyer would read
# ---------------------------------------------------------------------------------------------

@regrader("prompting")
def regrade_prompting(entry: PlanEntry, records: list[dict]) -> list[dict]:
    """Grade every reply of 01 (and any single-turn prompting experiment) with the task's graders.

    The graders read `extract_reply(text, version=arm)["reply"]`: the message inside <reply>, not the hidden
    <reasoning>. A reply that broke the output format is graded on the parser's fallback text, and the
    `contract` row says so (passed 0, with the parser's error as the detail).
    """
    tasks = {t["id"]: t for t in load_tasks("prompting")}
    by_key = {(r["item_id"], int(r["trial"]), int(r["turn"])): r for r in records}
    rows: list[dict] = []
    for arm, task_id, trial in entry.cells():
        record = by_key.get((entry.item_id(arm, task_id), trial, 0))
        if record is None:
            raise RegradeError(f"{entry.id}: no record for {arm}/{task_id} trial {trial}")
        if task_id not in tasks:
            raise RegradeError(f"{entry.id}: task {task_id!r} is not in tasks/prompting.json")
        specs = tasks[task_id]["graders"]
        parsed = extract_reply(record["response"]["text"], version=arm)
        try:
            grades = grade_text(parsed["reply"], specs)
        except ValueError as exc:  # an unknown grader name in the task file
            raise RegradeError(f"{entry.id}: {exc}") from exc
        for name, grade in zip(check_names(specs), grades):
            rows.append(make_row(entry, arm, task_id, trial, name, grade.passed, grade.label, grade.detail))
        passed_all = all(g.passed for g in grades)
        rows.append(make_row(entry, arm, task_id, trial, "ALL", passed_all, None if passed_all else "FAILED_CHECK",
                             "Every grader passed." if passed_all else "At least one grader failed."))
        rows.append(make_row(entry, arm, task_id, trial, "contract", parsed["ok"], None if parsed["ok"] else "CONTRACT_BROKEN",
                             "The reply followed its output format." if parsed["ok"] else str(parsed["error"])))
    return rows


# ---------------------------------------------------------------------------------------------
# The other tracks. Their functions take (entry, records) and build rows with make_row; the bodies live in
# scripts/lesson_grade.py (agents, hooks, skills, judge) and scripts/homework_grade.py (homework).
# ---------------------------------------------------------------------------------------------

REGRADERS["agents"] = lambda entry, records: regrade_agents(entry, records, make_row, RegradeError)  # scripts/lesson_grade.py
REGRADERS["hooks"] = lambda entry, records: regrade_agents(entry, records, make_row, RegradeError)
REGRADERS["skills"] = lambda entry, records: regrade_skills(entry, records, make_row, RegradeError)
REGRADERS["judge"] = lambda entry, records: regrade_judge(entry, records, make_row, RegradeError)
REGRADERS["homework"] = lambda entry, records: regrade_homework(entry, records, make_row, RegradeError)  # scripts/homework_grade.py


# ---------------------------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------------------------

def grade_experiment(entry: PlanEntry, recordings_dir: Path | None = None) -> list[dict]:
    """Read one experiment's recordings and return its grade rows (unsorted)."""
    function = REGRADERS.get(entry.track)
    if function is None:
        raise RegradeError(f"{entry.id}: no regrader is registered for track {entry.track!r}")
    file = recording_file(entry.id, recordings_dir)
    if not file.is_file():
        raise RegradeError(f"{entry.id}: recording file {file.name} not found (run scripts/make_illustrative_recordings.py)")
    return function(entry, load_records(file))


def sort_rows(rows: list[dict]) -> list[dict]:
    """A fixed order, so two runs write the same bytes: experiment, arm, task, trial, then check."""
    return sorted(rows, key=lambda r: (r["experiment"], r["arm"], r["task"], int(r["trial"]), r["check"]))


def write_csv(rows: list[dict], target: Path) -> None:
    """UTF-8, LF line ends, header first. Opens with newline="" so Windows does not add carriage returns."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pass_summary(rows: list[dict]) -> dict[str, tuple[int, int]]:
    """{experiment: (runs that passed ALL, runs)}."""
    out: dict[str, list[int]] = {}
    for row in rows:
        if row["check"] == "ALL":
            counts = out.setdefault(row["experiment"], [0, 0])
            counts[0] += row["passed"]
            counts[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute every grade from the recordings into a CSV (regrade, do not re-run the model).",
        epilog="Exit codes: 0 ok, 1 problems with the data, 2 could not run.",
    )
    parser.add_argument("--out", type=Path, default=None, help="CSV to write (default: cache/results.csv)")
    parser.add_argument("--recordings", type=Path, default=None, help="recordings folder (default: recordings/)")
    parser.add_argument("--plan", type=Path, default=None, help="plan file (default: recordings/plan.toml)")
    parser.add_argument("--only", default="", help="regrade only experiments whose id contains this text")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.out if args.out is not None else repo_path("cache", "results.csv")
    print("=== Regrade: recompute every grade from the recordings ===")
    try:
        plan = load_plan(args.plan)
    except (OSError, ValueError) as exc:
        print(f"Could not read the plan: {exc}", file=sys.stderr)
        return 2

    rows: list[dict] = []
    problems: list[str] = []
    graded = 0
    for entry in plan:
        if not entry.implemented or args.only not in entry.id:
            continue
        try:
            entry_rows = grade_experiment(entry, args.recordings)
        except RegradeError as exc:
            problems.append(str(exc))
            continue
        except (OSError, ValueError, KeyError) as exc:
            print(f"Could not read the recordings of {entry.id}: {exc}", file=sys.stderr)
            return 2
        rows.extend(entry_rows)
        graded += 1
        passed, runs = pass_summary(entry_rows).get(entry.id, (0, 0))
        print(f"graded {entry.id}: {runs} runs, {passed} passed every grader")

    for problem in problems:
        print(f"  problem: {problem}")
    if problems:
        print()
        print("=== Verdict ===")
        print(f"NEEDS ATTENTION - {len(problems)} experiment(s) could not be graded; no file written")
        return 1

    rows = sort_rows(rows)
    try:
        write_csv(rows, out)
    except OSError as exc:
        print(f"Could not write {out}: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {out.name}: {len(rows)} rows")
    print()
    print("=== Verdict ===")
    print(f"PASS - {graded} experiment(s) regraded, {len(rows)} rows written to {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
