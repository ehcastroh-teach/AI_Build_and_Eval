"""Run the course evals from the recordings and print the tables. One command per track.

WHY: the notebooks teach one idea at a time; this script is the "Tier 3" version of each idea: the
same numbers from one command, the same on Windows, macOS and Linux. It reads the recordings and
grades them with the real graders (the same code as scripts/regrade.py). It never calls a model.

Subcommands:
    prompting   Reggie prompt versions: pass rate per version and per grader, with Wilson intervals
    plan        how many trials per arm to tell two pass rates apart (a simulation)
    desk        the handoff desk agent (not implemented yet)
    snapshot    the Monday snapshot skill, ON against OFF (not implemented yet)
    triggers    does the skill description make the skill fire (not implemented yet)
    judge       the LLM judge against human labels (not implemented yet)
    all         every track, then a verdict (exits 2 while any track is not implemented)

Usage:
    uv run python scripts/run_eval.py prompting [--task t2] [--arm v2,v4] [--recordings DIR]
    uv run python scripts/run_eval.py plan --p0 0.7 --p1 0.9 [--alpha 0.05] [--power 0.8] [--reps 2000]
    uv run python scripts/run_eval.py desk [--report] [--hooks logger,budget]
    uv run python scripts/run_eval.py all

Exit codes:
    0  the command ran and printed its tables
    1  a problem with the data (a recording is missing or a grader is unknown)
    2  usage error, a subcommand that is not implemented yet, or the script could not run

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.

For people extending this file: write a function `cmd_<name>(args) -> int`, add it to COMMANDS, and
give it a parser in build_parser(). `cmd_not_implemented` shows the pattern for the ones still open.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):  # the repo root (for build_eval) and scripts/ (for regrade)
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import pandas as pd  # noqa: E402

import regrade  # noqa: E402
from build_eval.config import banner, manifest_status  # noqa: E402
from build_eval.evals.report import rate_text  # noqa: E402
from build_eval.evals.stats import power_two_proportions, wilson  # noqa: E402
from recplan import load_plan  # noqa: E402

PROMPTING_EXPERIMENT = "01_prompting_with_gemini/reggie"
PLAN_SEED = 20261207
SAMPLE_SIZE_GRID = (4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300)
NOT_IMPLEMENTED_TRACKS = ("desk", "snapshot", "triggers", "judge")


# ---------------------------------------------------------------------------------------------
# Shared printing
# ---------------------------------------------------------------------------------------------

def print_header(title: str) -> None:
    print(f"=== {title} ===")
    print(banner())  # says ILLUSTRATIVE DATA in capitals when the manifest says the recordings are illustrative
    print()


def print_verdict(ok: bool, message: str) -> None:
    print()
    print("=== Verdict ===")
    print(("PASS - " if ok else "NEEDS ATTENTION - ") + message)


def interval_text(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return f"{low:.2f} to {high:.2f}"


def split_list(text: str) -> set[str]:
    """'v2,v4' gives {'v2', 'v4'}; an empty string gives an empty set (meaning no filter)."""
    return {part.strip() for part in text.split(",") if part.strip()}


# ---------------------------------------------------------------------------------------------
# prompting
# ---------------------------------------------------------------------------------------------

def prompting_tables(rows: list[dict], arm_order: tuple[str, ...], task_order: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """The three tables of the prompting command, as DataFrames (so a notebook can reuse them)."""
    overall: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_grader: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    per_task: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        arm, task, check, passed = row["arm"], row["task"], row["check"], row["passed"]
        if check == "ALL":
            overall[arm][0] += passed
            overall[arm][1] += 1
            per_task[(arm, task)][0] += passed
            per_task[(arm, task)][1] += 1
        elif check != "contract":
            name = check.split("#")[0]
            per_grader[(name, arm)][0] += passed
            per_grader[(name, arm)][1] += 1

    overall_df = pd.DataFrame(
        [{"version": arm, "passed": overall[arm][0], "runs": overall[arm][1],
          "rate": overall[arm][0] / overall[arm][1], "interval_95": interval_text(*overall[arm])}
         for arm in arm_order if arm in overall]
    )
    grader_df = pd.DataFrame(
        [{"grader": name, "version": arm, "k_of_n": rate_text(k, n), "k": k, "n": n}
         for (name, arm), (k, n) in sorted(per_grader.items(), key=lambda kv: (kv[0][0], arm_order.index(kv[0][1])))]
    )
    matrix = pd.DataFrame(
        {arm: {task: f"{per_task[(arm, task)][0]}/{per_task[(arm, task)][1]}" for task in task_order if (arm, task) in per_task}
         for arm in arm_order if any((arm, t) in per_task for t in task_order)}
    )
    matrix.index.name = "task"
    return {"overall": overall_df, "grader": grader_df, "matrix": matrix}


def cmd_prompting(args: argparse.Namespace) -> int:
    print_header("Prompting eval: Reggie prompt versions, graded from the recordings")
    try:
        plan = {entry.id: entry for entry in load_plan(args.plan)}
    except (OSError, ValueError) as exc:
        print(f"Could not read the plan: {exc}", file=sys.stderr)
        return 2
    entry = plan.get(PROMPTING_EXPERIMENT)
    if entry is None:
        print(f"The plan has no experiment {PROMPTING_EXPERIMENT}.")
        print_verdict(False, "no prompting experiment in the plan")
        return 1
    try:
        all_rows = regrade.grade_experiment(entry, args.recordings)
    except regrade.RegradeError as exc:
        print(f"Problem: {exc}")
        print_verdict(False, "the recordings could not be graded")
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"Could not read the recordings: {exc}", file=sys.stderr)
        return 2

    arms, tasks = split_list(args.arm), split_list(args.task)
    unknown = (arms - set(entry.arms)) | (tasks - set(entry.tasks))
    if unknown:
        print(f"Unknown version or task: {', '.join(sorted(unknown))}. Versions: {', '.join(entry.arms)}. Tasks: {', '.join(entry.tasks)}.")
        return 2
    rows = [r for r in all_rows if (not arms or r["arm"] in arms) and (not tasks or r["task"] in tasks)]
    arm_order = tuple(a for a in entry.arms if not arms or a in arms)
    task_order = tuple(t for t in entry.tasks if not tasks or t in tasks)
    tables = prompting_tables(rows, arm_order, task_order)

    print("A run passes when every grader on its task passes. 'k of n' counts runs; the interval is a 95% Wilson interval.")
    print()
    print("Table 1. Overall pass rate per prompt version")
    print(tables["overall"].to_string(index=False, formatters={"rate": "{:.2f}".format}))
    print()
    print("Table 2. Pass rate per grader (pooled over the tasks that use it)")
    print(tables["grader"][["grader", "version", "k_of_n"]].to_string(index=False))
    print()
    print("Table 3. Passing runs per task and version (each cell is passes/trials)")
    print(tables["matrix"].to_string())
    n_runs = int(tables["overall"]["runs"].sum()) if not tables["overall"].empty else 0
    suffix = " (illustrative data)" if manifest_status() == "illustrative" else ""
    print_verdict(True, f"graded {n_runs} runs from the recordings{suffix}")
    return 0


# ---------------------------------------------------------------------------------------------
# plan: how many trials?
# ---------------------------------------------------------------------------------------------

def sample_size_table(p0: float, p1: float, alpha: float, target: float, reps: int, seed: int,
                      grid: tuple[int, ...] = SAMPLE_SIZE_GRID) -> tuple[list[tuple[int, float]], int | None]:
    """Power at growing n per arm, and the smallest n that reaches `target` (None if the grid ends first).

    Power = how often Fisher's exact test (at level alpha) calls the two arms different, when their true
    pass rates are p0 and p1. It is a simulation (`reps` draws per row), so the n it finds is an estimate.
    The scan goes up the grid; when a grid point first reaches the target, the n between the previous
    grid point and this one are checked one by one to find the smallest.
    """
    table: list[tuple[int, float]] = []
    previous = 0
    for n in grid:
        power = power_two_proportions(p0, p1, n, reps, seed, alpha)
        table.append((n, power))
        if power >= target:
            for between in range(previous + 1, n):
                p = power_two_proportions(p0, p1, between, reps, seed, alpha)
                table.append((between, p))
                if p >= target:
                    table.sort()
                    return table, between
            table.sort()
            return table, n
        previous = n
    return table, None


def cmd_plan(args: argparse.Namespace) -> int:
    print("=== Sample size plan: how many trials per arm? ===")
    for name, value in (("--p0", args.p0), ("--p1", args.p1)):
        if not 0.0 < value < 1.0:
            print(f"{name} must be strictly between 0 and 1 (you gave {value}).", file=sys.stderr)
            return 2
    if args.p0 == args.p1:
        print("--p0 and --p1 are the same, so there is no difference to find.", file=sys.stderr)
        return 2
    if not 0.0 < args.alpha < 1.0 or not 0.0 < args.power < 1.0 or args.reps < 100:
        print("Need 0 < alpha < 1, 0 < power < 1 and at least 100 repetitions.", file=sys.stderr)
        return 2
    print(f"Question: how many trials per arm tell a pass rate of {args.p0:g} from {args.p1:g}?")
    print(f"Test: Fisher's exact test, two-sided, alpha = {args.alpha:g}. Target power: {args.power:g}.")
    print("Assumption: trials are independent (each one is a fresh draw with the same true pass rate).")
    print("Repeats of the same task are only roughly independent, so treat the answer as a minimum.")
    print(f"Method: simulation, {args.reps} repetitions per row, seed {args.seed}. The same seed gives the same table.")
    print()
    table, needed = sample_size_table(args.p0, args.p1, args.alpha, args.power, args.reps, args.seed)
    print(pd.DataFrame(table, columns=["n_per_arm", "power"]).to_string(index=False, formatters={"power": "{:.2f}".format}))
    print()
    if needed is None:
        print(f"No n up to {SAMPLE_SIZE_GRID[-1]} per arm reached power {args.power:g}.")
        print_verdict(False, "the grid ended before the target power was reached")
        return 1
    print(f"Smallest n per arm with power at least {args.power:g}: {needed} ({2 * needed} trials in all).")
    print_verdict(True, f"{needed} trials per arm to tell {args.p0:g} from {args.p1:g}")
    return 0


# ---------------------------------------------------------------------------------------------
# the rest: not implemented yet
# ---------------------------------------------------------------------------------------------

def cmd_not_implemented(args: argparse.Namespace) -> int:
    name = args.command
    print(f"=== {name} ===")
    print(f"The {name} command is not implemented yet.")
    print_verdict(False, f"{name}: not implemented yet")
    return 2


def cmd_all(args: argparse.Namespace) -> int:
    """Run every track command. Exit 2 if any is not implemented yet, 1 if any found a problem."""
    codes: dict[str, int] = {}
    for name in ("prompting", *NOT_IMPLEMENTED_TRACKS):
        sub = argparse.Namespace(**{**vars(args), "command": name})
        codes[name] = COMMANDS[name](sub)
        print()
    ok = [n for n, c in codes.items() if c == 0]
    open_ = [n for n, c in codes.items() if c == 2]
    bad = [n for n, c in codes.items() if c == 1]
    print("=== All tracks ===")
    print(f"ran: {', '.join(ok) or 'none'}; not implemented yet: {', '.join(open_) or 'none'}; problems: {', '.join(bad) or 'none'}")
    if bad:
        print_verdict(False, f"problems in: {', '.join(bad)}")
        return 1
    if open_:
        print_verdict(False, f"not implemented yet: {', '.join(open_)}")
        return 2
    print_verdict(True, "every track ran")
    return 0


COMMANDS = {
    "prompting": cmd_prompting,
    "plan": cmd_plan,
    "desk": cmd_not_implemented,
    "snapshot": cmd_not_implemented,
    "triggers": cmd_not_implemented,
    "judge": cmd_not_implemented,
    "all": cmd_all,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_eval.py",
        description="Run the course evals from the recordings and print the tables. Never calls a model.",
        epilog="Exit codes: 0 ok, 1 problems with the data, 2 usage error or not implemented yet.",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("--recordings", type=Path, default=None, help="recordings folder (default: recordings/)")
        p.add_argument("--plan", type=Path, default=None, help="plan file (default: recordings/plan.toml)")
        return p

    p = add("prompting", "pass rate per Reggie prompt version, with Wilson intervals")
    p.add_argument("--task", default="", help="only these tasks, comma separated (for example t2 or t2,t7)")
    p.add_argument("--arm", default="", help="only these prompt versions, comma separated (for example v2,v4)")

    p = add("plan", "how many trials per arm to tell two pass rates apart")
    p.add_argument("--p0", type=float, required=True, help="the baseline pass rate, between 0 and 1")
    p.add_argument("--p1", type=float, required=True, help="the improved pass rate, between 0 and 1")
    p.add_argument("--alpha", type=float, default=0.05, help="false alarm rate of the test (default 0.05)")
    p.add_argument("--power", type=float, default=0.8, help="target chance of detecting the difference (default 0.8)")
    p.add_argument("--reps", type=int, default=2000, help="simulation repetitions per row (default 2000)")
    p.add_argument("--seed", type=int, default=PLAN_SEED, help="random seed (default fixed, so the table repeats)")

    p = add("desk", "the handoff desk agent: pass^k per ladder step (not implemented yet)")
    p.add_argument("--report", action="store_true", help="print the pass^k table per ladder step")
    p.add_argument("--hooks", default="", help="hooks to apply, comma separated (for example logger,budget)")
    add("snapshot", "the Monday snapshot skill, ON against OFF (not implemented yet)")
    add("triggers", "does the skill description make the skill fire (not implemented yet)")
    add("judge", "the LLM judge against human labels (not implemented yet)")
    p = add("all", "every track, then a verdict")
    p.add_argument("--task", default="", help=argparse.SUPPRESS)
    p.add_argument("--arm", default="", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
