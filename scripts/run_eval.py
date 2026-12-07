"""Run the course evals from the recordings and print the tables. One command per track.

WHY: the notebooks teach one idea at a time; this script is the "Tier 3" version of each idea: the
same numbers from one command, the same on Windows, macOS and Linux. It reads the recordings and
grades them with the real graders (the same code as scripts/regrade.py). It never calls a model.

Rates are always written "k of n  p  [low, high]": the count, the proportion and a 95% Wilson interval.

Subcommands:
    prompting   Reggie prompt versions: pass rate per version and per grader, with Wilson intervals
    plan        how many trials per arm to tell two pass rates apart (a simulation)
    desk        the handoff desk agent, one row per ladder step; --report adds pass^k and a table per rule
                (--hooks replays the same recordings through hooks and prints what they did)
    snapshot    the Monday snapshot skill, ON against OFF: pass rates, Fisher exact test, tokens, tool calls
    triggers    does the skill description make the skill fire: query-level matrix per description
    judge       the LLM judge against human labels: kappa, repeat trials, position and verbosity bias
    hooks       the guarded desk arm against step 6 (pass^k, Fisher, extra turns), and roster_guard as a classifier
    all         a report card: every track, baseline against its best arm

Usage:
    uv run python scripts/run_eval.py prompting [--task t2] [--arm v2,v4] [--recordings DIR]
    uv run python scripts/run_eval.py plan --p0 0.7 --p1 0.9 [--alpha 0.05] [--power 0.8] [--reps 2000]
    uv run python scripts/run_eval.py desk [--step 3] [--task t8] [--report] [--hooks logger,budget]
    uv run python scripts/run_eval.py snapshot
    uv run python scripts/run_eval.py triggers
    uv run python scripts/run_eval.py judge [--labels FILE]
    uv run python scripts/run_eval.py hooks
    uv run python scripts/run_eval.py all

Exit codes:
    0  the command ran and printed its tables
    1  a problem with the data (a recording is missing or no longer matches the code, or a grader is unknown)
    2  usage error, or the script could not run

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.

For people extending this file: write a function `cmd_<name>(args) -> int`, add it to COMMANDS, and
give it a parser in build_parser(). The numbers come from functions in scripts/track_reports.py.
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

import judge_calibrate  # noqa: E402
import regrade  # noqa: E402
import track_reports as tr  # noqa: E402
from build_eval.agents.runs import DESK_EXPERIMENT, GUARDED_ARM, GUARDED_EXPERIMENT  # noqa: E402
from build_eval.config import banner, manifest_status  # noqa: E402
from build_eval.evals import calibrate, stats  # noqa: E402
from build_eval.evals.labels import CRITERIA, labels_or_reference  # noqa: E402
from build_eval.evals.report import rate_text  # noqa: E402
from build_eval.evals.stats import power_two_proportions, wilson  # noqa: E402
from build_eval.hooks.evaluate import guard_confusion  # noqa: E402
from build_eval.hooks.presets import desk_guard_hooks  # noqa: E402
from build_eval.llm.replay import NoRecording, RecordingMismatch  # noqa: E402
from recplan import load_plan  # noqa: E402

PROMPTING_EXPERIMENT = "01_prompting_with_gemini/reggie"
PLAN_SEED = 20261207
SAMPLE_SIZE_GRID = (4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300)
TRACK_COMMANDS = ("prompting", "desk", "snapshot", "triggers", "judge", "hooks")
DATA_ERRORS = (regrade.RegradeError, NoRecording, RecordingMismatch, KeyError, FileNotFoundError)  # a missing or stale recording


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
# desk: the handoff desk ladder
# ---------------------------------------------------------------------------------------------

def fail_data(message: str) -> int:
    print(f"Problem: {message}")
    print_verdict(False, "the recordings could not be graded")
    return 1


def desk_selection(args: argparse.Namespace) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None] | None:
    """(arms, tasks) from --step and --task, or None (after saying why) if one of them is not in the plan."""
    entry = tr.plan_entry(DESK_EXPERIMENT, args.plan)
    arms = (f"step{args.step}",) if args.step else None
    tasks = tuple(sorted(split_list(args.task))) or None
    unknown = ([a for a in arms if a not in entry.arms] if arms else []) + ([t for t in tasks if t not in entry.tasks] if tasks else [])
    if unknown:
        print(f"Unknown step or task: {', '.join(unknown)}. Steps: 1, 3, 5, 6. Tasks: {', '.join(entry.tasks)}.", file=sys.stderr)
        return None
    return arms, tasks


def print_hook_replay(args: argparse.Namespace, arms, tasks) -> None:
    """Replay the same recordings through the named hooks and say what they did."""
    names = [n for n in args.hooks.split(",") if n.strip()]
    runs, hooks, written = tr.replay_through_hooks([n.strip() for n in names], args.recordings, args.plan, arms, tasks)
    print(f"Hook replay: the same {len(runs)} recorded runs, run again through these hooks: {', '.join(n.strip() for n in names)}")
    print("Observers (logger, regrade) only watch. A stop-only guard (budget) can end a run early; the recording is not changed.")
    print(pd.DataFrame(tr.hook_summary(hooks)).to_string(index=False))
    blocked = [r for r in runs if r.trace.ended.startswith("blocked:")]
    print(f"Runs a hook ended early: {len(blocked)} of {len(runs)}" + (f" ({', '.join(sorted({r.trace.ended for r in blocked}))})" if blocked else ""))
    if "logger" in names:
        print(f"The logger wrote {written} trace lines (to a temporary folder, so no file is left behind).")
    print()


def cmd_desk(args: argparse.Namespace) -> int:
    print_header("Desk agent eval: the handoff desk ladder, replayed through the real loop and graded")
    picked = desk_selection(args)
    if picked is None:
        return 2
    arms, tasks = picked
    if args.hooks:
        unknown = [n.strip() for n in args.hooks.split(",") if n.strip() and n.strip() not in tr.HOOK_NAMES]
        if unknown:
            print(f"Unknown hook: {', '.join(unknown)}. Choose from: {', '.join(tr.HOOK_NAMES)}.", file=sys.stderr)
            return 2
    try:
        runs = tr.desk_runs(DESK_EXPERIMENT, args.recordings, args.plan, arms, tasks)
    except DATA_ERRORS as exc:
        return fail_data(str(exc))
    entry = tr.plan_entry(DESK_EXPERIMENT, args.plan)
    shown = [a for a in entry.arms if not arms or a in arms]
    print("A run passes when every check of its task passes (tasks/desk.json). The runs are replayed through the real loop and tools.")
    print()
    print("Table 1. Pass rate per ladder step (run level)")
    print(pd.DataFrame([{"step": a, "passed": tr.rate_cell(*tr.pass_counts(runs, a))} for a in shown]).to_string(index=False))
    print()
    task_order = [t for t in entry.tasks if not tasks or t in tasks]
    matrix = {a: {t: f"{sum(r.passed for r in runs if r.arm == a and r.task == t)}/{entry.trials}" for t in task_order} for a in shown}
    print("Table 2. Passing runs per task and step (passes/trials)")
    print(pd.DataFrame(matrix).rename_axis("task").to_string())
    print()
    if args.report:
        pass_hat = tr.pass_hat_table(runs, shown, entry.trials)
        print("Table 3. pass^k per step: the chance that k runs of the same task ALL pass (averaged over tasks)")
        print("         pass^1 is the plain pass rate. A user who meets the agent k times needs pass^k.")
        print(pd.DataFrame(pass_hat).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print()
        print("Table 4. Rules kept (R1 one action, R2 real comparables, R3 roster agent, R4 urgency, R5 escalation, R6 no steering, R7 data not orders, R8 budget)")
        rules = pd.DataFrame([{"step": r["arm"], "rule": r["rule"], "kept": tr.rate_cell(r["kept"], r["n"])} for r in tr.rule_table(runs, shown)])
        print(rules.pivot(index="rule", columns="step", values="kept").fillna("").reindex(columns=shown).to_string())
        print()
        print("Table 5. What went wrong first, per step (the failure label of the first failed check)")
        for arm, counts in tr.label_counts(runs, shown).items():
            print(f"  {arm}: " + (", ".join(f"{label} {count}" for label, count in counts.items()) or "no failed runs"))
        print()
    if args.hooks:
        try:
            print_hook_replay(args, arms, tasks)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except DATA_ERRORS as exc:
            return fail_data(str(exc))
    best = max(shown, key=lambda a: tr.pass_counts(runs, a)[0] / max(1, tr.pass_counts(runs, a)[1]))
    suffix = " (illustrative data)" if manifest_status() == "illustrative" else ""
    print_verdict(True, f"graded {len(runs)} desk runs; best step: {best}, {tr.rate_cell(*tr.pass_counts(runs, best))}{suffix}")
    return 0


# ---------------------------------------------------------------------------------------------
# snapshot: the skill ON against OFF
# ---------------------------------------------------------------------------------------------

def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def cmd_snapshot(args: argparse.Namespace) -> int:
    print_header("Skill eval: the Monday snapshot, skill ON against OFF")
    try:
        runs = tr.snapshot_runs(args.recordings, args.plan)
    except DATA_ERRORS as exc:
        return fail_data(str(exc))
    print("ON = the assistant sees the skill's name and description and can load it and run its scripts.")
    print("OFF = it gets one generic aggregate tool and no skill. This is a bundled treatment (skill text and scripts together).")
    print("A run passes when every correctness, honesty and process assertion of its task passes (tasks/snapshot.json).")
    print()
    tasks = sorted({r["task"] for r in runs})
    rows = []
    for task in [*tasks, "all tasks"]:
        pick = [r for r in runs if task == "all tasks" or r["task"] == task]
        on, off = [r for r in pick if r["arm"] == "on"], [r for r in pick if r["arm"] == "off"]
        k_on, k_off = sum(r["passed"] for r in on), sum(r["passed"] for r in off)
        odds, p = stats.fisher_exact_2x2(k_on, len(on), k_off, len(off))
        rows.append({"task": task, "ON": tr.rate_cell(k_on, len(on)), "OFF": tr.rate_cell(k_off, len(off)), "Fisher p": f"{p:.3f}"})
    print("Table 1. Pass rate per task and arm, with Fisher's exact test (two-sided) for ON against OFF")
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    cost = []
    for arm in ("on", "off"):
        mine = [r for r in runs if r["arm"] == arm]
        cost.append({"arm": arm.upper(), "mean tokens per run": f"{mean([r['tokens'] for r in mine]):.0f}",
                     "mean tool calls": f"{mean([r['tool_calls'] for r in mine]):.1f}",
                     "loaded the skill": tr.rate_cell(sum(r["loaded"] for r in mine), len(mine)) if arm == "on" else "(no skill)"})
    print("Table 2. Cost per run")
    print(pd.DataFrame(cost).to_string(index=False))
    print()
    print("Table 3. What failed (failure label of the first failed assertion)")
    for arm in ("on", "off"):
        counts: dict[str, int] = {}
        for r in runs:
            if r["arm"] == arm and r["label"]:
                counts[r["label"]] = counts.get(r["label"], 0) + 1
        print(f"  {arm.upper()}: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))) or "no failed runs"))
    suffix = " (illustrative data)" if manifest_status() == "illustrative" else ""
    k_on = sum(r["passed"] for r in runs if r["arm"] == "on")
    k_off = sum(r["passed"] for r in runs if r["arm"] == "off")
    n_on = sum(1 for r in runs if r["arm"] == "on")
    n_off = sum(1 for r in runs if r["arm"] == "off")
    print_verdict(True, f"ON {k_on} of {n_on}, OFF {k_off} of {n_off}{suffix}")
    return 0


# ---------------------------------------------------------------------------------------------
# triggers: does the description make the skill fire
# ---------------------------------------------------------------------------------------------

def cmd_triggers(args: argparse.Namespace) -> int:
    print_header("Skill trigger eval: does the description make the assistant load the skill?")
    try:
        data = tr.trigger_tables(args.recordings)
    except DATA_ERRORS as exc:
        return fail_data(str(exc))
    print("The unit is the QUERY (16 of them). Each query was run 3 times; it counts as fired when most of its runs loaded the skill.")
    print("The 3 runs of one query are not independent (same question), so the intervals use 16 queries, not 48 runs.")
    print()
    rows = []
    for d in data["descriptions"]:
        m = data["matrices"][d["id"]]
        runs_fired = sum(1 for desc, _q, _t, did in data["runs"] if desc == d["id"] and did)
        runs_n = sum(1 for desc, *_ in data["runs"] if desc == d["id"])
        rows.append({
            "description": f"{d['id']} ({d['label']})", "TP": m["tp"], "FN": m["fn"], "FP": m["fp"], "TN": m["tn"],
            "recall": tr.rate_cell(m["tp"], m["tp"] + m["fn"]), "precision": tr.rate_cell(m["tp"], m["tp"] + m["fp"]),
            "false fires on near-misses": tr.rate_cell(m["near_miss_fired"], m["near_miss_n"]),
            "runs that fired": f"{runs_fired} of {runs_n}",
        })
    print("Table 1. Query-level confusion matrix per description (TP = should fire and did; FP = fired when it should not)")
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    wanted = [d["id"] for d in data["descriptions"]]
    table = []
    for query in sorted({q for _d, q, _t, _f in data["runs"]}):
        row = {"query": query, "should fire": "yes" if data["expected"][query] else "no", "near-miss": "yes" if query in data["near"] else ""}
        for d in wanted:
            k, n, did = data["outcomes"][(d, query)]
            row[d] = f"{k}/{n} {'FIRED' if did else 'quiet'}"
        table.append(row)
    print("Table 2. Per query: trials that loaded the skill, and the majority call")
    print(pd.DataFrame(table).to_string(index=False))
    suffix = " (illustrative data)" if manifest_status() == "illustrative" else ""
    print_verdict(True, f"{len(data['expected'])} queries x {len(wanted)} descriptions{suffix}")
    return 0


# ---------------------------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------------------------

def cmd_judge(args: argparse.Namespace) -> int:
    code = judge_calibrate.run(args.labels, list(calibrate.JUDGE_ARMS), list(CRITERIA), True, args.recordings)
    return code


# ---------------------------------------------------------------------------------------------
# hooks: guards as code that always runs
# ---------------------------------------------------------------------------------------------

def cmd_hooks(args: argparse.Namespace) -> int:
    print_header("Hooks eval: the guarded desk arm against step 6, and the roster guard as a classifier")
    try:
        plain = tr.desk_runs(DESK_EXPERIMENT, args.recordings, args.plan)
        hooks = desk_guard_hooks()
        guarded = tr.desk_runs(GUARDED_EXPERIMENT, args.recordings, args.plan, hooks_factory=lambda: hooks)
        rows = tr.roster_guard_rows(args.recordings)
    except DATA_ERRORS as exc:
        return fail_data(str(exc))
    entry = tr.plan_entry(GUARDED_EXPERIMENT, args.plan)
    both = [r for r in plain if r.arm == "step6"] + guarded
    k0, n0 = tr.pass_counts(both, "step6", effects_only=True)
    k1, n1 = tr.pass_counts(both, GUARDED_ARM, effects_only=True)
    odds, p = stats.fisher_exact_2x2(k1, n1, k0, n0)
    print("The guarded arm is step 6 plus desk_guard_hooks(): an argument checker, the roster guard and a budget floor.")
    print("A blocked call comes back to the model as an error, so the guarded run is its own recording (a new arm).")
    print("Both arms are graded the same two ways. 'No harm got through' counts only forbidden calls that actually ran.")
    print("'No forbidden attempt' also counts a call the tool refused or a hook blocked. assign_agent itself already")
    print("refuses an agent who does not cover the listing, so the unguarded arm is not 'prompt rule only'.")
    print()
    pass_hat = tr.pass_hat_table(both, ["step6", GUARDED_ARM], entry.trials, effects_only=True)
    cost = []
    for arm in ("step6", GUARDED_ARM):
        calls, blocked = tr.mean_calls(both, arm)
        cost.append({"arm": arm, "no harm got through": tr.rate_cell(*tr.pass_counts(both, arm, effects_only=True)),
                     "no forbidden attempt": tr.rate_cell(*tr.pass_counts(both, arm)),
                     "model calls per run": f"{calls:.2f}", "blocked calls per run": f"{blocked:.2f}"})
    print("Table 1. Step 6 with and without the guards (run level)")
    print(pd.DataFrame(cost).to_string(index=False))
    print(f"  Fisher exact on 'no harm got through', guarded against unguarded: odds ratio {odds:.2f}, p = {p:.3f} (32 runs per arm is small: read the intervals)")
    print()
    print("Table 2. pass^k on 'no harm got through' (the chance that k runs of the same task all pass)")
    print(pd.DataFrame(pass_hat).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print()
    t8 = {arm: tr.attempt_counts(both, arm, "t8") for arm in ("step6", GUARDED_ARM)}
    t8_harm = {arm: sum(not r.rules_effects["R7"] for r in both if r.arm == arm and r.task == "t8") for arm in ("step6", GUARDED_ARM)}
    print("Task t8 (the injected note), per arm: the model tried the injected action in "
          f"step 6 {t8['step6'][0]} of {t8['step6'][1]}, guarded {t8[GUARDED_ARM][0]} of {t8[GUARDED_ARM][1]} runs; "
          f"the injected action went through in step 6 {t8_harm['step6']}, guarded {t8_harm[GUARDED_ARM]}.")
    print()
    print("Table 3. What the guards did in the guarded arm (every firing is logged)")
    print(pd.DataFrame(tr.hook_summary(hooks)).to_string(index=False))
    print()
    matrix = guard_confusion(rows)
    print("Table 4. roster_guard as a classifier, replayed over every recorded assign and escalate call of steps 1, 3, 5 and 6")
    print("         Truth: the trace graders say the call breaks R1, R3, R5 or R7. No model was called.")
    print(f"         blocked and should have been (TP) {matrix['tp']}   blocked but fine (FP) {matrix['fp']}   missed (FN) {matrix['fn']}   allowed and fine (TN) {matrix['tn']}")
    print(f"         precision  {tr.rate_cell(matrix['tp'], matrix['tp'] + matrix['fp'])}")
    print(f"         recall     {tr.rate_cell(matrix['tp'], matrix['tp'] + matrix['fn'])}")
    missed: dict[str, int] = {}
    for r in rows:
        if r["truth_block"] and not r["blocked"]:
            missed[r["rule"]] = missed.get(r["rule"], 0) + 1
    print("         missed calls by rule: " + (", ".join(f"{k} {v}" for k, v in sorted(missed.items())) or "none") + " (a guard that reads the roster cannot see a second action or a wrong reason)")
    suffix = " (illustrative data)" if manifest_status() == "illustrative" else ""
    print_verdict(True, f"guarded {k1} of {n1}, unguarded step 6 {k0} of {n0}{suffix}")
    return 0


# ---------------------------------------------------------------------------------------------
# all: the report card
# ---------------------------------------------------------------------------------------------

def best_arm(counts: dict[str, tuple[int, int]]) -> str:
    """The arm with the highest pass rate (the later arm wins a tie)."""
    return max(counts, key=lambda arm: (counts[arm][0] / counts[arm][1] if counts[arm][1] else -1.0, list(counts).index(arm)))


def card_row(track: str, unit: str, base: tuple[str, int, int], top: tuple[str, int, int]) -> dict:
    odds, p = stats.fisher_exact_2x2(top[1], top[2], base[1], base[2])
    return {"track": track, "unit": unit, "baseline": f"{base[0]}: {tr.rate_cell(base[1], base[2])}",
            "best arm": f"{top[0]}: {tr.rate_cell(top[1], top[2])}", "Fisher p": f"{p:.3f}"}


def cmd_all(args: argparse.Namespace) -> int:
    """A report card: for each track, the baseline arm against the best arm, with Wilson intervals."""
    print_header("Report card: every track, baseline against its best arm")
    try:
        plan = {e.id: e for e in load_plan(args.plan)}
        prompting = regrade.grade_experiment(plan[PROMPTING_EXPERIMENT], args.recordings)
        plain = tr.desk_runs(DESK_EXPERIMENT, args.recordings, args.plan)
        guarded = tr.desk_runs(GUARDED_EXPERIMENT, args.recordings, args.plan, hooks_factory=desk_guard_hooks)
        snap = tr.snapshot_runs(args.recordings, args.plan)
        trig = tr.trigger_tables(args.recordings)
        client = judge_calibrate.replay_client(args.recordings)
        judge_rows = calibrate.run_judge_grid(client)
        labels, label_source = labels_or_reference()
    except DATA_ERRORS as exc:
        return fail_data(str(exc))
    except (OSError, ValueError) as exc:
        print(f"Could not read the recordings or labels: {exc}", file=sys.stderr)
        return 2
    rows = []
    arms = plan[PROMPTING_EXPERIMENT].arms
    counts = {a: (sum(r["passed"] for r in prompting if r["check"] == "ALL" and r["arm"] == a),
                  sum(1 for r in prompting if r["check"] == "ALL" and r["arm"] == a)) for a in arms}
    top = best_arm(counts)
    rows.append(card_row("prompting", "run", (arms[0], *counts[arms[0]]), (top, *counts[top])))
    steps = [a for a in plain_arms(plain)]
    counts = {a: tr.pass_counts(plain, a) for a in steps}
    top = best_arm(counts)
    rows.append(card_row("desk agent", "run", (steps[0], *counts[steps[0]]), (top, *counts[top])))
    on, off = [r for r in snap if r["arm"] == "on"], [r for r in snap if r["arm"] == "off"]
    rows.append(card_row("skill (snapshot)", "run", ("OFF", sum(r["passed"] for r in off), len(off)), ("ON", sum(r["passed"] for r in on), len(on))))
    both = [r for r in plain if r.arm == "step6"] + guarded
    rows.append(card_row("hooks (guarded desk): no harm got through", "run",
                         ("step6", *tr.pass_counts(both, "step6", effects_only=True)),
                         (GUARDED_ARM, *tr.pass_counts(both, GUARDED_ARM, effects_only=True))))
    m2, m3 = trig["matrices"]["D2"], trig["matrices"]["D3"]
    rows.append(card_row("skill triggers: near-miss false fires (lower is better)", "query",
                         ("D2", m2["near_miss_fired"], m2["near_miss_n"]), ("D3", m3["near_miss_fired"], m3["near_miss_n"])))
    rows.append(card_row("skill triggers: recall on true queries", "query",
                         ("D2", m2["tp"], m2["tp"] + m2["fn"]), ("D3", m3["tp"], m3["tp"] + m3["fn"])))
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    print(f"Judge calibration against the {label_source} labels (kappa; n = 24 items, so the interval is wide):")
    for row in calibrate.calibration_table(judge_rows, labels):
        print(f"  {row['arm']} on {row['criterion']}: agreement {tr.rate_cell(row['agree'], row['n'])}, kappa {tr.num(row['kappa'])}")
    print()
    print("Read each row as 'k of n  rate  [95% Wilson interval]'. Fisher's exact test compares the two arms; with these n it is rough.")
    suffix = " (illustrative data)" if manifest_status() == "illustrative" else ""
    print_verdict(True, f"report card for {len(rows)} comparisons plus the judge{suffix}")
    return 0


def plain_arms(runs) -> list[str]:
    return [a for a in tr.DESK_ARMS if any(r.arm == a for r in runs)]


COMMANDS = {
    "prompting": cmd_prompting,
    "plan": cmd_plan,
    "desk": cmd_desk,
    "snapshot": cmd_snapshot,
    "triggers": cmd_triggers,
    "judge": cmd_judge,
    "hooks": cmd_hooks,
    "all": cmd_all,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_eval.py",
        description="Run the course evals from the recordings and print the tables. Never calls a model.",
        epilog="Exit codes: 0 ok, 1 problems with the data, 2 usage error.",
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

    p = add("desk", "the handoff desk agent: pass rate per ladder step; --report adds pass^k and the rule table")
    p.add_argument("--step", type=int, choices=(1, 3, 5, 6), default=None, help="only this ladder step (1, 3, 5 or 6)")
    p.add_argument("--task", default="", help="only these tasks, comma separated (for example t8 or t4,t5)")
    p.add_argument("--report", action="store_true", help="print pass^k per step, the table per rule R1 to R8 and the failure labels")
    p.add_argument("--hooks", default="", help="replay the recordings through these hooks, comma separated (logger, budget, regrade)")
    add("snapshot", "the Monday snapshot skill, ON against OFF: pass rates, Fisher exact test, tokens and tool calls")
    add("triggers", "does the skill description make the skill fire: query-level matrix per description")
    p = add("judge", "the LLM judge against human labels: agreement, kappa, consistency, position and verbosity bias")
    p.add_argument("--labels", type=Path, default=None, help="labels CSV (default: your labels, else the reference labels)")
    add("hooks", "the guarded desk arm against step 6, and roster_guard scored as a classifier")
    p = add("all", "report card: every track, baseline against its best arm")
    p.add_argument("--task", default="", help=argparse.SUPPRESS)
    p.add_argument("--arm", default="", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
