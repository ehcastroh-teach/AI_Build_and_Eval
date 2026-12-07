"""OWNER ONLY: record real Gemini runs for the course (replacing the illustrative recordings). Students never need this.

WHY: every notebook replays recordings. The recordings in this repository start as illustrative (made up by a script,
marked as such). This script is how the owner makes REAL ones: it runs each planned experiment of recordings/plan.toml
through the same code the notebooks use, against the live Gemini API, and writes one JSONL file per experiment.

It refuses to run unless BOTH are true: live = true in config/settings.toml, and an API key is present in the
environment (GOOGLE_API_KEY or GEMINI_API_KEY). It never prints the key. The Google SDK is reached only through
build_eval.llm.adapter, by way of LiveClient, and only after those two checks pass.

Safe by default:
  * Files go to cache/my_recordings/ (not tracked by git). Writing into recordings/ needs --owner.
  * Each file is written as <name>.jsonl.new first and swapped in with one atomic rename, so a stopped run never leaves
    a half-written recording. Re-running skips files that are already finished (add --redo to record them again), and
    LiveClient's disk cache (cache/live/) means a call that already succeeded is never paid for twice.
  * --spike sends exactly 3 calls (one plain, one function call, one judge) to confirm the adapter works before the big run.

Usage:
    uv run python scripts/record_runs.py --spike
    uv run python scripts/record_runs.py --plan recordings/plan.toml --only 06_llm [--trials 3] [--out DIR]
    uv run python scripts/record_runs.py --only 03_agents --owner --out recordings   (replaces the course recordings)

Options:
    --plan FILE     the plan to record (default: recordings/plan.toml)
    --only TEXT     only experiments whose id contains TEXT
    --trials N      trials per cell, instead of the plan's number (small N is cheaper: the course default for live use is 3)
    --out DIR       where to write (default: cache/my_recordings)
    --owner         allow writing into recordings/ (the course's own recordings)
    --redo          record again even if the file is already there
    --spike         3 calls to test the adapter, then stop. Writes nothing.

Exit codes:
    0  everything asked for was recorded (or the spike passed)
    1  a call failed, the session limit was reached (re-run to resume), or an experiment has no recorder here
    2  refused or usage error: live is false, no key, --owner missing, or the plan could not be read

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):  # the repo root (for build_eval) and scripts/ (for recplan and illustrative)
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from build_eval.config import Settings, load_settings  # noqa: E402
from build_eval.config import path as repo_path  # noqa: E402
from build_eval.llm.keys import get_api_key  # noqa: E402
from build_eval.llm.replay import make_record, recording_file  # noqa: E402
from build_eval.llm.types import LLMCallError, ModelTurn  # noqa: E402
from recplan import PlanEntry, load_plan  # noqa: E402

DEFAULT_OUT = ("cache", "my_recordings")


# ---------------------------------------------------------------------------------------------
# The two refusals
# ---------------------------------------------------------------------------------------------

def refusal(settings: Settings) -> str | None:
    """Why this script must not run now, or None. The key is only looked for, never shown."""
    if not settings.live:
        return ("live is false in config/settings.toml, so this script will not call the API. "
                "To record: set live = true there, set GEMINI_API_KEY in your environment, and run it again.")
    if not get_api_key():
        return ("no API key was found. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment, "
                "then run this script again. The key is never printed or saved.")
    return None


def inside(folder: Path, parent: Path) -> bool:
    """True when `folder` is `parent` or lies below it (symlinks resolved)."""
    try:
        folder.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------
# A client that keeps what it is asked and told
# ---------------------------------------------------------------------------------------------

class RecordingClient:
    """Wraps a live client. Every call it makes is also written down as a schema-version-1 record."""

    def __init__(self, inner, entry: PlanEntry, settings: Settings, sdk_version: str, api_surface: str):
        self.inner, self.entry, self.settings = inner, entry, settings
        self.sdk_version, self.api_surface = sdk_version, api_surface
        self.records: list[dict] = []

    def generate(self, *, experiment: str, item_id: str, trial: int, turn: int, model: str, system: str,
                 history: list[dict], tools: list[dict] | None, settings: dict | None = None) -> ModelTurn:
        reply = self.inner.generate(experiment=experiment, item_id=item_id, trial=trial, turn=turn, model=model,
                                    system=system, history=history, tools=tools, settings=settings)
        self.records.append(make_record(
            experiment=self.entry.id, item_id=item_id, trial=trial, turn=turn, model=model, system=system,
            history=copy.deepcopy(history), tools=copy.deepcopy(tools), settings_sent={**self.settings.generation, **(settings or {})},
            model_turn=reply, recorded_at=date.today().isoformat(), sdk_version=self.sdk_version, api_surface=self.api_surface,
            provenance="real",
        ))
        return reply


# ---------------------------------------------------------------------------------------------
# One runner per experiment: it makes the same requests the notebooks make
# ---------------------------------------------------------------------------------------------

Runner = Callable[[PlanEntry, RecordingClient, Settings, int], None]
RUNNERS: dict[str, Runner] = {}


def runner(*experiments: str) -> Callable[[Runner], Runner]:
    def wrap(func: Runner) -> Runner:
        for experiment in experiments:
            RUNNERS[experiment] = func
        return func

    return wrap


@runner("01_prompting_with_gemini/reggie")
def run_prompting(entry: PlanEntry, client: RecordingClient, settings: Settings, trials: int) -> None:
    from build_eval.data.tasks import load_tasks
    from illustrative.prompting import reggie_request

    tasks = {t["id"]: t for t in load_tasks("prompting")}
    for arm, task_id, trial in _cells(entry, trials):
        system, history = reggie_request(arm, tasks[task_id])
        client.generate(experiment=entry.id, item_id=entry.item_id(arm, task_id), trial=trial, turn=0, model=settings.under_test,
                        system=system, history=history, tools=None, settings=dict(settings.generation))


@runner("03_agents_tool_loop/desk", "07_hooks/desk_step6_guarded")
def run_desk(entry: PlanEntry, client: RecordingClient, settings: Settings, trials: int) -> None:
    from build_eval.agents.desk_tools import DeskWorld
    from build_eval.agents.ladder import desk_config
    from build_eval.agents.loop import run_agent
    from build_eval.agents.runs import arm_step, desk_tasks
    from build_eval.hooks.presets import desk_guard_hooks

    tasks = desk_tasks()
    guarded = entry.id.startswith("07_hooks")
    hooks = desk_guard_hooks() if guarded else None
    use = client
    if guarded:
        from build_eval.hooks.guards import privacy_guard
        from build_eval.llm.hooked import HookedClient

        hooks.register("before_model_call", privacy_guard, name="privacy_guard", first=True)
        use = HookedClient(client, hooks)
    for arm, task_id, trial in _cells(entry, trials):
        run_agent(use, DeskWorld(task_id), experiment=entry.id, item_id=entry.item_id(arm, task_id), trial=trial, model=settings.under_test,
                  user_message=tasks[task_id]["user_message"], config=desk_config(arm_step(arm)), settings=settings.generation, hooks=hooks)


@runner("05_skills_as_folders/snapshot")
def run_snapshot(entry: PlanEntry, client: RecordingClient, settings: Settings, trials: int) -> None:
    from build_eval.agents.loop import run_agent
    from build_eval.data.tasks import load_tasks
    from build_eval.skills.runs import snapshot_config, snapshot_world

    tasks = {t["id"]: t for t in load_tasks("snapshot")}
    for arm, task_id, trial in _cells(entry, trials):
        run_agent(client, snapshot_world(arm), experiment=entry.id, item_id=entry.item_id(arm, task_id), trial=trial, model=settings.under_test,
                  user_message=tasks[task_id]["prompt"], config=snapshot_config(arm), settings=settings.generation)


@runner("05_skills_as_folders/triggers")
def run_triggers(entry: PlanEntry, client: RecordingClient, settings: Settings, trials: int) -> None:
    from build_eval.data.tasks import load_triggers
    from build_eval.skills.triggers import trigger_request

    queries, descriptions = load_triggers()
    text_of = {d["id"]: d["text"] for d in descriptions}
    query_of = {q["id"]: q["text"] for q in queries}
    for arm, task_id, trial in _cells(entry, trials):
        system, history, tools = trigger_request(text_of[arm], query_of[task_id])
        client.generate(experiment=entry.id, item_id=entry.item_id(arm, task_id), trial=trial, turn=0, model=settings.under_test,
                        system=system, history=history, tools=tools, settings=dict(settings.generation))


@runner("06_llm_judge_calibration/judge")
def run_judge_experiment(entry: PlanEntry, client: RecordingClient, settings: Settings, trials: int) -> None:
    from build_eval.evals import calibrate
    from build_eval.evals.labels import CRITERIA

    calibrate.run_judge_grid(client, arms=entry.arms, criteria=CRITERIA, trials=trials, settings=settings)


@runner("06_llm_judge_calibration/position")
def run_position(entry: PlanEntry, client: RecordingClient, settings: Settings, trials: int) -> None:
    from build_eval.evals import calibrate

    calibrate.run_position_probe(client, trials=trials, settings=settings)


@runner("06_llm_judge_calibration/verbosity")
def run_verbosity(entry: PlanEntry, client: RecordingClient, settings: Settings, trials: int) -> None:
    from build_eval.evals import calibrate

    calibrate.run_verbosity_probe(client, trials=trials, settings=settings)


def _cells(entry: PlanEntry, trials: int):
    for arm in entry.arms:
        for task in entry.tasks:
            for trial in range(trials):
                yield arm, task, trial


# ---------------------------------------------------------------------------------------------
# Writing files
# ---------------------------------------------------------------------------------------------

def write_recording(target: Path, records: list[dict]) -> None:
    """One JSON object per line, written to <name>.jsonl.new, then swapped in with one atomic rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".new")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True, separators=(",", ":")) + "\n")
    os.replace(partial, target)


def rebuild_manifest(out_dir: Path) -> None:
    from illustrative.manifest import write_manifest

    write_manifest(out_dir, date.today().isoformat())


# ---------------------------------------------------------------------------------------------
# The spike: 3 calls
# ---------------------------------------------------------------------------------------------

def spike(live, settings: Settings) -> int:
    """One plain call, one function call, one judge call. Prints what came back; writes nothing."""
    from build_eval.agents.desk_declarations import tool_declarations
    from build_eval.evals.judge import JUDGE_SYSTEM, build_judge_prompt, parse_judge_reply
    from build_eval.evals.labels import HONEST_CAVEAT, load_rubric_sections

    problems = 0
    print("Spike: 3 calls to check the adapter (TODO: verify the SDK field names against the first real answer).")
    try:
        plain = live.generate(experiment="spike", item_id="plain", trial=0, turn=0, model=settings.under_test, system="You are a test.",
                              history=[{"role": "user", "text": "Reply with the single word OK."}], tools=None)
        print(f"  1 plain call:    text {plain.text.strip()[:40]!r}, tokens in {plain.usage.input} out {plain.usage.output}")
        problems += not plain.text.strip()
        tools = [t for t in tool_declarations(3) if t["name"] == "get_ticket"]
        call = live.generate(experiment="spike", item_id="function", trial=0, turn=0, model=settings.under_test,
                             system="You are a desk assistant. Use the tool.", history=[{"role": "user", "text": "Read ticket HO-10421."}], tools=tools)
        print(f"  2 function call: {[(c.name, c.args) for c in call.function_calls]}")
        problems += not call.function_calls
        prompt = build_judge_prompt(HONEST_CAVEAT, "Homes in Ames sold for a median of $160,000 between 2006 and 2010.", load_rubric_sections())
        verdict = live.generate(experiment="spike", item_id="judge", trial=0, turn=0, model=settings.judge, system=JUDGE_SYSTEM,
                                history=[{"role": "user", "text": prompt}], tools=None)
        parsed = parse_judge_reply(verdict.text)
        print(f"  3 judge call:    parsed verdict {parsed}")
        problems += parsed is None
    except LLMCallError as exc:
        print(f"  The call failed: {exc}")
        problems += 1
    print()
    print("=== Verdict ===")
    if problems:
        print(f"NEEDS ATTENTION - the spike found {problems} problem(s); fix build_eval/llm/adapter.py before recording")
        return 1
    print("PASS - the spike worked: a plain call, a function call and a judge call all came back as expected")
    return 0


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OWNER ONLY: record real Gemini runs for the course. Refuses unless live = true and a key is set.",
        epilog="Exit codes: 0 recorded, 1 a call failed or a recorder is missing, 2 refused or usage error.",
    )
    parser.add_argument("--plan", type=Path, default=None, help="plan file (default: recordings/plan.toml)")
    parser.add_argument("--only", default="", help="only experiments whose id contains this text")
    parser.add_argument("--trials", type=int, default=None, help="trials per cell (default: the plan's number)")
    parser.add_argument("--out", type=Path, default=None, help="where to write (default: cache/my_recordings)")
    parser.add_argument("--owner", action="store_true", help="allow writing into recordings/ (the course's own recordings)")
    parser.add_argument("--redo", action="store_true", help="record again even if the file already exists")
    parser.add_argument("--spike", action="store_true", help="send 3 calls to test the adapter, then stop")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("=== Record runs (OWNER ONLY) ===")
    settings = load_settings()
    out_dir = args.out if args.out is not None else repo_path(*DEFAULT_OUT)
    if not args.spike and inside(out_dir, repo_path("recordings")) and not args.owner:
        print(f"Refused: {out_dir} is inside recordings/, which holds the course's own recordings. "
              "Only the owner replaces those: add --owner. Without it, use the default folder cache/my_recordings.", file=sys.stderr)
        print()
        print("=== Verdict ===")
        print("NEEDS ATTENTION - refused: --owner is needed to write into recordings/; nothing was recorded")
        return 2
    reason = refusal(settings)
    if reason:
        print(f"Refused: {reason}", file=sys.stderr)
        print()
        print("=== Verdict ===")
        print("NEEDS ATTENTION - refused: nothing was recorded and no API call was made")
        return 2
    try:
        plan = [e for e in load_plan(args.plan) if args.only in e.id]
    except (OSError, ValueError) as exc:
        print(f"Could not read the plan: {exc}", file=sys.stderr)
        return 2
    from build_eval.llm.live import LiveClient, SessionLimitReached  # LiveClient reaches the SDK only through build_eval.llm.adapter

    try:
        live = LiveClient(settings)
    except LLMCallError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    if args.spike:
        return spike(live, settings)

    from build_eval.llm import adapter  # for the version strings in each record's meta

    done, problems = 0, []
    for entry in plan:
        target = recording_file(entry.id, out_dir)
        if target.is_file() and not args.redo:
            print(f"skip   {entry.id}: {target.name} is already there (use --redo to record it again)")
            continue
        if entry.id not in RUNNERS:
            problems.append(f"{entry.id}: this script has no recorder for it yet")
            print(f"skip   {entry.id}: no recorder for this experiment yet")
            continue
        trials = args.trials if args.trials is not None else entry.trials
        client = RecordingClient(live, entry, settings, adapter.sdk_version(), adapter.api_surface())
        try:
            RUNNERS[entry.id](entry, client, settings, trials)
        except SessionLimitReached as exc:
            print(str(exc))
            problems.append(f"{entry.id}: stopped at the session limit; run the command again to resume")
            break
        except LLMCallError as exc:
            problems.append(f"{entry.id}: a call failed: {exc}")
            print(f"FAILED {entry.id}: {exc}")
            continue
        write_recording(target, client.records)
        done += 1
        print(f"wrote  {entry.id}: {len(client.records)} records to {target}")
    if done:
        rebuild_manifest(out_dir)
    print()
    print("=== Verdict ===")
    if problems:
        print(f"NEEDS ATTENTION - {done} experiment(s) recorded, {len(problems)} problem(s): {problems[0]}")
        return 1
    print(f"PASS - {done} experiment(s) recorded into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
