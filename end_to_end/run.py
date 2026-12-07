#!/usr/bin/env python3
"""The whole course in one run: a plain-English request becomes a checked, interactive dashboard.

Usage (from the repository root, on Windows, macOS or Linux):
    uv run python end_to_end/run.py            replay the recorded run (offline, no key, no network)
    uv run python end_to_end/run.py --open     the same, then open the dashboard in your browser
    uv run python end_to_end/run.py --live     run it for real on your own Gemini key (see README.md)

What happens:
  1. prompt.txt is the request. Reggie (an agent: the repo's own loop in build_eval/agents/loop.py) gets it,
     with hooks on: a privacy guard, a budget cap, a script allowlist, an argument check and a trace logger.
  2. The agent sees one skill's name and description, loads it, and runs its scripts. The scripts read
     data/ames.csv and compute every number. The agent only orchestrates and writes the summary.
  3. The harness grades the run with the repo's deterministic graders and checks every claim.
  4. The skill's build_dashboard.py renders out/dashboard.html: one file, no network needed to open it.

In replay mode the MODEL TURNS come from recorded/monday_dashboard.jsonl, an illustrative recording (written by
a script, not by a model; see make_recording.py). The TOOL and SCRIPT calls run for real, every time.

Exit codes: 0 the dashboard was written, 1 the run did not produce one (the message says why), 2 setup problem.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import webbrowser
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):  # `pipeline` lives here; build_eval lives one folder up
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

try:
    from pipeline import agent, paths
    from pipeline.claims import check_claims
    from pipeline.contract import parse_reply
    from pipeline.recording import RecordingClient, recording_info
    from pipeline.scorecard import build_scorecard
    from pipeline.timeline import build_timeline

    from build_eval.config import REPO_ROOT
    from build_eval.llm import LLMCallError, NoRecording, RecordingMismatch, SessionLimitReached
except ImportError as exc:  # most often: plain `python` outside the course environment
    print(f"Could not load the course code ({exc}).\n"
          "Fix: from the repository folder run `uv sync`, then `uv run python end_to_end/run.py`.", file=sys.stderr)
    sys.exit(2)

OUTPUTS = (paths.BUNDLE_NAME, paths.RUN_NAME, paths.EVALS_NAME, paths.DASHBOARD_NAME, f"{paths.EXPERIMENT}.jsonl")
ILLUSTRATIVE_NOTE = "Model turns replayed from an illustrative recording, not a measured run."


def say(text: str = "") -> None:
    print(text, flush=True)


def fail(code: int, text: str) -> int:
    print("\n" + text, file=sys.stderr, flush=True)
    return code


def clean(out_dir: Path) -> None:
    """Start from a clean state: remove what an earlier run wrote (never anything else)."""
    for name in OUTPUTS:
        (out_dir / name).unlink(missing_ok=True)
    (paths.WORK_DIR / paths.BUNDLE_NAME).unlink(missing_ok=True)


def bundle_path(trace) -> Path | None:
    """Where the agent's analyze.py call wrote the bundle (the value after --out), if it ran and succeeded."""
    for call in reversed(trace.tool_calls):
        args = call.args.get("args") or []
        is_analyze = call.name == "run_skill_script" and "analyze" in str(call.args.get("script")) and not call.is_error
        if is_analyze and "--out" in args and args.index("--out") + 1 < len(args):
            return REPO_ROOT / args[args.index("--out") + 1]
    return None


def render(bundle: Path, run_file: Path, evals_file: Path, out: Path) -> tuple[bool, str]:
    """Run the skill's build_dashboard.py, the same way the loader runs a script: Python, no shell."""
    script = paths.SKILL_DIR / "scripts" / "build_dashboard.py"
    done = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(script), str(bundle), str(run_file), str(evals_file), "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=False,
    )
    return done.returncode == 0, (done.stdout + done.stderr).strip()


def write_json(file: Path, data: dict) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=1, ensure_ascii=False)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prompt -> agent -> skill -> scripts -> dashboard -> evals, in one run.")
    parser.add_argument("--live", action="store_true", help="call Gemini with your own key instead of replaying")
    parser.add_argument("--open", action="store_true", help="open the dashboard in your browser when it is done")
    parser.add_argument("--out", type=Path, help="output folder (default: end_to_end/out, or end_to_end/out/live with --live)")
    parser.add_argument("--prompt", type=Path, default=paths.PROMPT_FILE,
                        help="the request file (default: end_to_end/prompt.txt)")
    parser.add_argument("--recordings", type=Path, default=paths.RECORDED_DIR,
                        help="folder that holds monday_dashboard.jsonl (replay only)")
    args = parser.parse_args(argv)

    shipped = args.recordings.resolve() == paths.RECORDED_DIR.resolve()
    default_out = paths.LIVE_OUT_DIR if args.live else (paths.OUT_DIR if shipped else paths.OUT_DIR / "replay")
    out_dir = (args.out or default_out).resolve()  # a replay of your own recording never overwrites the sample
    try:
        prompt = paths.read_text(args.prompt)
    except OSError as exc:
        return fail(2, f"Could not read the request file {args.prompt}: {exc}")
    if not prompt:
        return fail(2, f"The request file {args.prompt} is empty. Write your request in it and run again.")
    say("=== Monday market dashboard: end-to-end run ===")
    say(f"Mode: {'LIVE (your key, real model calls)' if args.live else 'replay (offline, no key, no network)'}")
    clean(out_dir)
    removed = agent.tidy_skill_folder()
    if removed:
        say(f"Removed operating-system junk files from the skill folder: {', '.join(removed)}")

    if args.live:
        from build_eval.config import load_settings
        model, recorded_at = load_settings().under_test, date.today().isoformat()
    else:
        recording = args.recordings / f"{paths.EXPERIMENT}.jsonl"
        info = recording_info(recording)
        if info is None:
            return fail(2, f"No recording at {recording}. Fix: run `uv run python end_to_end/make_recording.py`.")
        model, recorded_at = info["model"], info["recorded_at"]
        if info["provenance"] == "illustrative":
            say(ILLUSTRATIVE_NOTE + " Tool and script calls run for real.")
    say(f"Model: {model}")

    try:
        setup = agent.build(live=args.live, out_dir=out_dir, model=model, recordings_dir=args.recordings.resolve())
    except LLMCallError as exc:
        return fail(2, f"Live mode could not start: {exc}")
    recorder = None
    if args.live:
        from build_eval.llm import adapter  # live only: the adapter is the one file that touches the SDK

        recorder = RecordingClient(setup.client.inner, recorded_at=date.today().isoformat(),
                                   sdk_version=adapter.sdk_version(), api_surface=adapter.api_surface(), provenance="real")
        setup.client.inner = recorder
    say("Hooks: " + ", ".join(f"{name} ({point}, {posture})" for point, name, posture in setup.hooks.describe()))

    self_test = agent.privacy_self_test()
    say(f"\n[1/4] Agent run. Request: {prompt.splitlines()[0][:70]}...")
    try:
        trace = agent.run(setup, prompt)
    except (RecordingMismatch, NoRecording) as exc:
        return fail(2, f"{exc}\n\nThe recording answers the request in prompt.txt exactly as shipped. If you edited "
                       "prompt.txt (or a skill file), either undo the edit (the original text is in end_to_end/README.md, "
                       "or run `git checkout end_to_end/prompt.txt`) or run it for real with --live "
                       "(see end_to_end/README.md, 'Go live').")
    except SessionLimitReached as exc:
        return fail(1, str(exc))
    finally:
        if recorder is not None and recorder.records:
            saved = recorder.write(out_dir / "recording" / f"{paths.EXPERIMENT}.jsonl")
            say(f"Your live run is saved as a recording: {saved}")
    for step in trace.events:
        if step["blocked"]:
            say(f"  hook {step['hook']} BLOCKED on turn {step['turn'] + 1}: {step['reason']}")
    say(f"  ended: {trace.ended} after {trace.n_model_calls} model calls and {len(trace.tool_calls)} tool calls")
    if trace.blocked_by == "privacy_guard":
        return fail(1, "The privacy guard stopped the run before a model call, so nothing was sent. Remove the "
                       "private text (a key, an email, a phone number) from prompt.txt and run again.")
    if trace.blocked_by:
        say(f"  note: {trace.blocked_by} stopped the run early; the dashboard shows what it produced.")

    bundle_file = bundle_path(trace)
    if bundle_file is None or not bundle_file.is_file():
        return fail(1, "The agent never ran analyze.py successfully, so there is nothing to chart. That is a finding "
                       f"about the model, not a crash: read the trace in {out_dir / (paths.EXPERIMENT + '.jsonl')}.")
    bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
    out_bundle = out_dir / paths.BUNDLE_NAME
    out_bundle.write_text(bundle_file.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    say("\n[2/4] Checking the reply and every claim against the script's numbers")
    reply = parse_reply(trace.final_text)
    claim_results = check_claims(reply["claims"], bundle, reply["narrative"])
    for problem in reply["problems"]:
        say(f"  contract: {problem}")
    for c in claim_results:
        if c["verdict"] != "verified":
            say(f"  claim {c['id']} {c['verdict'].upper()}: \"{c['text']}\" ({c['detail']})")

    say("\n[3/4] Grading the run (deterministic graders, hook checks, repeated script runs)")
    timeline = build_timeline(trace, setup.observers, setup.world.system_block())
    scorecard = build_scorecard(prompt=prompt, trace=trace, reply=reply, claim_results=claim_results, bundle=bundle,
                                self_test=self_test, max_turns=agent.MAX_TURNS, max_tool_calls=agent.MAX_TOOL_CALLS)
    turns = setup.observers["turn_log"].records
    provenance = sorted({t["provenance"] for t in turns})
    run = {
        "schema": "ames_market_dashboard/run/1",
        "meta": {
            "mode": "live" if args.live else "replay",
            "provenance": provenance,
            "illustrative": "illustrative" in provenance,
            "note": ILLUSTRATIVE_NOTE if "illustrative" in provenance else "Model turns from a live run on your key.",
            "model": model,
            "model_ids": sorted({str(t["model_id"]) for t in turns}),
            "recorded_at": recorded_at,
            "data": "Ames, Iowa home sales 2006-2010 (De Cock 2011), end_to_end/data/ames.csv",
            "company": "GodZillow and Reggie are fictional.",
        },
        "prompt": prompt,
        "system_prompt": setup.config.system,
        "skill": {"name": paths.SKILL_NAME, "files": sorted(p.relative_to(paths.SKILL_DIR).as_posix()
                                                             for p in paths.SKILL_DIR.rglob("*") if p.is_file())},
        "hooks": [{"point": p, "hook": n, "posture": s} for p, n, s in setup.hooks.describe()],
        "reply": reply,
        "claims": claim_results,
        "timeline": timeline,
        "privacy_self_test": self_test,
    }
    run_file, evals_file = out_dir / paths.RUN_NAME, out_dir / paths.EVALS_NAME
    write_json(run_file, run)
    write_json(evals_file, scorecard)
    g = scorecard["grader_counts"]
    c = scorecard["claims"]
    say(f"  graders passed: {g['passed']} of {g['total']}")
    say(f"  claims verified: {c['k']} of {c['n']} (95% Wilson interval {c['wilson95'][0]:.2f} to {c['wilson95'][1]:.2f})")
    say(f"  verdict: {scorecard['verdict'].upper()}")
    for reason in scorecard["reasons"]:
        say(f"    - {reason}")

    say("\n[4/4] Rendering the dashboard with the skill's build_dashboard.py")
    dashboard = out_dir / paths.DASHBOARD_NAME
    ok, message = render(out_bundle, run_file, evals_file, dashboard)
    if not ok:
        return fail(1, f"build_dashboard.py failed: {message}")
    say(f"  {dashboard}")
    say("\nOpen that file in any browser (double-click it). It needs no network.")
    if args.open:
        webbrowser.open(dashboard.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
