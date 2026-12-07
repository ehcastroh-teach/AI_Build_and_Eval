#!/usr/bin/env python3
"""Write recorded/monday_dashboard.jsonl: the ILLUSTRATIVE recording that run.py replays.

Usage:
    uv run python end_to_end/make_recording.py            write the recording
    uv run python end_to_end/make_recording.py --check    write it to a temporary folder and compare (exit 1 if it differs)

No model is called. pipeline/illustrative.py plays Reggie with a fixed policy, inside the repo's real loop, with
the real hooks, and the skill's scripts really run against data/ames.csv. Its final summary is filled from the
scripts' own output. Every turn is saved with provenance "illustrative" and model id "ILLUSTRATIVE-NOT-A-MODEL",
so nothing downstream can mistake it for a measured run.

Run it again whenever prompt.txt, the system prompt, the skill, a script or the data changes: the recording holds
every request, and replay refuses a request that does not match. The test suite runs --check.

Exit codes: 0 written (or unchanged with --check), 1 the recording would change, 2 the run itself failed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from pipeline import agent, illustrative, paths
from pipeline.recording import RecordingClient

from build_eval.llm import ScriptedClient
from build_eval.llm.replay import ReplayClient


def generate(target: Path, scratch: Path) -> tuple[Path, object]:
    """Run the illustrative policy through the real loop and write the recording to `target`."""
    from build_eval.config import load_settings

    model = load_settings().under_test
    agent.tidy_skill_folder()
    setup = agent.build(live=False, out_dir=scratch, model=model)
    recorder = RecordingClient(ScriptedClient(illustrative.policy), recorded_at=illustrative.RECORDED_AT,
                               sdk_version="none", api_surface="illustrative", provenance="illustrative")
    setup.client.inner = recorder
    trace = agent.run(setup, paths.read_text(paths.PROMPT_FILE))
    if trace.ended != "answer":
        raise RuntimeError(f"the illustrative run ended with {trace.ended!r}, not an answer")
    recorder.write(target)
    # Prove the file replays: the repo's ReplayClient must answer every request with the same reply.
    replay = agent.build(live=False, out_dir=scratch, model=model)
    replay.client.inner = ReplayClient(target.parent)
    again = agent.run(replay, paths.read_text(paths.PROMPT_FILE))
    if again.final_text != trace.final_text:
        raise RuntimeError("the recording does not replay to the same reply")
    return target, trace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the illustrative recording for the end-to-end example.")
    parser.add_argument("--check", action="store_true", help="compare with the committed recording instead of writing")
    args = parser.parse_args(argv)
    committed = paths.RECORDED_DIR / f"{paths.EXPERIMENT}.jsonl"
    scratch = Path(tempfile.mkdtemp(prefix="e2e_recording_"))
    try:
        target = (scratch / "check" / committed.name) if args.check else committed
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            written, trace = generate(target, scratch / "traces")
        except Exception as exc:  # noqa: BLE001 - report any failure as one plain sentence
            print(f"The illustrative run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        if args.check:
            same = committed.is_file() and committed.read_bytes() == written.read_bytes()
            print("=== Verdict ===")
            print("PASS - the committed recording is up to date." if same else
                  "FAIL - the recording would change. Run: uv run python end_to_end/make_recording.py")
            return 0 if same else 1
        print(f"Wrote {paths.rel(written)}: {trace.n_model_calls} illustrative model turns, "
              f"{len(trace.tool_calls)} tool calls run for real, {len(trace.blocked_calls)} blocked by a hook.")
        return 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
