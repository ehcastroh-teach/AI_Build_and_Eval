"""A failed, blocked or mismatched run must never touch the committed sample in example/out/ (or any output folder).

WHY: example/README.md invites two experiments, an edited request and an email address in the request. Before, run.py
cleaned the output folder first, so either one deleted the committed sample dashboard (and a student who downloaded a
ZIP cannot run `git checkout` to get it back). Now a run builds in out/work/stage/ and copies out only when it succeeded.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from conftest import E2E, run_pipeline

SAMPLE = E2E / "out"
SAMPLE_FILES = ("bundle.json", "dashboard.html", "evals.json", "monday_dashboard.jsonl", "run.json")


def snapshot(folder: Path) -> dict[str, str]:
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in SAMPLE_FILES}


def test_the_sample_is_committed_and_complete():
    assert all((SAMPLE / name).is_file() for name in SAMPLE_FILES)


def test_a_request_with_no_recording_leaves_the_sample_alone(tmp_path):
    before = snapshot(SAMPLE)
    request = tmp_path / "my_request.txt"
    request.write_text("Please also add a chart of bathrooms.\n", encoding="utf-8")
    done = run_pipeline("--prompt", str(request))
    assert done.returncode == 2, done.stdout + done.stderr
    assert "no recording for this request" in done.stderr.lower()
    assert "git checkout" not in done.stderr  # a student who downloaded a ZIP cannot run it
    assert "Nothing in example/out/ was changed" in done.stderr
    assert snapshot(SAMPLE) == before


def test_a_privacy_block_leaves_the_sample_alone(tmp_path):
    before = snapshot(SAMPLE)
    request = tmp_path / "my_request.txt"
    request.write_text("Build the dashboard and email it to jane.doe@gmail.com when it is done.\n", encoding="utf-8")
    done = run_pipeline("--prompt", str(request))
    assert done.returncode == 1, done.stdout + done.stderr
    assert "privacy guard" in done.stderr.lower()
    assert snapshot(SAMPLE) == before


def test_a_failed_run_leaves_any_output_folder_alone(tmp_path):
    out = tmp_path / "mine"
    out.mkdir()
    for name in SAMPLE_FILES:
        (out / name).write_text(f"KEEP {name}", encoding="utf-8")
    request = tmp_path / "my_request.txt"
    request.write_text("A request the recording does not answer.\n", encoding="utf-8")
    done = run_pipeline("--prompt", str(request), "--out", str(out))
    assert done.returncode == 2
    assert all((out / name).read_text(encoding="utf-8") == f"KEEP {name}" for name in SAMPLE_FILES)


def test_a_successful_replay_rewrites_the_sample_byte_for_byte():
    """The committed sample can always be restored: the default replay rebuilds exactly these bytes."""
    before = snapshot(SAMPLE)
    done = run_pipeline()
    assert done.returncode == 0, done.stdout + done.stderr
    assert snapshot(SAMPLE) == before


def test_a_replay_with_another_request_file_never_writes_the_sample_folder(tmp_path):
    """Even when it succeeds, a run with options other than the shipped ones goes to out/replay/, not out/."""
    shipped = (E2E / "prompt.txt").read_text(encoding="utf-8")
    same_text = tmp_path / "copy_of_the_request.txt"
    same_text.write_text(shipped, encoding="utf-8")
    before = snapshot(SAMPLE)
    done = run_pipeline("--prompt", str(same_text))
    assert done.returncode == 0, done.stdout + done.stderr
    assert str(SAMPLE / "replay" / "dashboard.html") in done.stdout
    assert snapshot(SAMPLE) == before
