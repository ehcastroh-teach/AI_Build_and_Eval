"""Offline by default: no network, no SDK, a recording that cannot drift, and friendly failures."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import textwrap

import pytest
from conftest import E2E, RUN, run_pipeline

from build_eval.llm.replay import validate_record

SCRIPTS = E2E / "skills" / "ames_market_dashboard" / "scripts"
NETWORK_MODULES = {"socket", "ssl", "http", "urllib", "requests", "httpx", "ftplib", "smtplib", "google", "asyncio"}


def test_fresh_interpreter_with_sockets_blocked_runs_the_whole_pipeline(tmp_path):
    """Sockets are blocked from the first line of a new Python process; the run must still succeed without the SDK."""
    code = textwrap.dedent(f"""
        import runpy, socket, sys
        class Blocked:
            def __init__(self, *a, **k):
                raise AssertionError("the pipeline tried to open a network socket")
        socket.socket = Blocked
        socket.create_connection = Blocked
        sys.argv = [{str(RUN)!r}, "--out", {str(tmp_path)!r}]
        try:
            runpy.run_path({str(RUN)!r}, run_name="__main__")
        except SystemExit as exit_:
            print("SDK_LOADED=" + str("google.genai" in sys.modules))
            raise
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=240,
                          check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "SDK_LOADED=False" in done.stdout
    assert (tmp_path / "dashboard.html").is_file()


def test_skill_scripts_import_nothing_that_talks_to_a_network():
    """The scripts run in child processes the socket block above cannot reach, so check their imports directly."""
    for script in sorted(SCRIPTS.glob("*.py")):
        tree = ast.parse(script.read_text(encoding="utf-8"))
        found = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        found |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        assert not found & NETWORK_MODULES, f"{script.name} imports {sorted(found & NETWORK_MODULES)}"


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("unshare") is None, reason="needs Linux unshare")
def test_linux_network_namespace_with_no_interfaces(tmp_path):
    """Strongest form, Linux only: the whole run, child processes included, inside a namespace with no network."""
    probe = subprocess.run(["unshare", "-rn", "true"], capture_output=True, check=False)
    if probe.returncode != 0:
        pytest.skip("user namespaces are not available here")
    done = subprocess.run(["unshare", "-rn", sys.executable, str(RUN), "--out", str(tmp_path)],
                          capture_output=True, text=True, encoding="utf-8", timeout=240, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "dashboard.html").is_file()


def test_recording_is_illustrative_valid_and_up_to_date():
    file = E2E / "recorded" / "monday_dashboard.jsonl"
    records = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 6
    for record in records:
        assert validate_record(record) == []
        assert record["provenance"] == "illustrative"
        assert record["meta"]["model_id"] == "ILLUSTRATIVE-NOT-A-MODEL"
    done = subprocess.run([sys.executable, str(E2E / "make_recording.py"), "--check"], capture_output=True,
                          text=True, encoding="utf-8", timeout=240, check=False)
    assert done.returncode == 0, done.stdout + done.stderr


def test_an_edited_prompt_gets_a_plain_explanation_not_a_wrong_answer(tmp_path):
    edited = tmp_path / "prompt.txt"
    edited.write_text((E2E / "prompt.txt").read_text(encoding="utf-8").replace("Old Town", "Gilbert"), encoding="utf-8")
    done = run_pipeline("--prompt", str(edited), "--out", str(tmp_path / "out"))
    assert done.returncode == 2
    assert "no recording for this request" in done.stderr and "--live" in done.stderr
    assert not (tmp_path / "out" / "dashboard.html").exists()


def test_windows_line_endings_and_a_bom_in_the_prompt_still_replay(tmp_path):
    """Notepad may save CRLF and a byte-order mark; that is not an edit."""
    original = (E2E / "prompt.txt").read_text(encoding="utf-8")
    saved = tmp_path / "prompt.txt"
    saved.write_bytes(b"\xef\xbb\xbf" + original.replace("\n", "\r\n").encode("utf-8"))
    done = run_pipeline("--prompt", str(saved), "--out", str(tmp_path / "out"))
    assert done.returncode == 0, done.stdout + done.stderr


def test_private_data_in_the_prompt_is_blocked_before_any_model_call(tmp_path):
    address = "jane.doe" + "@" + "gmail.com"  # built at run time: a real-looking address, never sent anywhere
    risky = tmp_path / "prompt.txt"
    risky.write_text((E2E / "prompt.txt").read_text(encoding="utf-8") + f"\nEmail it to {address}.", encoding="utf-8")
    done = run_pipeline("--prompt", str(risky), "--out", str(tmp_path / "out"))
    assert done.returncode == 1
    assert "privacy guard stopped the run before a model call" in done.stderr
    assert not (tmp_path / "out" / "monday_dashboard.jsonl").exists()  # a failed run publishes nothing to the output folder
    # The trace of the blocked run is in the scratch (staging) folder, so a student can still read it.
    trace = json.loads((E2E / "out" / "work" / "stage" / "monday_dashboard.jsonl").read_text(encoding="utf-8"))
    assert trace["ended"] == "blocked:privacy_guard" and trace["n_model_calls"] == 0
