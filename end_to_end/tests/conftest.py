"""Shared fixtures for the end-to-end example's tests. Offline: no key, no network, no model."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

E2E = Path(__file__).resolve().parent.parent
if str(E2E) not in sys.path:
    sys.path.insert(0, str(E2E))

RUN = E2E / "run.py"


def run_pipeline(*args: str, timeout: int = 240) -> subprocess.CompletedProcess:
    """Run end_to_end/run.py in a fresh interpreter, the way a student does."""
    return subprocess.run([sys.executable, str(RUN), *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, check=False)


@pytest.fixture(scope="session")
def pipeline_out(tmp_path_factory) -> Path:
    """One full replay run into a fresh folder that already holds stale files (so 'from a clean state' is tested)."""
    out = tmp_path_factory.mktemp("e2e_out")
    for name in ("dashboard.html", "run.json", "evals.json", "bundle.json", "monday_dashboard.jsonl"):
        (out / name).write_text("STALE from an earlier run", encoding="utf-8")
    done = run_pipeline("--out", str(out))
    assert done.returncode == 0, done.stdout + done.stderr
    return out


@pytest.fixture(scope="session")
def outputs(pipeline_out) -> dict:
    load = lambda name: json.loads((pipeline_out / name).read_text(encoding="utf-8"))
    trace = json.loads((pipeline_out / "monday_dashboard.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    return {"bundle": load("bundle.json"), "run": load("run.json"), "evals": load("evals.json"), "trace": trace,
            "html": (pipeline_out / "dashboard.html").read_text(encoding="utf-8")}
