"""scripts/run_eval.py: the command line, run as a user would (a subprocess), and its exit codes.

Why: notebooks call this script as "Tier 3", so its contract (a table, a `=== Verdict ===` block, and
exit codes 0, 1, 2) must hold. The `plan` command is checked against a direct call of the same
simulation, because its numbers must be reproducible.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _folder in (ROOT, SCRIPTS):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import run_eval  # noqa: E402


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "run_eval.py"), *args],
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=300,
    )


def test_help_lists_every_subcommand():
    result = run("--help")
    assert result.returncode == 0
    for name in ("prompting", "desk", "snapshot", "triggers", "judge", "plan", "all"):
        assert name in result.stdout


def test_no_subcommand_is_a_usage_error():
    assert run().returncode == 2


def test_prompting_prints_tables_and_a_verdict():
    result = run("prompting")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "ILLUSTRATIVE DATA" in out
    assert "Table 1. Overall pass rate per prompt version" in out
    assert "number_within" in out and "95% interval" in out
    assert "=== Verdict ===" in out and "PASS" in out.split("=== Verdict ===")[1]
    for version in ("v0", "v1", "v2", "v3", "v4", "v5"):
        assert version in out


def test_prompting_filters_to_one_task():
    result = run("prompting", "--task", "t2", "--arm", "v2,v4")
    assert result.returncode == 0
    assert "1 of 6" in result.stdout and "6 of 6" in result.stdout
    assert "t7" not in result.stdout.split("Table 3")[1]


def test_prompting_numbers_come_from_the_recordings_not_from_prose():
    """The k of n shown for t2 must equal what regrading the recordings gives."""
    import regrade
    from recplan import load_plan

    entry = next(e for e in load_plan() if e.id == run_eval.PROMPTING_EXPERIMENT)
    rows = regrade.grade_experiment(entry)
    k = sum(r["passed"] for r in rows if r["arm"] == "v2" and r["task"] == "t2" and r["check"] == "ALL")
    assert f"{k} of 6" in run("prompting", "--task", "t2", "--arm", "v2").stdout


def test_prompting_unknown_task_exits_2():
    assert run("prompting", "--task", "t99").returncode == 2


def test_prompting_without_recordings_exits_1(tmp_path):
    result = run("prompting", "--recordings", str(tmp_path))
    assert result.returncode == 1
    assert "NEEDS ATTENTION" in result.stdout


def test_plan_prints_the_table_and_the_n_needed():
    result = run("plan", "--p0", "0.7", "--p1", "0.9")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "n_per_arm" in out and "power" in out
    assert "Fisher" in out and "independent" in out and "alpha = 0.05" in out and "0.8" in out
    assert "Smallest n per arm" in out and "=== Verdict ===" in out


def test_plan_is_reproducible_and_matches_the_simulation():
    table, needed = run_eval.sample_size_table(0.7, 0.9, 0.05, 0.8, reps=500, seed=run_eval.PLAN_SEED)
    assert needed is not None and 40 <= needed <= 120
    powers = dict(table)
    assert powers[needed] >= 0.8
    assert all(power < 0.8 for n, power in table if n < needed)
    again, needed_again = run_eval.sample_size_table(0.7, 0.9, 0.05, 0.8, reps=500, seed=run_eval.PLAN_SEED)
    assert (table, needed) == (again, needed_again)


def test_plan_takes_alpha_and_power():
    result = run("plan", "--p0", "0.5", "--p1", "0.9", "--alpha", "0.1", "--power", "0.9", "--reps", "400")
    assert result.returncode == 0
    assert "alpha = 0.1" in result.stdout and "Target power: 0.9" in result.stdout


@pytest.mark.parametrize("args", [
    ("plan", "--p0", "0.7", "--p1", "0.7"),
    ("plan", "--p0", "0", "--p1", "0.9"),
    ("plan", "--p0", "0.7", "--p1", "1.2"),
    ("plan", "--p0", "0.7"),
    ("plan", "--p0", "0.7", "--p1", "0.9", "--alpha", "2"),
])
def test_plan_rejects_bad_input_with_exit_2(args):
    assert run(*args).returncode == 2


@pytest.mark.parametrize("name", ["desk", "snapshot", "triggers", "judge"])
def test_other_tracks_are_not_implemented_yet(name):
    result = run(name)
    assert result.returncode == 2
    assert "not implemented yet" in result.stdout and "=== Verdict ===" in result.stdout


def test_desk_accepts_its_report_flag():
    result = run("desk", "--report")
    assert result.returncode == 2 and "not implemented yet" in result.stdout


def test_all_runs_prompting_then_exits_2_while_tracks_are_open():
    result = run("all")
    assert result.returncode == 2
    assert "Table 1. Overall pass rate per prompt version" in result.stdout
    assert "not implemented yet: desk, snapshot, triggers, judge" in result.stdout


def test_docstring_states_usage_exit_codes_and_verdict():
    doc = run_eval.__doc__
    assert "Usage:" in doc and "Exit codes:" in doc and "=== Verdict ===" in doc
