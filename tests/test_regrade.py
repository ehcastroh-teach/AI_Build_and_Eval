"""scripts/regrade.py: grades are recomputed from the recordings, byte-stable, and exit codes are honest.

Why: "regrade, do not re-run" only works if the CSV is a pure function of the recordings and the
graders. These tests run the script twice, edit one recorded reply and watch exactly its grades
change, and check the 0 / 1 / 2 exit codes.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
for _folder in (ROOT, SCRIPTS):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import make_illustrative_recordings as gen  # noqa: E402
import regrade  # noqa: E402
from build_eval.data.tasks import load_tasks  # noqa: E402
from recplan import load_plan  # noqa: E402

EXPERIMENT = "01_prompting_with_gemini/reggie"


@pytest.fixture(scope="module")
def rec_dir(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("rec")
    assert gen.main(["--out", str(folder)]) == 0
    return folder


def _read(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_header_and_row_count(rec_dir, tmp_path):
    out = tmp_path / "results.csv"
    assert regrade.main(["--out", str(out), "--recordings", str(rec_dir), "--only", "01_prompting"]) == 0
    rows = _read(out)
    assert list(rows[0]) == regrade.FIELDS
    tasks = {t["id"]: t for t in load_tasks("prompting")}
    per_trial = sum(len(t["graders"]) + 2 for t in tasks.values())  # graders, ALL, contract
    assert len(rows) == 6 * 6 * per_trial  # 6 versions x 6 trials x every check of all 7 tasks


def test_two_runs_write_identical_bytes(rec_dir, tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    assert regrade.main(["--out", str(a), "--recordings", str(rec_dir)]) == 0
    assert regrade.main(["--out", str(b), "--recordings", str(rec_dir)]) == 0
    assert a.read_bytes() == b.read_bytes()
    assert b"\r" not in a.read_bytes()


def test_repo_results_match_a_fresh_regrade(rec_dir, tmp_path):
    """cache/results.csv, when present, is what regrading the committed recordings gives today."""
    repo_csv = ROOT / "cache" / "results.csv"
    if not repo_csv.is_file():
        pytest.skip("cache/ is not committed; nothing to compare")
    fresh = tmp_path / "fresh.csv"
    assert regrade.main(["--out", str(fresh), "--recordings", str(ROOT / "recordings")]) == 0
    assert fresh.read_bytes() == repo_csv.read_bytes()


def test_rows_are_sorted(rec_dir, tmp_path):
    out = tmp_path / "r.csv"
    regrade.main(["--out", str(out), "--recordings", str(rec_dir)])
    rows = _read(out)
    keys = [(r["experiment"], r["arm"], r["task"], int(r["trial"]), r["check"]) for r in rows]
    assert keys == sorted(keys)


def test_all_row_means_every_grader_passed(rec_dir, tmp_path):
    out = tmp_path / "r.csv"
    regrade.main(["--out", str(out), "--recordings", str(rec_dir), "--only", "01_prompting"])
    runs: dict[tuple, dict[str, str]] = {}
    for row in _read(out):
        runs.setdefault((row["arm"], row["task"], row["trial"]), {})[row["check"]] = row["passed"]
    for key, checks in runs.items():
        graders = [v for k, v in checks.items() if k not in regrade.SUMMARY_CHECKS]
        assert checks["ALL"] == ("1" if all(v == "1" for v in graders) else "0"), key


def test_repeated_grader_names_are_numbered(rec_dir, tmp_path):
    out = tmp_path / "r.csv"
    regrade.main(["--out", str(out), "--recordings", str(rec_dir), "--only", "01_prompting"])
    t3_checks = {r["check"] for r in _read(out) if r["task"] == "t3"}
    assert {"number_within#1", "number_within#2", "no_steering_terms", "ALL", "contract"} == t3_checks


def test_editing_one_reply_changes_exactly_its_grades(rec_dir, tmp_path):
    """Regrade, do not re-run: change a recorded text and only that run's rows move."""
    folder = tmp_path / "edited"
    shutil.copytree(rec_dir, folder)
    file = folder / "01_prompting_with_gemini" / "reggie.jsonl"
    records = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    target = next(r for r in records if r["item_id"] == "v4/t2" and r["trial"] == 0)
    target["response"]["text"] = "<reply>\nAbout $300,000.\n</reply>"
    file.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    before, after = tmp_path / "before.csv", tmp_path / "after.csv"
    assert regrade.main(["--out", str(before), "--recordings", str(rec_dir)]) == 0
    assert regrade.main(["--out", str(after), "--recordings", str(folder)]) == 0
    old, new = _read(before), _read(after)
    changed = [(o, n) for o, n in zip(old, new) if o != n]
    assert changed and all((o["arm"], o["task"], o["trial"]) == ("v4", "t2", "0") for o, _ in changed)
    verdict = next(n for o, n in changed if n["check"] == "number_within")
    assert verdict["passed"] == "0" and verdict["label"] == "WRONG_NUMBER"


def test_a_broken_reply_gets_a_contract_row(rec_dir, tmp_path):
    out = tmp_path / "r.csv"
    regrade.main(["--out", str(out), "--recordings", str(rec_dir)])
    broken = [r for r in _read(out) if r["check"] == "contract" and r["passed"] == "0"]
    assert broken and all(r["label"] == "CONTRACT_BROKEN" and r["detail"] for r in broken)


def test_missing_recording_exits_1_and_writes_nothing(tmp_path):
    out = tmp_path / "r.csv"
    assert regrade.main(["--out", str(out), "--recordings", str(tmp_path / "empty")]) == 1
    assert not out.exists()


def test_an_empty_agent_recording_exits_1(tmp_path):
    """The agent track has a regrader now; a recording with no model calls in it cannot be replayed, which is a data problem."""
    plan = tmp_path / "plan.toml"
    plan.write_text(
        '[[experiment]]\nid = "03_x/desk"\nnotebook = "03"\ntrack = "agents"\nscenario = "godzillow"\n'
        'arms = ["step1"]\ntasks = ["t1"]\ntrials = 1\nturns = 1\ncalls = 1\nstatus = "implemented"\n',
        encoding="utf-8",
    )
    (tmp_path / "03_x").mkdir()
    (tmp_path / "03_x" / "desk.jsonl").write_text("", encoding="utf-8")
    assert regrade.main(["--plan", str(plan), "--recordings", str(tmp_path), "--out", str(tmp_path / "r.csv")]) == 1


def test_planned_entries_are_skipped(tmp_path):
    plan = tmp_path / "plan.toml"
    plan.write_text(
        '[[experiment]]\nid = "03_x/desk"\nnotebook = "03"\ntrack = "agents"\nscenario = "godzillow"\n'
        'arms = ["step1"]\ntasks = ["t1"]\ntrials = 1\nturns = 1\ncalls = 1\nstatus = "planned"\n',
        encoding="utf-8",
    )
    out = tmp_path / "r.csv"
    assert regrade.main(["--plan", str(plan), "--recordings", str(tmp_path / "none"), "--out", str(out)]) == 0
    assert _read(out) == []


def test_an_unreadable_plan_exits_2(tmp_path):
    assert regrade.main(["--plan", str(tmp_path / "missing.toml"), "--out", str(tmp_path / "r.csv")]) == 2


def test_command_line_help_and_exit_codes(tmp_path):
    script = str(SCRIPTS / "regrade.py")
    helped = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert helped.returncode == 0 and "--out" in helped.stdout
    ran = subprocess.run([sys.executable, script, "--out", str(tmp_path / "x.csv")], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert ran.returncode == 0 and "=== Verdict ===" in ran.stdout and "PASS" in ran.stdout
    bad = subprocess.run([sys.executable, script, "--bogus"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert bad.returncode == 2


def test_the_module_docstring_states_usage_and_exit_codes():
    doc = regrade.__doc__
    assert "Usage:" in doc and "Exit codes:" in doc and "=== Verdict ===" in doc
