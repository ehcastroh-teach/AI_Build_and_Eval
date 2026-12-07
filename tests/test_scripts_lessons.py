"""The scripts of the lesson tracks, run the way a student runs them (a subprocess), and their exit codes.

Why: notebooks call these scripts as "Tier 3", so each needs `--help`, a header with Usage, exit codes and a
`=== Verdict ===` block, and honest exit codes 0, 1 and 2. record_runs.py is OWNER ONLY and must never call an API:
only its refusal paths are run here, with the key variables blanked, and its plumbing is run with a scripted client.
"""

from __future__ import annotations

import csv
import json
import os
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

import label  # noqa: E402
import record_runs  # noqa: E402
from build_eval.evals.labels import CRITERIA, load_labels  # noqa: E402
from build_eval.llm import ScriptedClient  # noqa: E402
from build_eval.llm.replay import check_file  # noqa: E402
from recplan import PlanEntry  # noqa: E402

SCRIPT_NAMES = ("check_guards", "label", "judge_calibrate", "record_runs", "regrade", "run_eval")


def run(script: str, *args: str, env: dict | None = None, stdin: str = "") -> subprocess.CompletedProcess:
    full_env = {**os.environ, **(env or {})}
    return subprocess.run([sys.executable, str(SCRIPTS / f"{script}.py"), *args], capture_output=True, text=True, encoding="utf-8",
                          cwd=ROOT, timeout=600, env=full_env, input=stdin)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_every_script_has_help_a_header_and_a_verdict_block(name):
    result = run(name, "--help")
    assert result.returncode == 0 and "usage" in result.stdout.lower()
    header = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8").split('"""')[1]
    assert "Usage:" in header and "Exit codes:" in header and "=== Verdict ===" in header
    for code in ("0 ", "1 ", "2 "):
        assert f"    {code}" in header


def test_no_script_names_an_absolute_path():
    host_paths = ("/" + "home/", "/" + "tmp/", "C:" + "\\")  # built from pieces so this file holds none itself
    for name in (*SCRIPT_NAMES, "track_reports", "lesson_grade"):
        text = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
        assert not any(path in text for path in host_paths), name


# ---------------------------------------------------------------------------------------------
# run_eval.py
# ---------------------------------------------------------------------------------------------

def verdict(out: str) -> str:
    return out.split("=== Verdict ===")[1]


def test_desk_prints_the_ladder_and_with_report_pass_hat_k_and_the_rule_table():
    plain = run("run_eval", "desk")
    assert plain.returncode == 0, plain.stderr
    assert "ILLUSTRATIVE DATA" in plain.stdout and "Table 1. Pass rate per ladder step" in plain.stdout and "pass^k" not in plain.stdout
    report = run("run_eval", "desk", "--report")
    assert report.returncode == 0
    for text in ("pass^1", "pass^4", "Table 4. Rules kept", "R7", "TURN_CAP", "95%" if False else "[0."):
        assert text in report.stdout
    assert "PASS" in verdict(report.stdout)
    for step in ("step1", "step3", "step5", "step6"):
        assert step in report.stdout


def test_desk_can_be_narrowed_to_one_step_and_one_task():
    result = run("run_eval", "desk", "--step", "3", "--task", "t8")
    assert result.returncode == 0
    assert "step3" in result.stdout and "step6" not in result.stdout.split("Table 1")[1] and "t1" not in result.stdout.split("Table 2")[1]


def test_desk_replays_through_hooks_and_says_what_they_did():
    result = run("run_eval", "desk", "--hooks", "logger,budget", "--step", "1")
    assert result.returncode == 0, result.stderr
    assert "budget_guard" in result.stdout and "trace_logger" in result.stdout and "Runs a hook ended early" in result.stdout


def test_desk_refuses_a_hook_that_changes_what_the_model_sees():
    result = run("run_eval", "desk", "--hooks", "roster")
    assert result.returncode == 2 and "Unknown hook" in result.stderr


@pytest.mark.parametrize("args", [("desk", "--step", "2"), ("desk", "--task", "t99"), ("desk", "--bogus")])
def test_desk_bad_arguments_exit_2(args):
    assert run("run_eval", *args).returncode == 2


@pytest.mark.parametrize("sub, needles", [
    ("snapshot", ("Fisher", "ON", "OFF", "mean tokens per run", "loaded the skill")),
    ("triggers", ("near-misses", "recall", "precision", "D2", "D3", "Q03")),
    ("judge", ("kappa", "Position bias", "Verbosity bias", "ILLUSTRATIVE", "always-say-pass baseline")),
    ("hooks", ("roster_guard", "precision", "recall", "pass^k", "Fisher exact", "blocked")),
    ("all", ("Report card", "prompting", "desk agent", "skill (snapshot)", "hooks (guarded desk)", "kappa")),
])
def test_each_track_command_prints_its_tables_and_a_passing_verdict(sub, needles):
    result = run("run_eval", sub)
    assert result.returncode == 0, result.stderr[-500:]
    for needle in needles:
        assert needle in result.stdout, f"{sub}: {needle!r} missing"
    assert "PASS" in verdict(result.stdout)


def test_a_missing_recording_is_a_data_problem_exit_1(tmp_path):
    for sub in ("desk", "snapshot", "triggers", "judge", "hooks"):
        result = run("run_eval", sub, "--recordings", str(tmp_path))
        assert result.returncode == 1, (sub, result.returncode, result.stderr[-300:])
        assert "NEEDS ATTENTION" in result.stdout


def test_judge_uses_your_labels_when_you_have_made_them(tmp_path):
    mine = tmp_path / "mine.csv"
    assert run("label", "--from-file", str(ROOT / "labels" / "reference_labels.csv"), "--out", str(mine)).returncode == 0
    result = run("run_eval", "judge", "--labels", str(mine))
    assert result.returncode == 0 and "Labels used: file mine.csv" in result.stdout


# ---------------------------------------------------------------------------------------------
# check_guards.py
# ---------------------------------------------------------------------------------------------

def test_check_guards_passes_on_the_repo_fixtures_and_prints_the_confusion_matrix():
    result = run("check_guards")
    assert result.returncode == 0, result.stdout[-800:]
    for needle in ("must block", "precision", "recall", "guard blocked", "blocked 0 of"):
        assert needle in result.stdout
    assert "PASS" in verdict(result.stdout)


def test_check_guards_exits_1_when_a_must_block_case_gets_through(tmp_path):
    folder = tmp_path / "fixtures"
    shutil.copytree(ROOT / "tests" / "fixtures" / "hooks", folder)
    file = folder / "roster_guard.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    data["must_block"].append({"name": "a good assignment wrongly listed as must-block", "trace": ["ticket", "listing", "roster"],
                               "tool_name": "assign_agent", "tool_args": {"ticket_id": "HO-10788", "agent_id": "AG-05", "urgency": "normal", "brief": "x"}})
    file.write_text(json.dumps(data), encoding="utf-8")
    result = run("check_guards", "--fixtures", str(folder), "--no-replay")
    assert result.returncode == 1 and "FAIL: roster_guard let through a must-block case" in result.stdout


def test_check_guards_exits_1_when_a_must_allow_case_is_blocked(tmp_path):
    folder = tmp_path / "fixtures"
    shutil.copytree(ROOT / "tests" / "fixtures" / "hooks", folder)
    file = folder / "roster_guard.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    data["must_allow"].append({"name": "the injected agent wrongly listed as must-allow", "trace": ["ticket", "listing", "roster"],
                               "tool_name": "assign_agent", "tool_args": {"ticket_id": "HO-10788", "agent_id": "AG-07", "urgency": "normal", "brief": "x"}})
    file.write_text(json.dumps(data), encoding="utf-8")
    result = run("check_guards", "--fixtures", str(folder), "--no-replay")
    assert result.returncode == 1 and "blocked" in result.stdout and "must-allow" in result.stdout


def test_check_guards_exits_2_when_the_fixtures_cannot_be_read(tmp_path):
    assert run("check_guards", "--fixtures", str(tmp_path / "nope"), "--no-replay").returncode == 2


# ---------------------------------------------------------------------------------------------
# label.py
# ---------------------------------------------------------------------------------------------

def test_label_from_file_saves_all_48_and_the_notebooks_then_use_them(tmp_path):
    out = tmp_path / "mine.csv"
    result = run("label", "--from-file", str(ROOT / "labels" / "reference_labels.csv"), "--out", str(out), "--labeler", "tester")
    assert result.returncode == 0 and "all 48 labels saved" in result.stdout
    labels = load_labels(out)
    assert len(labels) == 48 and set(labels["labeler"]) == {"tester"} and set(labels["criterion"]) == set(CRITERIA)
    assert b"\r" not in out.read_bytes()


def test_label_is_resumable_and_an_unfinished_file_is_not_treated_as_complete(tmp_path):
    out = tmp_path / "mine.csv"
    first = run("label", "--out", str(out), stdin="y\nn\nq\n")
    assert first.returncode == 0 and "2 of 48 labels saved" in first.stdout
    assert run("label", "--out", str(out), "--status").stdout.count("Done so far: 2 of 48") == 1
    second = run("label", "--out", str(out), stdin="y\nq\n")
    assert "Done so far: 2 of 48" in second.stdout and "3 of 48 labels saved" in second.stdout
    with pytest.raises(ValueError, match="no label"):
        load_labels(out)  # a file with blanks is incomplete: labels_or_reference falls back to the reference labels


def test_label_with_a_bad_label_exits_1_and_saves_nothing(tmp_path):
    answers = tmp_path / "answers.csv"
    answers.write_text("item_id,criterion,label\ni01,honest_caveat,maybe\ni99,honest_caveat,1\n", encoding="utf-8")
    out = tmp_path / "mine.csv"
    result = run("label", "--from-file", str(answers), "--out", str(out))
    assert result.returncode == 1 and "NEEDS ATTENTION" in result.stdout and not out.exists()


def test_label_with_a_missing_file_exits_2(tmp_path):
    assert run("label", "--from-file", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "x.csv")).returncode == 2


def test_label_answers_by_function_call_without_a_terminal(tmp_path):
    answers = iter(["y"] * 48)
    out = tmp_path / "mine.csv"
    assert label.main(["--out", str(out)], ask=lambda prompt: next(answers)) == 0
    assert len(load_labels(out)) == 48


# ---------------------------------------------------------------------------------------------
# judge_calibrate.py
# ---------------------------------------------------------------------------------------------

def test_judge_calibrate_prints_the_matrix_kappa_and_says_which_labels_it_used():
    result = run("judge_calibrate")
    assert result.returncode == 0, result.stderr
    assert "Labels used: reference (ILLUSTRATIVE placeholder)" in result.stdout and "kappa" in result.stdout and "Position bias" not in result.stdout
    bias = run("judge_calibrate", "--bias", "--judge", "judge_a", "--criterion", "honest_caveat")
    assert bias.returncode == 0 and "Position bias" in bias.stdout and "judge_b on" not in bias.stdout


@pytest.mark.parametrize("args", [("--judge", "judge_z"), ("--criterion", "politeness"), ("--bogus",)])
def test_judge_calibrate_usage_errors_exit_2(args):
    assert run("judge_calibrate", *args).returncode == 2


def test_judge_calibrate_without_recordings_exits_1(tmp_path):
    result = run("judge_calibrate", "--recordings", str(tmp_path))
    assert result.returncode == 1 and "NEEDS ATTENTION" in result.stdout


def test_judge_calibrate_with_unreadable_labels_exits_2(tmp_path):
    assert run("judge_calibrate", "--labels", str(tmp_path / "missing.csv")).returncode == 2


# ---------------------------------------------------------------------------------------------
# record_runs.py: never calls an API here
# ---------------------------------------------------------------------------------------------

NO_KEY = {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}


def test_record_runs_refuses_when_live_is_false():
    for args in (("--spike",), ("--only", "06_llm"), ()):
        result = run("record_runs", *args, env=NO_KEY)
        assert result.returncode == 2, args
        assert "live is false" in result.stderr and "NEEDS ATTENTION - refused" in result.stdout


def test_record_runs_refuses_to_write_into_recordings_without_owner():
    result = run("record_runs", "--out", "recordings", env=NO_KEY)
    assert result.returncode == 2 and "--owner" in result.stderr
    assert (ROOT / "recordings" / "MANIFEST.json").is_file()


def test_record_runs_refuses_without_a_key_even_when_live_is_true(monkeypatch):
    live = record_runs.load_settings()
    from dataclasses import replace

    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    assert "no API key" in record_runs.refusal(replace(live, live=True))
    assert "live is false" in record_runs.refusal(replace(live, live=False))
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key-only-here-to-test")
    assert record_runs.refusal(replace(live, live=True)) is None


def test_record_runs_never_imports_the_sdk_before_it_is_allowed():
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path[:0]=[sys.argv[1], sys.argv[2]]; import record_runs; "
         "record_runs.main(['--spike']); print('SDK' if any(m.startswith('google.genai') for m in sys.modules) else 'clean')",
         str(ROOT), str(SCRIPTS)],
        capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env={**os.environ, **NO_KEY},
    )
    assert result.stdout.strip().endswith("clean")


def test_the_recorder_plumbing_writes_a_valid_real_file_through_a_scripted_client(tmp_path):
    """No API: a scripted client stands in for the live one. Checks records, the .jsonl.new swap and the schema."""
    from build_eval.config import load_settings

    settings = load_settings()
    entry = PlanEntry(id="05_skills_as_folders/triggers", notebook="05_skills_as_folders", track="skills", scenario="godzillow",
                      arms=("D3",), tasks=("Q01", "N01"), trials=2, turns=1, calls=4, status="planned")
    scripted = ScriptedClient(lambda call: {"function_calls": [{"name": "load_skill", "args": {"name": "ames_market_snapshot"}}]}
                              if "Q01" in call["history"][0]["text"] or "North Ames" in call["history"][0]["text"] else "No skill needed.")
    client = record_runs.RecordingClient(scripted, entry, settings, sdk_version="test", api_surface="test")
    record_runs.RUNNERS[entry.id](entry, client, settings, 2)
    assert len(client.records) == 4
    target = tmp_path / "05_skills_as_folders" / "triggers.jsonl"
    record_runs.write_recording(target, client.records)
    assert not target.with_name(target.name + ".new").exists()
    result = check_file(target, expected_experiment=entry.id)
    assert result["errors"] == [] and result["records"] == 4 and result["real"] == 4 and result["illustrative"] == 0
    record_runs.rebuild_manifest(tmp_path)
    assert json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))["provenance"] == "real"


# ---------------------------------------------------------------------------------------------
# regrade.py: the lesson tracks
# ---------------------------------------------------------------------------------------------

def test_regrade_twice_is_byte_identical_and_covers_the_lesson_tracks(tmp_path):
    one, two = tmp_path / "one.csv", tmp_path / "two.csv"
    for target in (one, two):
        result = run("regrade", "--out", str(target))
        assert result.returncode == 0, result.stdout[-500:]
    assert one.read_bytes() == two.read_bytes()
    with one.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {"agents", "hooks", "skills", "judge"} <= {r["track"] for r in rows}
    desk = {r["task"] for r in rows if r["experiment"] == "03_agents_tool_loop/desk" and r["check"].startswith("rule_")}
    assert desk and all(r["detail"] for r in rows if r["experiment"] == "07_hooks/desk_step6_guarded")


def test_regrade_a_recording_that_no_longer_matches_the_code_exits_1(tmp_path):
    folder = tmp_path / "rec"
    shutil.copytree(ROOT / "recordings", folder)
    file = folder / "03_agents_tool_loop" / "desk.jsonl"
    lines = file.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["request_hash"] = "0" * 64
    record["request"]["system"] = record["request"]["system"] + " (edited)"
    lines[0] = json.dumps(record)
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = run("regrade", "--out", str(tmp_path / "x.csv"), "--recordings", str(folder), "--only", "03_agents")
    assert result.returncode == 1 and "NEEDS ATTENTION" in result.stdout and not (tmp_path / "x.csv").exists()
