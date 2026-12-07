"""The first-run smoke test: each check, the exit code, and the key never being shown."""

import json
import sys
from pathlib import Path

import pytest

from build_eval import check_setup as cs
from build_eval.config import Settings
from build_eval.llm import ModelTurn, make_record
from build_eval.llm.replay import recording_file

SECRET = "SECRET-TEST-VALUE-0123456789"
REPLAY = Settings(False, "model-a", "model-b", {}, 4, 60, 5)
LIVE = Settings(True, "model-a", "model-b", {}, 4, 60, 5)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def _manifest(root: Path) -> None:
    (root / "recordings").mkdir(parents=True, exist_ok=True)
    (root / "recordings" / "MANIFEST.json").write_text(json.dumps({"files": []}), encoding="utf-8")


def _good_record(provenance="illustrative") -> dict:
    return make_record(
        experiment="x/y", item_id="a", trial=0, turn=0, model="m", system="s", history=[{"role": "user", "text": "q"}],
        tools=None, settings_sent={}, model_turn=ModelTurn(text="t", provenance=provenance),
        recorded_at="2026-12-07", sdk_version="none", api_surface="none",
    )


def test_python_check():
    assert cs.check_python((3, 12, 4)).status == "ok"
    bad = cs.check_python((3, 13, 0))
    assert bad.status == "fail" and "3.13.0" in bad.message and "uv run" in bad.fix


def test_package_check():
    assert cs.check_package("numpy", "numpy").status == "ok"
    missing = cs.check_package("not-a-package", "pase_no_such_module")
    assert missing.status == "fail" and "uv sync" in missing.fix


def test_ames_missing_is_reported_clearly_not_a_crash(tmp_path):
    result = cs.check_ames(tmp_path)
    assert result.status == "fail" and "missing" in result.message and result.fix.startswith("Fix:")


def test_ames_ok_wrong_and_crlf(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    content = b"a,b\n1,2\n3,4\n"
    (data / "ames.csv").write_bytes(content)
    import hashlib
    monkeypatch.setattr(cs, "AMES_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(cs, "AMES_ROWS", 2)
    assert cs.check_ames(tmp_path).status == "ok"
    (data / "ames.csv").write_bytes(content.replace(b"\n", b"\r\n"))
    crlf = cs.check_ames(tmp_path)
    assert crlf.status == "warn" and "line endings" in crlf.message
    (data / "ames.csv").write_bytes(b"a,b\n1,2\n")
    assert cs.check_ames(tmp_path).status == "fail"


def test_recordings_missing_manifest_is_tolerated_with_a_plain_sentence(tmp_path):
    result = cs.check_recordings(tmp_path)
    assert result.status == "warn" and "not there yet" in result.message


def test_recordings_valid_and_invalid(tmp_path):
    _manifest(tmp_path)
    file = recording_file("x/y", tmp_path / "recordings")
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(_good_record()) + "\n", encoding="utf-8")
    ok = cs.check_recordings(tmp_path)
    assert ok.status == "ok" and "1 records" in ok.message
    broken = _good_record()
    del broken["provenance"]
    file.write_text(json.dumps(broken) + "\n", encoding="utf-8")
    assert cs.check_recordings(tmp_path).status == "fail"


def test_recordings_unreadable_manifest(tmp_path):
    (tmp_path / "recordings").mkdir()
    (tmp_path / "recordings" / "MANIFEST.json").write_text("{nope", encoding="utf-8")
    assert cs.check_recordings(tmp_path).status == "fail"


def test_cache_check_creates_and_detects_a_problem(tmp_path):
    assert cs.check_cache(tmp_path).status == "ok" and (tmp_path / "cache").is_dir()
    assert not (tmp_path / "cache" / ".write_test").exists()
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "cache").write_text("a file where the folder should be", encoding="utf-8")
    assert cs.check_cache(blocked).status == "fail"


def test_path_length_warning(tmp_path):
    assert cs.check_path_length(Path("short"), windows=True).status == "ok"
    long_root = Path("x" * 90)
    on_windows = cs.check_path_length(long_root, windows=True)
    assert on_windows.status == "warn" and "90 characters" in on_windows.message and "short path" in on_windows.fix
    assert cs.check_path_length(long_root, windows=False).status == "warn"


def test_key_check_never_shows_the_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", SECRET)
    result, found = cs.check_key(REPLAY)
    assert found and "yes" in result.message and SECRET not in result.message + result.fix


def test_live_without_key_fails_and_adds_the_macos_note(monkeypatch):
    monkeypatch.setattr(cs, "check_genai", lambda: cs.CheckResult("ok", "google-genai (stubbed)"))
    results = cs.run_checks(Path("."), LIVE)
    messages = [r.message for r in results]
    assert any("no API key was found" in m for m in messages)
    assert any("start_mac.command" in m for m in messages)


def test_replay_without_key_has_no_macos_note_and_is_fine():
    messages = [r.message for r in cs.run_checks(Path("."), REPLAY)]
    assert not any("start_mac.command" in m for m in messages)
    assert any("API key detected: no" in m for m in messages)


def _patch_main(monkeypatch, tmp_path, settings):
    monkeypatch.setattr(cs, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cs, "load_settings", lambda: settings)


def test_main_exit_codes_and_plain_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    _patch_main(monkeypatch, tmp_path, REPLAY)
    assert cs.main([]) == 1  # no data/ames.csv in the temp folder: a hard failure
    out = capsys.readouterr().out
    assert "FAIL" in out and "Fix:" in out and "data/ames.csv is missing" in out
    assert SECRET not in out
    assert out.isascii()
    # now make the hard checks pass
    data = tmp_path / "data"
    data.mkdir()
    body = b"a\n1\n"
    (data / "ames.csv").write_bytes(body)
    import hashlib
    monkeypatch.setattr(cs, "AMES_SHA256", hashlib.sha256(body).hexdigest())
    monkeypatch.setattr(cs, "AMES_ROWS", 1)
    assert cs.main([]) == 0
    out = capsys.readouterr().out
    assert "all hard checks passed" in out and SECRET not in out


def test_ping_is_skipped_in_replay_mode_and_never_calls_the_model(tmp_path, monkeypatch, capsys):
    def explode(settings):
        raise AssertionError("ping must not run in replay mode")

    monkeypatch.setattr(cs, "run_ping", explode)
    _patch_main(monkeypatch, tmp_path, REPLAY)
    cs.main(["--ping"])
    assert "The ping was skipped" in capsys.readouterr().out


def test_ping_is_skipped_in_live_mode_without_a_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cs, "run_ping", lambda s: (_ for _ in ()).throw(AssertionError("no key, no ping")))
    monkeypatch.setattr(cs, "check_genai", lambda: cs.CheckResult("ok", "stub"))
    _patch_main(monkeypatch, tmp_path, LIVE)
    assert cs.main(["--ping"]) == 1
    assert "The ping was skipped" in capsys.readouterr().out


def test_real_repo_run_never_crashes(capsys):
    """Whatever state the repo is in, the smoke test prints lines and returns 0 or 1."""
    assert cs.main([]) in (0, 1)
    assert "Python" in capsys.readouterr().out


# ---------------------------------------------------------------- a moved folder leaves a stale .venv

# A POSIX venv keeps its entry points in .venv/bin as scripts whose first line names the Python that built them, and
# check_environment_location reads that line to spot a moved folder (venv_script_python). A Windows venv has no such
# script: its entry points are .exe launchers in .venv/Scripts, so there is nothing to read, and the Windows launcher
# relies on the course_folder.txt stamp instead (covered by the stamp tests below, which run on every OS).
posix_venv_only = pytest.mark.skipif(
    sys.platform == "win32",
    reason="a Windows venv has no #! script in .venv/bin; the moved-folder check there is the stamp file, tested separately",
)


def _fake_venv(root, python_path, stamp=None, exec_style=False):
    scripts = root / ".venv" / "bin"
    scripts.mkdir(parents=True)
    if exec_style:
        head = f"#!/bin/sh\n'''exec' \"{python_path}\" \"$0\" \"$@\"\n' '''\n"
    else:
        head = f"#!{python_path}\n"
    (scripts / "jupyter").write_text(head + "# -*- coding: utf-8 -*-\n", encoding="utf-8")
    if stamp is not None:
        (root / ".venv" / cs.STAMP_NAME).write_text(str(stamp) + "\n", encoding="utf-8")


def test_venv_check_passes_when_there_is_no_venv(tmp_path):
    assert cs.check_environment_location(tmp_path).status == "ok"


def test_venv_check_passes_for_a_venv_built_here(tmp_path):
    _fake_venv(tmp_path, tmp_path / ".venv" / "bin" / "python", stamp=tmp_path)
    assert cs.check_environment_location(tmp_path).status == "ok"


@posix_venv_only
@pytest.mark.parametrize("exec_style", [False, True])
def test_venv_check_fails_when_the_folder_was_moved(tmp_path, exec_style):
    old = tmp_path.parent / "old_location"
    _fake_venv(tmp_path, old / ".venv" / "bin" / "python", exec_style=exec_style)
    result = cs.check_environment_location(tmp_path)
    assert result.status == "fail"
    assert "delete the folder named .venv" in result.fix


def test_venv_check_fails_on_a_stamp_for_another_folder(tmp_path):
    _fake_venv(tmp_path, tmp_path / ".venv" / "bin" / "python", stamp=tmp_path.parent / "elsewhere")
    result = cs.check_environment_location(tmp_path)
    assert result.status == "fail"
    assert "delete the folder named .venv" in result.fix


def test_move_advice_always_says_to_delete_the_venv(tmp_path):
    result = cs.check_path_length(tmp_path / ("a" * 100), windows=True)
    assert result.status == "warn" and ".venv" in result.fix


# ---------------------------------------------------------------- an accented folder name and a stamp that is not UTF-8

CP850_STAMP = "\\cours\\Jos\u00e9\\course".encode("cp850")  # what cmd's echo stores for an accented path


def test_a_stamp_that_is_not_utf8_does_not_crash_check_setup(tmp_path):
    """The round 2 crash: UnicodeDecodeError 'utf-8' codec can't decode byte 0x82, uncaught, so check_setup died."""
    with pytest.raises(UnicodeDecodeError):
        CP850_STAMP.decode("utf-8")  # the premise: these bytes are not valid UTF-8
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / cs.STAMP_NAME).write_bytes(CP850_STAMP)
    result = cs.check_environment_location(tmp_path)  # used to raise
    assert result.status == "warn" and "cannot be read" in result.message  # unknown, not stale and not a crash
    assert ".venv" in result.fix


@posix_venv_only
def test_an_unreadable_stamp_does_not_hide_a_stale_venv_that_can_be_seen_another_way(tmp_path):
    old = tmp_path.parent / "old_location"
    _fake_venv(tmp_path, old / ".venv" / "bin" / "python")
    (tmp_path / ".venv" / cs.STAMP_NAME).write_bytes(CP850_STAMP)
    assert cs.check_environment_location(tmp_path).status == "fail"


@posix_venv_only
def test_an_unreadable_stamp_with_a_matching_venv_is_fine(tmp_path):
    _fake_venv(tmp_path, tmp_path / ".venv" / "bin" / "python")
    (tmp_path / ".venv" / cs.STAMP_NAME).write_bytes(CP850_STAMP)
    assert cs.check_environment_location(tmp_path).status == "ok"


def test_main_exits_cleanly_with_an_unreadable_stamp(tmp_path, monkeypatch, capsys):
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / cs.STAMP_NAME).write_bytes(CP850_STAMP)
    monkeypatch.setattr(cs, "REPO_ROOT", tmp_path)
    cs.main([])  # must not raise; the ames file is missing in tmp_path, so the exit code is not the point
    assert "Traceback" not in capsys.readouterr().out
