"""scripts/venv_stamp.py: the Windows launcher's note of which folder .venv was built for.

The launcher used to write it with cmd's `echo`, in the console code page; an accented folder name then made the
note invalid UTF-8 and crashed check_setup. Python writes and reads it now, and an unreadable note means "rebuild".
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "venv_stamp.py"
spec = importlib.util.spec_from_file_location("venv_stamp", SCRIPT)
assert spec is not None and spec.loader is not None
vs = importlib.util.module_from_spec(spec)
sys.modules["venv_stamp"] = vs
spec.loader.exec_module(vs)

CP850_STAMP = "D:\\cours\\Jos\u00e9\\course".encode("cp850")


def make_folder(base: Path, name: str) -> Path:
    folder = base / name
    (folder / ".venv").mkdir(parents=True)
    return folder


def test_write_then_check_matches(tmp_path):
    folder = make_folder(tmp_path, "course")
    assert vs.write(folder) is True
    assert vs.read_stamp(folder) == str(folder)
    assert vs.matches(folder) is True


def test_a_folder_with_an_accented_name_round_trips_as_utf8(tmp_path):
    try:
        folder = make_folder(tmp_path, "Jos\u00e9_course")
    except (OSError, UnicodeError):
        pytest.skip("this file system cannot hold an accented folder name")
    assert vs.write(folder) is True
    assert (folder / ".venv" / vs.STAMP_NAME).read_bytes().decode("utf-8").strip() == str(folder)
    assert vs.matches(folder) is True


def test_a_stamp_for_another_folder_does_not_match(tmp_path):
    folder = make_folder(tmp_path, "course")
    other = make_folder(tmp_path, "elsewhere")
    vs.write(other)
    (folder / ".venv" / vs.STAMP_NAME).write_bytes((other / ".venv" / vs.STAMP_NAME).read_bytes())
    assert vs.matches(folder) is False


def test_a_stamp_that_is_not_utf8_is_a_mismatch_not_a_crash(tmp_path):
    folder = make_folder(tmp_path, "course")
    (folder / ".venv" / vs.STAMP_NAME).write_bytes(CP850_STAMP)
    assert vs.read_stamp(folder) is None
    assert vs.matches(folder) is False


def test_a_missing_stamp_or_missing_venv_is_a_mismatch(tmp_path):
    folder = make_folder(tmp_path, "course")
    assert vs.matches(folder) is False
    bare = tmp_path / "bare"
    bare.mkdir()
    assert vs.matches(bare) is False and vs.write(bare) is False


def test_the_script_reports_through_its_exit_code():
    done = subprocess.run([sys.executable, str(SCRIPT), "bogus"], capture_output=True, text=True, check=False)
    assert done.returncode == 2 and "usage" in done.stderr
    assert vs.main(["bogus"]) == 2 and vs.main([]) == 2


def test_the_windows_launcher_uses_the_script_and_not_echo_for_the_stamp():
    text = (SCRIPT.parent.parent / "start_windows.bat").read_text(encoding="utf-8")
    assert "scripts\\venv_stamp.py check" in text and "scripts\\venv_stamp.py write" in text
    assert "course_folder.txt\" echo" not in text and "STAMPED" not in text


def test_both_launchers_can_stop_after_the_setup_check_and_ci_uses_it():
    root = SCRIPT.parent.parent
    bat = (root / "start_windows.bat").read_text(encoding="utf-8")
    sh = (root / "start_mac.command").read_text(encoding="utf-8")
    ci = (root / ".github" / "workflows" / "run_notebooks.yml").read_text(encoding="utf-8")
    assert bat.index("COURSE_SKIP_JUPYTER goto :done") < bat.index("Step 3 of 3")
    assert sh.index("COURSE_SKIP_JUPYTER") < sh.index("Step 3 of 3: opening")
    assert "start_windows.bat < NUL" in ci and "sh start_mac.command < /dev/null" in ci
