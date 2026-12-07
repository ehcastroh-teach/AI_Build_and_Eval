"""Tests for scripts/check_portability.py.

Why: the gate is only worth trusting if it is seen to catch each kind of
problem. Name checks run on plain strings (so the tests also work on Windows
and case-insensitive Macs, where such files cannot even be created). Checks that
need files use a temporary folder and write only harmless text.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_portability.py"
spec = importlib.util.spec_from_file_location("check_portability", SCRIPT)
assert spec is not None and spec.loader is not None
cp = importlib.util.module_from_spec(spec)
sys.modules["check_portability"] = cp
spec.loader.exec_module(cp)

FAKE_KEY = "AI" + "za" + "x" * 35  # built at run time so this file holds no key literal


def write(root: Path, rel: str, text: str = "x\n", newline: str = "\n") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline=newline) as handle:
        handle.write(text)
    return path


# ---------------------------------------------------------------- names

def test_case_collision_detected() -> None:
    problems = cp.find_case_collisions(["Data/a.csv", "data/a.csv", "other.txt"])
    assert len(problems) == 1
    assert "differ only by case" in problems[0]


def test_no_collision_for_distinct_names() -> None:
    assert cp.find_case_collisions(["a/b.txt", "a/c.txt"]) == []


def test_reserved_name_detected() -> None:
    problems = cp.find_windows_problems(["docs/con.txt", "aux", "ok/lpt1.md", "fine.txt"])
    assert len(problems) == 3
    assert all("reserved device name" in p for p in problems)


def test_illegal_and_trailing_characters_detected() -> None:
    problems = cp.find_windows_problems(["a:b.txt", "name.", "what?.md", "good.txt"])
    assert len(problems) == 3


def test_non_ascii_name_detected() -> None:
    assert cp.find_windows_problems(["café.txt"])


def test_long_path_counts_repo_folder_name() -> None:
    short = "a" * (cp.MAX_REPO_PATH - len(cp.REPO_NAME) - 1)  # exactly at the limit
    ok, _longest, length = cp.find_long_paths([short])
    assert ok == [] and length == cp.MAX_REPO_PATH
    problems, _longest, _length = cp.find_long_paths([short + "b"])
    assert len(problems) == 1


def test_tree_with_reserved_name_or_skip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            write(root, "nul.txt")
        except OSError:
            pytest.skip("this file system refuses reserved names, which is the point")
        paths = [rel for rel, _ in cp.walk_paths(root)]
        assert cp.find_windows_problems(paths)


def test_tree_with_case_collision_or_skip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, "Data/a.txt")
        write(root, "data/b.txt")
        paths = [rel for rel, _ in cp.walk_paths(root)]
        if len({p.lower() for p in paths}) == len(paths):
            pytest.skip("this file system is case-insensitive, so only one folder exists")
        assert cp.find_case_collisions(paths)


# ---------------------------------------------------------------- secrets

def test_key_literal_detected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, "notes.md", f"my key is {FAKE_KEY} do not share\n")
        problems = cp.find_secrets(root)
        assert len(problems) == 1
        assert "key literal" in problems[0]


def test_key_assignment_detected_but_placeholders_pass() -> None:
    bad = cp.scan_text_for_keys("a.sh", "export GEMINI_API_KEY=abcdefghijklmnop1234\n")
    assert bad
    placeholders = (
        'setx GEMINI_API_KEY "..."\n'
        'export GEMINI_API_KEY="your key here"\n'
        "$env:GOOGLE_API_KEY = $key\n"
    )
    assert cp.scan_text_for_keys("README.md", placeholders) == []


def test_env_file_value_detected() -> None:
    assert cp.scan_text_for_keys(".env", "GEMINI_API_KEY=short\n")


def test_source_cache_is_not_scanned() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, ".source_cache/page.md", FAKE_KEY + "\n")
        assert cp.find_secrets(root) == []


# ---------------------------------------------------------------- line endings

def test_bat_must_be_crlf_and_command_must_be_lf() -> None:
    assert cp.check_line_ending_bytes("start_windows.bat", b"@echo off\nexit /b 0\n")
    assert cp.check_line_ending_bytes("start_windows.bat", b"@echo off\r\nexit /b 0\r\n") is None
    assert cp.check_line_ending_bytes("start_mac.command", b"#!/bin/sh\r\n")
    assert cp.check_line_ending_bytes("start_mac.command", b"#!/bin/sh\n") is None
    assert cp.check_line_ending_bytes("tool.py", b"print(1)\r\n")


def test_tree_line_endings_and_missing_launchers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, "start_windows.bat", "@echo off\n", newline="\n")  # wrong on purpose
        write(root, "start_mac.command", "#!/bin/sh\n")
        paths = [rel for rel, _ in cp.walk_paths(root)]
        problems = cp.find_line_ending_problems(root, paths)
        assert any("start_windows.bat" in p for p in problems)
        assert not any("start_mac.command" in p for p in problems)
        assert cp.find_line_ending_problems(root, paths[:0]) == []


# ---------------------------------------------------------------- executable bit and local paths

def test_command_file_must_have_mode_100755() -> None:
    modes = cp.parse_git_ls_files(
        "100644 aaaa 0\tstart_mac.command\n"
        "100755 bbbb 0\tscripts/other.command\n"
        "100644 cccc 0\tREADME.md\n"
    )
    assert modes["start_mac.command"] == "100644"
    problems = cp.find_command_mode_problems(modes)
    assert len(problems) == 1 and "start_mac.command" in problems[0] and "100755" in problems[0]
    assert cp.find_command_mode_problems({"start_mac.command": "100755"}) == []


def test_git_mode_check_reads_a_real_checkout() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed here")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, "start_mac.command", "#!/bin/sh\n")
        (root / "start_mac.command").chmod(0o644)
        subprocess.run([git, "init", "-q", str(root)], check=True)
        subprocess.run([git, "-C", str(root), "config", "core.fileMode", "true"], check=True)
        subprocess.run([git, "-C", str(root), "add", "start_mac.command"], check=True)
        modes = cp.git_modes(root)
        assert modes is not None
        assert modes["start_mac.command"] == "100644"
        assert any("start_mac.command" in p for p in cp.find_command_mode_problems(modes))
        subprocess.run(
            [git, "-C", str(root), "update-index", "--chmod=+x", "start_mac.command"], check=True
        )
        modes = cp.git_modes(root)
        assert modes is not None
        assert cp.find_command_mode_problems(modes) == []


def test_git_mode_check_is_skipped_outside_a_checkout() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # A plain folder (a ZIP copy) is not a git checkout of its own, so nothing is checked.
        assert cp.git_modes(Path(tmp)) is None


def test_the_real_launcher_is_committed_executable() -> None:
    root = Path(__file__).resolve().parent.parent
    modes = cp.git_modes(root)
    if modes is None:
        pytest.skip("not a git checkout")
    assert modes.get("start_mac.command") == "100755"


def test_local_home_path_detected() -> None:
    unix = "/ho" + "me/someone/Projects/x"
    mac = "/Us" + "ers/someone/Projects/x"
    win = "C:" + "\\Us" + "ers\\someone\\x"
    for line in (unix, mac, win):
        assert cp.scan_text_for_local_paths("a.md", f"see {line} here\n"), line
    assert cp.scan_text_for_local_paths("a.md", "move it to C:" + "\\build_eval\n") == []
    assert cp.scan_text_for_local_paths("a.md", "use ~/build_eval or /usr/local/bin\n") == []


def test_tree_local_path_found_and_source_cache_skipped() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, "report.md", "ran in " + "/ho" + "me/someone/Projects/x\n")
        write(root, ".source_cache/page.md", "/ho" + "me/someone/Projects/x\n")
        problems = cp.find_local_paths(root)
        assert len(problems) == 1 and problems[0].startswith("report.md")


# ---------------------------------------------------------------- batch file labels

# The shape of an earlier launcher bug: step 2 jumped to a label that did not exist, and :fail_check was defined twice.
BROKEN_BAT = (
    "@echo off\r\n"
    '"%UV%" run python -m build_eval.check_setup\r\n'
    "if errorlevel 1 goto :fail_venv\r\n"
    "goto :done\r\n"
    ":fail_check\r\n"
    "echo step 3\r\n"
    ":fail_check\r\n"
    "echo check failed\r\n"
    "goto :fail\r\n"
    ":fail\r\n"
    "exit /b 1\r\n"
    ":done\r\n"
    "exit /b 0\r\n"
)


def test_a_goto_to_a_missing_label_and_a_duplicate_label_are_found():
    problems = cp.find_bat_label_problems("start_windows.bat", BROKEN_BAT)
    assert any("goto :fail_venv" in p and "does not exist" in p for p in problems)
    assert any(":fail_check appears 2 times" in p for p in problems)
    assert len(problems) == 2


def test_a_consistent_bat_file_passes_and_goto_eof_is_built_in():
    good = "@echo off\ngoto :a\n:a\nif errorlevel 1 goto :b\ngoto :eof\n:b\nexit /b 1\nrem goto :nowhere\n:: goto :nowhere\n"
    assert cp.find_bat_label_problems("x.bat", good) == []


def test_labels_are_matched_without_regard_to_case_and_colons_in_text_are_not_labels():
    assert cp.find_bat_label_problems("x.bat", "GOTO :Done\r\necho C:\\build_eval\r\n:done\r\n") == []


def test_the_real_launcher_has_every_label_exactly_once():
    root = Path(__file__).resolve().parent.parent
    assert cp.find_bat_problems(root, ["start_windows.bat"]) == []


def test_a_tree_with_the_broken_launcher_fails_the_gate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "start_windows.bat").write_bytes(BROKEN_BAT.encode("utf-8"))
        results = cp.run_checks(root, require_launchers=False)
        assert len(results["Batch file labels"]["problems"]) == 2


# ---------------------------------------------------------------- wheels

WIN = "win_amd64"
LIN = "manylinux_2_17_x86_64.manylinux2014_x86_64"
MAC_X = "macosx_10_9_x86_64"
MAC_A = "macosx_11_0_arm64"


def lock_text(packages: str) -> str:
    return (
        'version = 1\nrequires-python = "==3.12.*"\n\n'
        '[[package]]\nname = "proj"\nversion = "0.1.0"\n'
        'source = { editable = "." }\n'
        'dependencies = [\n'
        '    { name = "good" },\n    { name = "badmac" },\n    { name = "pure" },\n'
        '    { name = "winonly", marker = "sys_platform == \'win32\'" },\n'
        ']\n\n' + packages
    )


def pkg(name: str, *tags: str) -> str:
    wheels = "".join(
        f'    {{ url = "https://example.invalid/{name}-1.0-cp312-cp312-{tag}.whl", hash = "sha256:00" }},\n'
        for tag in tags
    )
    return (
        f'[[package]]\nname = "{name}"\nversion = "1.0"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
        f"wheels = [\n{wheels}]\n\n"
    )


def test_wheel_check_flags_missing_macos_x86_64() -> None:
    packages = (
        pkg("good", WIN, LIN, MAC_X, MAC_A)
        + pkg("badmac", WIN, LIN, MAC_A)
        + (
            '[[package]]\nname = "pure"\nversion = "1.0"\n'
            'source = { registry = "https://pypi.org/simple" }\n'
            'wheels = [\n    { url = "https://example.invalid/pure-1.0-py3-none-any.whl", hash = "sha256:00" },\n]\n\n'
        )
        + pkg("winonly", WIN)
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, "uv.lock", lock_text(packages))
        problems = cp.find_wheel_problems(cp.read_lock(root))
    assert len(problems) == 1
    assert "badmac" in problems[0] and "macos-x86_64" in problems[0]


def test_universal2_serves_both_mac_architectures() -> None:
    served = cp.wheel_platforms("x-1.0-cp312-cp312-macosx_10_9_universal2.whl", 12)
    assert served == {"macos-x86_64", "macos-arm64"}


def test_wheel_for_another_python_does_not_count() -> None:
    assert cp.wheel_platforms("x-1.0-cp313-cp313-win_amd64.whl", 12) is None
    assert cp.wheel_platforms("x-1.0-cp39-abi3-win_amd64.whl", 12) == {"windows"}


def test_marker_gate_limits_platforms() -> None:
    assert cp.marker_allows("sys_platform == 'win32'", "windows")
    assert not cp.marker_allows("sys_platform == 'win32'", "linux")
    assert cp.marker_allows("sys_platform != 'emscripten'", "linux")
    assert cp.marker_allows("python_full_version < '3.13'", "macos-arm64")


def test_real_lock_if_present_has_no_parse_error() -> None:
    root = Path(__file__).resolve().parent.parent
    lock = cp.read_lock(root)
    if lock is None:
        pytest.skip("no uv.lock in this checkout")
    assert isinstance(cp.find_wheel_problems(lock), list)


# ---------------------------------------------------------------- whole run

def test_main_exit_codes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root, "notes.md", FAKE_KEY + "\n")
        assert cp.main(["--root", str(root)]) == 1
    assert cp.main(["--root", str(Path(tmp) / "does_not_exist")]) == 2
