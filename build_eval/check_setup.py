"""First-run smoke test: is this computer ready to run the course?

WHY: most "it does not work" reports on day one are an environment problem (wrong Python,
a half-copied folder, a folder path that is too long on Windows). This prints one plain line
per check, and for every problem one sentence plus the exact fix.

Usage:  uv run python -m build_eval.check_setup [--ping]
        --ping makes ONE real model call, and only if live = true and a key exists.
Exit code: 0 when every hard check passed (warnings are fine), 1 otherwise.
All output is plain ASCII so it prints correctly in any Windows console.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import re
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from build_eval.config import REPO_ROOT, MANIFEST_RELATIVE, Settings, load_settings
from build_eval.llm.keys import key_status
from build_eval.llm.replay import check_file

AMES_SHA256 = "e4da1dc91445cb6b798a7dcd6fdfe0a225659d10be7b298fd62513678fc0f5ab"
AMES_ROWS = 2930
LONG_PATH_LIMIT = 80
# The launchers write the course folder they built the environment for into this file.
STAMP_NAME = "course_folder.txt"
# Where an entry-point script in .venv records the Python it runs: "#!/abs/path/python" or
# an `exec "/abs/path/python"` line. A moved folder leaves the OLD path here.
SCRIPT_PYTHON = re.compile(r"""["']?(/[^"'\n]*?/bin/python[0-9.]*)""")
STALE_FIX = (
    "Fix: close JupyterLab, delete the folder named .venv inside the course folder, then start the "
    "launcher again (or run uv sync). Moving the course folder after setup leaves the old location "
    "inside .venv, so always delete .venv after a move."
)
REQUIRED_PYTHON = (3, 12)
PACKAGES = (
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("statsmodels", "statsmodels"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
)
MACOS_NOTE = (
    "On macOS, a double-clicked start_mac.command does not read your .zshrc file, so the key can be "
    "invisible here. Fix: add the line export GEMINI_API_KEY=... to the .zprofile file in your home "
    "folder (and .zshrc), open a new Terminal window, and start again."
)


@dataclass(frozen=True)
class CheckResult:
    """One line of output. status is 'ok', 'warn' or 'fail'; `fix` is shown for warn and fail."""

    status: str
    message: str
    fix: str = ""


def _ok(message: str) -> CheckResult:
    return CheckResult("ok", message)


def _warn(message: str, fix: str) -> CheckResult:
    return CheckResult("warn", message, fix)


def _fail(message: str, fix: str) -> CheckResult:
    return CheckResult("fail", message, fix)


def check_python(version: tuple[int, int, int] | None = None) -> CheckResult:
    v = version if version is not None else tuple(sys.version_info[:3])
    text = ".".join(str(p) for p in v)
    if tuple(v[:2]) == REQUIRED_PYTHON:
        return _ok(f"Python {text}")
    return _fail(
        f"Python is {text}, but this course needs 3.{REQUIRED_PYTHON[1]}.",
        'Fix: start the course with "uv run" (uv installs the right Python for you), not with a system Python.',
    )


def check_package(dist_name: str, import_name: str) -> CheckResult:
    try:
        module = importlib.import_module(import_name)
    except ImportError:
        return _fail(f"{dist_name} is not installed.", 'Fix: run "uv sync" in the course folder, then try again.')
    return _ok(f"{dist_name} {getattr(module, '__version__', 'unknown version')}")


def check_genai() -> CheckResult:
    """Only called in live mode: replay never imports google.genai."""
    try:
        importlib.import_module("google.genai")
        version = metadata.version("google-genai")
    except Exception:
        return _fail("google-genai could not be imported, and live mode needs it.", 'Fix: run "uv sync" in the course folder.')
    return _ok(f"google-genai {version}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_ames(root: Path) -> CheckResult:
    file = root / "data" / "ames.csv"
    if not file.is_file():
        return _fail(
            "data/ames.csv is missing.",
            "Fix: download the course ZIP again and extract all of it (the data folder must be next to the notebooks).",
        )
    raw = file.read_bytes()
    with file.open("r", encoding="utf-8", newline="") as handle:
        rows = sum(1 for _ in csv.reader(handle)) - 1
    digest = _sha256(raw)
    if digest != AMES_SHA256 and _sha256(raw.replace(b"\r\n", b"\n")) == AMES_SHA256:
        return _warn(
            f"data/ames.csv has {rows:,} rows and the right content, but its line endings were changed (Windows style).",
            "Fix: this is harmless for the notebooks. To restore the original, download the course ZIP again.",
        )
    if rows != AMES_ROWS or digest != AMES_SHA256:
        return _fail(
            f"data/ames.csv is not the course copy (it has {rows:,} rows, SHA-256 starts {digest[:12]}).",
            "Fix: download the course ZIP again and replace the data folder.",
        )
    return _ok(f"data/ames.csv has {rows:,} rows, SHA-256 {digest[:12]}... matches")


def check_recordings(root: Path) -> CheckResult:
    manifest = root / MANIFEST_RELATIVE
    if not manifest.is_file():
        return _warn(
            "recordings/MANIFEST.json is not there yet, so there are no recorded model runs to replay.",
            "Fix: if you downloaded a finished course, download the ZIP again; if you are building it, run scripts/make_illustrative_recordings.py.",
        )
    try:
        json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _fail("recordings/MANIFEST.json cannot be read as JSON.", "Fix: download the course ZIP again to restore it.")
    rec_dir = root / "recordings"
    total = bad = 0
    for file in sorted(rec_dir.rglob("*.jsonl")):
        result = check_file(file, expected_experiment=file.relative_to(rec_dir).with_suffix("").as_posix())
        total += result["records"]
        bad += bool(result["errors"])
    if bad:
        return _fail(
            f"{bad} recording file(s) have records that do not match the schema.",
            "Fix: run python scripts/check_recordings.py for details, or download the course ZIP again.",
        )
    return _ok(f"recordings manifest present, {total:,} records are schema-valid")


def venv_script_python(venv: Path) -> Path | None:
    """The Python that .venv/bin/jupyter (POSIX) points at, or None if it cannot be told."""
    script = venv / "bin" / "jupyter"
    try:
        with script.open("rb") as handle:
            head = handle.read(512).decode("utf-8", errors="replace")
    except OSError:
        return None
    if not head.startswith("#!"):
        return None
    match = SCRIPT_PYTHON.search(head)
    return Path(match.group(1)) if match else None


def check_environment_location(root: Path) -> CheckResult:
    """Is the .venv built for THIS folder? A moved course folder keeps the old path inside .venv."""
    venv = root / ".venv"
    if not venv.is_dir():
        return _ok("no .venv folder here (uv keeps the environment elsewhere or builds it on first run)")
    stamp = venv / STAMP_NAME
    stamped, unreadable = "", False
    if stamp.is_file():
        try:
            stamped = stamp.read_bytes().decode("utf-8").strip()
        except (OSError, UnicodeDecodeError):
            # Written by something that is not UTF-8 (for example cmd's echo in a console code page, with an accented
            # folder name). We cannot tell what it says, so it is "unknown": not a failure and not a crash.
            unreadable = True
    if stamped and os.path.normcase(os.path.realpath(stamped)) != os.path.normcase(os.path.realpath(root)):
        return _fail(f"The .venv was built for another folder ({stamped}), not this one.", STALE_FIX)
    target = venv_script_python(venv)
    if target is not None:
        here = os.path.normcase(os.path.realpath(venv))
        there = os.path.normcase(os.path.realpath(target.parent.parent))
        if there != here:
            return _fail(f"The .venv points at another folder ({target.parent.parent}), not this one.", STALE_FIX)
        return _ok("the .venv belongs to this folder")
    if unreadable:
        return _warn(
            "The note in .venv that says which folder it was built for cannot be read, so it was not checked.",
            "Fix: if jupyter stops with 'No such file or directory' after you moved the course folder, delete the "
            "folder named .venv inside it and start the launcher again.",
        )
    return _ok("the .venv belongs to this folder")


def check_cache(root: Path) -> CheckResult:
    cache = root / "cache"
    probe = cache / ".write_test"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        return _fail(
            "The cache folder cannot be written to.",
            "Fix: make sure the course folder is not read-only (move it out of a protected folder such as Program Files).",
        )
    return _ok("cache/ is writable")


def check_path_length(root: Path, windows: bool | None = None) -> CheckResult:
    on_windows = (os.name == "nt") if windows is None else windows
    length = len(str(root))
    if length <= LONG_PATH_LIMIT:
        return _ok(f"folder path is {length} characters (limit {LONG_PATH_LIMIT})")
    message = f"The folder path is {length} characters long, and over {LONG_PATH_LIMIT} can break installs on Windows."
    if on_windows:
        return _warn(message, "Fix: move the course folder to a short path, for example a folder named build_eval directly on your C drive, delete the .venv folder inside it, and start the launcher again from there.")
    return _warn(message, "Fix: harmless here, but Windows users should extract the course to a short path, for example a folder named build_eval directly on the C drive.")


def check_mode(settings: Settings) -> CheckResult:
    if settings.live:
        return _ok(f"mode is live (models: {settings.under_test}, {settings.judge})")
    return _ok("mode is replay (recorded runs, no network). To run live, see the Live mode section of README.md")


def check_key(settings: Settings) -> tuple[CheckResult, bool]:
    """Returns (result, key_found). Never shows the key, only where it was found."""
    status = key_status()
    found = status != "not set"
    answer = "yes" if found else "no"
    if found or not settings.live:
        suffix = "" if settings.live else " (not needed in replay mode)"
        return _ok(f"API key detected: {answer} - {status}{suffix}"), found
    return _fail(
        "live = true in config/settings.toml, but no API key was found.",
        "Fix: set GEMINI_API_KEY (see the Live mode section of README.md), or set live = false.",
    ), found


def run_ping(settings: Settings) -> CheckResult:
    """ONE real model call. Only runs on request, in live mode, with a key."""
    from build_eval.llm import adapter  # lazy: pulls in the SDK only here
    from build_eval.llm.types import LLMCallError

    try:
        turn = adapter.call_model(
            settings.under_test, "Reply with one word.", [{"role": "user", "text": "Say ok."}], None, {"max_output_tokens": 16}
        )
    except LLMCallError as exc:
        return _fail(f"The ping failed: {exc}", "Fix: check your key and your internet connection, then try again.")
    return _ok(f"ping answered by {turn.model_id} in {turn.latency_ms} ms")


def run_checks(root: Path, settings: Settings, ping: bool = False) -> list[CheckResult]:
    """All checks in display order."""
    results = [check_python()]
    results += [check_package(dist, name) for dist, name in PACKAGES]
    if settings.live:
        results.append(check_genai())
    results.append(check_ames(root))
    results.append(check_recordings(root))
    results.append(check_environment_location(root))
    results.append(check_cache(root))
    results.append(check_path_length(root))
    results.append(check_mode(settings))
    key_result, key_found = check_key(settings)
    results.append(key_result)
    if settings.live and not key_found:
        results.append(CheckResult("warn", MACOS_NOTE))
    if ping:
        if settings.live and key_found:
            results.append(run_ping(settings))
        else:
            results.append(_warn("The ping was skipped.", "Fix: it needs live = true in config/settings.toml and an API key."))
    return results


def format_result(result: CheckResult) -> list[str]:
    tag = {"ok": "ok   ", "warn": "WARN ", "fail": "FAIL "}[result.status]
    lines = [f"{tag} {result.message}"]
    if result.fix:
        lines.append(f"      {result.fix}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m build_eval.check_setup", description="Check that this computer is ready for the course.")
    parser.add_argument("--ping", action="store_true", help="make one real model call (live mode with a key only)")
    args = parser.parse_args(argv)
    settings = load_settings()
    print("Checking your setup (nothing here sends data anywhere)...")
    results = run_checks(REPO_ROOT, settings, ping=args.ping)
    for result in results:
        for line in format_result(result):
            print(line)
    failed = sum(r.status == "fail" for r in results)
    print()
    if failed:
        print(f"Result: {failed} check(s) failed. Fix them using the lines above, then run this again.")
        return 1
    print("Result: all hard checks passed. You are ready to open orientation.ipynb.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
