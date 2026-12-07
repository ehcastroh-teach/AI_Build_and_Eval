#!/usr/bin/env python3
"""Portability gate: will this repo unzip and run on Windows, macOS and Linux?

Why this exists: the course is handed to students as a ZIP or a clone, and one
bad file name or one missing wheel stops a whole class on the first day. This
script reads the repo tree and uv.lock (it never installs, runs or writes
anything) and reports problems in plain words.

What it checks (the section names are printed in the report):

1. File names Windows can create: no reserved device names (CON, NUL, COM1 ...),
   no illegal characters, no trailing dot or space, ASCII only.
2. Case-insensitive collisions: two paths that differ only by upper or lower
   case (or by Unicode form) become one file on Windows and default macOS.
3. Path length: the longest repo path, counting the repo folder name
   AI_Build_and_Eval as the prefix, must be at most 100 characters,
   so that a doubled Downloads folder still fits under the 260 limit of Windows.
4. No symlinks (Windows ZIP and Git checkouts turn them into text files).
5. Line endings: start_windows.bat is CRLF; start_mac.command, *.sh and *.py
   are LF.
6. Secrets: no Google API key literal and no GEMINI_API_KEY= or GOOGLE_API_KEY=
   assignment of a real-looking value in any file (the .venv, .git and
   .source_cache folders are not scanned).
7. Executable bits: a `.command` file must be committed with mode 100755 in
   git. Without the bit a Mac student who double-clicks it gets "you do not
   have appropriate access privileges", and a GitHub ZIP keeps the git mode.
   (Outside a git checkout, for example an unzipped copy, this check is
   skipped.) A `.sh` file without the bit is only a note: it is run as
   `sh name.sh`. The `sh start_mac.command` fallback always works.
9. Local paths: no home-directory path of the author's machine in any
   committed text file.
10. Batch file labels: in every .bat file each `goto :name` must point at a
    label `:name` that exists exactly once. cmd stops with "The system cannot
    find the batch label specified" on a missing label, and silently uses the
    first of two equal labels, so a bad splice breaks the launcher and nothing
    short of running it on Windows would show it.
8. Wheel coverage in uv.lock: every package that ships binary wheels must have
   a macOS x86_64 (or universal2) wheel, a macOS arm64 (or universal2) wheel,
   a win_amd64 wheel and a manylinux x86_64 wheel, for the course Python.
   Packages gated by a platform marker only need the platforms the marker
   allows. Pure Python wheels (none-any) are fine everywhere.

Usage: python scripts/check_portability.py [--root PATH]
Exit codes: 0 pass, 1 findings to fix, 2 the script could not run.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tomllib
import unicodedata
from pathlib import Path

REPO_NAME = "AI_Build_and_Eval"
MAX_REPO_PATH = 100

# Folders that are never part of what a student receives or never hold source.
SKIP_DIRS = {
    ".git", ".venv", "__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".ruff_cache", ".mypy_cache",
}
# Extra folders skipped only at the top of the repo (gitignored run-time output).
SKIP_TOP_DIRS = {"cache", "output"}
# Folders whose text is not ours (cached web pages, environments): no secret scan.
NO_SCAN_DIRS = {
    ".git", ".venv", ".source_cache", "__pycache__", "cache", "output",
    ".pytest_cache", ".ruff_cache", ".mypy_cache",
}
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".pdf", ".zip", ".whl", ".gz",
    ".parquet", ".pyc", ".woff", ".woff2", ".ttf", ".otf", ".mp4", ".mov",
}
MAX_SCAN_BYTES = 5_000_000

WIN_ILLEGAL = re.compile(r'[<>:"|?*\\\x00-\x1f]')
WIN_RESERVED = (
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

# These four patterns are also in build_eval/privacy.py (the privacy guard uses them on every model request).
# This script must run with nothing installed, so it keeps its own copy; tests/test_privacy.py fails if they differ.
KEY_LITERAL = re.compile(r"AIza[0-9A-Za-z_\-]{30,}")
KEY_ASSIGN = re.compile(
    r"""\b(GEMINI_API_KEY|GOOGLE_API_KEY)\b["']?\]?\s*[:=]\s*["']?([^\s"'`]+)"""
)
PLACEHOLDER = re.compile(r"your|key|xxx|placeholder|example|redacted|\.\.\.|changeme|todo", re.I)
KEY_VALUE = re.compile(r"[A-Za-z0-9_\-]{16,}")

# A home-directory path in a committed file leaks the author's machine. The
# pattern is built from pieces so this file does not match its own scan.
LOCAL_PATH = re.compile(
    "(?:" + "/ho" + "me/[A-Za-z0-9_.-]+/|" + "/Us" + "ers/[A-Za-z0-9_.-]+/|"
    + r"[A-Za-z]:\\+" + "Us" + r"ers\\+)"
)

BAT_LABEL = re.compile(r"^\s*:(?!:)([A-Za-z0-9_.\-]+)\s*$")
BAT_GOTO = re.compile(r"\bgoto\s+:?([A-Za-z0-9_.\-]+)", re.IGNORECASE)

SECTIONS = (
    "File names Windows can create",
    "Case-insensitive collisions",
    "Path length",
    "Symlinks",
    "Line endings",
    "Secrets",
    "Executable bits",
    "Wheel coverage in uv.lock",
    "Local paths",
    "Batch file labels",
)


# ---------------------------------------------------------------- tree walking

def walk_paths(root: Path) -> list[tuple[str, bool]]:
    """Return (posix relative path, is_dir) for everything that would ship."""
    found: list[tuple[str, bool]] = []

    def onerror(exc: OSError) -> None:
        raise OSError(f"cannot list {exc.filename}: {exc.strerror}")

    for dirpath, dirnames, filenames in os.walk(root, onerror=onerror):
        here = Path(dirpath)
        at_top = here == root
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIP_DIRS and not (at_top and d in SKIP_TOP_DIRS)
        )
        for name in dirnames:
            found.append(((here / name).relative_to(root).as_posix(), True))
        for name in sorted(filenames):
            found.append(((here / name).relative_to(root).as_posix(), False))
    return found


# ---------------------------------------------------------------- name checks

def find_windows_problems(paths: list[str]) -> list[str]:
    """Names Windows refuses (or that break ZIP tools): the pure, testable core."""
    problems: list[str] = []
    for rel in paths:
        for part in rel.split("/"):
            if WIN_ILLEGAL.search(part):
                problems.append(f"{rel}: `{part}` has a character Windows forbids")
            if part.endswith((".", " ")):
                problems.append(f"{rel}: `{part}` ends with a dot or a space")
            if part.split(".")[0].upper() in WIN_RESERVED:
                problems.append(f"{rel}: `{part}` is a reserved device name on Windows")
            if not part.isascii():
                problems.append(f"{rel}: `{part}` is not plain ASCII (ZIP tools mangle it)")
    return problems


def find_case_collisions(paths: list[str]) -> list[str]:
    """Pairs of paths that become one path on a case-insensitive file system."""
    seen: dict[str, str] = {}
    problems: list[str] = []
    for rel in paths:
        key = unicodedata.normalize("NFC", rel).casefold()
        if key in seen and seen[key] != rel:
            problems.append(f"{rel} and {seen[key]} differ only by case or Unicode form")
        else:
            seen.setdefault(key, rel)
    return problems


def find_long_paths(
    paths: list[str], prefix: str = REPO_NAME, limit: int = MAX_REPO_PATH
) -> tuple[list[str], str, int]:
    """Return (too-long paths, the longest path, its length) counting the repo folder name."""
    longest, longest_len = "", 0
    problems: list[str] = []
    for rel in paths:
        full = f"{prefix}/{rel}"
        if len(full) > longest_len:
            longest, longest_len = full, len(full)
        if len(full) > limit:
            problems.append(f"{full} is {len(full)} characters (limit {limit})")
    return problems, longest, longest_len


def find_symlinks(root: Path, paths: list[str]) -> list[str]:
    return [f"{rel}: symlink (Windows turns it into a text file)"
            for rel in paths if (root / rel).is_symlink()]


# ---------------------------------------------------------------- line endings

def check_line_ending_bytes(rel: str, data: bytes) -> str | None:
    """Return a problem for one file, or None. .bat must be CRLF, others LF."""
    bare_lf = data.count(b"\n") - data.count(b"\r\n")
    if rel.endswith(".bat"):
        if bare_lf:
            return f"{rel}: {bare_lf} line(s) end in LF only; a .bat file must be CRLF"
    elif rel.endswith((".command", ".sh", ".py")):
        if b"\r" in data:
            return f"{rel}: contains CR characters; this file must use LF line endings"
    return None


def find_line_ending_problems(
    root: Path, paths: list[str], require_launchers: bool = True
) -> list[str]:
    problems: list[str] = []
    if require_launchers:
        for launcher in ("start_windows.bat", "start_mac.command"):
            if not (root / launcher).is_file():
                problems.append(f"{launcher}: launcher is missing from the repo root")
    for rel in paths:
        if not rel.endswith((".bat", ".command", ".sh", ".py")):
            continue
        path = root / rel
        if path.is_symlink() or not path.is_file():
            continue
        problem = check_line_ending_bytes(rel, path.read_bytes())
        if problem:
            problems.append(problem)
    return problems


# ---------------------------------------------------------------- secrets

def scan_text_for_keys(rel: str, text: str) -> list[str]:
    """Find key literals and key assignments in one file's text."""
    problems: list[str] = []
    is_env_file = Path(rel).name.startswith(".env")
    for lineno, line in enumerate(text.splitlines(), start=1):
        if KEY_LITERAL.search(line):
            problems.append(f"{rel} line {lineno}: looks like a Google API key literal")
        for match in KEY_ASSIGN.finditer(line):
            value = match.group(2)
            looks_real = (
                KEY_VALUE.fullmatch(value) is not None
                and PLACEHOLDER.search(value) is None
            )
            if looks_real or (is_env_file and value):
                problems.append(f"{rel} line {lineno}: {match.group(1)} is assigned a value")
    return problems


def find_secrets(root: Path) -> list[str]:
    problems: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in NO_SCAN_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() in BINARY_SUFFIXES or path.is_symlink():
                continue
            try:
                if path.stat().st_size > MAX_SCAN_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            problems.extend(scan_text_for_keys(path.relative_to(root).as_posix(), text))
    return problems


# ---------------------------------------------------------------- executable bits

def find_exec_notes(root: Path, paths: list[str]) -> list[str]:
    """Notes (not failures) about launcher scripts without the executable bit."""
    if os.name == "nt":
        return []
    notes: list[str] = []
    for rel in paths:
        if rel.endswith((".command", ".sh")):
            path = root / rel
            if path.is_file() and not os.access(path, os.X_OK):
                notes.append(
                    f"{rel} has no executable bit (normal in a ZIP); run it as `sh {rel}`"
                )
    return notes


def parse_git_ls_files(output: str) -> dict[str, str]:
    """Map path to git mode from `git ls-files -s` output (mode, object, stage, TAB, path)."""
    modes: dict[str, str] = {}
    for line in output.splitlines():
        meta, _tab, path = line.partition("\t")
        fields = meta.split()
        if fields and path:
            modes[path] = fields[0]
    return modes


def find_command_mode_problems(modes: dict[str, str]) -> list[str]:
    """A tracked .command file must have git mode 100755 so a double-click works on a Mac."""
    return [
        f"{rel}: git mode is {mode}, it must be 100755 (run: git update-index --chmod=+x {rel})"
        for rel, mode in sorted(modes.items())
        if rel.endswith(".command") and mode != "100755"
    ]


def git_modes(root: Path) -> dict[str, str] | None:
    """The git mode of every tracked file, or None when root is not a git checkout (a ZIP copy)."""
    try:
        top = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
            return None  # root sits inside some other repo: not this repo's own checkout
        done = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-s"],
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return parse_git_ls_files(done.stdout)


# ---------------------------------------------------------------- local paths

def scan_text_for_local_paths(rel: str, text: str) -> list[str]:
    """Find home-directory paths of the author's machine in one file's text."""
    problems: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if LOCAL_PATH.search(line):
            problems.append(f"{rel} line {lineno}: contains a local home-directory path")
    return problems


def find_local_paths(root: Path) -> list[str]:
    problems: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in NO_SCAN_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.suffix.lower() in BINARY_SUFFIXES or path.is_symlink():
                continue
            try:
                if path.stat().st_size > MAX_SCAN_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            problems.extend(scan_text_for_local_paths(path.relative_to(root).as_posix(), text))
    return problems


# ---------------------------------------------------------------- batch file labels

def find_bat_label_problems(rel: str, text: str) -> list[str]:
    """Every `goto` target of one .bat file must be a label that exists exactly once (`goto :eof` is built in)."""
    labels: dict[str, list[int]] = {}
    gotos: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        label = BAT_LABEL.match(line)
        if label:
            labels.setdefault(label.group(1).lower(), []).append(lineno)
            continue
        if line.lstrip().lower().startswith("rem ") or line.lstrip().startswith("::"):
            continue
        for target in BAT_GOTO.findall(line):
            gotos.append((lineno, target.lower()))
    problems: list[str] = []
    for name, lines in sorted(labels.items()):
        if len(lines) > 1:
            where = ", ".join(str(n) for n in lines)
            problems.append(f"{rel}: label :{name} appears {len(lines)} times (lines {where}); cmd uses the first one")
    for lineno, target in gotos:
        if target != "eof" and target not in labels:
            problems.append(f"{rel} line {lineno}: goto :{target} points at a label that does not exist")
    return problems


def find_bat_problems(root: Path, paths: list[str]) -> list[str]:
    problems: list[str] = []
    for rel in paths:
        path = root / rel
        if rel.endswith(".bat") and path.is_file() and not path.is_symlink():
            problems.extend(find_bat_label_problems(rel, path.read_text(encoding="utf-8", errors="replace")))
    return problems


# ---------------------------------------------------------------- uv.lock wheels

PLATFORMS = ("windows", "macos-x86_64", "macos-arm64", "linux")
ENVS = {
    "windows": {"sys_platform": "win32", "platform_system": "Windows", "os_name": "nt"},
    "macos-x86_64": {"sys_platform": "darwin", "platform_system": "Darwin", "os_name": "posix"},
    "macos-arm64": {"sys_platform": "darwin", "platform_system": "Darwin", "os_name": "posix"},
    "linux": {"sys_platform": "linux", "platform_system": "Linux", "os_name": "posix"},
}
TERM = re.compile(r"""(\w+)\s*(==|!=|<=|>=|<|>)\s*(['"])(.*?)\3""")
SAFE_EXPR = re.compile(r"^(?:\s|\(|\)|True|False|and|or|not)+$")


def marker_allows(marker: str, platform: str) -> bool:
    """Loose marker check: only platform terms count, every other term is True."""
    env = ENVS[platform]

    def term(match: re.Match[str]) -> str:
        var, op, _quote, value = match.groups()
        if var not in env:
            return "True"
        if op == "==":
            return str(env[var] == value)
        if op == "!=":
            return str(env[var] != value)
        return "True"

    expr = TERM.sub(term, marker)
    if not SAFE_EXPR.match(expr):
        return True  # something unexpected: stay loose, never hide a package
    try:
        return _eval_bool(ast.parse(expr.strip(), mode="eval").body)
    except (SyntaxError, ValueError):
        return True


def _eval_bool(node: ast.AST) -> bool:
    """Evaluate a tree made only of True, False, and, or, not (no eval needed)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_bool(node.operand)
    if isinstance(node, ast.BoolOp):
        values = [_eval_bool(v) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    raise ValueError("unsupported marker expression")


def wheel_platforms(filename: str, py_minor: int) -> set[str] | None:
    """Platforms one wheel serves for this Python, or None if it does not fit the Python."""
    stem = filename[: -len(".whl")] if filename.endswith(".whl") else filename
    parts = stem.split("-")
    if len(parts) < 5:
        return None
    py_tag, abi_tag, plat_tag = parts[-3], parts[-2], parts[-1]
    if not python_tag_fits(py_tag, abi_tag, py_minor):
        return None
    served: set[str] = set()
    for tag in plat_tag.split("."):
        if tag == "any":
            return set(PLATFORMS)
        if tag == "win_amd64":
            served.add("windows")
        elif tag.startswith("macosx_"):
            if tag.endswith("universal2"):
                served.update({"macos-x86_64", "macos-arm64"})
            elif tag.endswith("x86_64"):
                served.add("macos-x86_64")
            elif tag.endswith("arm64"):
                served.add("macos-arm64")
        elif (tag.startswith("manylinux") and tag.endswith("x86_64")) or tag == "linux_x86_64":
            served.add("linux")
    return served


def python_tag_fits(py_tag: str, abi_tag: str, py_minor: int) -> bool:
    for tag in py_tag.split("."):
        if tag in ("py3", f"py3{py_minor}", f"cp3{py_minor}"):
            return True
        match = re.fullmatch(r"cp3(\d+)", tag)
        if match and abi_tag == "abi3" and int(match.group(1)) <= py_minor:
            return True
    return False


def read_lock(root: Path) -> dict | None:
    lock = root / "uv.lock"
    if not lock.is_file():
        return None
    with lock.open("rb") as handle:
        return tomllib.load(handle)


def dependency_edges(package: dict) -> list[tuple[str, str]]:
    """All (dependency name, marker) pairs a package lists, in every group."""
    groups: list[list[dict]] = [package.get("dependencies", [])]
    groups += list(package.get("optional-dependencies", {}).values())
    groups += list(package.get("dev-dependencies", {}).values())
    return [(dep["name"], dep.get("marker", "")) for group in groups for dep in group]


def needed_platforms(packages: list[dict]) -> dict[str, set[str]]:
    """For each package, the platforms where something unconditional or gated needs it."""
    names = {p["name"] for p in packages}
    needed: dict[str, set[str]] = {name: set() for name in names}
    for package in packages:
        if package.get("source", {}).keys() & {"editable", "virtual", "directory"}:
            needed[package["name"]] = set(PLATFORMS)  # the project itself is a root
    changed = True
    while changed:
        changed = False
        for package in packages:
            here = needed[package["name"]]
            if not here:
                continue
            for dep, marker in dependency_edges(package):
                if dep not in needed:
                    continue
                allowed = {p for p in here if not marker or marker_allows(marker, p)}
                if not allowed <= needed[dep]:
                    needed[dep] |= allowed
                    changed = True
    return needed


def find_wheel_problems(lock: dict) -> list[str]:
    packages = lock.get("package", [])
    requires = str(lock.get("requires-python", ""))
    minor_match = re.search(r"3\.(\d+)", requires)
    py_minor = int(minor_match.group(1)) if minor_match else 12
    needed = needed_platforms(packages)
    problems: list[str] = []
    for package in packages:
        name = package["name"]
        source = package.get("source", {})
        if source.keys() & {"editable", "virtual", "directory"}:
            continue
        need = needed.get(name, set())
        if not need:
            continue  # nobody installs it on any course platform
        if source.keys() & {"git", "path", "url"}:
            problems.append(f"{name}: comes from a {', '.join(source)} source, no wheel to check")
            continue
        served: set[str] = set()
        for wheel in package.get("wheels", []):
            url = wheel.get("url", "")
            platforms = wheel_platforms(url.rsplit("/", 1)[-1], py_minor)
            if platforms:
                served |= platforms
        if not package.get("wheels"):
            problems.append(f"{name}: sdist only, so it compiles on install")
            continue
        missing = sorted(need - served)
        if missing:
            problems.append(f"{name} {package.get('version', '')}: no wheel for {', '.join(missing)}")
    return problems


# ---------------------------------------------------------------- driver

def run_checks(root: Path, require_launchers: bool = True, prefix: str = REPO_NAME) -> dict:
    """Run every section and return {section: {"problems": [...], "notes": [...]}}."""
    entries = walk_paths(root)
    paths = [rel for rel, _is_dir in entries]
    long_problems, longest, longest_len = find_long_paths(paths, prefix=prefix)
    lock = read_lock(root)
    if lock is None:
        wheel_problems = ["uv.lock not found (the lock is how this gate sees the wheels)"]
    else:
        wheel_problems = find_wheel_problems(lock)
    modes = git_modes(root)
    exec_problems = find_command_mode_problems(modes) if modes is not None else []
    exec_notes = find_exec_notes(root, paths)
    if modes is None:
        exec_notes.append("not a git checkout, so the git mode of start_mac.command was not checked")
    return {
        SECTIONS[0]: {"problems": find_windows_problems(paths), "notes": []},
        SECTIONS[1]: {"problems": find_case_collisions(paths), "notes": []},
        SECTIONS[2]: {
            "problems": long_problems,
            "notes": [f"longest path: {longest} ({longest_len} characters, limit {MAX_REPO_PATH})"]
            if longest else [],
        },
        SECTIONS[3]: {"problems": find_symlinks(root, paths), "notes": []},
        SECTIONS[4]: {
            "problems": find_line_ending_problems(root, paths, require_launchers),
            "notes": [],
        },
        SECTIONS[5]: {"problems": find_secrets(root), "notes": []},
        SECTIONS[6]: {"problems": exec_problems, "notes": exec_notes},
        SECTIONS[7]: {"problems": wheel_problems, "notes": []},
        SECTIONS[8]: {"problems": find_local_paths(root), "notes": []},
        SECTIONS[9]: {"problems": find_bat_problems(root, paths), "notes": []},
    }


def print_report(results: dict) -> int:
    total = 0
    for section, body in results.items():
        print(f"\n=== {section} ===")
        for problem in body["problems"]:
            print(f"  MISSING: {problem}")
        for note in body["notes"]:
            print(f"  NOTE: {note}")
        if not body["problems"]:
            print("  PASS")
        total += len(body["problems"])
    print("\n=== Verdict ===")
    if total:
        print(f"NEEDS ATTENTION - {total} portability problem(s) to fix. See the lines above.")
        return 1
    print("PASS - names, paths, line endings, secrets and wheels look portable.")
    return 0


def default_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that the repo is portable.")
    parser.add_argument("--root", type=Path, default=None, help="repo root (default: this repo)")
    args = parser.parse_args(argv)
    root = (args.root if args.root is not None else default_root()).resolve()
    if not root.is_dir():
        print(f"root is not a folder: {root}", file=sys.stderr)
        return 2
    try:
        results = run_checks(root)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"check_portability could not finish: {exc}", file=sys.stderr)
        return 2
    return print_report(results)


if __name__ == "__main__":
    sys.exit(main())
