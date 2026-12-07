#!/usr/bin/env python3
"""Run every notebook top to bottom, offline, and say OK or FAIL for each.

Why this exists: this is a pure-Python port of execute_notebooks.sh from the
ehcastroh-teach skill, so Windows (no bash) can run the same gate. It uses
nbclient and nbformat, which come with nbconvert in the dev group.

This is also the socket-blocked offline test of the build plan. The course
promises that every notebook runs from recordings with no network and no key.
To prove it, this script (by default) adds one hidden cell at the start of each
notebook that makes Python code unable to reach any computer except this one:
socket.socket.connect, socket.socket.connect_ex, socket.create_connection and
socket.getaddrinfo raise ConnectionError for any host that is not loopback
(localhost, 127.x.x.x, ::1). Loopback stays open because the notebook kernel
talks to Jupyter that way (the kernel's own ZeroMQ messaging is C code and is
not touched anyway). A hidden cell at the end asserts that google.genai was
never imported, since replay mode must not need the Gemini SDK.

Nothing is written into the repo: each notebook is executed in memory and the
result is thrown away. The working folder of each run is the notebook's own
folder, and every cell has a 180 second timeout.

Usage: python scripts/run_all_notebooks.py [--root PATH] [--only STEM]
           [--no-offline] [--fail-fast]
Exit codes: 0 every notebook ran clean, 1 at least one failed (or none found),
2 the script could not run.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

CELL_TIMEOUT_SECONDS = 180
SKIP_DIR_NAMES = {".venv", ".git", ".ipynb_checkpoints", "node_modules", "__pycache__"}

# Runs inside the notebook kernel before the first notebook cell.
OFFLINE_GUARD = '''\
# Injected by scripts/run_all_notebooks.py (offline test). Not part of the notebook.
import socket as _socket

_LOOPBACK_NAMES = {"localhost", "127.0.0.1", "::1", "ip6-localhost"}


def _is_loopback(host):
    if host is None or isinstance(host, (bytes, bytearray)):
        host = "" if host is None else bytes(host).decode("ascii", "replace")
    host = str(host).strip().lower()
    return host == "" or host in _LOOPBACK_NAMES or host.startswith("127.")


def _blocked(host):
    raise ConnectionError(
        "OFFLINE TEST: the notebook tried to reach " + repr(host)
        + ". Replay mode must not use the network."
    )


def _host_of_address(address):
    # AF_INET and AF_INET6 addresses are tuples whose first item is the host.
    # Anything else (such as a Unix socket path) is local by nature.
    if isinstance(address, tuple) and address:
        return address[0]
    return ""


_real_connect = _socket.socket.connect
_real_connect_ex = _socket.socket.connect_ex
_real_create_connection = _socket.create_connection
_real_getaddrinfo = _socket.getaddrinfo


def _guarded_connect(self, address):
    if not _is_loopback(_host_of_address(address)):
        _blocked(_host_of_address(address))
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    if not _is_loopback(_host_of_address(address)):
        _blocked(_host_of_address(address))
    return _real_connect_ex(self, address)


def _guarded_create_connection(address, *args, **kwargs):
    if not _is_loopback(_host_of_address(address)):
        _blocked(_host_of_address(address))
    return _real_create_connection(address, *args, **kwargs)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if not _is_loopback(host):
        _blocked(host)
    return _real_getaddrinfo(host, *args, **kwargs)


_socket.socket.connect = _guarded_connect
_socket.socket.connect_ex = _guarded_connect_ex
_socket.create_connection = _guarded_create_connection
_socket.getaddrinfo = _guarded_getaddrinfo
'''

# Runs inside the notebook kernel after the last notebook cell.
OFFLINE_FINAL = '''\
# Injected by scripts/run_all_notebooks.py (offline test). Not part of the notebook.
import sys as _sys

assert "google.genai" not in _sys.modules, (
    "OFFLINE TEST: google.genai was imported, but replay mode must not need it"
)
'''


def default_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_notebooks(root: Path, only: list[str] | None = None) -> list[Path]:
    """Notebooks at the repo root and one folder down, sorted, minus tool folders."""
    candidates = list(root.glob("*.ipynb")) + list(root.glob("*/*.ipynb"))
    found = [
        path for path in candidates
        if not any(part in SKIP_DIR_NAMES or part.startswith(".")
                   for part in path.relative_to(root).parts[:-1])
    ]
    if only:
        wanted = {stem.removesuffix(".ipynb") for stem in only}
        found = [path for path in found if path.stem in wanted]
    return sorted(found, key=lambda path: path.relative_to(root).as_posix())


def tail_lines(text: str, count: int = 8) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return "\n".join("    " + line for line in lines[-count:])


def execute_one(path: Path, offline: bool) -> tuple[bool, str]:
    """Run one notebook in memory. Return (ok, message)."""
    # Imported here so that `--help` and the module import work without them.
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError

    with path.open("r", encoding="utf-8") as handle:
        notebook = nbformat.read(handle, as_version=4)
    if offline:
        notebook.cells.insert(0, nbformat.v4.new_code_cell(OFFLINE_GUARD))
        notebook.cells.append(nbformat.v4.new_code_cell(OFFLINE_FINAL))
    client = NotebookClient(
        notebook,
        timeout=CELL_TIMEOUT_SECONDS,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
        allow_errors=False,
    )
    try:
        client.execute()
    except CellTimeoutError as exc:
        return False, f"a cell took longer than {CELL_TIMEOUT_SECONDS} seconds\n{tail_lines(str(exc))}"
    except CellExecutionError as exc:
        return False, tail_lines(str(exc), 10)
    except Exception as exc:  # noqa: BLE001 - report any kernel problem as a failure
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def run(root: Path, only: list[str] | None, offline: bool, fail_fast: bool) -> int:
    notebooks = find_notebooks(root, only)
    mode = "offline (network blocked)" if offline else "network NOT blocked"
    print(f"Running {len(notebooks)} notebook(s) under {root.name}, {mode}")
    if not notebooks:
        print("\n=== Verdict ===")
        print("NEEDS ATTENTION - no notebooks found to run.")
        return 1
    failures: list[str] = []
    for path in notebooks:
        name = path.relative_to(root).as_posix()
        print(f"--- {name} ---", flush=True)
        started = time.monotonic()
        ok, message = execute_one(path, offline)
        seconds = time.monotonic() - started
        if ok:
            print(f"  OK ({seconds:.1f} s)")
        else:
            print(f"  FAIL ({seconds:.1f} s)")
            print(message)
            failures.append(name)
            if fail_fast:
                break
    print("\n=== Verdict ===")
    if failures:
        print(f"NEEDS ATTENTION - {len(failures)} notebook(s) failed: {', '.join(failures)}")
        return 1
    print("PASS - every notebook executes clean.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute every notebook, offline by default.")
    parser.add_argument("--root", type=Path, default=None, help="repo root (default: this repo)")
    parser.add_argument("--only", action="append", metavar="STEM",
                        help="run only the notebook with this file name stem (repeatable)")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True,
                        help="block outbound network from Python code (default on)")
    parser.add_argument("--keep-going", action="store_true", default=True,
                        help="run every notebook even after a failure (the default)")
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop at the first failing notebook")
    args = parser.parse_args(argv)
    root = (args.root if args.root is not None else default_root()).resolve()
    if not root.is_dir():
        print(f"root is not a folder: {root}", file=sys.stderr)
        return 2
    if sys.platform == "win32":
        # ZeroMQ needs the selector event loop on Windows.
        policy = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy is not None:
            asyncio.set_event_loop_policy(policy())
    try:
        return run(root, args.only, args.offline, args.fail_fast)
    except ImportError as exc:
        print(f"run_all_notebooks needs nbclient and nbformat (uv sync installs them): {exc}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
