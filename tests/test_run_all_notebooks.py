"""Tests for scripts/run_all_notebooks.py, including the offline socket blocker.

Why: the course promises that replay needs no network. These tests build tiny
notebooks in a temporary folder and run the real script on them. The blocked
notebook asks for http://example.com, but the connect is refused before any
socket opens, so no real network traffic happens in these tests.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_all_notebooks.py"

PASSING = """\
import socket

# Loopback must keep working under the offline test.
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen(1)
client = socket.create_connection(server.getsockname())
client.close()
server.close()
print("loopback ok")
"""

NETWORK = """\
import urllib.request

urllib.request.urlopen("http://example.com", timeout=5)
"""

RAW_SOCKET = """\
import socket

socket.socket().connect(("example.com", 80))
"""

GENAI = """\
import google.genai
"""


def write_notebook(folder: Path, name: str, source: str) -> Path:
    notebook = nbformat.v4.new_notebook()
    notebook.cells.append(nbformat.v4.new_code_cell(source))
    notebook.metadata["kernelspec"] = {
        "name": "python3", "display_name": "Python 3", "language": "python",
    }
    path = folder / name
    with path.open("w", encoding="utf-8") as handle:
        nbformat.write(notebook, handle)
    return path


def run_script(root: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), *extra],
        capture_output=True, text=True, encoding="utf-8", timeout=300, check=False,
    )


def test_passing_notebook_exits_zero_and_writes_nothing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = write_notebook(root, "good.ipynb", PASSING)
        before = path.read_bytes()
        result = run_script(root)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "OK" in result.stdout
        assert "PASS" in result.stdout
        assert path.read_bytes() == before  # nothing written back
        assert sorted(p.name for p in root.iterdir()) == ["good.ipynb"]


def test_network_notebook_fails_offline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_notebook(root, "good.ipynb", PASSING)
        write_notebook(root, "net.ipynb", NETWORK)
        result = run_script(root)
        assert result.returncode == 1, result.stdout + result.stderr
        assert "net.ipynb" in result.stdout
        assert "OFFLINE TEST" in result.stdout
        assert "NEEDS ATTENTION" in result.stdout


def test_raw_socket_connect_is_blocked() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_notebook(root, "raw.ipynb", RAW_SOCKET)
        result = run_script(root)
        assert result.returncode == 1
        assert "OFFLINE TEST" in result.stdout


def test_only_filter_selects_by_stem() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_notebook(root, "good.ipynb", PASSING)
        write_notebook(root, "net.ipynb", NETWORK)
        result = run_script(root, "--only", "good")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "net.ipynb" not in result.stdout


def test_notebook_one_folder_down_runs_in_its_own_folder() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sub = root / "lessons"
        sub.mkdir()
        write_notebook(sub, "where.ipynb", "from pathlib import Path\nassert Path('where.ipynb').is_file()\n")
        result = run_script(root)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "lessons/where.ipynb" in result.stdout


def test_no_notebooks_is_not_a_pass() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result = run_script(Path(tmp))
        assert result.returncode == 1


def test_missing_root_exits_two() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result = run_script(Path(tmp) / "nope")
        assert result.returncode == 2


@pytest.mark.skipif(
    importlib.util.find_spec("google.genai") is None, reason="google-genai is not installed"
)
def test_importing_google_genai_fails_the_final_assertion() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_notebook(root, "genai.ipynb", GENAI)
        result = run_script(root)
        assert result.returncode == 1, result.stdout + result.stderr
        assert "google.genai" in result.stdout
