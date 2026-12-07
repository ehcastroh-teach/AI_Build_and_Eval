"""Replay mode must never touch the network and never import google.genai."""

import json
import socket
import subprocess
import sys

import pytest

from build_eval.config import REPO_ROOT, Settings
from build_eval.llm import (
    FunctionCall, LiveClient, LLMCallError, ModelTurn, ReplayClient, Usage, get_client, make_record,
)
from build_eval.llm.replay import recording_file

EXPERIMENT = "guard/exp"
HISTORY = [{"role": "user", "text": "hello"}]


def _write_recording(tmp_path):
    turn = ModelTurn(text="hi there", function_calls=[FunctionCall("f", {}, "c0")], usage=Usage(1, 2, None),
                     model_id="ILLUSTRATIVE-NOT-A-MODEL", provenance="illustrative")
    record = make_record(
        experiment=EXPERIMENT, item_id="a/b", trial=0, turn=0, model="m", system="sys", history=HISTORY,
        tools=None, settings_sent={}, model_turn=turn, recorded_at="2026-12-07", sdk_version="none", api_surface="none",
    )
    file = recording_file(EXPERIMENT, tmp_path)
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _ask(client):
    return client.generate(experiment=EXPERIMENT, item_id="a/b", trial=0, turn=0, model="m",
                           system="sys", history=HISTORY, tools=None)


def _replay_settings() -> Settings:
    return Settings(False, "m", "j", {}, 4, 60, 5)


def test_replay_works_with_sockets_blocked_and_does_not_load_the_sdk(tmp_path, monkeypatch):
    _write_recording(tmp_path)
    sdk_loaded_before = "google.genai" in sys.modules

    class Blocked:
        def __init__(self, *args, **kwargs):
            raise AssertionError("replay tried to open a network socket")

    monkeypatch.setattr(socket, "socket", Blocked)
    client = get_client(_replay_settings(), tmp_path)
    assert isinstance(client.inner, ReplayClient)  # get_client wraps the replay client in a HookedClient
    assert _ask(client).text == "hi there"
    assert ("google.genai" in sys.modules) == sdk_loaded_before  # replay did not load it
    assert "google.genai" not in sys.modules  # and nothing else in this test run loaded it either


def test_fresh_interpreter_replays_offline_without_importing_the_sdk(tmp_path):
    """The strongest form of the guard: a new Python process, sockets blocked from the first line."""
    _write_recording(tmp_path)
    code = (
        "import socket, sys\n"
        "from pathlib import Path\n"
        "class Blocked:\n"
        "    def __init__(self, *a, **k):\n"
        "        raise RuntimeError('network blocked')\n"
        "socket.socket = Blocked\n"
        "from build_eval.config import load_settings\n"
        "from build_eval.llm import get_client\n"
        "client = get_client(load_settings(), Path(sys.argv[1]))\n"
        f"turn = client.generate(experiment='{EXPERIMENT}', item_id='a/b', trial=0, turn=0, model='m',\n"
        f"    system='sys', history={HISTORY!r}, tools=None)\n"
        "assert turn.text == 'hi there'\n"
        "assert 'google.genai' not in sys.modules, 'replay imported google.genai'\n"
        "assert 'build_eval.llm.adapter' not in sys.modules, 'replay imported the adapter'\n"
        "print('REPLAY-OK')\n"
    )
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=REPO_ROOT, capture_output=True,
                          text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    assert "REPLAY-OK" in done.stdout


def test_importing_the_adapter_module_does_not_load_the_sdk():
    code = (
        "import sys\n"
        "import build_eval.llm.adapter\n"
        "assert 'google.genai' not in sys.modules\n"
        "print('IMPORT-OK')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                          encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    assert "IMPORT-OK" in done.stdout


def test_live_mode_without_a_key_fails_before_loading_the_adapter(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    live = Settings(True, "m", "j", {}, 4, 60, 5)
    with pytest.raises(LLMCallError, match="needs an API key"):
        get_client(live)
    with pytest.raises(LLMCallError):
        LiveClient(live)
