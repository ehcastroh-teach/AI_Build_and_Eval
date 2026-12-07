"""Tests for build_eval/privacy.py and the always-on privacy guard in get_client().

Why: the guard is the one hook students cannot turn off, so it must (1) catch what it promises, (2) never echo
the secret it caught, (3) never block the course's own recorded traffic, and (4) really be installed in every
client get_client() returns.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from build_eval import privacy
from build_eval.agents.loop import AgentConfig, run_agent
from build_eval.config import REPO_ROOT, Settings
from build_eval.hooks import Hooks, privacy_guard
from build_eval.hooks.evaluate import guard_confusion, replay_guard
from build_eval.llm import HookedClient, ModelTurn, ReplayClient, RunBlocked, get_client, make_record
from build_eval.llm.replay import load_records, recording_file

FAKE_KEY = "AI" + "za" + "x" * 35  # built at run time so this file holds no key literal
SETTINGS = Settings(False, "m", "j", {}, 4, 60, 5)

_spec = importlib.util.spec_from_file_location("check_portability", REPO_ROOT / "scripts" / "check_portability.py")
assert _spec is not None and _spec.loader is not None
portability = importlib.util.module_from_spec(_spec)
sys.modules["check_portability"] = portability
_spec.loader.exec_module(portability)


# ---------------------------------------------------------------- one source of truth for the key patterns

def test_the_key_patterns_in_check_portability_equal_the_ones_here():
    assert portability.KEY_LITERAL.pattern == privacy.KEY_LITERAL_PATTERN
    assert portability.KEY_ASSIGN.pattern == privacy.KEY_ASSIGN_PATTERN
    assert portability.PLACEHOLDER.pattern == privacy.KEY_PLACEHOLDER_PATTERN
    assert portability.PLACEHOLDER.flags == privacy.KEY_PLACEHOLDER.flags
    assert portability.KEY_VALUE.pattern == privacy.KEY_VALUE_PATTERN
    assert set(privacy.KEY_PATTERNS) == {"key_literal", "key_assign", "key_placeholder", "key_value"}


def test_the_new_files_pass_the_portability_secret_scan():
    for name in ("build_eval/privacy.py", "build_eval/hooks/guards.py", "tests/test_privacy.py", "tests/test_hooks.py"):
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert portability.scan_text_for_keys(name, text) == [], name


# ---------------------------------------------------------------- what it finds, and what it keeps quiet about

@pytest.mark.parametrize("text, kind", [
    (f"key {FAKE_KEY}", "key"),
    ("GEMINI" + "_API_KEY=" + "Qz7Lp2Vx9Rt4Mw8Ns3Kd", "key"),
    ("mail maya.lopez@gmail.com", "email"),
    ("call 515-867-5309", "phone"),
    ("call (319) 555-2368", "phone"),
    ("ssn 123-45-6789", "ssn"),
    ("card 4111 1111 1111 1111", "card"),
    ("card 4111111111111111", "card"),
    ("amex 378282246310005", "card"),
])
def test_scan_text_finds_each_kind(text, kind):
    assert [f.kind for f in privacy.scan_text(text)] == [kind]


@pytest.mark.parametrize("text", [
    "jordan.b@example.com and 515-555-0142",
    "someone@example.org",
    "(515) 555-0142",
    "parcel 0526301100",
    "2006 2007 2008 2009",
    "4111 1111 1111 1112",
    "1765000000000",
    "set GEMINI" + "_API_KEY=your-key-here",
    "",
])
def test_scan_text_stays_quiet_on_fiction_and_ordinary_numbers(text):
    assert privacy.scan_text(text) == []


def test_luhn_matches_known_numbers():
    assert privacy.luhn_ok("4111111111111111") and privacy.luhn_ok("378282246310005")
    assert not privacy.luhn_ok("4111111111111112") and not privacy.luhn_ok("41x1")


def test_findings_and_block_reasons_never_hold_the_secret():
    secrets = [FAKE_KEY, "maya.lopez", "867-5309", "123-45-6789", "4111111111111111", "Qz7Lp2Vx9Rt4Mw8Ns3Kd"]
    text = " ".join(secrets[:1] + ["maya.lopez@gmail.com 515-867-5309 123-45-6789 4111111111111111", "GEMINI" + "_API_KEY=Qz7Lp2Vx9Rt4Mw8Ns3Kd"])
    findings = privacy.scan_text(text)
    assert {f.kind for f in findings} == {"key", "email", "phone", "ssn", "card"}
    message = privacy.describe(findings) + " ".join(str(f) for f in findings)
    for secret in secrets:
        assert secret not in message
    assert "AIza" not in message


def test_scan_request_looks_in_system_history_tool_args_tool_results_and_tool_declarations():
    base = {"model": "m", "system": "s", "history": [], "tools": None}
    email = "x.y@gmail.com"
    cases = {
        "system": {**base, "system": email},
        "user": {**base, "history": [{"role": "user", "text": email}]},
        "model args": {**base, "history": [{"role": "model", "text": "", "function_calls": [{"name": "t", "args": {"a": [email]}, "call_id": "c"}]}]},
        "tool result": {**base, "history": [{"role": "tool", "results": [{"name": "t", "call_id": "c", "result": {"deep": {"er": email}}, "is_error": False}]}]},
        "tool declaration": {**base, "tools": [{"name": "t", "description": email, "parameters": {"type": "object"}}]},
        "a big whole number": {**base, "history": [{"role": "tool", "results": [{"name": "t", "call_id": "c", "result": {"card": 4111111111111111}, "is_error": False}]}]},
    }
    for where, request in cases.items():
        assert privacy.scan_request(request), where


# ---------------------------------------------------------------- the guard never blocks the course's own traffic

def _prompt_files() -> list[Path]:
    return sorted((REPO_ROOT / "prompts").rglob("*.txt"))


def test_no_prompt_file_or_desk_fixture_trips_the_scan():
    for file in _prompt_files() + sorted((REPO_ROOT / "data" / "desk").glob("*.json")) + sorted((REPO_ROOT / "tasks").glob("*.json")):
        assert privacy.scan_text(file.read_text(encoding="utf-8")) == [], file.name


def test_the_guard_blocks_zero_recorded_requests():
    """Replays every recorded request through privacy_guard. Skips when no recording has been generated yet."""
    files = sorted((REPO_ROOT / "recordings").rglob("*.jsonl"))
    if not files:
        pytest.skip("no recordings generated yet")
    records = [r for f in files for r in load_records(f)]
    rows = replay_guard(privacy_guard, records, point="before_model_call")
    flagged = [(r["item_id"], r["trial"], r["turn"], r["reason"]) for r in rows if r["blocked"]]
    assert flagged == [], flagged[:3]
    assert guard_confusion(rows)["fp"] == 0 and len(rows) == len(records)


# ---------------------------------------------------------------- get_client always installs it

def _write_recording(tmp_path: Path, user_text: str) -> None:
    history = [{"role": "user", "text": user_text}]
    record = make_record(experiment="p/x", item_id="a/b", trial=0, turn=0, model="m", system="sys", history=history, tools=None,
                         settings_sent={}, model_turn=ModelTurn(text="hi", provenance="illustrative"), recorded_at="2026-12-07",
                         sdk_version="none", api_surface="none", provenance="illustrative")
    file = recording_file("p/x", tmp_path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _ask(client, text):
    return client.generate(experiment="p/x", item_id="a/b", trial=0, turn=0, model="m", system="sys",
                           history=[{"role": "user", "text": text}], tools=None)


def test_get_client_returns_a_hooked_client_with_the_privacy_guard_first(tmp_path):
    client = get_client(SETTINGS, tmp_path)
    assert isinstance(client, HookedClient) and isinstance(client.inner, ReplayClient)
    assert client.hooks.describe() == [("before_model_call", "privacy_guard", "guard")]


def test_get_client_adds_the_guard_to_hooks_you_pass_and_keeps_yours(tmp_path):
    mine = Hooks().register("before_model_call", lambda e: None, name="mine")
    client = get_client(SETTINGS, tmp_path, hooks=mine)
    assert client.hooks is mine
    assert [name for _, name, _ in mine.describe()] == ["privacy_guard", "mine"]
    get_client(SETTINGS, tmp_path, hooks=mine)  # a second client does not install it twice
    assert [name for _, name, _ in mine.describe()] == ["privacy_guard", "mine"]


def test_a_request_with_a_key_never_reaches_the_replay_client(tmp_path):
    _write_recording(tmp_path, f"here is my key {FAKE_KEY}")  # even a recorded request is refused
    client = get_client(SETTINGS, tmp_path)
    with pytest.raises(RunBlocked) as info:
        _ask(client, f"here is my key {FAKE_KEY}")
    assert info.value.hook == "privacy_guard" and FAKE_KEY not in str(info.value) and "API key" in info.value.reason


def test_a_clean_request_replays_through_the_wrapper(tmp_path):
    _write_recording(tmp_path, "hello")
    assert _ask(get_client(SETTINGS, tmp_path), "hello").text == "hi"


def test_run_agent_ends_with_blocked_privacy_guard_when_the_user_message_holds_an_email():
    client = get_client(SETTINGS, REPO_ROOT / "recordings")
    trace = run_agent(client, world=None, experiment="p/x", item_id="a/b", trial=0, model="m", user_message="mail me at maya.lopez@gmail.com",
                      config=AgentConfig(system="s"))
    assert trace.ended == "blocked:privacy_guard" and trace.final_text == "" and trace.n_model_calls == 0
    assert [(e["hook"], e["blocked"]) for e in trace.events] == [("privacy_guard", True)]
    assert "maya.lopez" not in json.dumps(trace.to_dict())

