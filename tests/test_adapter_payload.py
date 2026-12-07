"""The adapter's PURE payload builders and parsers, tested with plain objects.

These tests never import google.genai and never call call_model(). They only check that our own
conversion code is self-consistent; the SDK shapes themselves are unverified until the owner's spike.
"""

import json
from types import SimpleNamespace

import pytest

from build_eval.llm import adapter


def test_history_to_steps_covers_every_role():
    history = [
        {"role": "user", "text": "Look up GZ-1"},
        {"role": "model", "text": "", "raw_parts": [],
         "function_calls": [{"name": "lookup", "args": {"id": "GZ-1"}, "call_id": "c1"}]},
        {"role": "tool", "results": [
            {"name": "lookup", "call_id": "c1", "result": {"price": 5}, "is_error": False},
            {"name": "lookup", "call_id": "c2", "result": {"error": "timeout"}, "is_error": True},
        ]},
        {"role": "model", "text": "Done.", "function_calls": [], "raw_parts": []},
    ]
    steps = adapter.history_to_steps(history)
    assert [s["type"] for s in steps] == ["user_input", "function_call", "function_result", "function_result", "model_output"]
    assert steps[1] == {"type": "function_call", "id": "c1", "name": "lookup", "arguments": {"id": "GZ-1"}}
    assert json.loads(steps[2]["result"][0]["text"]) == {"price": 5}
    assert "is_error" not in steps[2] and steps[3]["is_error"] is True


def test_raw_parts_are_sent_back_unchanged():
    raw = [{"type": "thought", "signature": "abc"}, {"type": "function_call", "id": "c1", "name": "f", "arguments": {}}]
    steps = adapter.history_to_steps([{"role": "model", "text": "", "function_calls": [], "raw_parts": raw}])
    assert steps == raw


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError):
        adapter.history_to_steps([{"role": "robot"}])


def test_request_is_stateless_and_declares_tools():
    tools = [{"name": "lookup", "description": "Find a listing.", "parameters": {"type": "object", "properties": {}}}]
    request = adapter.build_interactions_request("m", "Be brief.", [{"role": "user", "text": "hi"}], tools, {"max_output_tokens": 50})
    assert request["store"] is False
    assert request["model"] == "m" and request["system_instruction"] == "Be brief."
    assert request["tools"][0]["type"] == "function" and request["tools"][0]["name"] == "lookup"
    assert request["generation_config"] == {"max_output_tokens": 50}
    bare = adapter.build_interactions_request("m", "", [{"role": "user", "text": "hi"}], None, None)
    assert "tools" not in bare and "system_instruction" not in bare and "generation_config" not in bare


def test_unknown_generation_setting_is_a_loud_error():
    with pytest.raises(ValueError, match="max_output_token"):
        adapter.build_interactions_request("m", "", [], None, {"max_output_token": 5})


def test_parse_interaction_reads_text_calls_and_usage():
    interaction = SimpleNamespace(
        status="requires_action", model="gemini-x",
        steps=[
            {"type": "thought", "signature": "sig"},
            {"type": "model_output", "content": [{"type": "text", "text": "Checking."}]},
            {"type": "function_call", "id": "c9", "name": "lookup", "arguments": {"id": "GZ-2"}},
        ],
        usage=SimpleNamespace(total_input_tokens=100, total_output_tokens=20, total_thought_tokens=7),
    )
    turn = adapter.parse_interaction(interaction, "fallback-model", 123)
    assert turn.text == "Checking." and turn.function_calls[0].call_id == "c9"
    assert turn.function_calls[0].args == {"id": "GZ-2"}
    assert [p["type"] for p in turn.raw_parts] == ["thought", "model_output", "function_call"]
    assert (turn.usage.input, turn.usage.output, turn.usage.thinking) == (100, 20, 7)
    assert turn.model_id == "gemini-x" and turn.latency_ms == 123 and turn.provenance == "real"


def test_parse_interaction_failed_status_raises():
    with pytest.raises(adapter.LLMCallError):
        adapter.parse_interaction(SimpleNamespace(status="failed", steps=[], usage=None), "m", 1)


def test_sdk_errors_are_mapped_without_leaking_text():
    class FakeApiError(Exception):
        code = 429

    wrapped = adapter._wrap_sdk_error(FakeApiError("key=SECRET"))
    assert wrapped.retryable and wrapped.status_code == 429
    assert "SECRET" not in str(wrapped)
    assert not adapter._wrap_sdk_error(type("E", (Exception,), {"code": 400})("x")).retryable
