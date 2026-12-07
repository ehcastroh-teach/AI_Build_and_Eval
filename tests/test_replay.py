"""Replay client, request hash, record schema and ScriptedClient."""

import json

import pytest

from build_eval.llm import (
    MISMATCH_MESSAGE, FunctionCall, ModelTurn, NoRecording, RecordingMismatch, ReplayClient,
    ScriptedClient, Usage, make_record, request_hash, turn_from_record,
)
from build_eval.llm.replay import check_file, recording_file, validate_record

HISTORY = [{"role": "user", "text": "What is the median price?"}]
EXPERIMENT = "demo/exp"


def _turn() -> ModelTurn:
    return ModelTurn(
        text="About $160,000, from 2006 to 2010 sales.",
        function_calls=[FunctionCall("lookup", {"id": 7}, "call_0")],
        raw_parts=[{"type": "model_output"}],
        finish_reason="STOP",
        usage=Usage(120, 30, None),
        latency_ms=250,
        model_id="ILLUSTRATIVE-NOT-A-MODEL",
        provenance="illustrative",
    )


def _record(item_id="v4/t3", trial=0, turn=0, history=HISTORY, tools=None, system="Be brief.") -> dict:
    return make_record(
        experiment=EXPERIMENT, item_id=item_id, trial=trial, turn=turn, model="m", system=system,
        history=history, tools=tools, settings_sent={"max_output_tokens": 1024}, model_turn=_turn(),
        recorded_at="2026-12-07", sdk_version="none", api_surface="none",
    )


def _write(tmp_path, records) -> None:
    file = recording_file(EXPERIMENT, tmp_path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_request_hash_ignores_key_order_and_settings_but_not_content():
    a = request_hash("m", "s", [{"role": "user", "text": "x"}], None)
    b = request_hash("m", "s", [{"text": "x", "role": "user"}], None)
    assert a == b and len(a) == 64
    assert a != request_hash("m", "s", [{"role": "user", "text": "y"}], None)
    assert a != request_hash("m2", "s", [{"role": "user", "text": "x"}], None)
    assert a != request_hash("m", "s", [{"role": "user", "text": "x"}], [])


def test_record_is_schema_valid_and_round_trips():
    record = _record()
    assert validate_record(record) == []
    back = turn_from_record(record)
    assert back == _turn()


def test_replay_returns_the_recorded_turn(tmp_path):
    _write(tmp_path, [_record()])
    client = ReplayClient(tmp_path)
    got = client.generate(experiment=EXPERIMENT, item_id="v4/t3", trial=0, turn=0, model="m",
                          system="Be brief.", history=HISTORY, tools=None)
    assert got.text.startswith("About $160,000")
    assert got.function_calls[0].name == "lookup"
    assert got.provenance == "illustrative"


def test_hash_mismatch_gives_the_plain_english_message(tmp_path):
    _write(tmp_path, [_record()])
    client = ReplayClient(tmp_path)
    with pytest.raises(RecordingMismatch) as err:
        client.generate(experiment=EXPERIMENT, item_id="v4/t3", trial=0, turn=0, model="m",
                        system="You edited this system prompt.", history=HISTORY, tools=None)
    assert str(err.value) == MISMATCH_MESSAGE
    assert "You changed the prompt or tools, so there is no recording for this request." in str(err.value)
    assert "Set live = true in config/settings.toml" in str(err.value)
    assert "Live mode section of README.md" in str(err.value)


def test_missing_key_raises_no_recording_naming_the_key_and_file(tmp_path):
    _write(tmp_path, [_record()])
    client = ReplayClient(tmp_path)
    with pytest.raises(NoRecording) as err:
        client.generate(experiment=EXPERIMENT, item_id="v4/t3", trial=9, turn=0, model="m",
                        system="Be brief.", history=HISTORY, tools=None)
    text = str(err.value)
    assert "v4/t3" in text and "trial 9" in text and "demo/exp.jsonl" in text


def test_missing_file_raises_no_recording(tmp_path):
    client = ReplayClient(tmp_path)
    with pytest.raises(NoRecording, match="no_such/experiment"):
        client.generate(experiment="no_such/experiment", item_id="a", trial=0, turn=0, model="m",
                        system="", history=[], tools=None)


def test_replay_loads_lazily(tmp_path):
    ReplayClient(tmp_path / "does_not_exist_yet")  # building the client must not touch the disk


def test_bad_experiment_names_are_rejected(tmp_path):
    for bad in ("../secrets", "a/../b", "a\\b", ""):
        with pytest.raises(ValueError):
            recording_file(bad, tmp_path)


def test_multi_turn_keys_are_distinct(tmp_path):
    second = _record(turn=1, history=[*HISTORY, {"role": "model", "text": "ok", "function_calls": [], "raw_parts": []}])
    _write(tmp_path, [_record(turn=0), second])
    client = ReplayClient(tmp_path)
    got = client.generate(experiment=EXPERIMENT, item_id="v4/t3", trial=0, turn=1, model="m",
                          system="Be brief.", history=second["request"]["history"], tools=None)
    assert got.text


def test_validate_record_flags_missing_provenance_and_bad_hash():
    record = _record()
    del record["provenance"]
    assert any("provenance" in p for p in validate_record(record))
    record = _record()
    record["request_hash"] = "0" * 64
    assert any("request_hash" in p for p in validate_record(record))
    assert validate_record("not a dict") == ["record is not a JSON object"]


def test_check_file_counts_and_finds_duplicates(tmp_path):
    _write(tmp_path, [_record(), _record()])
    result = check_file(recording_file(EXPERIMENT, tmp_path), expected_experiment=EXPERIMENT)
    assert result["records"] == 2 and result["illustrative"] == 2 and result["real"] == 0
    assert any("duplicate" in e for e in result["errors"])
    wrong = check_file(recording_file(EXPERIMENT, tmp_path), expected_experiment="other")
    assert any("expected 'other'" in e for e in wrong["errors"])


def test_scripted_client_list_text_and_function_calls():
    client = ScriptedClient([
        {"text": "", "function_calls": [{"name": "lookup", "args": {"id": 1}}]},
        "All done.",
    ])
    first = client.generate(experiment="e", item_id="i", trial=0, turn=0, model="m", system="s", history=[], tools=None)
    assert first.function_calls[0].call_id == "call_0_0"
    second = client.generate(experiment="e", item_id="i", trial=0, turn=1, model="m", system="s", history=[], tools=None)
    assert second.text == "All done." and second.provenance == "scripted"
    assert len(client.calls) == 2 and client.calls[1]["turn"] == 1
    with pytest.raises(NoRecording, match="call number 2"):
        client.generate(experiment="e", item_id="i", trial=0, turn=2, model="m", system="s", history=[], tools=None)


def test_scripted_client_callable_sees_the_call():
    seen = []

    def script(call):
        seen.append(call["n"])
        return ModelTurn(text=f"call {call['n']}")

    client = ScriptedClient(script)
    assert client.generate(item_id="a").text == "call 0"
    assert client.generate(item_id="a").text == "call 1"
    assert seen == [0, 1]
