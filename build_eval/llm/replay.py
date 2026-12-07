"""Replay recorded model calls, and fake model calls for tests.

WHY: the course runs offline. Every model call a notebook makes was recorded once
(a JSON line in recordings/<experiment>.jsonl) and is played back here. The replay
checks that the request is the same one that was recorded, so a student who edits a
prompt gets a clear message instead of a wrong answer.

This module never imports google.genai and never opens a network connection.

Record schema (one JSON object per line), schema_version 1:
  schema_version, experiment, item_id, trial, turn, request_hash,
  request{model, system, history, tools, settings_sent},
  response{text, function_calls[{name,args,call_id}], raw_parts, finish_reason},
  usage{input, output, thinking},
  meta{model_id, recorded_at, sdk_version, api_surface, latency_ms},
  provenance ("real" or "illustrative")
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from build_eval.config import path as repo_path
from build_eval.llm.types import FunctionCall, ModelTurn, Usage

SCHEMA_VERSION = 1

MISMATCH_MESSAGE = (
    "You changed the prompt or tools, so there is no recording for this request. "
    "Set live = true in config/settings.toml to run it yourself "
    "(see the Live mode section of README.md)."
)


class NoRecording(Exception):
    """There is no recorded reply for this (item, trial, turn)."""


class RecordingMismatch(Exception):
    """A recording exists for this key, but the request is not the recorded request."""


def request_hash(model: str, system: str, history: list[dict], tools: list[dict] | None) -> str:
    """SHA-256 of the request, as canonical JSON. The ONLY implementation in the repo.

    Canonical = sorted keys, no spaces, ASCII only, so the same request always hashes
    the same on every machine. Settings (max tokens etc.) are not part of the hash.
    `tools=None` and `tools=[]` hash differently on purpose: they are different requests.
    """
    payload = {"model": model, "system": system, "history": history, "tools": tools}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_record(
    *,
    experiment: str,
    item_id: str,
    trial: int,
    turn: int,
    model: str,
    system: str,
    history: list[dict],
    tools: list[dict] | None,
    settings_sent: dict | None,
    model_turn: ModelTurn,
    recorded_at: str,
    sdk_version: str,
    api_surface: str,
    provenance: str | None = None,
) -> dict:
    """Build one schema-version-1 record. The generator and the recorder both use this."""
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": experiment,
        "item_id": item_id,
        "trial": trial,
        "turn": turn,
        "request_hash": request_hash(model, system, history, tools),
        "request": {
            "model": model,
            "system": system,
            "history": history,
            "tools": tools,
            "settings_sent": settings_sent or {},
        },
        "response": {
            "text": model_turn.text,
            "function_calls": [fc.to_dict() for fc in model_turn.function_calls],
            "raw_parts": list(model_turn.raw_parts),
            "finish_reason": model_turn.finish_reason,
        },
        "usage": model_turn.usage.to_dict(),
        "meta": {
            "model_id": model_turn.model_id,
            "recorded_at": recorded_at,
            "sdk_version": sdk_version,
            "api_surface": api_surface,
            "latency_ms": model_turn.latency_ms,
        },
        "provenance": provenance or model_turn.provenance,
    }


def turn_from_record(record: dict) -> ModelTurn:
    """Read a record back into a ModelTurn."""
    response = record["response"]
    meta = record.get("meta") or {}
    return ModelTurn(
        text=response.get("text") or "",
        function_calls=[FunctionCall.from_dict(fc) for fc in response.get("function_calls") or []],
        raw_parts=list(response.get("raw_parts") or []),
        finish_reason=response.get("finish_reason") or "STOP",
        usage=Usage.from_dict(record.get("usage")),
        latency_ms=meta.get("latency_ms"),
        model_id=meta.get("model_id"),
        provenance=record.get("provenance") or "real",
    )


def recording_file(experiment: str, recordings_dir: Path | None = None) -> Path:
    """recordings/<experiment>.jsonl. The experiment may contain '/' (a sub-folder)."""
    parts = [p for p in experiment.split("/") if p]
    if not parts or any(p in (".", "..") or "\\" in p or ":" in p for p in parts):
        raise ValueError(f"Bad experiment name: {experiment!r}")
    base = Path(recordings_dir) if recordings_dir is not None else repo_path("recordings")
    return base.joinpath(*parts[:-1], parts[-1] + ".jsonl")


def load_records(file: Path) -> list[dict]:
    """Read every record in a JSONL file (blank lines are skipped)."""
    records = []
    with file.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{file.name} line {number} is not valid JSON.") from exc
    return records


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_record(record: object) -> list[str]:
    """Check one record against the schema. Returns plain-English problems (empty list = valid)."""
    if not isinstance(record, dict):
        return ["record is not a JSON object"]
    problems: list[str] = []

    def need(cond: bool, message: str) -> None:
        if not cond:
            problems.append(message)

    need(record.get("schema_version") == SCHEMA_VERSION, f"schema_version must be {SCHEMA_VERSION}")
    need(isinstance(record.get("experiment"), str), "experiment must be a string")
    need(isinstance(record.get("item_id"), str), "item_id must be a string")
    need(_is_int(record.get("trial")) and record["trial"] >= 0, "trial must be an integer >= 0")
    need(_is_int(record.get("turn")) and record["turn"] >= 0, "turn must be an integer >= 0")
    need(record.get("provenance") in ("real", "illustrative"), "provenance is missing or not 'real'/'illustrative'")

    request = record.get("request")
    if isinstance(request, dict):
        need(isinstance(request.get("model"), str), "request.model must be a string")
        need(isinstance(request.get("system"), str), "request.system must be a string")
        need(isinstance(request.get("history"), list), "request.history must be a list")
        need(request.get("tools") is None or isinstance(request.get("tools"), list), "request.tools must be a list or null")
        need(isinstance(request.get("settings_sent"), dict), "request.settings_sent must be an object")
        digest = record.get("request_hash")
        need(isinstance(digest, str) and len(digest) == 64, "request_hash must be a 64-character hex string")
        if not problems and digest != request_hash(request["model"], request["system"], request["history"], request["tools"]):
            problems.append("request_hash does not match the request")
    else:
        problems.append("request must be an object")

    response = record.get("response")
    if isinstance(response, dict):
        need(isinstance(response.get("text"), str), "response.text must be a string")
        need(isinstance(response.get("raw_parts"), list), "response.raw_parts must be a list")
        need(isinstance(response.get("finish_reason"), str), "response.finish_reason must be a string")
        calls = response.get("function_calls")
        if isinstance(calls, list):
            for call in calls:
                ok = isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("args"), dict) and isinstance(call.get("call_id"), str)
                need(ok, "each function call needs string name, object args and string call_id")
        else:
            problems.append("response.function_calls must be a list")
    else:
        problems.append("response must be an object")

    usage = record.get("usage")
    if isinstance(usage, dict):
        need(_is_int(usage.get("input")) and _is_int(usage.get("output")), "usage.input and usage.output must be integers")
        need(usage.get("thinking") is None or _is_int(usage.get("thinking")), "usage.thinking must be an integer or null")
    else:
        problems.append("usage must be an object")

    meta = record.get("meta")
    if isinstance(meta, dict):
        need(isinstance(meta.get("recorded_at"), str) and len(meta["recorded_at"]) >= 10 and meta["recorded_at"][4] == "-", "meta.recorded_at must be an ISO date")
        need(isinstance(meta.get("sdk_version"), str), "meta.sdk_version must be a string")
        need(isinstance(meta.get("api_surface"), str), "meta.api_surface must be a string")
        need(meta.get("model_id") is None or isinstance(meta.get("model_id"), str), "meta.model_id must be a string or null")
        need(meta.get("latency_ms") is None or _is_int(meta.get("latency_ms")), "meta.latency_ms must be an integer or null")
    else:
        problems.append("meta must be an object")
    return problems


def check_file(file: Path, expected_experiment: str | None = None) -> dict:
    """Validate one JSONL file. Returns {"records", "illustrative", "real", "errors": [str]}."""
    result = {"records": 0, "illustrative": 0, "real": 0, "errors": []}
    seen: set[tuple] = set()
    with file.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                result["errors"].append(f"line {number}: not valid JSON")
                continue
            result["records"] += 1
            for problem in validate_record(record):
                result["errors"].append(f"line {number}: {problem}")
            if isinstance(record, dict):
                provenance = record.get("provenance")
                if provenance in ("real", "illustrative"):
                    result[provenance] += 1
                if expected_experiment is not None and record.get("experiment") != expected_experiment:
                    result["errors"].append(f"line {number}: experiment is {record.get('experiment')!r}, expected {expected_experiment!r}")
                key = (record.get("item_id"), record.get("trial"), record.get("turn"))
                if key in seen:
                    result["errors"].append(f"line {number}: duplicate (item_id, trial, turn) {key}")
                seen.add(key)
    return result


class ReplayClient:
    """Plays back recorded replies. Needs no key and no network."""

    def __init__(self, recordings_dir: Path | None = None):
        self.recordings_dir = Path(recordings_dir) if recordings_dir is not None else repo_path("recordings")
        self._index: dict[str, dict[tuple[str, int, int], dict]] = {}

    def _records_for(self, experiment: str) -> dict[tuple[str, int, int], dict]:
        if experiment not in self._index:
            file = recording_file(experiment, self.recordings_dir)
            if not file.is_file():
                raise NoRecording(
                    f"No recording file for experiment '{experiment}' (looked for recordings/{experiment}.jsonl). "
                    "Fix: check the experiment name, or run the recorder (see README.md)."
                )
            self._index[experiment] = {
                (r["item_id"], int(r["trial"]), int(r["turn"])): r for r in load_records(file)
            }
        return self._index[experiment]

    def generate(
        self,
        *,
        experiment: str,
        item_id: str,
        trial: int,
        turn: int,
        model: str,
        system: str,
        history: list[dict],
        tools: list[dict] | None,
        settings: dict | None = None,
    ) -> ModelTurn:
        key = (item_id, int(trial), int(turn))
        record = self._records_for(experiment).get(key)
        if record is None:
            raise NoRecording(
                f"No recording for item '{item_id}', trial {trial}, turn {turn} in recordings/{experiment}.jsonl. "
                "Fix: use an item and trial that were recorded, or turn on live mode (see README.md)."
            )
        if request_hash(model, system, history, tools) != record["request_hash"]:
            raise RecordingMismatch(MISMATCH_MESSAGE)
        return turn_from_record(record)


class ScriptedClient:
    """A fake model for tests and for teaching the loop. No recordings, no network.

    `script` is either
      - a list: the n-th call returns the n-th item, or
      - a callable `script(call: dict) -> item`, where `call` holds the keyword arguments
        of generate() plus the key "n" (0-based call counter).
    An item is a ModelTurn, a str (plain text reply), or a dict such as
    {"text": "...", "function_calls": [{"name": "lookup", "args": {"id": 1}}]}
    (a missing call_id becomes "call_<n>_<i>").
    Every call is appended to `self.calls` so a test can inspect what was asked.
    """

    def __init__(self, script: list | Callable[[dict], object]):
        self._script = script
        self.calls: list[dict] = []

    def generate(
        self,
        *,
        experiment: str = "scripted",
        item_id: str = "item",
        trial: int = 0,
        turn: int = 0,
        model: str = "scripted",
        system: str = "",
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
        settings: dict | None = None,
    ) -> ModelTurn:
        call = {
            "experiment": experiment, "item_id": item_id, "trial": trial, "turn": turn, "model": model,
            "system": system, "history": history or [], "tools": tools, "settings": settings,
            "n": len(self.calls),
        }
        self.calls.append(call)
        if callable(self._script):
            item = self._script(call)
        elif call["n"] < len(self._script):
            item = self._script[call["n"]]
        else:
            raise NoRecording(f"ScriptedClient has no scripted reply for call number {call['n']}.")
        return self._to_turn(item, call["n"], model)

    @staticmethod
    def _to_turn(item: object, n: int, model: str) -> ModelTurn:
        if isinstance(item, ModelTurn):
            return item
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            raise TypeError("A scripted reply must be a ModelTurn, a string or a dict.")
        calls = [
            FunctionCall(name=fc["name"], args=dict(fc.get("args") or {}), call_id=fc.get("call_id") or f"call_{n}_{i}")
            for i, fc in enumerate(item.get("function_calls") or [])
        ]
        return ModelTurn(
            text=item.get("text", ""),
            function_calls=calls,
            raw_parts=list(item.get("raw_parts") or []),
            finish_reason=item.get("finish_reason", "STOP"),
            usage=Usage.from_dict(item.get("usage")) if item.get("usage") else Usage(input=10, output=5),
            latency_ms=item.get("latency_ms", 1),
            model_id=item.get("model_id", model),
            provenance="scripted",
        )
