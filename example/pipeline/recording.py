"""RecordingClient: wrap any model client and keep every call it answers, in the repo's recording format.

WHY: the course replays recordings so it runs offline. This wrapper is how a recording gets made. It writes the
same schema-version-1 records as the owner's recorder (build_eval.llm.replay.make_record), so the repo's own
ReplayClient plays them back and `scripts/check_recordings.py`-style validation applies.

It is used two ways:
  - by make_recording.py, around a ScriptedClient (the illustrative stand-in model), and
  - by run.py --live, around the LiveClient, so a student can replay their own live run later.
"""
from __future__ import annotations

import json
from pathlib import Path

from build_eval.llm.replay import make_record, validate_record
from build_eval.llm.types import ModelTurn


class RecordingClient:
    """Implements the Client protocol: pass the call through, keep a record of it."""

    def __init__(self, inner, *, recorded_at: str, sdk_version: str, api_surface: str, provenance: str):
        self.inner = inner
        self.records: list[dict] = []
        self._meta = {"recorded_at": recorded_at, "sdk_version": sdk_version, "api_surface": api_surface}
        self._provenance = provenance

    def generate(self, *, experiment: str, item_id: str, trial: int, turn: int, model: str, system: str,
                 history: list[dict], tools: list[dict] | None, settings: dict | None = None) -> ModelTurn:
        reply = self.inner.generate(experiment=experiment, item_id=item_id, trial=trial, turn=turn, model=model,
                                    system=system, history=history, tools=tools, settings=settings)
        self.records.append(make_record(
            experiment=experiment, item_id=item_id, trial=trial, turn=turn, model=model, system=system,
            history=history, tools=tools, settings_sent=settings or {}, model_turn=reply,
            provenance=self._provenance, **self._meta,
        ))
        return reply

    def write(self, file: Path) -> Path:
        """Write the records as JSONL (one JSON object per line, LF endings). Every record is validated first."""
        for record in self.records:
            problems = validate_record(record)
            if problems:
                raise ValueError(f"record for turn {record.get('turn')} is invalid: {'; '.join(problems)}")
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r, sort_keys=True, ensure_ascii=True, separators=(",", ":")) for r in self.records]
        with file.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")
        return file


def recording_info(file: Path) -> dict | None:
    """{model, recorded_at, provenance} of the first record in a recording file, or None if there is none.

    Replay must ask for the model the recording was made with, whatever config/settings.toml says today.
    """
    try:
        with Path(file).open("r", encoding="utf-8") as handle:
            first = json.loads(handle.readline())
        return {"model": first["request"]["model"], "recorded_at": first["meta"]["recorded_at"],
                "provenance": first["provenance"]}
    except (OSError, ValueError, KeyError):
        return None
