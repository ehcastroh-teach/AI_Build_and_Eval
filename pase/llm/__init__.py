"""The model layer: replay by default, live on request.

Use `get_client()`; it returns a ReplayClient unless config/settings.toml says live = true.
Nothing here imports google.genai except pase/llm/adapter.py, and replay never loads that.
"""

from __future__ import annotations

from pathlib import Path

from pase.config import Settings, load_settings
from pase.llm.keys import get_api_key, key_status
from pase.llm.live import SMALL_N_LIVE_TRIALS, LiveClient, SessionLimitReached
from pase.llm.replay import (
    MISMATCH_MESSAGE,
    NoRecording,
    RecordingMismatch,
    ReplayClient,
    ScriptedClient,
    make_record,
    request_hash,
    turn_from_record,
)
from pase.llm.types import Client, FunctionCall, LLMCallError, ModelTurn, Usage


def get_client(settings: Settings | None = None, recordings_dir: Path | None = None) -> Client:
    """A ReplayClient, or a LiveClient when settings.live is true."""
    s = settings if settings is not None else load_settings()
    if s.live:
        return LiveClient(s)
    return ReplayClient(recordings_dir)


__all__ = [
    "Client", "FunctionCall", "LLMCallError", "LiveClient", "MISMATCH_MESSAGE", "ModelTurn",
    "NoRecording", "RecordingMismatch", "ReplayClient", "SMALL_N_LIVE_TRIALS", "ScriptedClient",
    "SessionLimitReached", "Usage", "get_api_key", "get_client", "key_status", "make_record",
    "request_hash", "turn_from_record",
]
