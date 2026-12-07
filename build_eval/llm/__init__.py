"""The model layer: replay by default, live on request.

Use `get_client()`; it returns a ReplayClient (wrapped in a HookedClient with the privacy guard on) unless
config/settings.toml says live = true, and then a LiveClient in the same wrapper.
Nothing here imports google.genai except build_eval/llm/adapter.py, and replay never loads that.
"""

from __future__ import annotations

from pathlib import Path

from build_eval.config import Settings, load_settings
from build_eval.hooks.registry import Hooks, RunBlocked
from build_eval.llm.hooked import HookedClient
from build_eval.llm.keys import get_api_key, key_status
from build_eval.llm.live import (
    SMALL_N_LIVE_JUDGE_TRIALS,
    SMALL_N_LIVE_TRIALS,
    LiveClient,
    SessionLimitReached,
    live_trials,
)
from build_eval.llm.replay import (
    MISMATCH_MESSAGE,
    NoRecording,
    RecordingMismatch,
    ReplayClient,
    ScriptedClient,
    make_record,
    request_hash,
    turn_from_record,
)
from build_eval.llm.types import Client, FunctionCall, LLMCallError, ModelTurn, Usage


def get_client(
    settings: Settings | None = None,
    recordings_dir: Path | None = None,
    hooks: Hooks | None = None,
) -> HookedClient:
    """A ReplayClient (or a LiveClient when settings.live is true), wrapped in a HookedClient.

    The privacy guard is ALWAYS installed, in every mode, and there is no setting to turn it off: it blocks a
    request that holds an API key, an email, a phone number, an SSN or a card number (see build_eval/privacy.py).
    Pass `hooks` to add your own hooks; the same Hooks object is then yours to read (`hooks.log`) and to hand to
    run_agent. The wrapped client is `client.inner`, the hooks are `client.hooks`.
    """
    from build_eval.hooks.guards import privacy_guard  # imported here: the hooks package is built on the types in this package

    s = settings if settings is not None else load_settings()
    inner = LiveClient(s) if s.live else ReplayClient(recordings_dir)
    chosen = hooks if hooks is not None else Hooks()
    if not chosen.has("privacy_guard"):
        chosen.register("before_model_call", privacy_guard, name="privacy_guard", first=True)
    return HookedClient(inner, chosen)


__all__ = [
    "Client", "FunctionCall", "HookedClient", "LLMCallError", "LiveClient", "MISMATCH_MESSAGE", "ModelTurn",
    "NoRecording", "RecordingMismatch", "ReplayClient", "RunBlocked", "SMALL_N_LIVE_JUDGE_TRIALS", "SMALL_N_LIVE_TRIALS", "ScriptedClient",
    "SessionLimitReached", "Usage", "get_api_key", "get_client", "key_status", "live_trials", "make_record",
    "request_hash", "turn_from_record",
]
