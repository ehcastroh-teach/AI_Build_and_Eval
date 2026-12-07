"""LiveClient: real Gemini calls, with a disk cache, a rate limit and retries.

WHY: live mode is for the student who wants to re-run something on their own free key.
Free tiers are slow and small, so the client (1) never pays twice for the same request
(cache/live/<request_hash>.json), (2) spaces calls out, (3) retries rate-limit and server
errors with growing waits, and (4) stops cleanly so the student can re-run the cell.

The SDK adapter is imported only when a LiveClient is built. Replay never builds one.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Callable

from build_eval.config import Settings, load_settings, path as repo_path
from build_eval.llm.keys import get_api_key
from build_eval.llm.replay import request_hash
from build_eval.llm.types import LLMCallError, ModelTurn

SMALL_N_LIVE_TRIALS = 3  # trials to run live (recordings use 4 to 12)
SMALL_N_LIVE_JUDGE_TRIALS = 1  # the judge notebook asks the judge hundreds of questions, so live asks each one once


def live_trials(requested: int, settings: Settings | None = None, live_cap: int = SMALL_N_LIVE_TRIALS) -> int:
    """How many trials to run: `requested` in replay mode, at most `live_cap` in live mode.

    Replay reads recordings and costs nothing, so a notebook asks for the full recorded count. A live run
    pays per call (and a free key has a per-minute and a per-session cap), so it asks for a handful.
    """
    s = settings if settings is not None else load_settings()
    if requested < 1:
        raise ValueError("requested trials must be at least 1")
    return min(requested, live_cap) if s.live else requested


class SessionLimitReached(Exception):
    """The per-session call cap was reached. Re-running the cell resumes from the cache."""


class TokenBucket:
    """A tiny rate limiter. Holds up to `rate_per_minute` tokens and refills evenly.

    The clock and the sleep function can be swapped, so tests run instantly.
    """

    def __init__(self, rate_per_minute: int, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.capacity = float(max(1, rate_per_minute))
        self.refill_per_second = self.capacity / 60.0
        self._tokens = self.capacity
        self._clock = clock
        self._sleep = sleep
        self._last = clock()

    def take(self) -> float:
        """Wait until one token is available, take it, and return the seconds waited."""
        waited = 0.0
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.refill_per_second)
        self._last = now
        if self._tokens < 1.0:
            waited = (1.0 - self._tokens) / self.refill_per_second
            self._sleep(waited)
            self._last = self._clock()
            self._tokens = 1.0
        self._tokens -= 1.0
        return waited


def backoff_seconds(attempt: int, rng: random.Random, base: float = 2.0, cap: float = 60.0) -> float:
    """Wait before retry number `attempt` (0-based): base * 2**attempt, capped, with jitter."""
    return min(cap, base * (2 ** attempt)) * rng.uniform(0.5, 1.5)


class LiveClient:
    """Calls the model through build_eval.llm.adapter. Needs a key; never prints it."""

    def __init__(
        self,
        settings: Settings | None = None,
        cache_dir: Path | None = None,
        backend: Callable[..., ModelTurn] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ):
        self.settings = settings if settings is not None else load_settings()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else repo_path("cache", "live")
        self.calls_made = 0
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._bucket = TokenBucket(self.settings.requests_per_minute, sleep=sleep)
        if backend is not None:  # tests pass a fake; real use falls through to the adapter
            self._backend = backend
        else:
            if not get_api_key():
                raise LLMCallError(
                    "Live mode needs an API key and none was found. "
                    "Fix: set GEMINI_API_KEY (see the Live mode section of README.md), or set live = false."
                )
            from build_eval.llm import adapter  # lazy: this is what pulls in the SDK later

            self._backend = adapter.call_model

    def __repr__(self) -> str:  # never include anything secret
        return f"LiveClient(calls_made={self.calls_made}, cache_dir={self.cache_dir.name!r})"

    def _cache_file(self, digest: str) -> Path:
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, digest: str, settings_sent: dict) -> ModelTurn | None:
        file = self._cache_file(digest)
        if not file.is_file():
            return None
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if data.get("settings_sent") != settings_sent:  # same prompt, different settings: do not reuse
            return None
        return ModelTurn.from_dict(data["turn"])

    def _write_cache(self, digest: str, settings_sent: dict, model_turn: ModelTurn) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        file = self._cache_file(digest)
        partial = file.with_suffix(".json.part")
        payload = {"request_hash": digest, "settings_sent": settings_sent, "turn": model_turn.to_dict()}
        partial.write_text(json.dumps(payload, sort_keys=True, indent=1), encoding="utf-8")
        os.replace(partial, file)  # atomic, so a stopped run never leaves a half-written cache file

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
        settings_sent = {**self.settings.generation, **(settings or {})}
        digest = request_hash(model, system, history, tools)
        cached = self._read_cache(digest, settings_sent)
        if cached is not None:
            return cached
        if self.calls_made >= self.settings.max_calls_per_session:
            raise SessionLimitReached(
                f"Stopped after {self.calls_made} live calls (max_calls_per_session). "
                "Everything so far is saved in cache/live, so resume by re-running this cell."
            )
        result = self._call_with_retries(model, system, history, tools, settings_sent)
        self.calls_made += 1
        self._write_cache(digest, settings_sent, result)
        return result

    def _call_with_retries(self, model: str, system: str, history: list[dict], tools: list[dict] | None, settings_sent: dict) -> ModelTurn:
        attempt = 0
        while True:
            self._bucket.take()
            try:
                return self._backend(model, system, history, tools, settings_sent)
            except LLMCallError as exc:
                if not exc.retryable or attempt >= self.settings.max_retries:
                    raise
                self._sleep(backoff_seconds(attempt, self._rng))
                attempt += 1
