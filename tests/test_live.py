"""LiveClient behaviour with a FAKE backend: cache, session cap, retries, throttle.

The real adapter is never called here (no key, no network).
"""

import random

import pytest

from build_eval.config import Settings
from build_eval.llm import LiveClient, LLMCallError, ModelTurn, SessionLimitReached
from build_eval.llm.live import TokenBucket, backoff_seconds

KW = dict(experiment="e", item_id="i", trial=0, turn=0, model="m", system="s",
          history=[{"role": "user", "text": "hi"}], tools=None)


def _settings(**over) -> Settings:
    base = dict(live=True, under_test="m", judge="j", generation={"max_output_tokens": 64},
                requests_per_minute=60, max_calls_per_session=3, max_retries=2)
    base.update(over)
    return Settings(**base)


class FakeBackend:
    def __init__(self, failures=()):
        self.calls = []
        self.failures = list(failures)

    def __call__(self, model, system, history, tools, settings):
        self.calls.append(settings)
        if self.failures:
            raise self.failures.pop(0)
        return ModelTurn(text=f"reply {len(self.calls)}", provenance="real", model_id=model)


def _client(tmp_path, backend, **over):
    return LiveClient(_settings(**over), cache_dir=tmp_path / "live", backend=backend,
                      sleep=lambda s: None, rng=random.Random(0))


def test_second_identical_request_is_served_from_the_cache(tmp_path):
    backend = FakeBackend()
    client = _client(tmp_path, backend)
    first = client.generate(**KW)
    second = client.generate(**KW)
    assert first.text == second.text == "reply 1"
    assert len(backend.calls) == 1 and client.calls_made == 1
    fresh = _client(tmp_path, backend)  # a new session also reuses the disk cache
    assert fresh.generate(**KW).text == "reply 1" and len(backend.calls) == 1


def test_changed_settings_do_not_reuse_the_cache(tmp_path):
    backend = FakeBackend()
    client = _client(tmp_path, backend)
    client.generate(**KW)
    client.generate(**KW, settings={"max_output_tokens": 8})
    assert len(backend.calls) == 2
    assert backend.calls[0] == {"max_output_tokens": 64} and backend.calls[1] == {"max_output_tokens": 8}


def test_session_cap_stops_cleanly_and_cache_resumes(tmp_path):
    backend = FakeBackend()
    client = _client(tmp_path, backend, max_calls_per_session=2)
    for i in range(2):
        client.generate(**{**KW, "history": [{"role": "user", "text": f"q{i}"}]})
    with pytest.raises(SessionLimitReached, match="resume by re-running this cell"):
        client.generate(**{**KW, "history": [{"role": "user", "text": "q2"}]})
    assert client.generate(**{**KW, "history": [{"role": "user", "text": "q0"}]}).text == "reply 1"  # cached, still allowed


def test_retryable_errors_are_retried_then_succeed(tmp_path):
    rate = LLMCallError("busy", status_code=429, retryable=True)
    backend = FakeBackend(failures=[rate, rate])
    assert _client(tmp_path, backend).generate(**KW).text == "reply 3"


def test_retries_give_up_after_max_retries(tmp_path):
    rate = LLMCallError("busy", status_code=429, retryable=True)
    backend = FakeBackend(failures=[rate, rate, rate])
    with pytest.raises(LLMCallError):
        _client(tmp_path, backend, max_retries=2).generate(**KW)
    assert len(backend.calls) == 3


def test_non_retryable_errors_are_raised_at_once(tmp_path):
    backend = FakeBackend(failures=[LLMCallError("bad request", status_code=400, retryable=False)])
    with pytest.raises(LLMCallError, match="bad request"):
        _client(tmp_path, backend).generate(**KW)
    assert len(backend.calls) == 1


def test_failed_calls_are_not_cached(tmp_path):
    backend = FakeBackend(failures=[LLMCallError("bad", retryable=False)])
    client = _client(tmp_path, backend)
    with pytest.raises(LLMCallError):
        client.generate(**KW)
    assert client.generate(**KW).text == "reply 2"


def test_backoff_grows_and_is_capped():
    rng = random.Random(1)
    waits = [backoff_seconds(a, rng) for a in range(8)]
    assert all(w <= 60 * 1.5 for w in waits)
    assert backoff_seconds(0, random.Random(1)) < backoff_seconds(5, random.Random(1))


def test_token_bucket_waits_only_when_empty():
    now = [0.0]
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    bucket = TokenBucket(2, clock=lambda: now[0], sleep=sleep)  # 2 per minute, starts full
    assert bucket.take() == 0.0 and bucket.take() == 0.0
    waited = bucket.take()  # empty: one token takes 30 seconds to come back
    assert waited == pytest.approx(30.0) and slept == [pytest.approx(30.0)]
    now[0] += 60  # a quiet minute refills the bucket
    assert bucket.take() == 0.0


# ---------------------------------------------------------------- live uses far fewer trials

def test_live_trials_is_the_full_count_in_replay_and_small_when_live():
    from build_eval.llm import SMALL_N_LIVE_JUDGE_TRIALS, SMALL_N_LIVE_TRIALS, live_trials

    replay = _settings(live=False)
    live = _settings(live=True)
    assert live_trials(6, replay) == 6
    assert live_trials(6, live) == SMALL_N_LIVE_TRIALS == 3
    assert live_trials(2, live) == 2  # never more than asked for
    assert live_trials(3, live, live_cap=SMALL_N_LIVE_JUDGE_TRIALS) == 1
    with pytest.raises(ValueError):
        live_trials(0, live)


def test_judge_notebook_helpers_ask_a_live_judge_once_per_question():
    """In live mode the 06 grid, position and verbosity probes must not make the 432 recorded-size calls."""
    from build_eval.evals import calibrate

    class CountingClient:
        def __init__(self):
            self.n = 0
            self.trials = set()

        def generate(self, **kw):
            self.n += 1
            self.trials.add(kw["trial"])
            return ModelTurn(text="{}", provenance="real", model_id="m")

    live = _settings(live=True)
    replay = _settings(live=False)
    counts = {}
    for label, s in (("live", live), ("replay", replay)):
        total = 0
        for run in (calibrate.run_judge_grid, calibrate.run_position_probe, calibrate.run_verbosity_probe):
            client = CountingClient()
            run(client, settings=s)
            assert client.trials == ({0} if label == "live" else {0, 1, 2})
            total += client.n
        counts[label] = total
    assert counts["replay"] == 432  # 288 judge + 72 position + 72 verbosity
    assert counts["live"] == 144
