"""The API key is found but never shown."""

import sys
import types

import pytest

from build_eval.llm import LiveClient, LLMCallError, get_api_key, key_status
from build_eval.llm import keys

SECRET = "SECRET-TEST-VALUE-0123456789"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)


def test_no_key():
    assert get_api_key() is None
    assert key_status() == "not set"


def test_gemini_key_only(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    assert get_api_key() == SECRET
    assert key_status() == "found (GEMINI_API_KEY)"


def test_google_key_wins_when_both_are_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-value")
    monkeypatch.setenv("GOOGLE_API_KEY", SECRET)
    assert get_api_key() == SECRET
    assert key_status() == "found (GOOGLE_API_KEY)"


def test_blank_values_count_as_not_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    assert get_api_key() is None and key_status() == "not set"


def test_status_never_contains_the_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", SECRET)
    assert SECRET not in key_status()


def test_colab_secrets_are_used_when_env_is_empty(monkeypatch):
    fake_userdata = types.SimpleNamespace(get=lambda name: SECRET if name == "GEMINI_API_KEY" else None)
    fake_colab = types.ModuleType("google.colab")
    fake_colab.userdata = fake_userdata
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    assert get_api_key() == SECRET
    assert key_status() == "found (Colab Secrets)"


def test_colab_failure_means_not_set(monkeypatch):
    def boom(name):
        raise RuntimeError("notebook access is off")

    fake_colab = types.ModuleType("google.colab")
    fake_colab.userdata = types.SimpleNamespace(get=boom)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    assert key_status() == "not set"


def test_live_client_without_a_key_explains_and_does_not_leak(monkeypatch):
    with pytest.raises(LLMCallError) as err:
        LiveClient()
    assert "GEMINI_API_KEY" in str(err.value) and "live = false" in str(err.value)


def test_live_client_repr_and_errors_do_not_contain_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)

    def backend(*args):
        raise LLMCallError("rate limited", status_code=429, retryable=False)

    client = LiveClient(cache_dir=tmp_path, backend=backend, sleep=lambda s: None)
    assert SECRET not in repr(client)
    with pytest.raises(LLMCallError) as err:
        client.generate(experiment="e", item_id="i", trial=0, turn=0, model="m", system="", history=[], tools=None)
    assert SECRET not in str(err.value)
    assert not any(SECRET in p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())


def test_module_has_no_print_calls():
    source = keys.__file__
    with open(source, "r", encoding="utf-8") as handle:
        assert "print(" not in handle.read()
