"""Settings, repo-root discovery and the banner."""

from pathlib import Path

import pytest

from build_eval import config
from build_eval.config import REPO_ROOT, Settings, banner, load_settings, manifest_status, path


def test_repo_root_holds_settings_file():
    assert (REPO_ROOT / "config" / "settings.toml").is_file()


def test_path_helper_is_rooted_at_repo_root():
    assert path("data", "ames.csv") == REPO_ROOT / "data" / "ames.csv"


def test_default_settings_match_the_design():
    s = load_settings()
    assert s.live is False
    assert s.under_test == "gemini-3.1-flash-lite"
    assert s.judge == "gemini-2.5-flash-lite"
    assert s.judge != s.under_test
    assert s.generation == {"max_output_tokens": 1024}
    assert (s.requests_per_minute, s.max_calls_per_session, s.max_retries) == (4, 60, 5)
    assert s.mode == "replay"


def test_settings_are_frozen():
    with pytest.raises(Exception):
        load_settings().live = True  # type: ignore[misc]


def _write(tmp_path: Path, text: str) -> Path:
    file = tmp_path / "settings.toml"
    file.write_text(text, encoding="utf-8")
    return file


def test_missing_section_gives_a_plain_error(tmp_path):
    file = _write(tmp_path, "[mode]\nlive = false\n")
    with pytest.raises(ValueError, match=r"\[models\]"):
        load_settings(file)


def test_wrong_type_gives_a_plain_error(tmp_path):
    text = (
        '[mode]\nlive = "yes"\n[models]\nunder_test = "a"\njudge = "b"\n'
        "[limits]\nrequests_per_minute = 1\nmax_calls_per_session = 1\nmax_retries = 1\n"
    )
    with pytest.raises(ValueError, match="live must be a bool"):
        load_settings(_write(tmp_path, text))


def test_bool_is_not_accepted_as_an_int(tmp_path):
    text = (
        "[mode]\nlive = false\n[models]\nunder_test = \"a\"\njudge = \"b\"\n"
        "[limits]\nrequests_per_minute = true\nmax_calls_per_session = 1\nmax_retries = 1\n"
    )
    with pytest.raises(ValueError, match="requests_per_minute must be a int"):
        load_settings(_write(tmp_path, text))


def test_banner_shows_mode_and_both_models(monkeypatch):
    monkeypatch.setattr(config, "manifest_status", lambda *a, **k: "real")
    text = banner()
    assert "replay" in text
    assert "gemini-3.1-flash-lite" in text and "gemini-2.5-flash-lite" in text
    assert "ILLUSTRATIVE" not in text


def test_banner_flags_illustrative_recordings(monkeypatch):
    monkeypatch.setattr(config, "manifest_status", lambda *a, **k: "illustrative")
    assert "ILLUSTRATIVE" in banner()


def test_banner_says_live_for_live_settings(monkeypatch):
    monkeypatch.setattr(config, "manifest_status", lambda *a, **k: "missing")
    live = Settings(True, "m1", "m2", {}, 4, 60, 5)
    text = banner(live)
    assert "live" in text and "m1" in text and "m2" in text


def test_manifest_status_variants(tmp_path):
    assert manifest_status(tmp_path / "none.json") == "missing"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert manifest_status(bad) == "unreadable"
    real = tmp_path / "real.json"
    real.write_text('{"files": [{"provenance": ["real"]}]}', encoding="utf-8")
    assert manifest_status(real) == "real"
    ill = tmp_path / "ill.json"
    ill.write_text('{"files": [{"provenance": ["real", "illustrative"]}]}', encoding="utf-8")
    assert manifest_status(ill) == "illustrative"
