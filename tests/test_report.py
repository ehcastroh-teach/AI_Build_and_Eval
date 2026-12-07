"""Report helpers: k-of-n text, tables and the red ILLUSTRATIVE callout."""

import pytest

from build_eval.evals import report as r


def test_rate_text_shows_counts_and_wilson_interval():
    assert r.rate_text(6, 6) == "6 of 6 (100%), 95% interval 0.61 to 1.00"
    assert r.rate_text(0, 6).startswith("0 of 6 (0%)")
    assert r.rate_text(0, 0) == "no trials"


def test_rate_table_builds_one_row_per_arm():
    table = r.rate_table([("v2", 1, 6), ("v4", 6, 6), ("empty", 0, 0)], label_name="prompt")
    assert list(table["prompt"]) == ["v2", "v4", "empty"]
    assert table.loc[1, "low"] == pytest.approx(0.6097, abs=1e-3)
    assert table.loc[2, "low"] == 0.0 and table.loc[2, "high"] == 1.0
    assert table.loc[0, "summary"].startswith("1 of 6")


def test_count_passes_and_confusion_frame():
    assert r.count_passes([True, False, True]) == (2, 3)
    frame = r.confusion_frame({"yy": 4, "yn": 1, "ny": 2, "nn": 3, "n": 10}, "me", "judge")
    assert frame.shape == (2, 2) and frame.iloc[0, 0] == 4 and frame.iloc[1, 1] == 3
    assert list(frame.columns) == ["judge: yes", "judge: no"]


def test_callout_html_is_red_and_says_illustrative():
    html = r.callout_html()
    assert "ILLUSTRATIVE DATA" in html and "#b00020" in html


def test_callout_prints_in_plain_python_when_forced(capsys, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "IPython.display", None)  # makes the import fail like plain Python
    r.illustrative_callout(force=True)
    assert "ILLUSTRATIVE DATA" in capsys.readouterr().out


def test_callout_is_silent_for_real_recordings(capsys, monkeypatch):
    monkeypatch.setattr(r, "manifest_status", lambda: "real")
    r.illustrative_callout()
    assert capsys.readouterr().out == ""
