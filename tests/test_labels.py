"""Label CSV reading and writing, item choice, and the reference fallback."""

import pandas as pd
import pytest

from build_eval.evals import labels as lb


def _frame(label_values, note="", criterion=lb.HONEST_CAVEAT):
    rows = []
    for i, value in enumerate(label_values):
        rows.append({
            "item_id": f"i{i:02d}", "track": "prompting", "source_record": f"rec/{i}", "criterion": criterion,
            "label": value, "labeler": "me", "rubric_version": "1", "labeled_at": "2026-12-07", "note": note,
        })
    return pd.DataFrame(rows)


def test_save_then_load_round_trip(tmp_path):
    file = tmp_path / "mine" / "my_labels.csv"
    lb.save_labels(_frame([1, 0, 1]), file)
    back = lb.load_labels(file)
    assert list(back["label"]) == [1, 0, 1]
    assert list(back.columns[: len(lb.LABEL_COLUMNS)]) == list(lb.LABEL_COLUMNS)
    raw = file.read_bytes()
    assert b"\r" not in raw  # LF line endings on every OS


def test_missing_columns_are_named(tmp_path):
    file = tmp_path / "bad.csv"
    file.write_text("item_id,label\na,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        lb.load_labels(file)


def test_blank_and_bad_labels(tmp_path):
    file = tmp_path / "x.csv"
    lb.save_labels(_frame([1, ""]), file)
    with pytest.raises(ValueError, match="no label"):
        lb.load_labels(file)
    partial = lb.load_labels(file, allow_blank=True)
    assert pd.isna(partial["label"].iloc[1])
    lb.save_labels(_frame([1, 2]), file)
    with pytest.raises(ValueError, match="0 or 1"):
        lb.load_labels(file)


def test_non_ascii_note_survives(tmp_path):
    file = tmp_path / "x.csv"
    lb.save_labels(_frame([1], note="caf\u00e9 note"), file)
    assert lb.load_labels(file)["note"].iloc[0] == "caf\u00e9 note"


def test_choose_items_is_balanced_and_seeded():
    items = pd.DataFrame({
        "item_id": [f"{t}{i}" for t in "abc" for i in range(10)],
        "track": [t for t in "abc" for _ in range(10)],
    })
    first = lb.choose_items(items, per_track=8, seed=5)
    again = lb.choose_items(items, per_track=8, seed=5)
    other = lb.choose_items(items, per_track=8, seed=6)
    assert list(first["item_id"]) == list(again["item_id"])
    assert list(first["item_id"]) != list(other["item_id"])
    assert first["track"].value_counts().to_dict() == {"a": 8, "b": 8, "c": 8}
    with pytest.raises(ValueError):
        lb.choose_items(items, per_track=11)


def test_align_labels_matches_on_item_id():
    a = _frame([1, 0, 1])
    b = _frame([1, 1, 1]).iloc[[2, 0, 1]]  # different order
    ids, la, lb_ = lb.align_labels(a, b, lb.HONEST_CAVEAT)
    assert ids == ["i00", "i01", "i02"] and la == [1, 0, 1] and lb_ == [1, 1, 1]
    assert lb.align_labels(a, b, lb.NO_OVERREACH)[0] == []


def test_labels_or_reference_prefers_a_complete_file_of_mine(tmp_path, capsys):
    mine, ref = tmp_path / "mine.csv", tmp_path / "ref.csv"
    lb.save_labels(_frame([1, 0]), mine)
    lb.save_labels(_frame([0, 0], note="illustrative placeholder - owner to replace"), ref)
    df, source = lb.labels_or_reference(mine, ref)
    assert source == "mine" and list(df["label"]) == [1, 0]
    assert capsys.readouterr().out == ""


def test_labels_or_reference_falls_back_loudly(tmp_path, capsys):
    ref = tmp_path / "ref.csv"
    lb.save_labels(_frame([0, 0], note="illustrative placeholder - owner to replace"), ref)
    df, source = lb.labels_or_reference(tmp_path / "nope.csv", ref)
    out = capsys.readouterr().out
    assert source == "reference (ILLUSTRATIVE placeholder)"
    assert "NOT YOURS" in out and "ILLUSTRATIVE" in out
    assert len(df) == 2


def test_labels_or_reference_handles_an_incomplete_file(tmp_path, capsys):
    mine, ref = tmp_path / "mine.csv", tmp_path / "ref.csv"
    lb.save_labels(_frame([1, ""]), mine)
    lb.save_labels(_frame([0, 0]), ref)
    _, source = lb.labels_or_reference(mine, ref)
    assert source == "reference"
    assert "incomplete" in capsys.readouterr().out


def test_no_labels_anywhere_is_a_plain_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No labels to use"):
        lb.labels_or_reference(tmp_path / "a.csv", tmp_path / "b.csv")


def test_rubric_loads_with_a_built_in_fallback(tmp_path):
    text = lb.load_rubric(tmp_path / "missing.md")
    assert lb.HONEST_CAVEAT in text and lb.NO_OVERREACH in text
    custom = tmp_path / "rubric.md"
    custom.write_text("my rubric", encoding="utf-8")
    assert lb.load_rubric(custom) == "my rubric"
