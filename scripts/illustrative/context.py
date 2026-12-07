"""Where the label files are, for the builders that need them (the judge track reads labels/items.csv).

WHY: the judge recordings are made from the 24 items students label, and those items are made from the
other recordings. scripts/make_illustrative_recordings.py builds the other tracks first, writes the label files,
then builds the judge track. This tiny module is how the generator tells the judge builder which folder to read
(the repo's labels/ normally, a temporary folder when the tests build into a temporary recordings folder).
"""
from __future__ import annotations

from pathlib import Path

from build_eval.config import path as repo_path

LABELS_DIR: Path | None = None


def set_labels_dir(folder: Path | None) -> None:
    global LABELS_DIR
    LABELS_DIR = Path(folder) if folder is not None else None


def labels_dir() -> Path:
    return LABELS_DIR if LABELS_DIR is not None else repo_path("labels")
