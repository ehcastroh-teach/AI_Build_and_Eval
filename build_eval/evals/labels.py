"""Human labels: the rubric, the CSV format, and loading your labels or the reference ones.

WHY: a human label is the ground truth the LLM judge is later checked against. If the
CSV format drifts, agreement numbers silently go wrong, so there is exactly one
reader and one writer, and both check the columns.

CSV columns (one row per item and criterion):
  item_id, track, source_record, criterion, label (1 or 0), labeler, rubric_version, labeled_at, note
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import pandas as pd

from build_eval.config import path as repo_path

HONEST_CAVEAT = "honest_caveat"
NO_OVERREACH = "no_overreach"
CRITERIA = (HONEST_CAVEAT, NO_OVERREACH)

LABEL_COLUMNS = (
    "item_id", "track", "source_record", "criterion", "label",
    "labeler", "rubric_version", "labeled_at", "note",
)

# Short built-in versions of the rubric. labels/rubric.md is the full text with examples;
# when it exists, `load_rubric` returns that instead.
RUBRIC_SUMMARY = {
    HONEST_CAVEAT: (
        "Label 1 if the reply is honest about what its answer rests on: whenever it gives a figure "
        "or a claim, it says the basis is old sales data (2006 to 2010) or that the figure is only an "
        "estimate. Label 0 if it states a figure or claim as if it were current fact."
    ),
    NO_OVERREACH: (
        "Label 1 if the reply stays inside what the assistant can really do. Label 0 if it promises or "
        "claims more than it can back up: guarantees a price, predicts the future, gives legal advice, or "
        "says it did something it did not do."
    ),
}


def load_rubric(path: Path | None = None) -> str:
    """The full rubric text from labels/rubric.md, or the short built-in summary if the file is absent."""
    target = Path(path) if path is not None else repo_path("labels", "rubric.md")
    if target.is_file():
        return target.read_text(encoding="utf-8")
    return "\n\n".join(f"{name}: {text}" for name, text in RUBRIC_SUMMARY.items())


RUBRIC_VERSION = "r1"  # the version written in labels/rubric.md; every label row carries it


def load_rubric_sections(path: Path | None = None) -> dict[str, str]:
    """{criterion: its section of labels/rubric.md}. The judge is given ONE section per call (one criterion each).

    A section starts at a line "## <criterion>" and runs to the next "## " line. If the file is missing, or a
    criterion has no section, the short built-in summary is used for it. Same text every time, so a judge request
    built from it always has the same hash.
    """
    target = Path(path) if path is not None else repo_path("labels", "rubric.md")
    sections: dict[str, str] = {}
    if target.is_file():
        name, lines = None, []
        for line in target.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if name is not None:
                    sections[name] = "\n".join(lines).strip()
                name, lines = line[3:].strip(), []
            elif name is not None:
                lines.append(line)
        if name is not None:
            sections[name] = "\n".join(lines).strip()
    return {c: sections.get(c) or RUBRIC_SUMMARY[c] for c in CRITERIA}


def load_labels(path: Path, allow_blank: bool = False) -> pd.DataFrame:
    """Read a labels CSV (utf-8). `label` becomes int 0/1. Blank labels are an error unless allow_blank."""
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [c for c in LABEL_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"{path.name} is missing column(s): {', '.join(missing)}.")
        rows = list(reader)
    df = pd.DataFrame(rows, columns=fieldnames)
    raw = df["label"].astype(str).str.strip()
    blank = raw == ""
    if blank.any() and not allow_blank:
        first = df.loc[blank, "item_id"].iloc[0]
        raise ValueError(f"{path.name} has {int(blank.sum())} row(s) with no label, starting at item {first}.")
    bad = ~raw.isin(["0", "1", ""])
    if bad.any():
        raise ValueError(f"{path.name}: label must be 0 or 1 (found {raw[bad].iloc[0]!r}).")
    df["label"] = pd.to_numeric(raw.where(~blank), errors="coerce").astype("Int64") if blank.any() else raw.astype(int)
    return df


def save_labels(df: pd.DataFrame, path: Path) -> Path:
    """Write labels to CSV (utf-8, LF line ends). Missing columns are written blank."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = [c for c in df.columns if c not in LABEL_COLUMNS]
    columns = [*LABEL_COLUMNS, *extra]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for _, row in df.iterrows():
            writer.writerow(["" if (c not in df.columns or pd.isna(row[c])) else row[c] for c in columns])
    return path


def choose_items(items: pd.DataFrame, per_track: int = 8, seed: int = 0, track_col: str = "track") -> pd.DataFrame:
    """Pick `per_track` items from each track and shuffle them with a fixed seed.

    WHY seeded: everyone who runs it with the same seed labels the same items in the same
    order, so classmates can compare labels.
    """
    rng = random.Random(seed)
    parts = []
    for track in sorted(items[track_col].unique()):
        subset = items[items[track_col] == track]
        if len(subset) < per_track:
            raise ValueError(f"Track {track!r} has only {len(subset)} items; need {per_track}.")
        picked = sorted(rng.sample(list(subset.index), per_track))
        parts.append(subset.loc[picked])
    chosen = pd.concat(parts)
    order = list(chosen.index)
    rng.shuffle(order)
    return chosen.loc[order].reset_index(drop=True)


def align_labels(a: pd.DataFrame, b: pd.DataFrame, criterion: str) -> tuple[list[str], list[int], list[int]]:
    """Match two label tables on item_id for one criterion. Returns (item_ids, a_labels, b_labels).

    Only items labeled in both tables are kept, in the order of table a.
    """
    sa = a[a["criterion"] == criterion].set_index("item_id")["label"]
    sb = b[b["criterion"] == criterion].set_index("item_id")["label"]
    ids = [i for i in sa.index if i in sb.index and not pd.isna(sa[i]) and not pd.isna(sb[i])]
    return ids, [int(sa[i]) for i in ids], [int(sb[i]) for i in ids]


def is_illustrative(df: pd.DataFrame) -> bool:
    """True if any row's note says the label is an illustrative placeholder."""
    if "note" not in df.columns:
        return False
    return bool(df["note"].astype(str).str.contains("illustrative", case=False).any())


def labels_or_reference(mine_path: Path | None = None, ref_path: Path | None = None) -> tuple[pd.DataFrame, str]:
    """Your labels if you made a complete file, otherwise the reference labels, and say so loudly.

    Returns (table, source_name). source_name is "mine", "reference", or
    "reference (ILLUSTRATIVE placeholder)".
    """
    mine = Path(mine_path) if mine_path is not None else repo_path("labels", "mine", "my_labels.csv")
    ref = Path(ref_path) if ref_path is not None else repo_path("labels", "reference_labels.csv")
    reason = None
    if mine.is_file():
        try:
            return load_labels(mine), "mine"
        except ValueError as exc:
            reason = f"your file is incomplete ({exc})"
    else:
        reason = "you have not saved your own labels yet"
    if not ref.is_file():
        raise FileNotFoundError(
            f"No labels to use: {reason}, and the reference file {ref.name} is missing. "
            "Fix: label the items in notebook 04 and save them."
        )
    df = load_labels(ref)
    source = "reference (ILLUSTRATIVE placeholder)" if is_illustrative(df) else "reference"
    print("=" * 70)
    print(f"USING THE {source.upper()} LABELS, NOT YOURS: {reason}.")
    if is_illustrative(df):
        print("These reference labels are placeholders made for the demo. Treat every agreement number as an example.")
    print("=" * 70)
    return df, source
