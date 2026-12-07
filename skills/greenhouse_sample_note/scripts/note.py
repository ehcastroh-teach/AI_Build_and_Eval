#!/usr/bin/env python3
"""A short note for one Greenhouse iris sample, printed as plain text.

Usage (from the repository root):
    python3 scripts/note.py GH-051
    python3 scripts/note.py GH-051 --json

Needs scikit-learn, which holds the real iris data (Fisher, 1936), so there is no download. The sample id is the plant's
place in that file: GH-001 to GH-050 come first (setosa), then GH-051 to GH-100, then GH-101 to GH-150.

The note holds the four measurements (cm) and, for each species, how many of the four measurements lie inside the
smallest-to-largest range seen for that species in the data. "Fits the range" describes the data. It is not a diagnosis.

WHY a script: counting which of four numbers fall inside three ranges is easy to get wrong in your head, and a script
prints the same answer every time.

Exit codes: 0 note printed, 1 unknown sample.
"""
import argparse
import json
import sys

MEASURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
REAL = "Fisher iris data, bundled with scikit-learn"


def load_samples():
    """(rows, ranges): rows are {sample_id: [four measurements]}, ranges are {species: [(min, max) per measurement]}."""
    from sklearn.datasets import load_iris

    bunch = load_iris()
    rows = {f"GH-{i + 1:03d}": [float(v) for v in row] for i, row in enumerate(bunch.data)}
    ranges = {}
    for code, species in enumerate(bunch.target_names):
        group = [row for row, target in zip(bunch.data, bunch.target) if target == code]
        ranges[str(species)] = [(float(min(col)), float(max(col))) for col in zip(*group)]
    return rows, ranges


def build_note(sample_id, rows, ranges):
    """The note as a dict. Every figure is computed here from the data; none is typed."""
    values = rows[sample_id]
    fits = {
        species: sum(1 for v, (lo, hi) in zip(values, bounds) if lo <= v <= hi)
        for species, bounds in ranges.items()
    }
    return {
        "sample_id": sample_id,
        "measurements_cm": dict(zip(MEASURES, values)),
        "measurements_inside_range": fits,
        "best_fit": [s for s, k in sorted(fits.items(), key=lambda item: (-item[1], item[0])) if k == max(fits.values())],
    }


def as_text(note):
    """The note as the short text an assistant can read back."""
    m = note["measurements_cm"]
    parts = ", ".join(f"{s} {k} of 4" for s, k in sorted(note["measurements_inside_range"].items(), key=lambda item: (-item[1], item[0])))
    return "\n".join([
        f"SAMPLE NOTE: {note['sample_id']}",
        f"Measurements (cm): sepal length {m['sepal_length']}, sepal width {m['sepal_width']}, "
        f"petal length {m['petal_length']}, petal width {m['petal_width']}",
        f"Measurements inside each species' observed range: {parts}",
        f"Best fit by this count: {' and '.join(note['best_fit'])}",
        f"Source: real measurements ({REAL}); the nursery Greenhouse is fictional. No prices or growing advice in the data.",
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print a note for one Greenhouse iris sample.")
    parser.add_argument("sample_id", help="a sample id such as GH-051")
    parser.add_argument("--json", action="store_true", help="print the note as JSON instead of text")
    args = parser.parse_args(argv)
    rows, ranges = load_samples()
    sid = args.sample_id.strip().upper()
    if sid not in rows:
        sys.exit(f"no sample {args.sample_id!r}. Ids look like GH-051 and run from GH-001 to GH-{len(rows):03d}")
    note = build_note(sid, rows, ranges)
    print(json.dumps(note, indent=2) if args.json else as_text(note))
    return 0


if __name__ == "__main__":
    sys.exit(main())
