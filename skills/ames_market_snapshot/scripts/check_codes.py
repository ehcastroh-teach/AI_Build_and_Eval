#!/usr/bin/env python3
"""The neighborhood codes in the Ames sales file, and what the user typed. Prints one JSON object. Standard library only.

Ported from the author's earlier GodZillow skill materials: skill/skills/S4/ames-market-snapshot/scripts/check_codes.py (paths and encodings made portable).

Usage:
    python3 scripts/check_codes.py data/ames.csv [name_or_code]

Without a name it lists the 28 codes with their full names and sale counts. With a name it says which code the
name resolves to, and which similarly named neighborhoods it must not be confused with.

WHY: "North Ames" and "Northwest Ames" are different places with different numbers. A script that resolves the
name and warns about its look-alike removes the most common mistake in the snapshot.
"""
import csv
import difflib
import json
import sys
from collections import Counter
from pathlib import Path

NAMES = Path(__file__).resolve().parent.parent / "references" / "neighborhood-names.csv"
CONDITIONS = {
    "Normal": "arm's-length sale; the only condition counted as a market sale",
    "Partial": "home not completed when last assessed (new construction); left out of arm's-length figures",
    "Abnorml": "abnormal sale: trade, foreclosure or short sale; left out",
    "Family": "sale between family members; left out",
    "Alloca": "two linked properties with separate deeds; left out",
    "AdjLand": "adjoining land purchase; left out",
}


def key(text):
    """Lowercase letters and digits only, so 'North  Ames' and 'northames' compare equal."""
    return "".join(c for c in text.lower() if c.isalnum())


def load_table(rows):
    """One dict per neighborhood: code, full name and the number of sales in the file."""
    counts = Counter(r["Neighborhood"] for r in rows)
    with NAMES.open(newline="", encoding="utf-8") as f:
        return [{"code": r["code"], "name": r["name"], "n": counts[r["code"]]} for r in csv.DictReader(f)]


def resolve(query, table):
    """Returns (match, how, candidates): a code or a full name matches exactly, else one partial name match."""
    wanted = key(query)
    for field in ("code", "name"):
        hits = [t for t in table if key(t[field]) == wanted]
        if hits:
            return hits[0], field, []
    partial = [t for t in table if wanted and wanted in key(t["name"])]
    if len(partial) == 1:
        return partial[0], "partial name", []
    return None, None, partial or [t for t in table if difflib.get_close_matches(wanted, [key(t["name"]), key(t["code"])], 1, 0.6)]


def near_neighbors(match, table):
    """Other neighborhoods whose names look almost the same as this one."""
    return [t for t in table if t is not match and difflib.SequenceMatcher(None, key(t["name"]), key(match["name"])).ratio() >= 0.7]


def check(rows, query):
    """The report as a dict: the codes table, or the resolution of one typed name."""
    table = load_table(rows)
    last_year = max(int(r["Yr.Sold"]) for r in rows)
    last_month = max(int(r["Mo.Sold"]) for r in rows if int(r["Yr.Sold"]) == last_year)
    out = {"source_rows": len(rows), "last_month_present": f"{last_year}-{last_month:02d}", "sale_conditions": CONDITIONS}
    if query is None:
        out["codes"] = table
        return out
    match, how, candidates = resolve(query, table)
    if match is None:
        out["resolution"] = {"query": query, "code": None, "error": "no single neighborhood matches", "candidates": candidates[:5]}
        return out
    near = near_neighbors(match, table)
    out["resolution"] = {
        "query": query, "code": match["code"], "name": match["name"], "n": match["n"], "matched_on": how,
        "near_neighbors": near,
        "warning": "not " + ", ".join(f"{t['code']} ({t['name']}, {t['n']} sales)" for t in near) if near else None,
    }
    return out


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    with Path(sys.argv[1]).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(json.dumps(check(rows, sys.argv[2] if len(sys.argv) == 3 else None), indent=2))


if __name__ == "__main__":
    main()
