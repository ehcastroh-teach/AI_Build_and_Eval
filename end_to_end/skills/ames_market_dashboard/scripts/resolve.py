#!/usr/bin/env python3
"""Turn neighborhood names, as a person types them, into the codes the Ames sales file uses. Standard library only.

Adapted from skills/ames_market_snapshot/scripts/check_codes.py (same matching rules), so it takes several names
in one call and prints one JSON object.

Usage:
    python resolve.py end_to_end/data/ames.csv "North Ames" "Old Town" ...

For each name it prints the code, the full name, the number of sales, and a warning about look-alikes
(North Ames is NAmes; Northwest Ames is NWAmes, a different place with different prices).

Exit codes: 0 every name resolved, 1 at least one name did not resolve (the JSON says which), 2 bad usage.

WHY a script: "North Ames" and "Northwest Ames" differ by one word and by tens of thousands of dollars. A model
that guesses the code gets it wrong some of the time; this script gets it right every time.
"""
import csv
import difflib
import json
import sys
from collections import Counter
from pathlib import Path

NAMES = Path(__file__).resolve().parent.parent / "references" / "neighborhood-names.csv"


def key(text):
    """Lowercase letters and digits only, so 'North  Ames' and 'northames' compare equal."""
    return "".join(c for c in text.lower() if c.isalnum())


def load_table(rows):
    """One dict per neighborhood: code, full name and the number of sales in the file."""
    counts = Counter(r["Neighborhood"] for r in rows)
    with NAMES.open(newline="", encoding="utf-8") as f:
        return [{"code": r["code"], "name": r["name"], "n": counts[r["code"]]} for r in csv.DictReader(f)]


def resolve(query, table):
    """(match, how): a code or full name matches exactly, else exactly one partial name match, else (None, None)."""
    wanted = key(query)
    for field in ("code", "name"):
        hits = [t for t in table if key(t[field]) == wanted]
        if hits:
            return hits[0], field
    partial = [t for t in table if wanted and wanted in key(t["name"])]
    if len(partial) == 1:
        return partial[0], "partial name"
    return None, None


def look_alikes(match, table):
    """Other neighborhoods whose names look almost the same as this one."""
    return [t for t in table if t is not match
            and difflib.SequenceMatcher(None, key(t["name"]), key(match["name"])).ratio() >= 0.7]


def report(rows, queries):
    table = load_table(rows)
    out, unresolved = [], []
    for query in queries:
        match, how = resolve(query, table)
        if match is None:
            close = difflib.get_close_matches(key(query), [key(t["name"]) for t in table], 3, 0.5)
            names = [t["name"] for t in table if key(t["name"]) in close]
            out.append({"query": query, "code": None, "error": "no single neighborhood matches", "did_you_mean": names})
            unresolved.append(query)
            continue
        near = look_alikes(match, table)
        out.append({
            "query": query, "code": match["code"], "name": match["name"], "n_sales": match["n"], "matched_on": how,
            "warning": ("not " + ", ".join(f"{t['code']} ({t['name']}, {t['n']} sales)" for t in near)) if near else None,
        })
    codes = [r["code"] for r in out if r.get("code")]
    return {"rows_in_file": len(rows), "resolved": out, "codes": ",".join(codes), "unresolved": unresolved}


def main():
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    with Path(sys.argv[1]).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = report(rows, sys.argv[2:])
    print(json.dumps(result, indent=1))
    return 1 if result["unresolved"] else 0


if __name__ == "__main__":
    sys.exit(main())
