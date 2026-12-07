#!/usr/bin/env python3
"""One neighborhood snapshot from the Ames sales file, printed as one JSON object. Standard library only.

Ported from the author's earlier GodZillow skill materials: skill/skills/S4/ames-market-snapshot/scripts/snapshot.py (paths and encodings made portable).

Usage:
    python3 scripts/snapshot.py data/ames.csv --neighborhood NAmes [--years 2006-2010] [--conditions all|Normal] [--months 1-6]

--neighborhood takes a code from scripts/check_codes.py, or "all" for every neighborhood.
Arm's-length means Sale.Condition is Normal. Every figure is computed here from the file; none is typed.

WHY a script: a model that adds up a column in its head gets a different answer each time. A script prints
the same numbers on every run, so every analyst who asks gets the same snapshot.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ARMS_LENGTH = "Normal"
NAMES = Path(__file__).resolve().parent.parent / "references" / "neighborhood-names.csv"


def median(values):
    """The middle value (or the mean of the two middle ones). Whole numbers print without a decimal."""
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    value = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return int(value) if value == int(value) else value


def span(text):
    """'2006-2010' -> (2006, 2010); '7' -> (7, 7)."""
    first, _, last = text.partition("-")
    return int(first), int(last or first)


def neighborhood_names():
    """Neighborhood code -> full name, from references/neighborhood-names.csv."""
    with NAMES.open(newline="", encoding="utf-8") as f:
        return {row["code"]: row["name"] for row in csv.DictReader(f)}


def select(rows, code, years, months):
    """Rows for one neighborhood (or all), within the years and, if given, the months."""
    return [r for r in rows
            if (code == "all" or r["Neighborhood"] == code)
            and years[0] <= int(r["Yr.Sold"]) <= years[1]
            and (months is None or months[0] <= int(r["Mo.Sold"]) <= months[1])]


def is_normal(row):
    return row["Sale.Condition"] == ARMS_LENGTH


def snapshot(rows, code, years, months, conditions):
    """The snapshot as a dict: counts, sales by year (the partial year flagged), medians and the data vintage."""
    names = neighborhood_names()
    if code != "all" and code not in names:
        sys.exit(f"unknown neighborhood code {code!r}; run scripts/check_codes.py data/ames.csv {code!r}")
    first_year = min(int(r["Yr.Sold"]) for r in rows)
    last_year = max(int(r["Yr.Sold"]) for r in rows)
    last_month = max(int(r["Mo.Sold"]) for r in rows if int(r["Yr.Sold"]) == last_year)
    chosen = select(rows, code, years, months)
    normal = [r for r in chosen if is_normal(r)]
    basis = chosen if conditions == "all" else normal
    by_year = []
    for year in range(years[0], years[1] + 1):
        sales = [r for r in chosen if int(r["Yr.Sold"]) == year]
        by_year.append({
            "year": year,
            "n_all": len(sales),
            "n_normal": sum(is_normal(r) for r in sales),
            "last_month_present": max((int(r["Mo.Sold"]) for r in sales), default=None),
            "partial_year": months is None and year == last_year and last_month < 12,
        })
    by_condition = sorted(Counter(r["Sale.Condition"] for r in chosen).items(), key=lambda kv: (-kv[1], kv[0]))
    by_type = sorted(Counter(r["Bldg.Type"] for r in basis).items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "neighborhood_code": code,
        "neighborhood_name": "All neighborhoods" if code == "all" else names[code],
        "filters": {
            "years": f"{years[0]}-{years[1]}",
            "months": None if months is None else f"{months[0]}-{months[1]}",
            "median_basis": "all sales" if conditions == "all" else "arm's-length (Normal) sales",
        },
        "n_all": len(chosen),
        "n_by_condition": dict(by_condition),
        "n_normal": len(normal),
        "normal_share": round(len(normal) / len(chosen), 3) if chosen else None,
        "excluded_from_arms_length": len(chosen) - len(normal),
        "by_year": by_year,
        "by_bldg_type": dict(by_type),
        "median_year_built": median([int(r["Year.Built"]) for r in basis]),
        "median_lot_area": median([int(r["Lot.Area"]) for r in basis]),
        "median_price_normal": median([int(r["price"]) for r in normal]),
        "median_price_all": median([int(r["price"]) for r in chosen]),
        "median_area_normal": median([int(r["area"]) for r in normal]),
        "median_price_per_sqft_by_condition": {
            condition: round(median([int(r["price"]) / int(r["area"]) for r in chosen if r["Sale.Condition"] == condition]), 1)
            for condition, _ in by_condition
        },
        "data_vintage": f"Ames, Iowa, {first_year}-{last_year} sales file; the last sale in it is {last_year}-{last_month:02d}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv_path")
    parser.add_argument("--neighborhood", required=True)
    parser.add_argument("--years")
    parser.add_argument("--months")
    parser.add_argument("--conditions", choices=["all", ARMS_LENGTH], default="all")
    args = parser.parse_args()
    with Path(args.csv_path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    years = span(args.years) if args.years else (min(int(r["Yr.Sold"]) for r in rows), max(int(r["Yr.Sold"]) for r in rows))
    months = span(args.months) if args.months else None
    print(json.dumps(snapshot(rows, args.neighborhood, years, months, args.conditions), indent=2))


if __name__ == "__main__":
    main()
