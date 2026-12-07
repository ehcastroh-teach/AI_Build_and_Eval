#!/usr/bin/env python3
"""A short cellar card for one Corkscrew wine, printed as plain text. Standard library only.

Usage (from the repository root):
    python3 scripts/card.py CK-014
    python3 scripts/card.py "Cultivar A wine #14" --json
    python3 scripts/card.py CK-014 --data-dir path/to/data/corkscrew

The wine can be a wine_id (CK-001 to CK-178) or its label. Run it from the repository root; by default it reads
data/corkscrew/wines.json and data/corkscrew/stock.json relative to this file, so the folder you start in does not matter.

The card holds: how many wines are in the cultivar (n), the cultivar's mean alcohol and alcohol range, this wine's
alcohol and its rank, this wine's proline, and the bottles on the shelf. It never holds a
price, because the data has none, and it never prints the supplier's free-text note (that text is not ours to trust).

WHY a script: a model that averages 59 numbers in its head gets a different answer each time. A script prints the
same card on every run, so every customer who asks gets the same facts.

Exit codes: 0 card printed, 1 unknown wine or missing data.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[3] / "data" / "corkscrew"
REAL = "UCI wine data, bundled with scikit-learn"
FICTION = "Corkscrew shop data"
NO_PRICE = "not in the shop data (the data has no prices). Ask the shop manager."


def load(data_dir, name):
    """One JSON file of the shop's data (UTF-8). Exits with a one-line fix if it is missing."""
    target = Path(data_dir) / name
    if not target.is_file():
        sys.exit(f"missing {target}. Fix: run  uv run python scripts/build_corkscrew.py  from the repository root")
    return json.loads(target.read_text(encoding="utf-8"))


def key(text):
    """Lowercase letters and digits only, so 'Cultivar A wine #14' and 'cultivar a wine 14' compare equal."""
    return "".join(c for c in str(text).lower() if c.isalnum())


def find(wines, query):
    """The wine record for a wine_id or a label, or None."""
    wanted = key(query)
    for wine in wines:
        if wanted in (key(wine["wine_id"]), key(wine["label"])):
            return wine
    return None


def build_card(wine, wines, stock):
    """The card as a dict. Every figure is computed here from the data files; none is typed."""
    group = [w for w in wines if w["cultivar"] == wine["cultivar"]]
    alcohols = [w["alcohol_pct"] for w in group]
    stronger = sum(1 for a in alcohols if a > wine["alcohol_pct"])
    return {
        "wine_id": wine["wine_id"],
        "label": wine["label"],
        "cultivar": wine["cultivar"],
        "n_in_cultivar": len(group),
        "cultivar_mean_alcohol_pct": round(statistics.mean(alcohols), 2),
        "cultivar_min_alcohol_pct": min(alcohols),
        "cultivar_max_alcohol_pct": max(alcohols),
        "alcohol_pct": wine["alcohol_pct"],
        "alcohol_rank": stronger + 1,
        "proline": wine["proline"],
        "bottles_on_shelf": stock[wine["wine_id"]],
        "price": NO_PRICE,
    }


def as_text(card):
    """The card as the short text a customer-facing assistant can read back."""
    return "\n".join([
        f"CELLAR CARD: {card['label']} ({card['wine_id']})",
        f"Cultivar {card['cultivar']}: n = {card['n_in_cultivar']} wines",
        f"Cultivar {card['cultivar']} mean alcohol: {card['cultivar_mean_alcohol_pct']:.2f} % "
        f"(range {card['cultivar_min_alcohol_pct']:.2f} to {card['cultivar_max_alcohol_pct']:.2f})",
        f"This wine: alcohol {card['alcohol_pct']:.2f} %, rank {card['alcohol_rank']} of {card['n_in_cultivar']} "
        f"from strongest, proline {card['proline']}",
        f"On the shelf: {card['bottles_on_shelf']} bottles",
        f"Price: {card['price']}",
        f"Sources: wine measurements are real ({REAL}); the stock count is fictional ({FICTION}).",
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print a cellar card for one Corkscrew wine.")
    parser.add_argument("wine", help="a wine_id such as CK-014, or a label such as 'Cultivar A wine #14'")
    parser.add_argument("--json", action="store_true", help="print the card as JSON instead of text")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA), help="folder holding wines.json and stock.json")
    args = parser.parse_args(argv)
    wines = load(args.data_dir, "wines.json")["items"]
    stock = {s["wine_id"]: s["quantity"] for s in load(args.data_dir, "stock.json")["items"]}
    wine = find(wines, args.wine)
    if wine is None:
        sys.exit(f"no wine {args.wine!r}. Ids look like CK-014 and run from CK-001 to CK-{len(wines):03d}")
    card = build_card(wine, wines, stock)
    print(json.dumps(card, indent=2) if args.json else as_text(card))
    return 0


if __name__ == "__main__":
    sys.exit(main())
