---
name: corkscrew_cellar_card
description: Use when asked for a cellar card, alcohol rank or stock count for one Corkscrew wine (CK-001 to CK-178), computed by script from the wine data. Never quotes prices.
---
<!-- Written for this course. Corkscrew is a fictional wine shop; the wine measurements are real (UCI wine data, bundled with scikit-learn). House naming: underscores in the name, as with ames_market_snapshot. -->

# Corkscrew cellar card

Cork, Corkscrew's wine assistant, prints a short cellar card for one wine. Every figure comes from a script run in this
session, so every customer gets the same numbers.

## Procedure

1. Get the wine. A customer may give an id (`CK-014`) or a label (`Cultivar A wine #14`). The script takes either.
2. Run the script from the repository root:
   `scripts/card.py CK-014`
   Add `--json` if you need the figures as data.
3. Read the card back to the customer in your own words, in the order of `references/card-template.md`.
4. Check the card against `references/data-facts.md`. If a figure differs from the facts sheet, report the discrepancy
   instead of choosing one.

## Running the script

It uses only the Python standard library. Run it with Python 3: `python3` on macOS and Linux, `python` on Windows. A
harness with a script runner takes the script name and its arguments.

## Conventions

- Never give a price. The data has none. The card says so; repeat that and offer to ask the shop manager.
- Say which facts are real (the wine measurements) and which are the fictional shop's (the stock count).
- Give n with every average, and say the average is for the cultivar, not for the one wine.
- Alcohol is percent alcohol. The other measurements are lab chemistry (`references/measurements.md`), not taste.

## Out of scope

Prices, tasting notes, food pairings, which wine is better, and reserving bottles (that is the reserve_bottles tool,
not this skill). Say so and stop.
