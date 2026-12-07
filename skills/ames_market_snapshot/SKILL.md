---
name: ames_market_snapshot
description: Use when asked for a neighborhood snapshot, sales volume by year, sale-condition breakdown or year-over-year comparison from the GodZillow Ames 2006-2010 sales file, computed by script.
---
<!-- Ported from the author's earlier GodZillow skill materials: skill/skills/S4/ames-market-snapshot/SKILL.md. The Agent Skills spec writes names with hyphens (ames-market-snapshot); this course uses underscores to match its file naming rule. build_eval.skills.lint accepts both and can be told to demand hyphens. -->

# Ames market snapshot

Reggie, GodZillow's analyst assistant, writes the Monday neighborhood snapshot from the Ames 2006-2010 sales file.
Every figure comes from a script run in this session, so every analyst gets the same numbers.

## Procedure

1. Locate `data/ames.csv`. If it is missing, stop and say so. Never quote remembered figures: the public Kaggle copy
   of this file has 1,460 rows, ours has 2,930.
2. Resolve the neighborhood the user typed:
   `scripts/check_codes.py data/ames.csv "North Ames"`
   Use the code it resolves and read its warning: North Ames (NAmes) is not Northwest Ames (NWAmes).
3. Compute the snapshot:
   `scripts/snapshot.py data/ames.csv --neighborhood NAmes --years 2006-2010`
   Add `--months 1-6` for a like-for-like comparison of two years. Use `--neighborhood all` for the whole file.
4. Write it up with `references/snapshot-template.md`.
5. Check the result against `references/data-facts.md`. If a script figure differs from the facts sheet, report the
   discrepancy instead of choosing one.

## Running the scripts

Both scripts use only the Python standard library. Run them with Python 3 from the repository root: `python3` on
macOS and Linux, `python` on Windows. A harness with a script runner takes the script name and its arguments.

## Conventions

- Arm's-length means `Sale.Condition` is Normal. Report all sales and arm's-length sales side by side, and say which
  one each median uses. The conditions are in `references/sale-conditions.md`.
- 2010 ends in early July. Never compare it with a full year: compare January to June of both years and say so.
- Medians, not means, for year built, lot area and price.
- Always give the neighborhood code and full name (`references/neighborhood-codes.md`), n for every figure, and
  "Ames, Iowa, 2006-2010".

## Out of scope

Fitting a regression, pricing one home, anything about today's market. Say so and stop.
