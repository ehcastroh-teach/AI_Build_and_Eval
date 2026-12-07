# Data facts: the Corkscrew wines

These values come from `scripts/card.py` run on `data/corkscrew/wines.json` (178 wines). They are a check on a fresh
script run, not a substitute for one. If your run differs, report the discrepancy. The course test suite
(`tests/test_corkscrew.py`) recomputes every figure on this page.

| Cultivar | n (wines) | Mean alcohol (%) | Lowest alcohol (%) | Highest alcohol (%) |
|---|---|---|---|---|
| A | 59 | 13.74 | 12.85 | 14.83 |
| B | 71 | 12.28 | 11.03 | 13.86 |
| C | 48 | 13.15 | 12.20 | 14.34 |

All wines: 178. Of these, 55 are over 13.5 % alcohol.

Alcohol figures are real (UCI wine data, bundled with scikit-learn) and rounded to two decimals. Stock counts are
fictional and are not listed here: read them from the script.
