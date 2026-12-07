# Data facts: Ames 2006-2010 sales file

Ported from the author's earlier GodZillow skill materials: skill/skills/S4/ames-market-snapshot/references/data-facts.md.

These values come from `scripts/snapshot.py` and `scripts/check_codes.py` run on `data/ames.csv` (2,930 rows). They are
a check on a fresh script run, not a substitute for one. If your run differs by more than the tolerance, report the
discrepancy. The course test suite (`tests/test_skill_lint.py`) recomputes every figure on this page.

## North Ames (`NAmes`)

| Figure | Value | Tolerance |
|---|---|---|
| Sales, all conditions | 443 | exact |
| Arm's-length (Normal) sales | 395 (89.2%) | exact |
| Left out of arm's-length | 48 (39 Abnorml, 8 Family, 1 Partial) | exact |
| Sales by year 2006-2010 | 99 / 105 / 86 / 95 / 58 | exact; 2010 is a partial year |
| Median year built | 1959 | exact |
| Median lot area | 9,500 sq ft | 50 sq ft |
| Median price, arm's-length | $141,000 | $500 |
| Median price, all sales | $140,000 | $500; not an arm's-length figure |

## Northridge Heights (`NridgHt`)

| Figure | Value | Tolerance |
|---|---|---|
| Sales, all conditions | 166 | exact |
| Arm's-length (Normal) sales | 100 (60.2%) | exact |
| Left out of arm's-length | 66 (63 Partial, 2 Abnorml, 1 Family) | exact |
| Sales by year 2006-2010 | 32 / 43 / 31 / 45 / 15 | exact; 2010 is a partial year |
| Median year built | 2006 | exact |
| Median lot area | 12,092 sq ft | 50 sq ft |
| Median price, arm's-length | $284,000 | $500 |
| Median price, all sales | $317,750 | $500; not an arm's-length figure |

## Somerset (`Somerst`)

| Figure | Value | Tolerance |
|---|---|---|
| Sales, all conditions | 182 | exact |
| Arm's-length (Normal) sales | 114 (62.6%) | exact |
| Left out of arm's-length | 68 (61 Partial, 5 Abnorml, 2 Family) | exact |
| Sales by year 2006-2010 | 29 / 51 / 41 / 40 / 21 | exact; 2010 is a partial year |
| Median year built | 2006 | exact |
| Median lot area | 8,282.5 sq ft | 50 sq ft |
| Median price, arm's-length | $222,250 | $500 |
| Median price, all sales | $225,500 | $500; not an arm's-length figure |

## The whole file, 2009 against 2010

The file ends in 2010-07. 2010 is a partial year, so a full-year comparison is wrong.

| Figure | 2009 | 2010 |
|---|---|---|
| All sales, the year as recorded | 648 | 341 (last month present: 7) |
| All sales, January to June | 320 | 333 |
| Arm's-length sales, January to June | 279 | 293 |

Like for like (January to June), all sales are up 4.1%.
