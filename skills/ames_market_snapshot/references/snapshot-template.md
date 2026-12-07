# Snapshot template

Ported from the author's earlier GodZillow skill materials: skill/skills/S4/ames-market-snapshot/references/snapshot-template.md.

Fill every bracket from a `scripts/snapshot.py` run in this session. A bracket with no script field behind it stays
out of the snapshot. Do not add figures the script did not print.

---

## [neighborhood_name] ([neighborhood_code]) - Monday snapshot

Source: GodZillow Ames sales file, [data_vintage].

| | All sales | Arm's-length (Normal) |
|---|---|---|
| Sales (n) | [n_all] | [n_normal] ([normal_share] of all) |
| Left out of arm's-length | - | [excluded_from_arms_length]: [n_by_condition, the non-Normal ones] |
| Median price | [median_price_all] | [median_price_normal] |

Median year built [median_year_built] and median lot area [median_lot_area] sq ft use [filters.median_basis].
Building types: [by_bldg_type].

### Sales by year

| Year | All sales | Arm's-length | Note |
|---|---|---|---|
| [year] | [n_all] | [n_normal] | [partial year: sales through month last_month_present only] |

Year-over-year: January to June of both years only, with n for each, and say that 2010 is a partial year.

Ames, Iowa, 2006-2010. Historical sales, not today's prices.
