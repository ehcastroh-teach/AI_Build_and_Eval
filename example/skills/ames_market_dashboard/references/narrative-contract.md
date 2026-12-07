# The reply contract for the Monday dashboard

Your final reply has exactly two tagged blocks, in this order, and nothing else:

```
<narrative>
3 to 6 short paragraphs for the sales team, separated by blank lines.
</narrative>
<claims>
[ one JSON object per checkable statement, see below ]
</claims>
```

## The narrative

- Lead with what matters. Short sentences. Plain words.
- Every number you write is copied from `analyze.py` output in this session. No arithmetic of your own.
- Say "arm's-length" when a median uses arm's-length sales only.
- Say once that the data are historical sales from 2006 to 2010, and that 2010 is a partial year.

## The claims

The dashboard re-checks every claim against the raw data, in the reader's browser. Write one claim for every
number or ranking you state. Each claim is a JSON object:

| Field | Meaning |
|---|---|
| `id` | `c1`, `c2`, ... in order |
| `text` | the exact words from your narrative that make the claim (copy them, do not rephrase) |
| `metric` | one of the metrics below |
| `hood` | a neighborhood code, when the metric is about one neighborhood |
| `basis` | `normal` (arm's-length sales) or `all` (every sale) |
| `value` | the number you stated, as a plain number (no `$`, no commas); a pair `[low, high]` for an interval |

Metrics:

| `metric` | What it is | Extra fields |
|---|---|---|
| `n_sales` | number of sales in `hood` | `basis` |
| `median_price` | median sale price in `hood` | `basis` |
| `median_price_ci` | 95% interval for that median, `[low, high]` | `basis` |
| `median_price_per_sqft` | median of price divided by living area | `basis` |
| `highest` / `lowest` | `hood` ranks first or last of the requested neighborhoods on `of` | `of` (`n_sales`, `median_price`, `median_price_per_sqft`), `basis` |
| `r_squared` | the price model's R-squared | none |
| `typical_error` | the price model's typical error, in dollars | none |
| `per_100_sqft` | dollars added by 100 more square feet at the same quality | none |
| `per_quality_point` | dollars added by one more quality point at the same size | none |
| `estimate` | the model's estimate for one home | `area`, `quality` |
| `prediction_interval` | its 95% prediction interval, `[low, high]` | `area`, `quality` |
| `last_month` | the last month with sales in `year` (a partial-year check) | `year` |

Example:

```
{"id": "c4", "text": "Its arm's-length median price is $141,000", "metric": "median_price", "hood": "NAmes", "basis": "normal", "value": 141000}
```
