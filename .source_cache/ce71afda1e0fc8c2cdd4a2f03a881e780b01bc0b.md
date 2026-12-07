---
url: https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_effectsize.html
retrieved: 2026-12-07T00:00:00Z
session: 08_eval_suite_capstone (author N5)
---

Note: WebFetch returns an answer to a prompt, not the raw page. This file holds those extracted notes (what the author read), not a byte copy of the page.

statsmodels, proportion_effectsize

- Signature: `proportion_effectsize(prop1, prop2, method='normal')`; only 'normal' is implemented.
- Effect size for a test comparing two proportions, meant for the power functions. Formula given: 2 * (arcsin(sqrt(prop1)) - arcsin(sqrt(prop2))).
- The page does not name the formula as Cohen's h; that name comes from the wider literature.
- Example on the page: proportion_effectsize(0.5, 0.4) is about 0.2014.
