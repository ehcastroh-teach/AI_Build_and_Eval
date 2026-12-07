# The statistics on the dashboard, in plain words

**Median.** Line the prices up from lowest to highest and take the middle one. Half the homes sold for less,
half for more. A few very expensive sales barely move it, which is why we use it instead of the mean.

**Arm's-length sale.** A sale between strangers on the open market (`Sale.Condition` is Normal). Family sales,
foreclosures and homes sold before they were finished are left out of arm's-length medians, because their
prices follow other rules.

**95% interval for a median.** The sales we have are one sample of what could have sold. The interval is the
range of medians that fit this sample. It is built so that, if we could repeat the sampling many times, about
95 of 100 such intervals would contain the true median. Fewer sales give a wider interval. This one comes from
order statistics: it runs from the j-th smallest to the j-th largest price, with j chosen from the binomial
distribution. It assumes nothing about the shape of the prices.

**Regression (the price model).** A straight-line rule: price = a + b times living area + c times quality.
Ordinary least squares picks a, b and c so the squared misses are as small as possible.

**Slope.** b is the dollars added by one more square foot when quality stays the same. The script reports it
per 100 square feet, which is easier to read. c is the dollars added by one more quality point when size stays
the same.

**R-squared.** The share of the spread in prices that the rule explains, from 0 (nothing) to 1 (everything).
0.73 means size and quality account for about three quarters of why prices differ. The rest is everything the
rule leaves out: location, age, condition, the market that week.

**Typical error.** The usual size of a miss, in dollars (the residual standard error). If it is $41,000, a
single estimate is often off by about that much in either direction.

**Prediction interval.** A range for ONE home's price. About 95% of homes like it sold inside it. It is much
wider than the interval for a median, because one home varies more than an average of many.

**Partial year.** The file stops in July 2010. A count for 2010 covers about half a year, so it will look like a
collapse next to 2009 when it is not.
