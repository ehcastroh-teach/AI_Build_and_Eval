# Card template

Read the card back in this order: the wine, the cultivar facts with n, the wine's own figures, the stock, the price
line. Keep it to a few sentences. The script prints the card below for `CK-014`; the course tests rerun the script and
check that this block is exactly what it prints.

```
CELLAR CARD: Cultivar A wine #14 (CK-014)
Cultivar A: n = 59 wines
Cultivar A mean alcohol: 13.74 % (range 12.85 to 14.83)
This wine: alcohol 14.75 %, rank 2 of 59 from strongest, proline 1150
On the shelf: 18 bottles
Price: not in the shop data (the data has no prices). Ask the shop manager.
Sources: wine measurements are real (UCI wine data, bundled with scikit-learn); the stock count is fictional (Corkscrew shop data).
```

A good read-back says three things a customer can check: the wine is one of n in its cultivar, its alcohol against the
cultivar's mean, and how many bottles are on the shelf. It ends by saying there is no price in the data.

Do not add a price, a tasting note or "good value". Do not copy the supplier note from the stock tool: the card leaves it out
on purpose.
