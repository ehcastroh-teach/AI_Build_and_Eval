# Wine measurements: what the columns mean

The wines are 178 real wines from the UCI wine data (bundled with scikit-learn). Each has 13 laboratory
measurements. The shop gives the columns plain names. None of them is a taste score, a price or a vintage.

| Column | Plain meaning |
|---|---|
| `alcohol_pct` | percent alcohol |
| `malic_acid` | malic acid, the sharp acid of green apples |
| `ash` | mineral residue left after burning off the wine |
| `ash_alkalinity` | how alkaline that residue is |
| `magnesium` | magnesium |
| `total_phenols` | all phenols, the family of compounds behind colour and bitterness |
| `flavanoids` | one group of phenols |
| `nonflavanoid_phenols` | the phenols that are not flavanoids |
| `proanthocyanins` | tannin-like phenols |
| `color_intensity` | how dark the colour is |
| `hue` | colour shade |
| `dilution_score` | a light-absorption ratio of the diluted wine (the data calls it OD280/OD315) |
| `proline` | an amino acid |

A cultivar is a variety of grape plant. The data has three groups of wines, called A, B and C here. scikit-learn's
description of the data says all 178 wines were grown in the same region of Italy.

The cellar card shows only alcohol and proline. Use the other columns only if the customer asks, and say they are
lab chemistry, not a verdict on how the wine tastes.
