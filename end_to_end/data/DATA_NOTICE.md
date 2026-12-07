# Data notice

This folder holds the only data the end-to-end example reads. Nothing is downloaded when it runs.

## The real data: `ames.csv`

`ames.csv` is the Ames Housing dataset: 2,930 residential home sales in Ames, Iowa, from 2006 to 2010, with 82 columns. Dean De Cock compiled it and published it in the Journal of Statistics Education, Volume 19, Number 3 (2011).

- Paper: [Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project](https://jse.amstat.org/v19n3/decock.pdf)
- Variable documentation: [Ames Data Documentation](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt)

It is a byte-for-byte copy of the repository's `data/ames.csv` (the course copy, with the focal columns named `price` and `area`). Its SHA-256 is `e4da1dc91445cb6b798a7dcd6fdfe0a225659d10be7b298fd62513678fc0f5ab`, and `end_to_end/tests/test_numbers.py` checks it. The copy is here so this folder runs on its own.

The sales file ends in July 2010, so 2010 is a partial year.

**License: an open owner item.** No redistribution license for this data has been confirmed. It is included only so the example runs offline. The code and text licenses of this repository (`LICENSE`, `LICENSE-CONTENT` at the repository root) do not cover `ames.csv`. If you reuse the data, follow the terms of the original publication and cite De Cock (2011). Before this repository is made public, the owner must confirm that redistributing the file is allowed, or replace the copy with a download step.

## The invented parts

GodZillow (a home marketplace) and Reggie (its analyst assistant) are fiction, invented for this course. So is the colleague's request in `prompt.txt`. Any resemblance to a real company or person is by accident.

The model turns in `recorded/monday_dashboard.jsonl` are illustrative: a script wrote them, not a model. See `recorded/README.md`.

## Privacy rule

Never type personal or private information into anything in this repository. On the free tier Google may use what you send to improve its products, and humans may read it. The privacy guard blocks keys, email addresses, phone numbers, social security numbers and card numbers before any model call, but it cannot catch everything. Use only the Ames data and the invented records here.
