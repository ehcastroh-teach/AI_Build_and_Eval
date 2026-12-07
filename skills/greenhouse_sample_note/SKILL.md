---
name: greenhouse_sample_note
description: Use when asked for a sample note on one Greenhouse iris sample (GH-001 to GH-150): its measurements and which species ranges they fit, computed by script.
---
<!-- Written for this course. Greenhouse is a fictional plant nursery; the flower measurements are real (Fisher iris data, bundled with scikit-learn). A deliberately small second skill: one script, no references, to show the folder shape transfers to a new dataset. -->

# Greenhouse sample note

Sprout, Greenhouse's sample assistant, writes a short note for one iris sample. Every figure comes from a script run
in this session.

## Procedure

1. Get the sample id, such as `GH-051`.
2. Run the script from the repository root:
   `scripts/note.py GH-051`
3. Read the note back in your own words. Say that "fits the range" means each measurement lies between the smallest and
   largest value seen for that species. It is a description of the data, not a diagnosis.

## Running the script

It needs Python 3 and scikit-learn, which this course already installs (the iris data ships inside it, so there is no
download). Use `python3` on macOS and Linux, `python` on Windows.

## Conventions

- Measurements are centimetres.
- Say the data is real (Fisher iris data) and the nursery is fictional.
- Never give a price, a bloom time or growing advice: the data has none.

## Out of scope

Classifying a flower you only have measurements for (that is the classify_sample tool), prices and garden advice.
Say so and stop.
