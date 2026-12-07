# Skills

A skill is a folder that teaches an assistant one job. This repo has one: `ames_market_snapshot/`, the Monday
neighborhood snapshot Reggie writes for GodZillow (a fictional marketplace) from the real Ames sales file.

Ported from the author's earlier GodZillow skill materials: skill/skills/S4/ames-market-snapshot.

## The layout (the Agent Skills format)

```
ames_market_snapshot/
  SKILL.md        required: a short header (name, description) and the instructions
  scripts/        optional: code the assistant runs, so the numbers are computed, not remembered
  references/     optional: longer notes the assistant reads only when it needs them
  assets/         optional: templates and other files (this skill has none)
```

`SKILL.md` starts with a header block between two `---` lines:

```
---
name: ames_market_snapshot
description: Use when asked for a neighborhood snapshot, ...
---
```

### Progressive disclosure: what is loaded when

An assistant does not read every skill in full at the start. That would fill its context before the user
says a word. Skills are loaded in three layers:

1. **Always:** the `name` and `description` of every skill, a line or two each. This is all the assistant has to
   decide whether a skill fits the request, so the description does the work of a search query.
2. **When the skill fits:** the body of `SKILL.md`.
3. **When the instructions point to it:** one `references/` file, or the output of one `scripts/` run.

Notebook 05 builds a small loader that does exactly this in plain Python.

## Why the name has underscores

The public Agent Skills specification writes names with hyphens (`ames-market-snapshot`). This course names every
file and folder in lowercase with underscores, so the folder here is `ames_market_snapshot` and so is the `name`.
`build_eval.skills.lint` accepts both spellings by default. Run it with `--hyphens-only` to see what a strict check says:

```
uv run python -m build_eval.skills.lint skills/ames_market_snapshot
uv run python -m build_eval.skills.lint --hyphens-only skills/ames_market_snapshot
```

If you publish a skill for other tools, rename the folder and the `name` field to use hyphens.

## The linter checks shape, not usefulness

`build_eval/skills/lint.py` checks 11 rules (L01 to L11): the file is there, the header parses, the name matches the
folder, the description starts with "Use when" and stays short, no XML-style tags, and every file the body mentions
exists. Passing means the folder is well formed. It does not mean the assistant will ever pick the skill. That is a
separate test, covered in notebook 05 with 16 queries that should and should not trigger it
(`tasks/triggers.json`).

## Data and scripts

Both scripts use only the Python standard library and read `data/ames.csv` (see `data/DATA_NOTICE.md`):

- `scripts/check_codes.py` turns a typed neighborhood name into the file's code, and warns about look-alikes
  (North Ames is not Northwest Ames).
- `scripts/snapshot.py` prints one JSON snapshot: counts, sales by year with the partial year flagged, and medians.

Arm's-length means `Sale.Condition` is `Normal`. The file ends in July 2010, so 2010 is a partial year.
