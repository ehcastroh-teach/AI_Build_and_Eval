"""Make the illustrative recordings: made-up model replies that let the course run offline.

WHY: the owner records real Gemini runs later (scripts/record_runs.py). Until then this script fills
every planned cell of recordings/plan.toml marked status = "implemented" with replies that follow
the story of the course (a weak prompt fails often, the last version rarely). Every record is marked
provenance "illustrative" and model_id "ILLUSTRATIVE-NOT-A-MODEL", and every notebook shows a red
ILLUSTRATIVE DATA callout above tables built from them.

The script never calls a model and never touches a network. It is seeded and byte-stable: run it twice
and every file has the same SHA-256. It rebuilds recordings/MANIFEST.json at the end.

Each experiment has a builder function in scripts/illustrative/<track>.py, registered with
@register("<experiment id>"). To add an experiment: write its builder, then set status = "implemented"
in recordings/plan.toml.

It also writes the label files the judge track is made from (labels/items.csv, reference_labels.csv,
my_labels_template.csv and probes.json): 24 recorded replies for students to label, and placeholder reference labels.
The judge track is built last, because it reads those files.

Usage:
    uv run python scripts/make_illustrative_recordings.py [--only TEXT] [--out DIR] [--labels DIR] [--plan FILE] [--list]

Options:
    --only TEXT   build only experiments whose id contains TEXT (the manifest still covers all files)
    --out DIR     write to DIR instead of recordings/ (used by the tests)
    --labels DIR  where to write the label files (default: labels/, or <out>/_labels when --out is given)
    --plan FILE   read this plan instead of recordings/plan.toml
    --list        print the plan and which entries have a builder, then stop

Exit codes:
    0  every implemented experiment was built and checked, and the manifest was written
    1  a problem in the plan or the builders (missing builder, missing cell, bad record)
    2  the script could not run (unreadable plan, cannot write files)

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):  # the repo root (for build_eval) and scripts/ (for illustrative)
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from build_eval.config import path as repo_path  # noqa: E402
from build_eval.llm.replay import recording_file, validate_record  # noqa: E402
from illustrative import PROVENANCE, RECORDED_AT, REGISTRY, load_builders, write_manifest  # noqa: E402
from illustrative.context import set_labels_dir  # noqa: E402
from recplan import PlanEntry, load_plan  # noqa: E402


def check_records(entry: PlanEntry, records: list[dict]) -> list[str]:
    """Problems with the records a builder returned: wrong ids, missing cells, schema errors."""
    problems: list[str] = []
    seen: set[tuple] = set()
    valid_items = {PlanEntry.item_id(arm, task) for arm in entry.arms for task in entry.tasks}
    for number, record in enumerate(records):
        for issue in validate_record(record):
            problems.append(f"record {number}: {issue}")
        if record.get("experiment") != entry.id:
            problems.append(f"record {number}: experiment is {record.get('experiment')!r}, expected {entry.id!r}")
        if record.get("item_id") not in valid_items:
            problems.append(f"record {number}: item_id {record.get('item_id')!r} is not in the plan")
        if record.get("provenance") != PROVENANCE:
            problems.append(f"record {number}: provenance is not {PROVENANCE!r}")
        key = (record.get("item_id"), record.get("trial"), record.get("turn"))
        if key in seen:
            problems.append(f"record {number}: duplicate key {key}")
        seen.add(key)
    for arm, task, trial in entry.cells():
        if (PlanEntry.item_id(arm, task), trial, 0) not in seen:
            problems.append(f"missing cell {arm}/{task} trial {trial}")
    return problems


def serialize(records: list[dict]) -> str:
    """One JSON object per line: ASCII only, LF line ends, fixed key order (so the bytes are stable)."""
    return "".join(json.dumps(r, ensure_ascii=True, separators=(",", ":")) + "\n" for r in records)


def write_atomic(target: Path, text: str) -> None:
    """Write UTF-8 with LF line ends to a temp file in the same folder, then swap it in."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(temp, target)


def build_entry(entry: PlanEntry, out_dir: Path) -> tuple[int, list[str]]:
    """Run one builder, check its records, write the file. Returns (records written, problems)."""
    builder = REGISTRY.get(entry.id)
    if builder is None:
        return 0, [f"no builder is registered for {entry.id} (status is 'implemented')"]
    records = builder(entry)
    problems = check_records(entry, records)
    if problems:
        return len(records), problems
    write_atomic(recording_file(entry.id, out_dir), serialize(records))
    return len(records), []


def make_labels(out_dir: Path, labels_dir: Path) -> dict | None:
    """Write items.csv, reference_labels.csv, my_labels_template.csv and probes.json from the recordings just built.

    They need the prompting, desk and snapshot recordings in `out_dir`. When one is missing (for example with
    --only), the label files that already exist are used as they are, and nothing is written.
    """
    from illustrative.items import DESK, PROMPTING, SNAPSHOT, write_label_files  # imported here: only this step needs them

    if not all(recording_file(experiment, out_dir).is_file() for experiment in (PROMPTING, DESK, SNAPSHOT)):
        if not (labels_dir / "items.csv").is_file():
            set_labels_dir(repo_path("labels"))  # a partial run: read the labels that are already in the repo
        return None
    return write_label_files(out_dir, labels_dir)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Make illustrative recordings (made-up replies, marked as such). Never calls a model.",
        epilog="Exit codes: 0 ok, 1 problems found, 2 could not run.",
    )
    parser.add_argument("--only", default="", help="build only experiments whose id contains this text")
    parser.add_argument("--out", type=Path, default=None, help="recordings folder to write (default: recordings/)")
    parser.add_argument("--plan", type=Path, default=None, help="plan file (default: recordings/plan.toml)")
    parser.add_argument("--labels", type=Path, default=None,
                        help="folder for items.csv and the other label files (default: labels/, or <out>/_labels with --out)")
    parser.add_argument("--list", action="store_true", help="show the plan and which entries have a builder")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out if args.out is not None else repo_path("recordings")
    print("=== Illustrative recordings (made-up replies, never a real model) ===")
    try:
        plan = load_plan(args.plan)
        load_builders()
    except (OSError, ValueError) as exc:
        print(f"Could not read the plan: {exc}", file=sys.stderr)
        return 2

    if args.list:
        for entry in plan:
            has_builder = "builder" if entry.id in REGISTRY else "no builder"
            print(f"{entry.id}: {entry.status}, {entry.calls} calls, {has_builder}")
        return 0

    labels_dir = args.labels if args.labels is not None else (repo_path("labels") if args.out is None else out_dir / "_labels")
    set_labels_dir(labels_dir)
    # The judge track is made from the items students label, and those come from the other tracks: build it last.
    ordered = [e for e in plan if e.track != "judge"] + [e for e in plan if e.track == "judge"]
    problems: list[str] = []
    built = 0
    total_records = 0
    labels_done = False
    for entry in ordered:
        if args.only not in entry.id:
            continue
        if entry.status != "implemented":
            note = " (has a builder: set status = \"implemented\" in plan.toml)" if entry.id in REGISTRY else ""
            print(f"skip   {entry.id}: status {entry.status}{note}")
            continue
        if entry.track == "judge" and not labels_done:
            labels_done = True
            try:
                summary = make_labels(out_dir, labels_dir)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"Could not make the label files: {exc}", file=sys.stderr)
                return 2
            if summary:
                print(f"labels written: {summary['items']} items; passes per criterion (k, n): {summary['positives']} (illustrative labels)")
        try:
            count, issues = build_entry(entry, out_dir)
        except OSError as exc:
            print(f"Could not write {entry.id}: {exc}", file=sys.stderr)
            return 2
        if issues:
            problems.extend(f"{entry.id}: {issue}" for issue in issues)
            print(f"FAILED {entry.id}: {len(issues)} problem(s)")
            continue
        built += 1
        total_records += count
        print(f"built  {entry.id}: {count} records (plan estimate {entry.calls})")

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = write_manifest(out_dir, RECORDED_AT)
    except (OSError, ValueError) as exc:
        print(f"Could not write the manifest: {exc}", file=sys.stderr)
        return 2
    print(f"manifest written: {manifest_path.name} ({built} experiment(s) built, {total_records} records)")

    for issue in problems[:10]:
        print(f"  problem: {issue}")
    if len(problems) > 10:
        print(f"  ... and {len(problems) - 10} more")
    print()
    print("=== Verdict ===")
    if problems:
        print(f"NEEDS ATTENTION - {len(problems)} problem(s) in the plan or the builders")
        return 1
    print(f"PASS - {built} experiment(s) built, {total_records} illustrative records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
