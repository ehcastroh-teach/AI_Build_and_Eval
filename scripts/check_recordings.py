"""Validate every recording file against the record schema.

Cross-cutting check. For each .jsonl under recordings/ it checks every record against the
schema in build_eval/llm/replay.py (validate_record), fails if a record has no provenance, and prints
the record count per file and the share of records marked illustrative.
An empty or missing recordings folder passes (nothing to check yet).

Usage: python scripts/check_recordings.py [recordings-dir]
Exit codes: 0 = all records valid, 1 = problems found, 2 = the script could not run.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_eval.config import path as repo_path  # noqa: E402
from build_eval.llm.replay import check_file  # noqa: E402

MAX_ERRORS_SHOWN = 5


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]) if args else repo_path("recordings")
    print("=== Recordings schema check ===")
    if not root.is_dir():
        print(f"No recordings folder at {root.name}/ yet, so there is nothing to check.")
        print()
        print("=== Verdict ===")
        print("PASS - no recordings to validate")
        return 0
    try:
        files = sorted(root.rglob("*.jsonl"))
    except OSError as exc:
        print(f"Could not list {root}: {exc}", file=sys.stderr)
        return 2

    total = illustrative = real = 0
    bad_files = 0
    for file in files:
        relative = file.relative_to(root)
        experiment = relative.with_suffix("").as_posix()
        try:
            result = check_file(file, expected_experiment=experiment)
        except (OSError, UnicodeDecodeError) as exc:
            print(f"Could not read {relative.as_posix()}: {exc}", file=sys.stderr)
            return 2
        total += result["records"]
        illustrative += result["illustrative"]
        real += result["real"]
        status = "ok" if not result["errors"] else f"{len(result['errors'])} problem(s)"
        print(f"{relative.as_posix()}: {result['records']} records ({result['illustrative']} illustrative, {result['real']} real) - {status}")
        for message in result["errors"][:MAX_ERRORS_SHOWN]:
            print(f"    {message}")
        if len(result["errors"]) > MAX_ERRORS_SHOWN:
            print(f"    ... and {len(result['errors']) - MAX_ERRORS_SHOWN} more")
        bad_files += bool(result["errors"])

    print()
    if not files:
        print("The recordings folder has no .jsonl files yet.")
    else:
        share = illustrative / total if total else 0.0
        print(f"Files: {len(files)}   Records: {total}   Illustrative share: {share:.0%} ({illustrative} of {total})")
    print()
    print("=== Verdict ===")
    if bad_files:
        print(f"NEEDS ATTENTION - {bad_files} file(s) have invalid records")
        return 1
    print(f"PASS - {total} records in {len(files)} file(s) are schema-valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
