#!/usr/bin/env python3
"""Remember which course folder the .venv was built for, and say whether it still matches.

Why this exists: the programs inside .venv (jupyter, pytest) hold the absolute path of the folder they were built in,
so a moved course folder leaves them broken (see check_setup). The Windows launcher needs to tell a moved folder from
an unmoved one. It used to write the folder name with cmd's `echo`, which stores it in the console code page (cp437 or
cp850), so a folder such as D:\\cours\\José\\course came out as bytes that are not valid UTF-8. Python writes and reads
the stamp here instead, always as UTF-8, and an unreadable stamp counts as "does not match" (the launcher then
rebuilds .venv, which is safe) and never as a crash.

Usage (from anywhere; the course folder is the one this file lives in):
    python scripts/venv_stamp.py write    write .venv/course_folder.txt
    python scripts/venv_stamp.py check     exit 0 when the stamp names this folder, 1 otherwise (missing, stale or unreadable)

Standard library only, so it also runs with the Python inside .venv before anything is synced.
Exit codes: 0 ok / match, 1 no match or no .venv, 2 usage error.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

STAMP_NAME = "course_folder.txt"  # the same name build_eval/check_setup.py reads
COURSE_FOLDER = Path(__file__).resolve().parent.parent


def stamp_file(folder: Path = COURSE_FOLDER) -> Path:
    return folder / ".venv" / STAMP_NAME


def read_stamp(folder: Path = COURSE_FOLDER) -> str | None:
    """The folder named in the stamp, or None when there is no stamp or it cannot be read as UTF-8."""
    try:
        return stamp_file(folder).read_bytes().decode("utf-8").strip() or None
    except (OSError, UnicodeDecodeError):
        return None


def same_folder(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def matches(folder: Path = COURSE_FOLDER) -> bool:
    stamped = read_stamp(folder)
    return stamped is not None and same_folder(stamped, folder)


def write(folder: Path = COURSE_FOLDER) -> bool:
    """Write the stamp. False when there is no .venv folder to put it in."""
    target = stamp_file(folder)
    if not target.parent.is_dir():
        return False
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(str(folder) + "\n")
    return True


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in ("write", "check"):
        print("usage: venv_stamp.py write|check", file=sys.stderr)
        return 2
    if args[0] == "write":
        return 0 if write() else 1
    return 0 if matches() else 1


if __name__ == "__main__":
    sys.exit(main())
