"""Render the "Expected output" images of the homework notebooks into assets/.

WHY: each homework question that shows a table or a chart has a picture of what a correct answer prints
(assets/<stem>_expected.png). The picture is made by running the SOLUTION of that question, which lives in a
module under scripts/expected/ and never in a notebook. So when a recording changes, you re-run this script and
the pictures follow. The output is byte-stable: run it twice and every file has the same SHA-256 (fixed figure
size, fixed resolution, no timestamps, no random numbers).

Usage:
    uv run python scripts/make_expected_outputs.py [--only TEXT] [--out DIR] [--list] [--check]

Options:
    --only TEXT   render only the images whose stem contains TEXT (for example hw02)
    --out DIR     write to DIR instead of assets/ (used by the tests)
    --list        print the stems of every registered image, then stop
    --check       render into a temporary folder and compare with the files in assets/ (nothing is written there)

Adding renderers: put a module in scripts/expected/ that defines RENDERERS, a dict {stem: function returning a
matplotlib Figure}, then add the module name to MODULES in scripts/expected/__init__.py (one line).

Exit codes:
    0  every image was rendered (or, with --check, every image in assets/ is current)
    1  a renderer failed, two modules claim the same stem, or an image in assets/ is out of date
    2  the script could not run (bad option, cannot write the files)

=== Verdict ===
The last lines of output start with "=== Verdict ===" and say PASS or NEEDS ATTENTION.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _folder in (_HERE.parent, _HERE):  # the repo root (for build_eval) and scripts/ (for the expected package)
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from build_eval.config import path as repo_path  # noqa: E402
from expected import MODULES  # noqa: E402
from expected.common import same_image, save_figure  # noqa: E402

SUFFIX = "_expected.png"

Renderer = Callable[[], object]


class RegistryError(Exception):
    """Two modules claim the same image stem, or a module has no RENDERERS."""


def image_name(stem: str) -> str:
    """The file name of one expected image: hw01_q1a -> hw01_q1a_expected.png."""
    return f"{stem}{SUFFIX}"


def collect(modules: tuple[str, ...] = MODULES) -> dict[str, Renderer]:
    """Import every registered module and gather {stem: renderer}, in module order then definition order."""
    found: dict[str, Renderer] = {}
    owner: dict[str, str] = {}
    for name in modules:
        module = importlib.import_module(f"expected.{name}")
        renderers = getattr(module, "RENDERERS", None)
        if not isinstance(renderers, dict):
            raise RegistryError(f"expected/{name}.py has no RENDERERS dict")
        for stem, func in renderers.items():
            if stem in found:
                raise RegistryError(f"image stem {stem!r} is defined in both {owner[stem]} and {name}")
            found[stem] = func
            owner[stem] = name
    return found


def render_all(out_dir: Path, only: str = "", renderers: dict[str, Renderer] | None = None) -> dict[str, Path]:
    """Render every (matching) image into out_dir. Returns {stem: file}."""
    chosen = renderers if renderers is not None else collect()
    written: dict[str, Path] = {}
    for stem, func in chosen.items():
        if only and only not in stem:
            continue
        written[stem] = save_figure(func(), out_dir / image_name(stem))
    return written


def referenced_images(notebook: Path) -> list[str]:
    """The image file names a notebook points at with assets/<name>_expected.png (case-insensitive extension)."""
    import json
    import re

    doc = json.loads(notebook.read_text(encoding="utf-8"))
    text = "\n".join("".join(cell.get("source", [])) for cell in doc.get("cells", []))
    return sorted(set(re.findall(r"assets/([A-Za-z0-9_]+_expected\.png)", text, flags=re.IGNORECASE)))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the expected-output images of the homework notebooks (from the solutions).",
        epilog="Exit codes: 0 ok, 1 a renderer failed or an image is out of date, 2 could not run.",
    )
    parser.add_argument("--only", default="", help="render only stems containing this text")
    parser.add_argument("--out", type=Path, default=None, help="folder to write to (default: assets/)")
    parser.add_argument("--list", action="store_true", help="list the registered image stems and stop")
    parser.add_argument("--check", action="store_true", help="compare a fresh render with assets/ and write nothing there")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print("=== Expected outputs: render the homework images from the solutions ===")
    try:
        renderers = collect()
    except (RegistryError, ImportError) as exc:
        print(f"Could not load the renderers: {exc}", file=sys.stderr)
        print()
        print("=== Verdict ===")
        print("NEEDS ATTENTION - the renderer registry could not be loaded")
        return 1
    if args.list:
        for stem in renderers:
            print(image_name(stem))
        return 0

    assets = args.out if args.out is not None else repo_path("assets")
    try:
        if args.check:
            with tempfile.TemporaryDirectory() as tmp:
                fresh = render_all(Path(tmp), args.only, renderers)
                stale = [image_name(s) for s, f in fresh.items()
                         if not (assets / f.name).is_file() or not same_image((assets / f.name).read_bytes(), f.read_bytes())]
            for name in stale:
                print(f"  out of date or missing: assets/{name}")
            print(f"checked {len(fresh)} image(s), {len(stale)} out of date or missing")
            print()
            print("=== Verdict ===")
            if stale:
                print(f"NEEDS ATTENTION - {len(stale)} image(s) need re-rendering: run scripts/make_expected_outputs.py")
                return 1
            print(f"PASS - {len(fresh)} image(s) are current")
            return 0
        written = render_all(assets, args.only, renderers)
    except OSError as exc:
        print(f"Could not write the images: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - a renderer bug must be reported, with the stem, not hidden
        print(f"A renderer failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print()
        print("=== Verdict ===")
        print("NEEDS ATTENTION - a renderer failed")
        return 1
    for stem, file in written.items():
        print(f"wrote {file.name}")
    print()
    print("=== Verdict ===")
    print(f"PASS - {len(written)} image(s) written to {assets.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
