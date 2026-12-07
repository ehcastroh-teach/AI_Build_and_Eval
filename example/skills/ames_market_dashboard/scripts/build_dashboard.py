#!/usr/bin/env python3
"""Render the Monday market dashboard: one self-contained HTML file. Standard library only.

Usage:
    python build_dashboard.py BUNDLE_JSON RUN_JSON EVALS_JSON --out DASHBOARD_HTML

BUNDLE_JSON  the data bundle analyze.py wrote (summary, model, sales rows)
RUN_JSON     what the run did: prompt, narrative, claims, timeline (written by the harness)
EVALS_JSON   the eval scorecard (written by the harness)

It reads assets/dashboard_template.html and puts the three JSON documents into it, inside one
<script type="application/json"> element. The page needs no network: its styles and code are inline, and it
draws its charts itself with SVG and canvas. It opens by double-click from any folder on Windows, macOS or
Linux.

Exit codes: 0 written, 1 an input is missing or not JSON, 2 bad usage.
"""
import argparse
import json
import sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / "assets" / "dashboard_template.html"
MARKER = "__DASHBOARD_DATA__"
TITLE_MARKER = "__DASHBOARD_TITLE__"


def embed(data):
    """JSON that is safe inside a <script> element: no '</', no '<!--', no line or paragraph separators."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (text.replace("</", "<\\/").replace("<!--", "<\\!--")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def main():
    parser = argparse.ArgumentParser(description="Render the Monday market dashboard.")
    parser.add_argument("bundle")
    parser.add_argument("run")
    parser.add_argument("evals")
    parser.add_argument("--out", required=True)
    try:
        args = parser.parse_args()
    except SystemExit:
        return 2
    docs = {}
    for key in ("bundle", "run", "evals"):
        try:
            docs[key] = json.loads(Path(getattr(args, key)).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(json.dumps({"error": f"could not read {key} from {getattr(args, key)}: {exc}"}))
            return 1
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARKER) != 1:
        print(json.dumps({"error": "the template must hold the data marker exactly once"}))
        return 1
    hoods = docs["bundle"]["summary"]["neighborhoods"]
    title = f"Monday market dashboard: {len(hoods)} Ames neighborhoods"
    html = template.replace(TITLE_MARKER, title).replace(MARKER, embed(docs))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(html)
    print(json.dumps({"written": args.out.replace("\\", "/"), "bytes": len(html.encode("utf-8"))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
