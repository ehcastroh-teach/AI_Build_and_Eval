"""A linter for skill folders: does the folder have the right shape?

Ported from the author's earlier GodZillow skill materials: skill/linter/lint_skill.py (rules L01-L11 from skill/linter/rules.md).

Standard library only, no network, no model. It checks shape, not usefulness. A skill can pass every rule
here and still never be used, because the model has to decide from the description alone whether to load it.
Notebook 05 shows that gap: a vague description passes the linter and fails the trigger test.

Rules (E = error, fails the lint; A = advisory, reported only):

  L01 E  SKILL.md exists at the folder root, spelled exactly that way
  L02 E  the file starts with ---, has a closing ---, and the block is flat "key: value" lines
  L03 E  name is present, 1-64 characters, lowercase letters, digits and separators (see below)
  L04 E  the folder name equals name
  L05 E  description is present and at most 1,024 characters
  L06 E  description starts with "Use when" and is under 200 characters (this course's own rule)
  L07 E  no XML-style tag in SKILL.md (it can collide with the harness's own prompt tags)
  L08 A  the body is under 500 lines
  L09 E  every `scripts/...`, `references/...` or `assets/...` path in backticks or a link exists
  L10 A  only SKILL.md, scripts/, references/, assets/, README.md and LICENSE sit at the folder root
  L11 A  no em-dash anywhere

On names: the Agent Skills spec writes them with hyphens (ames-market-snapshot). This course names files with
underscores (ames_market_snapshot), so by default L03 accepts hyphens and underscores. Pass
`hyphens_only=True` to hold a folder to the spec's rule.

Usage:
    uv run python -m build_eval.skills.lint skills/ames_market_snapshot
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NAME_HOUSE = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
NAME_SPEC = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
XML_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9_:-]*(?:\s[^<>]*)?/?>")
PATH_RE = re.compile(
    r"`((?:\./)?(?:scripts|references|assets)/[^`\s]+)`|\]\(((?:\./)?(?:scripts|references|assets)/[^)\s]+)\)"
)
ALLOWED_TOP = {"SKILL.md", "scripts", "references", "assets", "README.md", "LICENSE"}
EM_DASH = chr(0x2014)

RULES = {
    "L01": ("error", "SKILL.md present"),
    "L02": ("error", "frontmatter parses as key: value"),
    "L03": ("error", "name is well formed"),
    "L04": ("error", "folder name equals name"),
    "L05": ("error", "description present, at most 1,024 characters"),
    "L06": ("error", "description starts with 'Use when', under 200 characters"),
    "L07": ("error", "no XML-style tags"),
    "L08": ("advisory", "body under 500 lines"),
    "L09": ("error", "referenced files exist"),
    "L10": ("advisory", "only the standard top-level entries"),
    "L11": ("advisory", "no em-dash"),
}


def parse_frontmatter(text: str) -> tuple[dict | None, str, int]:
    """Return (fields or None, body, first body line number). None means the frontmatter is missing or malformed."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return None, text, 1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            fields: dict = {}
            for raw in lines[1:i]:
                if not raw.strip():
                    continue
                if ":" not in raw:
                    return None, text, 1
                key, _, value = raw.partition(":")
                fields[key.strip()] = value.strip().strip('"').strip("'")
            return fields, "\n".join(lines[i + 1:]), i + 2
    return None, text, 1


def strip_fences(body: str) -> str:
    """Remove fenced code blocks, which the XML and path rules do not apply to."""
    return re.sub(r"```.*?```", "", body, flags=re.S)


def lint(folder: Path | str, hyphens_only: bool = False) -> dict:
    """Lint one skill folder. Returns {"folder", "ok", "errors", "advisories"}; each finding is {"rule", "message"}."""
    folder = Path(folder)
    errors: list[dict] = []
    advisories: list[dict] = []

    def err(rule: str, msg: str) -> None:
        errors.append({"rule": rule, "message": msg})

    def adv(rule: str, msg: str) -> None:
        advisories.append({"rule": rule, "message": msg})

    skill_md = folder / "SKILL.md"
    if not skill_md.is_file():
        err("L01", "No SKILL.md in this folder")
        return {"folder": folder.name, "ok": False, "errors": errors, "advisories": advisories}

    text = skill_md.read_text(encoding="utf-8")
    fields, body, _ = parse_frontmatter(text)
    if fields is None:
        err("L02", "Frontmatter missing or not key: value")
        fields = {}

    name = fields.get("name", "")
    pattern = NAME_SPEC if hyphens_only else NAME_HOUSE
    if not name or len(name) > 64 or not pattern.match(name):
        err("L03", "name missing or not kebab-case" if hyphens_only else "name missing or not lowercase letters, digits, - and _")
    elif folder.name != name:
        err("L04", f"Folder is '{folder.name}' but name is '{name}'")

    desc = fields.get("description", "")
    if not desc or len(desc) > 1024:
        err("L05", "description missing or over 1,024 characters")
    elif not (desc.startswith("Use when") and len(desc) < 200):
        err("L06", f"description must start with 'Use when' and stay under 200 characters (got {len(desc)})")

    if XML_RE.search(strip_fences(text)):
        err("L07", "XML-style tags are not allowed in SKILL.md")

    body_lines = body.rstrip("\n").split("\n") if body.strip() else []
    if len(body_lines) >= 500:
        adv("L08", f"Body is {len(body_lines)} lines; keep it under 500 and move detail to references/")

    for m in PATH_RE.finditer(strip_fences(body)):
        rel = (m.group(1) or m.group(2)).removeprefix("./")
        if not (folder / rel).is_file():
            err("L09", f"Referenced file not found: {rel}")

    for entry in sorted(p.name for p in folder.iterdir()):
        if entry not in ALLOWED_TOP:
            adv("L10", f"Unexpected top-level entry: {entry}")

    for number, line in enumerate(text.split("\n"), start=1):
        if EM_DASH in line:
            adv("L11", f"Em-dash at line {number}; use a plain dash")

    return {"folder": folder.name, "ok": not errors, "errors": errors, "advisories": advisories}


def main(argv: list[str]) -> int:
    """Lint each folder named on the command line and print one JSON report per folder. Exit 1 if any has an error."""
    flags = [a for a in argv if a.startswith("--")]
    folders = [a for a in argv if not a.startswith("--")]
    if not folders:
        print("Usage: python -m build_eval.skills.lint [--hyphens-only] <skill-folder> [<skill-folder> ...]", file=sys.stderr)
        return 2
    bad = 0
    for arg in folders:
        result = lint(arg, hyphens_only="--hyphens-only" in flags)
        bad += 0 if result["ok"] else 1
        print(json.dumps(result, indent=2))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
