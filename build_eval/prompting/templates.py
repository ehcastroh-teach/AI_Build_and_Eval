"""A tiny prompt renderer: comments, if-blocks and placeholders. Nothing else.

WHY: the prompt files in prompts/ are plain text a student can open and diff. A few contain a switch
(v0 has a lending-partner paragraph behind {% if mortgage_partner_enabled %}), and each carries a header
comment saying where it came from. This module resolves those, so what you see in a notebook is exactly the
text the model gets. It is about 60 lines on purpose: if you can read it, you know what your prompt turns into.

Syntax (a small, familiar subset of Jinja):

    {# a comment, removed, and so is the line break after it #}
    {% if flag %} ... {% else %} ... {% endif %}      flags default to off; blocks may nest; each tag sits on its own line
    {{name}}                                          replaced when you pass name=..., left as is otherwise

A placeholder value that is not text (a dict or list) is written as indented JSON.

Typical use:

    render("v0")                                   the mortgage paragraph is off
    render("v0", mortgage_partner_enabled=True)    the mortgage paragraph is on
    render("v5", customer_context=ctx, user_message="what do homes typically sell for?")
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from build_eval.config import path as repo_path

VERSIONS = ("v0", "v1", "v2", "v3", "v4", "v5")

_COMMENT = re.compile(r"\{#.*?#\}\n?", re.DOTALL)
_TAG = re.compile(r"^[ \t]*\{%\s*(if\s+(\w+)|else|endif)\s*%\}[ \t]*\n?", re.MULTILINE)
_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def prompt_path(version: str) -> Path:
    """The file for one Reggie prompt version, e.g. prompts/reggie/v4.txt."""
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; choose one of {', '.join(VERSIONS)}")
    return repo_path("prompts", "reggie", f"{version}.txt")


def load_prompt(file: str | Path) -> str:
    """Read a prompt file (UTF-8) and drop its {# comments #}. A relative path is read from the repo root."""
    target = Path(file)
    if not target.is_absolute():
        target = repo_path(target)
    return _COMMENT.sub("", target.read_text(encoding="utf-8")).strip()


def _resolve_blocks(text: str, flags: dict) -> str:
    """Keep or drop each {% if %} block according to flags. A flag that is missing counts as off."""
    out: list[str] = []
    stack: list[bool] = []  # one entry per open if-block: is its current branch switched on?
    position = 0
    for match in _TAG.finditer(text):
        if all(stack):  # text before this tag counts only if every enclosing branch is on
            out.append(text[position:match.start()])
        position = match.end()
        kind = match.group(1).split()[0]
        if kind == "if":
            stack.append(bool(flags.get(match.group(2))))
        elif kind == "else":
            if not stack:
                raise ValueError("{% else %} without {% if %}")
            stack.append(not stack.pop())
        else:
            if not stack:
                raise ValueError("{% endif %} without {% if %}")
            stack.pop()
    if stack:
        raise ValueError("an {% if %} block is never closed")
    out.append(text[position:])
    return "".join(out)


def _fill(text: str, values: dict) -> str:
    def swap(match: re.Match) -> str:
        name = match.group(1)
        if name not in values:
            return match.group(0)
        value = values[name]
        return value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False)

    return _PLACEHOLDER.sub(swap, text)


def render_text(text: str, **flags) -> str:
    """Render prompt text: drop comments, resolve if-blocks, fill placeholders, tidy blank lines."""
    text = _COMMENT.sub("", text)
    text = _resolve_blocks(text, flags)
    text = _fill(text, flags)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def render(version: str, **flags) -> str:
    """Render one Reggie prompt version (v0 to v5). Flags default to off; extra names fill {{placeholders}}."""
    return render_text(prompt_path(version).read_text(encoding="utf-8"), **flags)
