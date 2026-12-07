"""Load skills the way an agent does: list names, read on demand, run a script.

WHY: a skill is a folder (SKILL.md, scripts/, references/). Putting every skill's full text in the system prompt
would waste the model's attention, so an agent harness shows only each skill's NAME and DESCRIPTION and lets the
model ask for more. That is "progressive disclosure", and it is three small tools:

  load_skill(name)                      the skill's SKILL.md and a list of its files
  read_skill_file(name, path)           one file from the skill (a reference)
  run_skill_script(name, script, args)  one script from the skill's scripts/ folder, run by Python, never a shell

The model picks WHEN to call them. What they may touch is fixed here, in plain code:
  - paths are relative and stay inside the skill's own folder (no "..", no absolute paths, no symlinks);
  - a script must be a .py file in skills/<name>/scripts/ (the same rule as the `skill_script_allowlist` guard,
    in build_eval/hooks/guards.py; we call the same function, so the rule holds with or without hooks);
  - a script runs as [sys.executable, ...] with no shell, a 20 second limit, the repo root as its working
    folder, no proxy settings, and its output cut to a safe length.

The OFF arm of the notebook 05 experiment gets none of that: only `aggregate`, a plain statistics tool over the
Ames file. ON versus OFF is a bundled treatment (skill text and scripts together versus one generic tool).

Hooks: `SkillSet(hooks=...)` fires before_tool_call and after_tool_call around each of the three tools when YOU
call them directly (Tier 1 in a notebook). Inside run_agent, the loop already fires the hooks around
`SkillWorld.call`, so SkillWorld does not fire them a second time.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
from typing import Callable

from build_eval.config import REPO_ROOT, path as repo_path
from build_eval.hooks.guards import SKILL_NAME, check_skill_script
from build_eval.hooks.registry import HookEvent, Hooks
from build_eval.skills.lint import parse_frontmatter

SCRIPT_TIMEOUT_S = 20
MAX_OUTPUT_CHARS = 8000
MAX_FILE_CHARS = 8000
TEXT_SUFFIXES = {".md", ".txt", ".csv", ".json", ".py", ".toml", ".yaml", ".yml"}
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "http_proxy", "https_proxy", "all_proxy", "ftp_proxy")
STATS = ("count", "mean", "median", "min", "max", "sum")
SKILL_TOOLS = ("load_skill", "read_skill_file", "run_skill_script")


def _cut(text: str, limit: int) -> tuple[str, bool]:
    """Cut text to `limit` characters. Returns (text, was_cut)."""
    if len(text) <= limit:
        return text, False
    return text[:limit] + "\n[output truncated]", True


# ---------------------------------------------------------------- declarations

def skill_tool_declarations() -> list[dict]:
    """The three skill tools in the course's plain-dict declaration format."""
    return [
        {
            "name": "load_skill",
            "description": "Reads one skill's instructions (its SKILL.md) and lists its scripts and reference files. "
                           "Call it when a skill's description fits the request, before doing the work.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "The skill's name from the skill list."}}, "required": ["name"]},
        },
        {
            "name": "read_skill_file",
            "description": "Reads one text file inside a skill, such as references/data-facts.md. Use a path that "
                           "load_skill listed. Returns the text.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "The skill's name."},
                "path": {"type": "string", "description": "A path inside the skill folder, such as 'references/sale-conditions.md'."},
            }, "required": ["name", "path"]},
        },
        {
            "name": "run_skill_script",
            "description": "Runs one Python script from a skill's scripts folder and returns its output. The script "
                           "computes from the data, so quote its numbers rather than estimating. Runs from the repository "
                           "root, so a data path looks like 'data/ames.csv'.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "description": "The skill's name."},
                "script": {"type": "string", "description": "The script file name, such as 'snapshot.py'."},
                "args": {"type": "array", "items": {"type": "string"},
                         "description": "Command-line arguments, each one a separate string."},
            }, "required": ["name", "script"]},
        },
    ]


def aggregate_tool_declaration() -> dict:
    """The one generic tool the OFF arm gets instead of a skill."""
    return {
        "name": "aggregate",
        "description": "Computes one statistic over the Ames sales file (2,930 home sales, Ames, Iowa, 2006-2010). "
                       "stat is one of count, mean, median, min, max, sum. column is a column header of the file, such as "
                       "price, area, Lot.Area, Year.Built, Yr.Sold, Mo.Sold, Neighborhood or Sale.Condition. "
                       "filters maps a column to a value, a list of values, or {\"min\": a, \"max\": b}. group_by splits "
                       "the answer by one column. The result states n, the number of rows used.",
        "parameters": {"type": "object", "properties": {
            "column": {"type": "string", "description": "The column to summarize."},
            "stat": {"type": "string", "enum": list(STATS), "description": "Which statistic."},
            "filters": {"type": "object", "description": "Optional row filters, column to value."},
            "group_by": {"type": "string", "description": "Optional column to group by."},
        }, "required": ["column", "stat"]},
    }


# ---------------------------------------------------------------- the generic aggregate tool

@lru_cache(maxsize=1)
def _ames_rows() -> tuple[list[str], list[dict]]:
    """The Ames file as (header, rows of strings), read once."""
    with repo_path("data", "ames.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _number(text: object) -> float | None:
    try:
        return float(str(text).replace(",", ""))
    except ValueError:
        return None


def _matches(cell: str, wanted: object) -> bool:
    """One filter test: equal (numbers compare as numbers), in a list, or inside {"min", "max"}."""
    if isinstance(wanted, dict):
        value = _number(cell)
        if value is None:
            return False
        low, high = _number(wanted.get("min", float("-inf"))), _number(wanted.get("max", float("inf")))
        return (low is None or value >= low) and (high is None or value <= high)
    options = wanted if isinstance(wanted, list) else [wanted]
    for option in options:
        if str(option).strip() == cell.strip():
            return True
        a, b = _number(option), _number(cell)
        if a is not None and b is not None and a == b:
            return True
    return False


def _clean(value: float) -> float | int:
    return int(value) if float(value).is_integer() else round(value, 4)


def _summarize(rows: list[dict], column: str, stat: str) -> float | int | None:
    if stat == "count":
        return len(rows)
    values = [v for v in (_number(r[column]) for r in rows) if v is not None]
    if not values:
        return None
    pick = {"mean": mean, "median": median, "min": min, "max": max, "sum": sum}[stat]
    return _clean(pick(values))


def aggregate(column=None, stat=None, filters=None, group_by=None) -> tuple[object, bool]:
    """A plain statistic over data/ames.csv. Returns (result, is_error) like every tool in this course.

    This is deliberately generic: it knows nothing about arm's-length sales, partial years or neighborhood
    codes. The OFF arm of the skills experiment has only this.
    """
    header, rows = _ames_rows()
    if column not in header:
        return {"error": f"unknown column {column!r}. Columns include: {', '.join(header[:12])}, ..."}, True
    if stat not in STATS:
        return {"error": "stat must be one of: " + ", ".join(STATS)}, True
    if filters is not None and not isinstance(filters, dict):
        return {"error": "filters must be an object mapping a column to a value"}, True
    for key in (filters or {}):
        if key not in header:
            return {"error": f"unknown filter column {key!r}"}, True
    if group_by is not None and group_by not in header:
        return {"error": f"unknown group_by column {group_by!r}"}, True
    chosen = [r for r in rows if all(_matches(r[k], v) for k, v in (filters or {}).items())]
    out: dict = {"column": column, "stat": stat, "filters": filters or {}, "n": len(chosen),
                 "source": "real: Ames sales record (De Cock 2011)"}
    if group_by is None:
        out["value"] = _summarize(chosen, column, stat)
    else:
        groups: dict[str, list[dict]] = {}
        for r in chosen:
            groups.setdefault(r[group_by], []).append(r)
        out["group_by"] = group_by
        out["groups"] = {k: {"n": len(v), "value": _summarize(v, column, stat)} for k, v in sorted(groups.items())}
    return out, False


# ---------------------------------------------------------------- skills

class SkillSet:
    """The skills in a folder (default skills/), and the three tools that read them."""

    def __init__(self, skills_dir: Path | None = None, hooks: Hooks | None = None):
        self.skills_dir = Path(skills_dir) if skills_dir is not None else repo_path("skills")
        self.hooks = hooks
        self.skills: dict[str, dict] = {}
        for folder in sorted(p for p in self.skills_dir.iterdir() if p.is_dir()):
            skill_md = folder / "SKILL.md"
            if not skill_md.is_file():
                continue
            fields, _, _ = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            description = (fields or {}).get("description", "")
            self.skills[folder.name] = {"name": folder.name, "description": description, "path": folder}

    def names(self) -> list[str]:
        return list(self.skills)

    def system_block(self) -> str:
        """The part of the system prompt that lists skills: name and description only (the model loads the rest)."""
        lines = [f"- {s['name']}: {s['description']}" for s in self.skills.values()]
        return (
            "<skills>\nYou can use these skills. Each has a name and a description. Load a skill only when its "
            "description fits the request.\n" + "\n".join(lines) + "\n"
            "Use load_skill(name) to read a skill's instructions, read_skill_file(name, path) for a file it names, "
            "and run_skill_script(name, script, args) to run one of its scripts.\n</skills>"
        )

    # ---- the three tools (each returns (result, is_error)) ----
    def _skill_dir(self, name: object) -> tuple[Path | None, str]:
        if not isinstance(name, str) or not SKILL_NAME.match(name) or name not in self.skills:
            return None, f"unknown skill {name!r}. Skills: {', '.join(self.skills) or 'none'}"
        return self.skills[name]["path"], ""

    def _load_skill(self, name=None) -> tuple[object, bool]:
        folder, problem = self._skill_dir(name)
        if folder is None:
            return {"error": problem}, True
        text = (folder / "SKILL.md").read_text(encoding="utf-8")
        _, body, _ = parse_frontmatter(text)
        listing = {kind: sorted(p.name for p in (folder / kind).iterdir() if p.is_file()) if (folder / kind).is_dir() else []
                   for kind in ("scripts", "references", "assets")}
        return {"name": name, "instructions": body.strip(), **listing}, False

    def _read_skill_file(self, name=None, path=None) -> tuple[object, bool]:
        folder, problem = self._skill_dir(name)
        if folder is None:
            return {"error": problem}, True
        if not isinstance(path, str) or not path.strip():
            return {"error": "path must be a non-empty string"}, True
        cleaned = path.replace("\\", "/")
        parts = cleaned.split("/")
        if "\x00" in cleaned or cleaned.startswith("/") or (len(cleaned) > 1 and cleaned[1] == ":") or ".." in parts:
            return {"error": f"path {path!r} must stay inside the skill folder (no '..', no absolute paths)"}, True
        target = folder.joinpath(*[p for p in parts if p and p != "."])
        if target.is_symlink() or not target.resolve().is_relative_to(folder.resolve()):
            return {"error": f"path {path!r} must stay inside the skill folder"}, True
        if not target.is_file():
            return {"error": f"no file {path!r} in skill {name}. Use a path load_skill listed"}, True
        if target.suffix.lower() not in TEXT_SUFFIXES:
            return {"error": f"{path!r} is not a text file this tool reads"}, True
        text, cut = _cut(target.read_text(encoding="utf-8", errors="replace"), MAX_FILE_CHARS)
        return {"name": name, "path": cleaned, "text": text, "truncated": cut}, False

    def _run_skill_script(self, name=None, script=None, args=None) -> tuple[object, bool]:
        problem = check_skill_script(self.skills_dir, name, script, args)
        if problem:
            return {"error": problem}, True
        cleaned = str(script).replace("\\", "/")
        cleaned = cleaned[len("scripts/"):] if cleaned.startswith("scripts/") else cleaned
        target = self.skills_dir / str(name) / "scripts" / cleaned
        env = {k: v for k, v in os.environ.items() if k not in PROXY_VARS}
        env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(target), *(args or [])],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=SCRIPT_TIMEOUT_S, stdin=subprocess.DEVNULL, shell=False, check=False,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"script timed out after {SCRIPT_TIMEOUT_S} seconds"}, True
        except OSError as exc:
            return {"error": f"could not start the script: {exc}"}, True
        stdout, cut_out = _cut(done.stdout, MAX_OUTPUT_CHARS)
        stderr, cut_err = _cut(done.stderr, MAX_OUTPUT_CHARS)
        result = {"exit_code": done.returncode, "stdout": stdout, "stderr": stderr, "truncated": cut_out or cut_err}
        return result, done.returncode != 0

    # ---- the same tools, with hooks around them, for calling by hand ----
    def _hooked(self, tool: str, args: dict, run: Callable[[], tuple[object, bool]]) -> tuple[object, bool]:
        if self.hooks is None:
            return run()
        block = self.hooks.fire(HookEvent("before_tool_call", tool_name=tool, tool_args=args))
        if block is not None:
            return {"error": f"blocked by {block.hook}: {block.reason}"}, True
        result, is_error = run()
        self.hooks.fire(HookEvent("after_tool_call", tool_name=tool, tool_args=args, tool_result=result, is_error=is_error))
        return result, is_error

    def load_skill(self, name: str) -> tuple[object, bool]:
        """Tool 1: the skill's instructions and file lists. Returns (result, is_error)."""
        return self._hooked("load_skill", {"name": name}, lambda: self._load_skill(name))

    def read_skill_file(self, name: str, path: str) -> tuple[object, bool]:
        """Tool 2: one text file inside the skill. Returns (result, is_error)."""
        return self._hooked("read_skill_file", {"name": name, "path": path}, lambda: self._read_skill_file(name, path))

    def run_skill_script(self, name: str, script: str, args: list[str] | None = None) -> tuple[object, bool]:
        """Tool 3: run one script from the skill's scripts/ folder. Returns (result, is_error)."""
        return self._hooked("run_skill_script", {"name": name, "script": script, "args": args or []},
                            lambda: self._run_skill_script(name, script, args))


class SkillWorld:
    """The sandbox for the skills experiment, in the shape run_agent expects: `world.call(name, args)`.

    arm="on"   the three skill tools (needs a SkillSet; defaults to the repo's skills/ folder)
    arm="off"  only the generic `aggregate` tool
    `tool_declarations()` and `system_block()` give the matching tool list and system-prompt text.
    """

    def __init__(self, skills: SkillSet | None = None, arm: str = "on"):
        if arm not in ("on", "off"):
            raise ValueError("arm must be 'on' or 'off'")
        self.arm = arm
        self.skills = skills if skills is not None else (SkillSet() if arm == "on" else None)

    def tool_declarations(self) -> list[dict]:
        return skill_tool_declarations() if self.arm == "on" else [aggregate_tool_declaration()]

    def system_block(self) -> str:
        """The skill list for the system prompt (empty for the OFF arm, which has no skills)."""
        return self.skills.system_block() if self.arm == "on" and self.skills is not None else ""

    def call(self, name: str, tool_input: dict) -> tuple[object, bool]:
        """Run one tool call. Bad input becomes an error result the model can read, not a crash."""
        if not isinstance(tool_input, dict):
            return {"error": "the arguments must be a JSON object"}, True
        try:
            if self.arm == "off" and name == "aggregate":
                known = {k: tool_input.get(k) for k in ("column", "stat", "filters", "group_by")}
                return aggregate(**known)
            if self.arm == "on" and self.skills is not None and name in SKILL_TOOLS:
                known = {"load_skill": ("name",), "read_skill_file": ("name", "path"),
                         "run_skill_script": ("name", "script", "args")}[name]
                return getattr(self.skills, f"_{name}")(**{k: tool_input.get(k) for k in known})
        except Exception as exc:  # noqa: BLE001 - report to the model as a tool error
            return {"error": f"{type(exc).__name__}: {exc}"}, True
        return {"error": f"unknown tool {name}"}, True
