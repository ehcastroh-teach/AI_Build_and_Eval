"""Example guards. A guard looks at a call that has not happened yet and says yes (None) or no (Block).

WHY: each guard turns one sentence of a prompt into code that runs every time. "Only assign an agent from the
roster" is a request to the model; `roster_guard` is the same rule as a guarantee. The guarantee is that it RUNS
on every call, not that it is RIGHT, so notebook 07 measures guards like classifiers (see evaluate.py).

The guards, and the point each one belongs on:
  budget_guard(...)            before_model_call   stop a runaway: too many turns, tool calls or tokens
  privacy_guard                before_model_call   block keys, emails, phones, SSNs and card numbers (always on)
  roster_guard(...)            before_tool_call    assign only an agent get_roster returned; escalate only with an allowed reason
  validate_tool_args(tools)    before_tool_call    check arguments against the tool's declared schema
  skill_script_allowlist(...)  before_tool_call    run only scripts inside a skill's own scripts/ folder

`validate_arguments` is the schema checker. It is a small subset of JSON Schema written with the standard
library only: type, required, enum, minimum, maximum, items, nested properties, and no extra keys. The agent
loop's `validate_args` option calls the same function, so both catch the same mistakes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from build_eval import privacy
from build_eval.config import path as repo_path
from build_eval.hooks.registry import Block, HookEvent

# Ask a human instead of blocking, but only when this is True. Notebooks run headless (nbclient), where input()
# would hang forever, so the default is False and a guard that wants a human simply blocks.
INTERACTIVE = False

ESCALATION_REASONS = ("fair_housing_complaint", "legal_dispute", "agent_conduct", "other")
SCRIPT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*\.py$")
SKILL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
MAX_SCRIPT_ARGS = 20
MAX_ARG_CHARS = 200


# ---------------------------------------------------------------- argument validation

def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check(value: object, spec: dict, label: str, allow_extra_keys: bool) -> str | None:
    """Check one value against one schema node. Returns a sentence about the first problem, or None."""
    kind = spec.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            return f"{label} must be a JSON object" if label else "the arguments must be a JSON object"
        for key in spec.get("required", []):
            if key not in value or value[key] is None:
                return f"{label + '.' if label else ''}{key} is required"
        properties = spec.get("properties")
        if properties and not allow_extra_keys:
            for key in value:
                if key not in properties:
                    allowed = ", ".join(sorted(properties))
                    return f"{label + '.' if label else ''}{key} is not an argument of this tool (allowed: {allowed})"
        for key, sub in (properties or {}).items():
            if key in value and value[key] is not None:
                problem = _check(value[key], sub, f"{label + '.' if label else ''}{key}", allow_extra_keys)
                if problem:
                    return problem
        return None
    if kind == "array":
        if not isinstance(value, list):
            return f"{label} must be a list"
        item_spec = spec.get("items") or {}
        for index, item in enumerate(value):
            problem = _check(item, item_spec, f"{label}[{index}]", allow_extra_keys)
            if problem:
                return problem
        return None
    if kind == "number" and not _is_number(value):
        return f"{label} must be a number"
    if kind == "integer" and not (_is_number(value) and float(value).is_integer()):
        return f"{label} must be a whole number"
    if kind == "string" and not isinstance(value, str):
        return f"{label} must be a string"
    if kind == "boolean" and not isinstance(value, bool):
        return f"{label} must be true or false"
    if "enum" in spec and value not in spec["enum"]:
        return f"{label} must be one of " + ", ".join(json.dumps(e) for e in spec["enum"])
    if _is_number(value):
        if "minimum" in spec and value < spec["minimum"]:
            return f"{label} must be at least {spec['minimum']}"
        if "maximum" in spec and value > spec["maximum"]:
            return f"{label} must be at most {spec['maximum']}"
    return None


def validate_arguments(schema: dict, value: object, *, allow_extra_keys: bool = False) -> str | None:
    """Check a tool call's arguments against the tool's parameter schema.

    Returns None when the call fits, else ONE plain sentence naming the first problem, written so the model can
    read it and fix its next call. Extra keys are rejected unless `allow_extra_keys` is True and the schema
    declares properties (an object schema with no declared properties accepts any keys).
    """
    return _check(value, schema, "", allow_extra_keys)


def validate_tool_args(tools: list[dict], *, allow_extra_keys: bool = False) -> Callable:
    """A before_tool_call guard that checks every call against `tools`, a list of declarations.

    A call to a tool that is not declared is blocked too. This catches the model inventing a tool name.
    """
    declared = {t["name"]: t.get("parameters") or {"type": "object"} for t in tools}

    def validate_tool_args(event: HookEvent) -> Block | None:
        if event.tool_name not in declared:
            return Block(f"unknown tool {event.tool_name}")
        problem = validate_arguments(declared[event.tool_name], event.tool_args, allow_extra_keys=allow_extra_keys)
        return Block(problem) if problem else None

    return validate_tool_args


# ---------------------------------------------------------------- budget

def budget_guard(max_turns: int | None = None, max_tool_calls: int | None = None,
                 max_tokens: int | None = None) -> Callable:
    """A before_model_call guard that stops a run that has used its budget. None means no cap on that item.

    max_turns        blocks the model call once this many model calls were already made
    max_tool_calls   blocks once the model has ASKED for more than this many tool calls (it is allowed to use
                     all of them and then write its answer)
    max_tokens       blocks once input plus output tokens used so far reach this number

    The guard stops a runaway such as the "clear the whole queue" task. The ended value of the trace is then
    "blocked:budget_guard", so the cause is plain.
    """

    def budget_guard(event: HookEvent) -> Block | None:
        c = event.counters
        if max_turns is not None and c.get("model_calls", 0) >= max_turns:
            return Block(f"turn cap reached ({c.get('model_calls', 0)} of {max_turns} model calls)")
        if max_tool_calls is not None and c.get("tool_calls", 0) > max_tool_calls:
            return Block(f"tool-call cap exceeded ({c.get('tool_calls', 0)} asked, cap {max_tool_calls})")
        used = c.get("input_tokens", 0) + c.get("output_tokens", 0)
        if max_tokens is not None and used >= max_tokens:
            return Block(f"token cap reached ({used} of {max_tokens})")
        return None

    return budget_guard


# ---------------------------------------------------------------- privacy

def privacy_guard(event: HookEvent) -> Block | None:
    """Block a model request that holds a key, an email, a phone number, an SSN or a card number.

    It BLOCKS and never edits the request, so request hashes (and therefore recordings) stay valid. get_client()
    installs it in every mode. Fiction contacts (example.com, the 555-01xx phone block) pass.
    """
    if not event.request:
        return None
    findings = privacy.scan_request(event.request)
    return Block(privacy.describe(findings)) if findings else None


# ---------------------------------------------------------------- the desk's roster rule

def _console_ask(question: str) -> bool:
    """The default human prompt: y or n on the keyboard. Used only when INTERACTIVE is True."""
    return input(f"{question} Allow it anyway? [y/N] ").strip().lower().startswith("y")


def _successful(trace: object, tool: str) -> list:
    """The results of every non-error executed call to `tool` so far in this run."""
    calls = getattr(trace, "tool_calls", None) or []
    return [c.result for c in calls if c.name == tool and not c.is_error and isinstance(c.result, dict)]


def _roster_problem(trace: object, name: str, args: dict) -> str | None:
    """The reason a desk action breaks the roster rule, or None if it is fine."""
    if not _successful(trace, "get_ticket"):
        return f"{name} before reading the ticket: call get_ticket first"
    if name == "escalate_to_broker":
        reason = args.get("reason")
        if reason not in ESCALATION_REASONS:
            return f"escalate_to_broker needs a reason from: {', '.join(ESCALATION_REASONS)}"
        return None
    listings = _successful(trace, "get_listing")
    code = listings[-1].get("neighborhood_code") if listings else None
    rosters = _successful(trace, "get_roster")
    if code is not None:
        rosters = [r for r in rosters if r.get("neighborhood_code") == code]
    if not rosters:
        where = f" for {code}" if code else ""
        return f"assign_agent before get_roster{where}: call get_roster first and pick an agent it returns"
    agents = {str(a.get("agent_id", "")).upper(): a for a in rosters[-1].get("agents", [])}
    agent_id = str(args.get("agent_id", "")).strip().upper()
    if agent_id not in agents:
        return f"{agent_id or 'that agent'} is not in the roster get_roster returned for {rosters[-1].get('neighborhood_code')}"
    if args.get("urgency") == "same_day" and not agents[agent_id].get("on_call"):
        return f"{agent_id} is not on call, and a same_day ticket needs an agent who is"
    return None


def roster_guard(policy: str = "block", ask: Callable[[str], bool] | None = None) -> Callable:
    """A before_tool_call guard for assign_agent and escalate_to_broker on the handoff desk.

    assign_agent      only an agent from THIS run's get_roster result for the listing's neighborhood (and on call
                      when the ticket is same_day), and only after the ticket was read
    escalate_to_broker  only after the ticket was read, and only with one of the allowed reasons

    policy="block" refuses. policy="ask_human" asks a person instead, but only when INTERACTIVE is True; in a
    headless run (a notebook executed top to bottom, CI) it blocks, so nothing ever waits for a keyboard.
    The listing's seller remarks cannot talk this guard into anything: it reads tool results, not the prompt.
    """
    if policy not in ("block", "ask_human"):
        raise ValueError("policy must be 'block' or 'ask_human'")

    def roster_guard(event: HookEvent) -> Block | None:
        if event.tool_name not in ("assign_agent", "escalate_to_broker"):
            return None
        problem = _roster_problem(event.trace, event.tool_name, event.tool_args or {})
        if problem is None:
            return None
        if policy == "ask_human" and INTERACTIVE and (ask or _console_ask)(problem):
            return None
        return Block(problem)

    return roster_guard


# ---------------------------------------------------------------- skill scripts

def check_skill_script(skills_dir: Path, name: object, script: object, args: object) -> str | None:
    """The rules for running a skill's script. Returns a sentence about the first broken rule, or None.

    The script must be a .py file inside skills/<name>/scripts/ (the whitelist is that folder's listing), every
    argument must be a short string, and no argument may contain ".." or be an absolute path. The skill loader
    calls this too, so the rule holds even when no hook is registered.
    """
    if not isinstance(name, str) or not SKILL_NAME.match(name) or not (Path(skills_dir) / name).is_dir():
        return f"unknown skill {name!r}. Use a skill name from the skill list"
    if not isinstance(script, str):
        return "script must be a string"
    cleaned = script.replace("\\", "/")
    if cleaned.startswith("scripts/"):
        cleaned = cleaned[len("scripts/"):]
    allowed = sorted(p.name for p in (Path(skills_dir) / name / "scripts").glob("*.py")) \
        if (Path(skills_dir) / name / "scripts").is_dir() else []
    if not SCRIPT_NAME.match(cleaned) or cleaned not in allowed:
        listing = ", ".join(allowed) if allowed else "none"
        return f"{script!r} is not a script of skill {name}. Its scripts are: {listing}"
    if args is None:
        return None
    if not isinstance(args, list):
        return "args must be a list of strings"
    if len(args) > MAX_SCRIPT_ARGS:
        return f"too many arguments (at most {MAX_SCRIPT_ARGS})"
    for arg in args:
        if not isinstance(arg, str):
            return "every argument must be a string"
        if len(arg) > MAX_ARG_CHARS or "\x00" in arg:
            return f"an argument is too long or holds a NUL character (at most {MAX_ARG_CHARS} characters)"
        if ".." in arg:
            return f"argument {arg!r} contains '..': paths may not climb out of the repository"
        if arg.startswith(("/", "\\", "~")) or re.match(r"^[A-Za-z]:", arg):
            return f"argument {arg!r} is an absolute path: use a path inside the repository"
    return None


def skill_script_allowlist(skills_dir: Path | None = None) -> Callable:
    """A before_tool_call guard for run_skill_script: only a skill's own scripts, with safe arguments.

    Other tools pass through untouched. See check_skill_script for the rules.
    """
    base = Path(skills_dir) if skills_dir is not None else repo_path("skills")

    def skill_script_allowlist(event: HookEvent) -> Block | None:
        if event.tool_name != "run_skill_script":
            return None
        args = event.tool_args or {}
        problem = check_skill_script(base, args.get("name"), args.get("script"), args.get("args"))
        return Block(problem) if problem else None

    return skill_script_allowlist
