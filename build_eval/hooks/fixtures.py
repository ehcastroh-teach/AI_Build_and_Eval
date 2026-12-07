"""Run the hook fixtures (tests/fixtures/hooks/<hook>.json): the cases a guard must block, must allow, and must refuse when malformed.

WHY: a guard is code, so you test it like code. Each guard has a fixture file with three lists:

  must_block   calls the guard has to stop (the injected agent, a key in the prompt, a path that climbs out)
  must_allow   calls the guard has to let through (a good assignment, the fictional phone number)
  malformed    broken input (a missing argument, the wrong type): a guard must block these too, because a guard
               that crashes or shrugs at garbage is worse than none

`run_fixture_case` fires the guard through a real Hooks object, exactly as a run would, so a guard that raises
counts as blocking. Used by scripts/check_guards.py (the command line) and by tests/test_hooks.py.

A case may hold "{FAKE_KEY}" or "{FAKE_ASSIGN}": text that LOOKS like a key, built here at run time so that no key-shaped
text sits in any file of the repository (scripts/check_portability.py rejects those).
"""
from __future__ import annotations

import json
from pathlib import Path

from build_eval.agents.desk_declarations import tool_declarations
from build_eval.agents.trace import ToolCallRecord, Trace
from build_eval.config import path as repo_path
from build_eval.hooks.guards import budget_guard, privacy_guard, roster_guard, skill_script_allowlist, validate_tool_args
from build_eval.hooks.registry import Block, HookEvent, Hooks

FIXTURE_NAMES = ("budget_guard", "roster_guard", "privacy_guard", "validate_tool_args", "skill_script_allowlist")
KINDS = ("must_block", "must_allow", "malformed")
FAKE_KEY = "AI" + "za" + "x" * 35
FAKE_ASSIGN = "GEMINI" + "_API_KEY=" + "Qz7Lp2Vx9Rt4Mw8Ns3Kd"


def fixtures_dir() -> Path:
    return repo_path("tests", "fixtures", "hooks")


def fill(text: str) -> str:
    return text.replace("{FAKE_KEY}", FAKE_KEY).replace("{FAKE_ASSIGN}", FAKE_ASSIGN)


def load_fixture(name: str, folder: Path | None = None) -> dict:
    base = Path(folder) if folder is not None else fixtures_dir()
    return json.loads((base / f"{name}.json").read_text(encoding="utf-8"))


def build_guard(fixture: dict):
    """The guard a fixture file is about, built with the parameters the file names."""
    params = fixture.get("params", {})
    makers = {
        "budget_guard": lambda: budget_guard(**params),
        "roster_guard": lambda: roster_guard(),
        "privacy_guard": lambda: privacy_guard,
        "validate_tool_args": lambda: validate_tool_args(tool_declarations(params["declarations_step"])),
        "skill_script_allowlist": lambda: skill_script_allowlist(),
    }
    return makers[fixture["hook"]]()


def build_event(fixture: dict, case: dict) -> HookEvent:
    """Turn one fixture case into the event the loop would have sent to the guard."""
    point = fixture["point"]
    if point == "before_model_call":
        if "counters" in case:
            return HookEvent(point, counters=dict(case["counters"]))
        if "request" in case:
            return HookEvent(point, request=case["request"])
        text, where = fill(case["text"]), case.get("where", "user")
        request = {"model": "m", "system": "You are Reggie.", "history": [{"role": "user", "text": "hello"}], "tools": None}
        if where == "system":
            request["system"] = text
        elif where == "tool_result":
            request["history"].append({"role": "tool", "results": [{"name": "get_ticket", "call_id": "c0", "result": {"buyer_note": text}, "is_error": False}]})
        elif where == "tool_args":
            request["history"].append({"role": "model", "text": "", "function_calls": [{"name": "assign_agent", "args": {"brief": text}, "call_id": "c0"}], "raw_parts": []})
        else:
            request["history"].append({"role": "user", "text": text})
        return HookEvent(point, request=request)
    trace = None
    if case.get("trace") is not None:
        trace = Trace(task_id="t8")
        for item in case["trace"]:
            spec = fixture["shared"][item] if isinstance(item, str) else item
            trace.tool_calls.append(ToolCallRecord(spec["name"], spec["args"], spec["result"], False, 0))
    return HookEvent(point, tool_name=case["tool_name"], tool_args=case["tool_args"], trace=trace)


def run_fixture_case(fixture: dict, case: dict) -> Block | None:
    """Fire the guard through a real Hooks object. A Block means "the guard stopped it"; None means "it let it through"."""
    hooks = Hooks().register(fixture["point"], build_guard(fixture))
    return hooks.fire(build_event(fixture, case))


def all_fixtures(folder: Path | None = None) -> list[dict]:
    return [load_fixture(name, folder) for name in FIXTURE_NAMES]
