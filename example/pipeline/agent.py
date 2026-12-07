"""One agent run: the repo's loop, the repo's hooks, the repo's skill loader. This file only wires them.

The hooks, and why each one is here (a prompt is a request; a hook is a guarantee):

  point               hook                     posture    what it guarantees
  before_model_call   privacy_guard            guard      nothing private (a key, an email, a phone) reaches
                                                          a model. get_client() installs it; it cannot be removed.
  before_model_call   budget_guard             guard      the run stops after MAX_TURNS model calls,
                                                          MAX_TOOL_CALLS tool calls or MAX_TOKENS tokens
  before_tool_call    skill_script_allowlist   guard      only the skill's own scripts run, and no argument
                                                          climbs out of the repository ("..") or is absolute
  before_tool_call    validate_tool_args       guard      every tool call matches its declared schema
  after_model_call    turn_log                 observer   one line per model call, for the timeline
  after_tool_call     tool_log                 observer   one line per tool call, for the timeline
  on_stop             trace_logger             observer   the finished trace, appended to <out>/monday_dashboard.jsonl
  on_error            error_recorder           observer   any model-call exception, with its turn

Guards fail closed (a crashing guard blocks); observers fail open (a crashing observer never stops the run).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from build_eval.agents.loop import AgentConfig, run_agent
from build_eval.agents.trace import Trace
from build_eval.config import Settings, load_settings
from build_eval.hooks import (
    HookEvent,
    Hooks,
    budget_guard,
    error_recorder,
    privacy_guard,
    skill_script_allowlist,
    trace_logger,
    validate_tool_args,
)
from build_eval.llm import HookedClient, get_client
from build_eval.skills.loader import SkillSet, SkillWorld
from pipeline import paths

MAX_TURNS = 8
MAX_TOOL_CALLS = 8
MAX_TOKENS = 60_000
JUNK_FILES = (".DS_Store", "Thumbs.db", "desktop.ini")


def _observer(name: str, fn):
    fn.__name__ = name
    fn.records = []
    return fn


def turn_log():
    """after_model_call observer: what each model call asked for and cost."""

    def turn_log(event: HookEvent) -> None:
        reply = event.response
        turn_log.records.append({
            "turn": event.turn,
            "input_tokens": reply.usage.input,
            "output_tokens": reply.usage.output,
            "calls": [c.name for c in reply.function_calls],
            "text_chars": len(reply.text or ""),
            "provenance": reply.provenance,
            "model_id": reply.model_id,
        })

    return _observer("turn_log", turn_log)


def tool_log():
    """after_tool_call observer: which tool ran, with what, and how much came back."""

    def tool_log(event: HookEvent) -> None:
        tool_log.records.append({
            "turn": event.turn, "tool": event.tool_name, "args": dict(event.tool_args or {}),
            "is_error": bool(event.is_error), "result_chars": len(json.dumps(event.tool_result, default=str)),
        })

    return _observer("tool_log", tool_log)


@dataclass
class RunSetup:
    """Everything one run needs, built once by `build`."""

    client: HookedClient
    world: SkillWorld
    config: AgentConfig
    hooks: Hooks
    settings: Settings
    model: str
    observers: dict


def tidy_skill_folder() -> list[str]:
    """Remove operating-system junk files (Finder's .DS_Store, Windows' Thumbs.db) from the skill folder.

    WHY: load_skill lists every file in the skill's folders, so a stray .DS_Store changes what the model sees,
    and the replayed request no longer matches the recording. These files never carry meaning.
    """
    removed = []
    for junk in JUNK_FILES:
        for file in paths.SKILL_DIR.rglob(junk):
            file.unlink(missing_ok=True)
            removed.append(paths.rel(file))
    return removed


def system_prompt(world: SkillWorld) -> str:
    """Reggie's standing instructions plus the skill list (names and descriptions only: progressive disclosure)."""
    return paths.read_text(paths.SYSTEM_FILE) + "\n\n" + world.system_block()


def build(*, live: bool, out_dir: Path, model: str, recordings_dir: Path | None = None,
          settings: Settings | None = None) -> RunSetup:
    """Wire the client, hooks, skills and loop settings for one run. Nothing is called yet."""
    base = settings if settings is not None else load_settings()
    run_settings = replace(base, live=live)
    world = SkillWorld(SkillSet(paths.SKILLS_DIR), arm="on")
    tools = world.tool_declarations()
    observers = {"turn_log": turn_log(), "tool_log": tool_log(), "trace_logger": trace_logger(out_dir),
                 "error_recorder": error_recorder()}
    hooks = Hooks()
    hooks.register("before_model_call", budget_guard(MAX_TURNS, MAX_TOOL_CALLS, MAX_TOKENS), name="budget_guard")
    hooks.register("before_tool_call", skill_script_allowlist(paths.SKILLS_DIR), name="skill_script_allowlist")
    hooks.register("before_tool_call", validate_tool_args(tools), name="validate_tool_args")
    hooks.register("after_model_call", observers["turn_log"], posture="observer")
    hooks.register("after_tool_call", observers["tool_log"], posture="observer")
    hooks.register("on_stop", observers["trace_logger"], posture="observer")
    hooks.register("on_error", observers["error_recorder"], posture="observer")
    client = get_client(run_settings, recordings_dir, hooks)  # adds privacy_guard first, in every mode
    config = AgentConfig(
        system=system_prompt(world), tools=tools, max_turns=MAX_TURNS, max_tool_calls=MAX_TOOL_CALLS,
        final_turn_no_tools=True, wrap_tool_output=True, validate_args=True,
    )
    return RunSetup(client, world, config, hooks, run_settings, model, observers)


def run(setup: RunSetup, user_message: str) -> Trace:
    """Run the request once with the repo's run_agent and return the finished Trace."""
    return run_agent(
        setup.client, setup.world, experiment=paths.EXPERIMENT, item_id=paths.ITEM_ID, trial=paths.TRIAL,
        model=setup.model, user_message=user_message, config=setup.config, settings=setup.settings,
    )


def privacy_self_test() -> dict:
    """Show the privacy guard blocking, without spending a model call: hand it a request with a fake key.

    The fake key is built at run time so no key-shaped text sits in this repository (check_portability.py
    rejects key literals). The guard is called directly, exactly as the loop calls it before every model call.
    """
    fake_key = "AI" + "za" + "Sy" + "x" * 33
    request = {"model": "any", "system": "", "tools": None,
               "history": [{"role": "user", "text": f"Use my key {fake_key} to run the dashboard."}]}
    block = privacy_guard(HookEvent("before_model_call", request=request))
    return {
        "hook": "privacy_guard", "point": "before_model_call",
        "input": "a request whose text holds a fake API key (built at run time)",
        "blocked": block is not None, "reason": block.reason if block else "",
    }
