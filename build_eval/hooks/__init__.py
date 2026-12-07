"""Hooks: code the agent loop runs automatically, at named moments. See registry.py for the idea.

    from build_eval.hooks import Hooks, Block, HookEvent, budget_guard, roster_guard, trace_logger

The guard-evaluation tools live in build_eval.hooks.evaluate (replay_guard, guard_confusion). They are loaded
on first use, so importing this package stays light and never touches the model layer.
"""
from __future__ import annotations

from build_eval.hooks.guards import (
    budget_guard,
    check_skill_script,
    privacy_guard,
    roster_guard,
    skill_script_allowlist,
    validate_arguments,
    validate_tool_args,
)
from build_eval.hooks.observers import auto_regrade, error_recorder, snapshot_missing_n, trace_logger
from build_eval.hooks.presets import desk_guard_hooks
from build_eval.hooks.registry import POINTS, Block, HookEvent, Hooks, RunBlocked

_LAZY = ("replay_guard", "guard_confusion", "rows_to_frame", "traces_from_records", "default_truth")


def __getattr__(name: str):
    if name in _LAZY:
        from build_eval.hooks import evaluate

        return getattr(evaluate, name)
    raise AttributeError(f"module 'build_eval.hooks' has no attribute {name!r}")


__all__ = [
    "Block", "HookEvent", "Hooks", "POINTS", "RunBlocked",
    "auto_regrade", "budget_guard", "check_skill_script", "desk_guard_hooks", "error_recorder", "privacy_guard", "roster_guard",
    "skill_script_allowlist", "snapshot_missing_n", "trace_logger", "validate_arguments", "validate_tool_args",
    *_LAZY,
]
