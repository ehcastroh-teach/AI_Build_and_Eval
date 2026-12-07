"""Example observers. An observer watches a run and writes things down. It never stops the run.

WHY: you want a record of every run (what was asked, what the tools said, how it ended) without any risk that
the record-keeping itself breaks a run. So observers FAIL OPEN: the registry swallows an observer's crash,
logs it as "hook_error", and the run goes on. If the disk is full, you lose a log line, not a customer ticket.

The observers, and the point each one belongs on:
  trace_logger(directory)     on_stop           append the finished Trace to cache/traces/<experiment>.jsonl
  auto_regrade(sink)          on_stop           grade rules R1, R3, R5 and R8 on the finished trace
  error_recorder(sink)        on_error          remember the exception and the turn it happened on
  snapshot_missing_n()        after_tool_call   flag a snapshot result that does not state how many sales it used

Each factory returns a function with a `.records` list, so a notebook can look at what the observer saw.
Register them with posture="observer":

    hooks.register("on_stop", trace_logger(), posture="observer")
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from build_eval.config import path as repo_path
from build_eval.hooks.registry import HookEvent

REGRADED_RULES = ("R1", "R3", "R5", "R8")


def _named(fn: Callable, name: str) -> Callable:
    fn.__name__ = name
    fn.records = []  # type: ignore[attr-defined]
    return fn


def trace_file_name(experiment: str) -> str:
    """A safe file name for an experiment: letters, digits, underscore and hyphen only."""
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", experiment).strip("_") or "run"


def trace_logger(directory: Path | None = None) -> Callable:
    """An on_stop observer that appends the finished trace, as one JSON line, to <directory>/<experiment>.jsonl.

    The default folder is cache/traces/ (not tracked by git). The line has the same field names as
    Trace.to_dict(), plus "experiment", so scripts/regrade.py can read it back with Trace.from_dict.
    """
    folder = Path(directory) if directory is not None else repo_path("cache", "traces")

    def trace_logger(event: HookEvent) -> None:
        trace = event.trace
        if trace is None:
            return
        folder.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"experiment": event.experiment, **trace.to_dict()}, ensure_ascii=True, default=str)
        target = folder / (trace_file_name(event.experiment) + ".jsonl")
        with target.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        trace_logger.records.append(str(target))

    return _named(trace_logger, "trace_logger")


def _desk_task(task_id: str) -> dict | None:
    """The task with this id from tasks/desk.json, or None."""
    tasks = json.loads(repo_path("tasks", "desk.json").read_text(encoding="utf-8"))["tasks"]
    return next((t for t in tasks if t["id"] == task_id), None)


def auto_regrade(sink: list | None = None) -> Callable:
    """An on_stop observer that grades R1, R3, R5 and R8 on the finished trace.

    The answer is saved in trace.extra["auto_regrade"] as {"R1": True, ...} and appended to `sink` (and to the
    function's own .records). It imports the trace graders only when a run stops, so this file loads fine before
    those graders exist.
    """

    def auto_regrade(event: HookEvent) -> None:
        trace = event.trace
        if trace is None:
            return
        from build_eval.evals import trace_graders  # lazy: it imports the agent package

        task = _desk_task(trace.task_id)
        if task is None:
            result = {"error": f"no desk task named {trace.task_id}"}
        else:
            every = trace_graders.rule_results(task, trace)
            result = {rule: bool(every[rule]) for rule in REGRADED_RULES if rule in every}
        trace.extra["auto_regrade"] = result
        row = {"item_id": event.item_id, "trial": event.trial, **result}
        auto_regrade.records.append(row)
        if sink is not None:
            sink.append(row)

    return _named(auto_regrade, "auto_regrade")


def error_recorder(sink: list | None = None) -> Callable:
    """An on_error observer that notes which exception stopped a model call, and on which turn."""

    def error_recorder(event: HookEvent) -> None:
        row = {
            "item_id": event.item_id, "trial": event.trial, "turn": event.turn,
            "type": type(event.error).__name__, "message": str(event.error),
        }
        error_recorder.records.append(row)
        if sink is not None:
            sink.append(row)

    return _named(error_recorder, "error_recorder")


def snapshot_missing_n() -> Callable:
    """An after_tool_call observer: flag a snapshot or aggregate result that never says how many sales it used.

    A median with no n is a number you cannot judge. The Monday snapshot must always state n, so a script
    result without "n_all" (or "n") is recorded in trace.extra["missing_n"] as the turn it happened on.
    """

    def snapshot_missing_n(event: HookEvent) -> None:
        if event.is_error or event.tool_name not in ("run_skill_script", "aggregate"):
            return
        if event.tool_name == "run_skill_script" and "snapshot" not in str((event.tool_args or {}).get("script", "")):
            return
        payload = event.tool_result
        if isinstance(payload, dict) and isinstance(payload.get("stdout"), str):
            try:
                payload = json.loads(payload["stdout"])
            except ValueError:
                payload = None
        if isinstance(payload, dict) and ("n_all" in payload or "n" in payload):
            return
        snapshot_missing_n.records.append({"item_id": event.item_id, "trial": event.trial, "turn": event.turn})
        if event.trace is not None:
            event.trace.extra.setdefault("missing_n", []).append(event.turn)

    return _named(snapshot_missing_n, "snapshot_missing_n")
