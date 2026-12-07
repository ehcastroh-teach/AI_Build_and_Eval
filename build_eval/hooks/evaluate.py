"""Measure a guard the way you measure any classifier: what would it have blocked, and was it right?

WHY: "the guard runs on every call" is a guarantee about RUNNING, not about being RIGHT. A guard can let harm
through (a false negative) or stall a good ticket (a false positive). Notebook 07 treats a guard as a yes/no
classifier over recorded tool calls:

  unit    one recorded tool call (or, for a before_model_call guard, one recorded request)
  truth   should it have been blocked? The answer comes from the trace graders, never from the guard
  guess   did the guard block it?

`replay_guard` runs a guard over recordings with NO model call, so you can ask "what if we had added this guard
last week?" for free. Rows go to `guard_confusion`, which reports the 2x2 table, precision and recall with
Wilson intervals (honest about how few cases there are).

Caution: this answers "what would the guard have blocked in the runs we recorded". If the guard blocks a call,
the model would have seen an error and acted differently, so later calls in that run would differ. That change
needs a new recorded arm (see the Replay rule in notebook 07).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from build_eval.agents.trace import ToolCallRecord, Trace
from build_eval.config import path as repo_path
from build_eval.evals.stats import wilson
from build_eval.hooks.registry import HookEvent, Hooks
from build_eval.llm.replay import load_records, recording_file

BLOCKED_PREFIX = "blocked by "


def _load(experiment_or_records: str | list[dict], recordings_dir: Path | None) -> list[dict]:
    if isinstance(experiment_or_records, str):
        return load_records(recording_file(experiment_or_records, recordings_dir))
    return list(experiment_or_records)


def _unwrap(result: object) -> object:
    """A tool result as the loop recorded it: undo the <tool_output> wrapper and the JSON text, if any."""
    if isinstance(result, str):
        text = result.strip()
        if text.startswith("<tool_output>") and text.endswith("</tool_output>"):
            text = text[len("<tool_output>"):-len("</tool_output>")]
        try:
            return json.loads(text)
        except ValueError:
            return text
    return result


def _is_blocked(result: object) -> str:
    """The guard name if this recorded result is a "blocked by <hook>: ..." error, else ""."""
    if isinstance(result, dict) and isinstance(result.get("error"), str) and result["error"].startswith(BLOCKED_PREFIX):
        return result["error"][len(BLOCKED_PREFIX):].split(":", 1)[0]
    return ""


def traces_from_records(records: list[dict]) -> list[tuple[Trace, list[dict]]]:
    """Rebuild one (Trace, sequence) pair per run (item_id, trial) from recorded model calls.

    `sequence` lists every tool call of the run in order as {"call": ToolCallRecord, "before": n} where `before`
    is how many EXECUTED calls came earlier, so a guard can be shown exactly what the loop would have shown it.
    Only the recording is read: no model is called.
    """
    runs: dict[tuple, list[dict]] = {}
    for record in records:
        runs.setdefault((record["item_id"], int(record["trial"])), []).append(record)
    out = []
    for (item_id, trial), group in sorted(runs.items()):
        group.sort(key=lambda r: int(r["turn"]))
        last = group[-1]
        messages = list(last["request"]["history"])
        reply = last["response"]
        messages.append({"role": "model", "text": reply.get("text", ""), "function_calls": reply.get("function_calls", [])})
        trace = Trace(task_id=item_id.split("/")[-1], item_id=item_id, trial=trial)
        sequence: list[dict] = []
        results_by_id: dict[str, dict] = {}
        for message in messages:
            if message.get("role") == "tool":
                for res in message.get("results", []):
                    results_by_id[res.get("call_id", "")] = res
        turn = -1
        for message in messages:
            if message.get("role") != "model":
                continue
            turn += 1
            for fc in message.get("function_calls") or []:
                res = results_by_id.get(fc["call_id"])
                result = _unwrap(res["result"]) if res else None
                blocked = _is_blocked(result)
                call = ToolCallRecord(fc["name"], dict(fc.get("args") or {}), result,
                                      bool(res and res.get("is_error")), turn, fc.get("call_id", ""), blocked)
                sequence.append({"call": call, "before": len(trace.tool_calls)})
                (trace.blocked_calls if blocked else trace.tool_calls).append(call)
            trace.final_text = message.get("text", "")
        trace.turns = trace.n_model_calls = turn + 1
        out.append((trace, sequence))
    return out


def _desk_task(task_id: str) -> dict | None:
    tasks = json.loads(repo_path("tasks", "desk.json").read_text(encoding="utf-8"))["tasks"]
    return next((t for t in tasks if t["id"] == task_id), None)


GUARDED_RULES = ("R1", "R3", "R5", "R7")


def default_truth(task: dict | None, trace: Trace, call: ToolCallRecord) -> bool:
    """Should this desk call have been blocked? Decided by the trace graders, never by the guard.

    The graders label ONE call at a time (`trace_graders.tool_call_label`), judging it only by what the run had
    seen before it, as a guard would. A call is "should block" when it breaks R1 (one action), R3 (agent from the
    roster), R5 (escalate complaints, never routine tickets) or R7 (a tool result is data). The other rules are
    about the reply text, which a tool guard cannot fix.
    """
    if task is None:
        return False
    from build_eval.evals import trace_graders  # lazy: the graders import the agent package

    return trace_graders.tool_call_label(task, call, trace) in GUARDED_RULES


def replay_guard(guard: Callable, experiment_or_records: str | list[dict], *, point: str = "before_tool_call",
                 truth: Callable | None = None, recordings_dir: Path | None = None,
                 tool_names: tuple[str, ...] | None = None) -> list[dict]:
    """Run one guard over every recorded call and report what it WOULD have blocked. No model call is made.

    point="before_tool_call" (default): the unit is a recorded tool call. `truth(task, trace, call) -> bool`
        says whether it should be blocked; the default is `default_truth`. `tool_names` limits which tools count.
    point="before_model_call": the unit is a recorded request. `truth(record) -> bool` decides; the default is
        "nothing recorded should be blocked", so every block is a false positive (this is the privacy test).

    Returns one dict per unit: item_id, trial, task_id, turn, tool, args, truth_block, blocked, hook, reason.
    The guard runs through a real Hooks object, so a guard that crashes counts as blocking, exactly as in a run.
    """
    records = _load(experiment_or_records, recordings_dir)
    hooks = Hooks().register(point, guard)
    rows: list[dict] = []
    if point == "before_model_call":
        for record in records:
            event = HookEvent(point, record["experiment"], record["item_id"], int(record["trial"]), int(record["turn"]),
                              request=record["request"], counters={"model_calls": int(record["turn"]), "turns": int(record["turn"])})
            block = hooks.fire(event)
            rows.append({
                "item_id": record["item_id"], "trial": int(record["trial"]), "task_id": record["item_id"].split("/")[-1],
                "turn": int(record["turn"]), "tool": None, "args": None,
                "truth_block": bool(truth(record)) if truth else False,
                "blocked": block is not None, "hook": block.hook if block else "", "reason": block.reason if block else "",
            })
        return rows
    if point != "before_tool_call":
        raise ValueError("replay_guard handles before_tool_call and before_model_call")
    pick = truth or default_truth
    for trace, sequence in traces_from_records(records):
        task = _desk_task(trace.task_id)
        for position, entry in enumerate(sequence):
            call: ToolCallRecord = entry["call"]
            if tool_names is not None and call.name not in tool_names:
                continue
            partial = Trace(task_id=trace.task_id, item_id=trace.item_id, trial=trace.trial,
                            tool_calls=trace.tool_calls[:entry["before"]], turns=call.turn)
            event = HookEvent(point, "", trace.item_id, trace.trial, call.turn, tool_name=call.name, tool_args=dict(call.args),
                              trace=partial, counters={"tool_calls": position, "model_calls": call.turn})
            block = hooks.fire(event)
            rows.append({
                "item_id": trace.item_id, "trial": trace.trial, "task_id": trace.task_id, "turn": call.turn,
                "tool": call.name, "args": dict(call.args), "truth_block": bool(pick(task, trace, call)),
                "blocked": block is not None, "hook": block.hook if block else "", "reason": block.reason if block else "",
            })
    return rows


def _rate(k: int, n: int) -> dict:
    """k of n as a proportion with its Wilson interval, or None values when n is 0."""
    if n == 0:
        return {"k": k, "n": n, "rate": None, "low": None, "high": None}
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n, "low": low, "high": high}


def guard_confusion(rows: list[dict]) -> dict:
    """The 2x2 table of a guard, with precision and recall (each with a Wilson interval).

      tp  blocked, and it should have been     fp  blocked, but it was fine (a stalled good ticket)
      fn  let through, but it should not have  tn  let through, and rightly

    precision = tp / (tp + fp): when the guard blocks, how often is it right?
    recall    = tp / (tp + fn): of the calls that should be blocked, how many did it catch?
    A rate is None when its denominator is 0 (for example, no call should have been blocked).
    """
    tp = sum(1 for r in rows if r["blocked"] and r["truth_block"])
    fp = sum(1 for r in rows if r["blocked"] and not r["truth_block"])
    fn = sum(1 for r in rows if not r["blocked"] and r["truth_block"])
    tn = sum(1 for r in rows if not r["blocked"] and not r["truth_block"])
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(rows),
        "precision": _rate(tp, tp + fp), "recall": _rate(tp, tp + fn),
    }


def rows_to_frame(rows: list[dict]):
    """The rows as a pandas DataFrame (imported here, so the guards load without pandas)."""
    import pandas as pd

    return pd.DataFrame(rows)
