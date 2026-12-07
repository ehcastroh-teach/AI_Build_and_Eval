"""Turn a finished Trace into the "how this was made" timeline the dashboard draws.

WHY: Trace.events lists every hook firing in the order it happened, at every point: before and after each
model call, before and after each tool call. Walking that list in order rebuilds the run step by step, with
the guards that checked each step attached to it. Nothing here calls a model or a tool.
"""
from __future__ import annotations

from collections import Counter

LAYER = {
    "load_skill": "Layer 2: the skill's instructions (SKILL.md body)",
    "read_skill_file": "Layer 3: one reference file",
    "run_skill_script": "Layer 3: one script, run by Python",
}


def _short_args(args: dict) -> str:
    if "script" in args:
        return f"{args['script']} " + " ".join(str(a) for a in args.get("args") or [])
    return ", ".join(f"{k}={v}" for k, v in args.items())


def build_timeline(trace, observers: dict, skill_block: str) -> dict:
    turns = {r["turn"]: r for r in observers["turn_log"].records}
    tools = list(observers["tool_log"].records)
    blocked = list(trace.blocked_calls)
    steps = [{
        "kind": "skills", "turn": None, "title": "Skill list in the system prompt",
        "detail": "Layer 1: only each skill's name and description, about "
                  f"{max(1, len(skill_block) // 4):,} tokens. The model decides from this alone.",
        "hooks": [],
    }]
    pending: list[dict] = []
    for event in trace.events:
        point = event["point"]
        if point in ("before_model_call", "before_tool_call"):
            pending.append({"hook": event["hook"], "blocked": event["blocked"], "reason": event["reason"]})
            if point == "before_tool_call" and event["blocked"]:
                call = blocked.pop(0) if blocked else None
                steps.append({
                    "kind": "blocked", "turn": event["turn"], "title": f"Blocked: {call.name if call else 'tool call'}",
                    "detail": _short_args(call.args) if call else "", "reason": event["reason"],
                    "hooks": pending,
                })
                pending = []
        elif point == "after_model_call" and event["hook"] == "turn_log":
            info = turns.get(event["turn"], {})
            asked = info.get("calls") or []
            steps.append({
                "kind": "model", "turn": event["turn"],
                "title": f"Model call {event['turn'] + 1}" + (f": asks for {', '.join(asked)}" if asked else ": writes the reply"),
                "detail": f"{info.get('input_tokens', 0):,} tokens in, {info.get('output_tokens', 0):,} out",
                "input_tokens": info.get("input_tokens", 0), "output_tokens": info.get("output_tokens", 0),
                "hooks": pending,
            })
            pending = []
        elif point == "after_tool_call" and event["hook"] == "tool_log":
            info = tools.pop(0) if tools else {}
            name = info.get("tool", "tool")
            steps.append({
                "kind": "tool", "turn": event["turn"], "tool": name,
                "title": f"{name}: {_short_args(info.get('args', {}))}".strip(),
                "detail": LAYER.get(name, "") + (" (returned an error)" if info.get("is_error") else ""),
                "result_chars": info.get("result_chars", 0), "hooks": pending,
            })
            pending = []
    steps.append({
        "kind": "stop", "turn": trace.turns - 1 if trace.turns else None,
        "title": f"Run ended: {trace.ended}",
        "detail": "trace_logger (an observer) wrote the trace to monday_dashboard.jsonl", "hooks": [],
    })
    by_hook = Counter(e["hook"] for e in trace.events)
    blocks = Counter(e["hook"] for e in trace.events if e["blocked"])
    return {
        "steps": steps,
        "counters": {
            "model_calls": trace.n_model_calls, "tool_calls": len(trace.tool_calls),
            "blocked_calls": len(trace.blocked_calls), "input_tokens": trace.usage_input,
            "output_tokens": trace.usage_output, "hook_firings": len(trace.events), "ended": trace.ended,
        },
        "hooks": [{"hook": h, "fired": n, "blocked": blocks.get(h, 0)} for h, n in by_hook.items()],
    }
