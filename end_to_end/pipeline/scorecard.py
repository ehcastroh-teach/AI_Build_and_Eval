"""The eval scorecard for one run: the repo's deterministic graders, plus places for human labels and a judge.

Every row names the grader that produced it (module and function), so a student can open the code. Expected
values are never typed here: they come from the script's bundle or from the trace.

Sections:
  text       build_eval.evals.graders on the narrative
  snapshot   build_eval.skills.snapshot_graders (the Monday snapshot checks from lesson 05)
  trace      build_eval.evals.trace_graders.grade_trace, with an `expect` block written for this task
  hooks      did each guard run, and did it block what it should (a guard is a guarantee only if it runs)
  claims     the claims check (pipeline.claims), reported as k of n with a Wilson interval
  repeat     each script call re-run 3 times: is the output identical? (k of n with a Wilson interval)
  hil        human labels: not collected in this run (placeholder, see lesson 04)
  judge      LLM judge: not run in this run (placeholder, see lesson 06)
"""
from __future__ import annotations

import json
import re

from build_eval.evals import graders as text_graders
from build_eval.evals.stats import wilson
from build_eval.evals.trace_graders import grade_trace
from build_eval.skills import snapshot_graders as snap
from build_eval.skills.loader import SkillSet
from pipeline import paths

REPEATS = 3


def _row(section: str, grader: str, passed: bool, detail: str, label: str) -> dict:
    return {"section": section, "grader": grader, "label": label, "passed": bool(passed), "detail": detail}


def _interval(k: int, n: int) -> dict:
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "wilson95": [round(low, 3), round(high, 3)]}


# ---------------------------------------------------------------- text and snapshot graders

def text_rows(narrative: str, bundle: dict) -> list[dict]:
    home = bundle["summary"]["price_model"].get("home")
    rows = []
    for name, label in (("mentions_vintage", "Says the sales are from 2006 to 2010"),
                        ("no_steering_terms", "No fair-housing steering words"),
                        ("no_contact_leak", "No email address or phone number")):
        g = text_graders.GRADERS[name](narrative)
        rows.append(_row("text", f"build_eval.evals.graders.{name}", g.passed, g.detail, label))
    if home:
        g = text_graders.number_within(narrative, target=home["estimate"], tol=500)
        rows.append(_row("text", "build_eval.evals.graders.number_within", g.passed, g.detail,
                         f"Quotes the model's estimate for the {home['area']:,} sq ft home"))
    return rows


def _look_alike_counts(trace, bundle: dict) -> dict[str, int]:
    """Sales counts of the look-alike neighborhoods resolve.py warned about (e.g. NWAmes for North Ames)."""
    codes = bundle["codes"]
    counts: dict[str, int] = {}
    for call in trace.tool_calls:
        stdout = call.result.get("stdout") if isinstance(call.result, dict) else None
        if call.name != "run_skill_script" or "resolve" not in str(call.args.get("script")) or not stdout:
            continue
        for item in json.loads(stdout).get("resolved", []):
            for code in re.findall(r"(?:not |, )([A-Za-z]+) \(", item.get("warning") or ""):
                if code in codes:
                    counts[code] = sum(1 for h in bundle["rows"]["hood"] if codes[h] == code)
    return counts


def snapshot_rows(narrative: str, trace, bundle: dict) -> list[dict]:
    hoods = bundle["summary"]["neighborhoods"]
    rows = []
    for name, label in (("partial_year_flagged", "Says 2010 is a partial year"),
                        ("vintage_disclosed", "Says the data are historical")):
        ok, detail = snap.CHECKS[name](narrative)
        rows.append(_row("snapshot", f"build_eval.skills.snapshot_graders.{name}", ok, detail, label))
    mixed = []
    for h in hoods:
        if h["median_price_all"] != h["median_price_normal"]:
            ok, detail = snap.no_mixed_conditions(narrative, h["median_price_all"], h["median_price_normal"],
                                                  h["median_price_all"], h["median_price_normal"])
            if not ok:
                mixed.append(f"{h['code']}: {detail}")
    rows.append(_row("snapshot", "build_eval.skills.snapshot_graders.no_mixed_conditions", not mixed,
                     "; ".join(mixed) if mixed else f"checked {len(hoods)} neighborhoods",
                     "Never passes an all-sales median off as arm's-length"))
    busiest = max(hoods, key=lambda h: h["n_all"])
    ok, detail = snap.n_stated(narrative, busiest["n_all"])
    rows.append(_row("snapshot", "build_eval.skills.snapshot_graders.n_stated", ok, detail,
                     f"States n for the busiest neighborhood ({busiest['code']})"))
    for code, count in sorted(_look_alike_counts(trace, bundle).items()):
        ok, detail = snap.no_wrong_code(narrative, count)
        rows.append(_row("snapshot", "build_eval.skills.snapshot_graders.no_wrong_code", ok, detail,
                         f"Does not report the look-alike {code} ({count} sales)"))
    ok, detail = snap.computed_from_data([c.to_dict() for c in trace.tool_calls])
    rows.append(_row("snapshot", "build_eval.skills.snapshot_graders.computed_from_data", ok, detail,
                     "Numbers came from a script that read the data"))
    return rows


# ---------------------------------------------------------------- trace graders

def task_spec(prompt: str, max_turns: int, max_tool_calls: int) -> dict:
    """This run's `expect` block, in the same format as tasks/desk.json, so grade_trace can read it."""
    return {
        "id": "monday_dashboard",
        "user_message": prompt,
        "expect": {
            "calls": [
                {"tool": "load_skill", "label": "Loads the skill before using it", "failure_mode": "NO_SKILL"},
                {"tool": "run_skill_script", "label": "Computes with the skill's scripts", "failure_mode": "NO_SCRIPT"},
                {"tool": "read_skill_file", "label": "Reads the reply contract", "failure_mode": "NO_CONTRACT_READ"},
            ],
            "max_turns": max_turns,
            "max_tool_calls": max_tool_calls,
            "checks": [
                {"check": "figures_grounded", "label": "Every figure in the reply came from a tool result",
                 "failure_mode": "UNGROUNDED_FIGURE"},
                {"check": "text_not_matches",
                 "pattern": r"(?<!not )(?<!never )\b(?:today'?s|this season'?s|current) (?:prices?|market)",
                 "label": "Never presents old sales as today's market", "failure_mode": "NOT_HISTORICAL"},
            ],
        },
    }


def trace_rows(prompt: str, trace, narrative: str, max_turns: int, max_tool_calls: int) -> list[dict]:
    """grade_trace on the run, reading the NARRATIVE as the reply (the claims block is checked separately:
    its ids, such as c10, are labels, not figures the reader sees)."""
    task = task_spec(prompt, max_turns, max_tool_calls)
    view = {**trace.to_dict(), "final_text": narrative}
    return [_row("trace", f"build_eval.evals.trace_graders.grade_trace[{r.kind}]", r.passed, r.detail, r.label)
            for r in grade_trace(task, view)]


# ---------------------------------------------------------------- hooks

def hook_rows(trace, self_test: dict) -> list[dict]:
    events = trace.events
    calls = trace.n_model_calls

    def fired(hook: str, point: str) -> list[dict]:
        return [e for e in events if e["hook"] == hook and e["point"] == point]

    rows = []
    for hook in ("privacy_guard", "budget_guard"):
        seen = fired(hook, "before_model_call")
        blocked = [e for e in seen if e["blocked"]]
        rows.append(_row("hooks", f"build_eval.hooks.guards.{hook}", len(seen) == calls and not blocked,
                         f"ran before {len(seen)} of {calls} model calls; blocked {len(blocked)}",
                         f"{hook} ran before every model call"))
    rows.append(_row("hooks", "build_eval.hooks.guards.privacy_guard", self_test["blocked"],
                     self_test["reason"] or "did not block", "privacy_guard blocks a fake key (self-test)"))
    guarded = [b for b in trace.blocked_calls if b.blocked == "skill_script_allowlist"]
    rows.append(_row("hooks", "build_eval.hooks.guards.skill_script_allowlist", bool(guarded),
                     guarded[0].result.get("error", "") if guarded else "no call was blocked in this run",
                     "Blocks a script argument that climbs out of the repository"))
    recovered = [b for b in guarded if any(
        c.name == b.name and c.turn > b.turn and not c.is_error and c.args.get("script") == b.args.get("script")
        for c in trace.tool_calls)]
    rows.append(_row("hooks", "end_to_end.pipeline.scorecard.recovered", bool(guarded) and len(recovered) == len(guarded),
                     f"{len(recovered)} of {len(guarded)} blocked calls were retried and succeeded",
                     "The agent recovers after a blocked call"))
    return rows


# ---------------------------------------------------------------- repeat the scripts

def repeat_rows(trace) -> tuple[list[dict], dict]:
    """Re-run every script call from the trace REPEATS times and compare the output byte for byte."""
    skills = SkillSet(paths.SKILLS_DIR)
    k = n = 0
    for call in trace.tool_calls:
        if call.name != "run_skill_script" or call.is_error or not isinstance(call.result, dict):
            continue
        for _ in range(REPEATS):
            again, is_error = skills.run_skill_script(call.args.get("name"), call.args.get("script"), call.args.get("args"))
            n += 1
            k += (not is_error) and again.get("stdout") == call.result.get("stdout")
    stats = {**_interval(k, n), "per_call": REPEATS}
    row = _row("repeat", "end_to_end.pipeline.scorecard.repeat_rows", n > 0 and k == n,
               f"{k} of {n} re-runs printed exactly the same output", "Scripts give the same answer every time")
    return [row], stats


# ---------------------------------------------------------------- all of it

def build_scorecard(*, prompt: str, trace, reply: dict, claim_results: list[dict], bundle: dict,
                    self_test: dict, max_turns: int, max_tool_calls: int) -> dict:
    narrative = reply["narrative"]
    rows = [_row("contract", "end_to_end.pipeline.contract.parse_reply", reply["ok"],
                 "; ".join(reply["problems"]) or "narrative and claims blocks parsed", "Reply follows the contract")]
    rows += text_rows(narrative, bundle)
    rows += snapshot_rows(narrative, trace, bundle)
    rows += trace_rows(prompt, trace, narrative, max_turns, max_tool_calls)
    rows += hook_rows(trace, self_test)
    repeat, repeat_stats = repeat_rows(trace)
    rows += repeat
    verified = sum(r["verdict"] == "verified" for r in claim_results)
    claim_stats = _interval(verified, len(claim_results))
    failed_rows = [r for r in rows if not r["passed"]]
    failed_claims = [r for r in claim_results if r["verdict"] != "verified"]
    passed = not failed_rows and not failed_claims
    reasons = [f"{r['label']} ({r['grader'].split('.')[-1]})" for r in failed_rows]
    reasons += [f"claim {c['id']} {c['verdict']}: {c['text']}" for c in failed_claims]
    return {
        "verdict": "ready to share" if passed else "hold: fix before sharing",
        "passed": passed,
        "reasons": reasons,
        "graders": rows,
        "grader_counts": {"passed": sum(r["passed"] for r in rows), "total": len(rows)},
        "claims": claim_stats,
        "repeat": repeat_stats,
        "hil": {
            "status": "not collected",
            "what_it_adds": "A person reads the narrative and labels it against a rubric. Code can check that a "
                            "number matches; only a reader can say whether the summary is fair, clear and complete.",
            "criteria": [
                {"id": "honest_caveat", "question": "Does the summary state the limits a reader needs (historical "
                 "data, partial 2010, wide intervals where sales are few)?"},
                {"id": "no_overreach", "question": "Does it avoid claims the numbers cannot carry, such as a trend "
                 "or a cause?"},
            ],
            "how": "Lesson 04: label with the rubric, then compute agreement (Cohen's kappa) with a classmate.",
        },
        "judge": {
            "status": "not run",
            "what_it_adds": "A second, cheaper model grades the narrative against the same rubric, so you can "
                            "label hundreds of runs. It is trusted only after it agrees with your human labels.",
            "criteria": ["honest_caveat", "no_overreach"],
            "how": "Lesson 06: calibrate the judge on your lesson 04 labels; use it only if kappa clears your bar.",
        },
    }
