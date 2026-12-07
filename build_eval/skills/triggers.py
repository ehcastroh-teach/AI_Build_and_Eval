"""Does a skill's description make the assistant load the skill? (notebook 05, Part 4)

WHY: a skill that never fires is dead weight, and one that fires on the wrong questions wastes a turn and
pushes the model toward the wrong script. The model decides from ONE sentence, the description, so the
description is what we test. One trigger run is one model call: the system prompt lists the skill with the
description under test, the user message is a query, and the run TRIGGERED when the reply is a call to
load_skill for that skill.

The unit of analysis is the QUERY (16 of them), not the 48 runs: the three runs of one query are the same
question asked again, so they are not independent. `query_outcomes` turns the runs into one yes/no per query
(did the majority of its trials fire?), and `trigger_matrix` counts those against what each query SHOULD do.

    system, history, tools = trigger_request(description_text, query_text)
    reply = client.generate(experiment=TRIGGER_EXPERIMENT, item_id="D3/Q01", trial=0, turn=0, model=..., system=system,
                            history=history, tools=tools)
    fired(reply.function_calls)
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from build_eval.prompting.templates import load_prompt
from build_eval.skills.loader import SkillSet, skill_tool_declarations
from build_eval.skills.runs import SKILL_NAME

TRIGGER_EXPERIMENT = "05_skills_as_folders/triggers"
TRIGGER_SYSTEM_FILE = "prompts/skills/triggers.txt"


def trigger_system(description: str) -> str:
    """The system prompt for one description: a short role line, then the skill list with this description."""
    skills = SkillSet()
    skills.skills = {name: dict(info, description=description) for name, info in skills.skills.items() if name == SKILL_NAME}
    return load_prompt(TRIGGER_SYSTEM_FILE) + "\n\n" + skills.system_block()


def trigger_request(description: str, query: str) -> tuple[str, list[dict], list[dict]]:
    """(system, history, tools) for one query under one description. Hash-stable: build it the same way every time."""
    return trigger_system(description), [{"role": "user", "text": query}], skill_tool_declarations()


def fired(function_calls: Iterable, skill: str = SKILL_NAME) -> bool:
    """True when the reply calls load_skill for `skill`. Accepts FunctionCall objects or plain dicts."""
    for item in function_calls:
        name = item["name"] if isinstance(item, dict) else item.name
        args = item["args"] if isinstance(item, dict) else item.args
        if name == "load_skill" and isinstance(args, dict) and args.get("name") == skill:
            return True
    return False


def query_outcomes(runs: Sequence[tuple[str, str, int, bool]]) -> dict[tuple[str, str], tuple[int, int, bool]]:
    """{(description, query): (fired runs, runs, fired by majority)} from (description, query, trial, fired) tuples."""
    counts: dict[tuple[str, str], list[int]] = {}
    for description, query, _trial, did_fire in runs:
        slot = counts.setdefault((description, query), [0, 0])
        slot[0] += int(did_fire)
        slot[1] += 1
    return {key: (k, n, 2 * k > n) for key, (k, n) in counts.items()}


def trigger_matrix(outcomes: dict[tuple[str, str], tuple[int, int, bool]], expected: dict[str, bool], description: str,
                   near_miss: set[str] | None = None) -> dict:
    """The query-level confusion matrix for one description.

    tp  should fire, did      fn  should fire, did not (a missed question)
    fp  should not, did       tn  should not, did not
    recall = tp / (tp + fn). precision = tp / (tp + fp). false_fire_rate_near_miss = share of near-miss queries that fired.
    A value is None when its denominator is 0.
    """
    tp = fp = fn = tn = 0
    near_fired = near_total = 0
    for (desc, query), (_k, _n, did) in outcomes.items():
        if desc != description:
            continue
        want = expected[query]
        tp += want and did
        fn += want and not did
        fp += (not want) and did
        tn += (not want) and not did
        if near_miss and query in near_miss:
            near_total += 1
            near_fired += int(did)

    def ratio(a: int, b: int) -> float | None:
        return a / b if b else None

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": tp + fp + fn + tn,
        "recall": ratio(tp, tp + fn), "precision": ratio(tp, tp + fp),
        "near_miss_fired": near_fired, "near_miss_n": near_total,
        "false_fire_rate_near_miss": ratio(near_fired, near_total),
    }
