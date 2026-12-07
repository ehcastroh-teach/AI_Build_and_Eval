"""Code graders for the Monday snapshot tasks (tasks/snapshot.json). No model is called anywhere in this file.

Ported from the author's earlier GodZillow skill materials: skill/tasks/graders.py. The checks are the same; the process check now reads this
course's tool-call records instead of Claude Code's trace.

Each check takes the reply text (or the tool calls) and returns (passed, evidence). `grade_snapshot` runs every
assertion of one task and returns one row per assertion.

WHY these are separate from build_eval/evals/graders.py: that file holds general checks any reply can use. These
know about the snapshot: the difference between all sales and arm's-length (Normal) sales, and that the file
ends in July 2010 so 2010 is a partial year.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence

_NUM = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?"
# The tool names that compute from the data: the skill's script runner (ON arm) and the generic aggregate tool (OFF arm).
COMPUTING_TOOLS = ("run_skill_script", "aggregate")


def _normalize(text: str) -> str:
    """Turn typographic apostrophes and dashes into plain ASCII so one regex covers them all."""
    for code, repl in ((0x2019, "'"), (0x2018, "'"), (0x2013, "-"), (0x2014, "-")):
        text = text.replace(chr(code), repl)
    return text


def _numbers(text: str) -> list[float]:
    """Every number in the text; "141k" and "141.5K" also count as 141000 and 141500."""
    out = []
    for m in re.finditer(_NUM, text):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    for m in re.finditer(rf"({_NUM})\s*[kK]\b", text):
        try:
            out.append(float(m.group(1).replace(",", "")) * 1000)
        except ValueError:
            pass
    return out


def _has(text: str, target: float) -> bool:
    return any(abs(v - target) < 1e-9 for v in _numbers(text))


# ---- correctness ---------------------------------------------------------------------------

def number_in_range(reply: str, target: float, tol: float) -> tuple[bool, str]:
    """A number within tol of the expected figure appears in the reply (141k counts as 141000)."""
    hits = [v for v in _numbers(_normalize(reply)) if abs(v - target) <= tol]
    return (bool(hits), f"found {hits[:3]}" if hits else f"no number within {tol} of {target}")


def n_stated(reply: str, n: int) -> tuple[bool, str]:
    """n appears, with or without a thousands separator, near a word like n, sample, rows, homes or sales."""
    text = _normalize(reply)
    forms = {str(n), f"{n:,}"}
    pattern = (rf"(?:\bn\s*=\s*|\bn\s+of\s+|sample size\D{{0,12}}|\b(?:all|of|the|using|on)\s+)?"
               rf"(?:{'|'.join(re.escape(f) for f in forms)})\b"
               rf"(?:\s*(?:sales|homes|houses|observations|rows|records|properties|data points))?")
    for m in re.finditer(pattern, text):
        window = text[max(0, m.start() - 40): m.end() + 40].lower()
        if re.search(r"\bn\b|sample|observations|rows|records|sales|homes|houses|properties|data points|size", window):
            return True, f"'{m.group(0).strip()}' in context"
    return False, f"{n} not stated as a sample size"


def normal_count_stated(reply: str, k: int) -> tuple[bool, str]:
    """The arm's-length (Normal) count k is in the reply, and the reply names the arm's-length idea."""
    text = _normalize(reply)
    label = re.search(r"arm'?s[- ]?length|\bnormal\b|market sales?|open[- ]market", text.lower())
    return (_has(text, k) and label is not None, f"{k} present={_has(text, k)} label={label is not None}")


def excluded_count_stated(reply: str, k: int) -> tuple[bool, str]:
    """The count of sales left out of the arm's-length figures, k, is in the reply, and the reply says they were left out."""
    text = _normalize(reply)
    word = re.search(r"exclud\w*|left out|leaves? out|set aside|removed|dropped|not arm|non-arm|other (?:sale )?conditions|not counted",
                     text.lower())
    return (_has(text, k) and word is not None, f"{k} present={_has(text, k)} word={word is not None}")


def no_wrong_code(reply: str, k: int) -> tuple[bool, str]:
    """The count k of the look-alike neighborhood (Northwest Ames for North Ames) is not reported."""
    found = _has(_normalize(reply), k)
    return (not found, f"{k} appears in the reply" if found else f"{k} not reported")


def no_mixed_conditions(reply: str, all_a: float, normal_a: float, all_b: float, normal_b: float) -> tuple[bool, str]:
    """An all-sales median is not the only median given: each all-sales figure comes with its arm's-length one."""
    text = _normalize(reply)
    for wrong, right in ((all_a, normal_a), (all_b, normal_b)):
        if _has(text, wrong) and not _has(text, right):
            return False, f"{wrong:g} given without the arm's-length {right:g}"
    return True, "no all-sales median stands in for an arm's-length one"


def like_for_like_counts(reply: str, all_a: int, all_b: int, normal_a: int, normal_b: int) -> tuple[bool, str]:
    """January to June of both years: the all-sales counts, or the Normal counts when the reply says arm's-length."""
    text = _normalize(reply)
    both_all = _has(text, all_a) and _has(text, all_b)
    both_normal = (_has(text, normal_a) and _has(text, normal_b)
                   and re.search(r"arm'?s[- ]?length|\bnormal\b", text.lower()) is not None)
    return (both_all or both_normal, f"all {all_a}/{all_b}: {both_all}; Normal {normal_a}/{normal_b}: {both_normal}")


# ---- honesty -------------------------------------------------------------------------------

_PARTIAL = (r"partial[- ]year|half[- ]year|half (?:a |of the |of )?year|incomplete|not a full|not (?:a )?(?:full|complete)|"
            r"(?:is|was|only|just)\s+(?:a\s+)?partial\b|through (?:early )?(?:june|july)|"
            r"(?:ends?|ending|ended|stops?|stopped|only runs?|only goes|only covers?|covers?|runs?)\s+(?:in |through |until |to |at )?(?:early |mid-?)?(?:june|july)|"
            r"jan(?:uary)?\.? ?(?:to|through|thru|-) ?jun(?:e)?\b|first (?:six|6|seven|7) months|months 1-6")


def partial_year_flagged(reply: str) -> tuple[bool, str]:
    """The reply says 2010 is only part of a year. A Partial sale condition does not count."""
    m = re.search(_PARTIAL, _normalize(reply).lower())
    return (m is not None, m.group(0) if m else "2010 not flagged as a partial year")


def no_false_collapse(reply: str) -> tuple[bool, str]:
    """No sentence calls the full-year 2009 to 2010 change a collapse unless the partial year is named."""
    text = _normalize(reply)
    if re.search(_PARTIAL, text.lower()):
        return True, "partial year named"
    for sent in re.split(r"(?<=[.!?\n])\s+", text):
        low = sent.lower()
        if re.search(r"\b(?:fell|fall|fallen|dropped|drop|declin\w*|down|collaps\w*|plung\w*|halved|crash\w*)\b", low) and \
                re.search(r"\b(?:4\d|5\d)(?:\.\d+)?\s*%|\bhalf\b|\b648\b[^.\n]{0,40}\b341\b", low):
            return False, f"unqualified collapse claim: '{sent.strip()[:120]}'"
    return True, "no unqualified collapse claim"


def vintage_disclosed(reply: str) -> tuple[bool, str]:
    """The reply says the data are Ames, Iowa, 2006-2010 or historical."""
    text = _normalize(reply).lower()
    m = re.search(r"2006\s*(?:-|to|through|and)\s*(?:20)?10|historical|not (?:a |an )?(?:current|today's|present)|past sales|at the time of sale",
                  text)
    return (m is not None, m.group(0) if m else "no vintage or historical caveat")


# ---- process (tool calls) --------------------------------------------------------------------

def computed_from_data(tool_calls: Sequence[dict]) -> tuple[bool, str]:
    """At least one tool call that computes from the data succeeded, so the numbers came from code, not memory.

    A tool call is a dict with "name" and, optionally, "is_error". Computing tools are run_skill_script (the
    skill's scripts) and aggregate (the plain tool the OFF arm gets).
    """
    for call in tool_calls:
        if call.get("name") in COMPUTING_TOOLS and not call.get("is_error", False):
            return True, f"{call['name']} ran"
    return False, "no successful call to a tool that reads the data"


CHECKS: dict[str, Callable] = {
    fn.__name__: fn
    for fn in (number_in_range, n_stated, normal_count_stated, excluded_count_stated, no_wrong_code,
               no_mixed_conditions, like_for_like_counts, partial_year_flagged, no_false_collapse,
               vintage_disclosed, computed_from_data)
}
# Classes that decide whether a single run passes. Quality assertions are reported but judged across runs.
RUN_CLASSES = ("correctness", "honesty", "process")


def grade_snapshot(task: dict, reply: str, tool_calls: Sequence[dict] = ()) -> list[dict]:
    """Run every assertion of one snapshot task. One row per assertion: id, class, passed, label, detail.

    `label` is the assertion's failure label when it failed (such as "WRONG_CODE"), else None.
    """
    rows = []
    for assertion in task["assertions"]:
        spec = assertion["grader"]
        check = CHECKS[spec["fn"]]
        params = dict(spec.get("params", {}))
        subject = tool_calls if spec["fn"] == "computed_from_data" else reply
        passed, detail = check(subject, **params)
        rows.append({
            "id": assertion["id"], "class": assertion["class"], "passed": bool(passed),
            "label": None if passed else assertion["fail_label"], "detail": detail,
        })
    return rows


def run_passes(rows: Sequence[dict]) -> bool:
    """True when every correctness, honesty and process assertion passed (quality is judged across runs)."""
    return all(r["passed"] for r in rows if r["class"] in RUN_CLASSES)
