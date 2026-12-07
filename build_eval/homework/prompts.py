"""Prompting homework: build the request for one question, read the reply, grade it.

WHY: the Reggie lesson has one helper (build_eval.prompting.contracts.build_messages) that turns "prompt version
plus one question" into a request. The homework scenarios need the same, for their own prompt files:

    prompts/corkscrew/v0.txt, v1.txt, v2.txt     Cork, the wine assistant (v2 asks for Answer and Source lines)
    prompts/greenhouse/v0.txt, v1.txt            Sprout, the plant assistant (v1 asks for Answer and Source lines)

A recording is replayed only when the request is exactly the one recorded, so everyone builds it with
`build_messages` and gets the same text and the same hash.

OUTPUT CONTRACT. The last version of each scenario asks for two lines:

    Answer: one or two sentences for the customer.
    Source: the data line used, or "none".

`extract_answer` takes that apart. It never raises: a reply that broke the contract is still graded on the best
text we have, and `ok` says plainly that the request was not honored (the contract is a request, the parser is the
guarantee). The earlier versions ask for no format, so their whole text is the answer.

Standard library plus the course's own graders. No model, no network.
"""
from __future__ import annotations

import re
from pathlib import Path

from build_eval.config import path as repo_path
from build_eval.data.tasks import load_tasks
from build_eval.evals.graders import Grade, grade_text
from build_eval.prompting.templates import render_text

VERSIONS: dict[str, tuple[str, ...]] = {"corkscrew": ("v0", "v1", "v2"), "greenhouse": ("v0", "v1")}
# The version that asks for Answer and Source lines (earlier versions ask for no format).
CONTRACT_VERSION: dict[str, str] = {"corkscrew": "v2", "greenhouse": "v1"}

_ANSWER = re.compile(r"^\s*Answer:\s*(.*?)(?=^\s*Source:|\Z)", re.IGNORECASE | re.DOTALL | re.MULTILINE)
_SOURCE = re.compile(r"^\s*Source:\s*(.*)$", re.IGNORECASE | re.MULTILINE)


def _check(scenario: str, version: str | None = None) -> None:
    if scenario not in VERSIONS:
        raise ValueError(f"unknown scenario {scenario!r}; choose corkscrew or greenhouse")
    if version is not None and version not in VERSIONS[scenario]:
        raise ValueError(f"unknown prompt version {version!r} for {scenario}; choose one of {', '.join(VERSIONS[scenario])}")


def prompt_path(scenario: str, version: str) -> Path:
    """The prompt file for one version, e.g. prompts/corkscrew/v1.txt."""
    _check(scenario, version)
    return repo_path("prompts", scenario, f"{version}.txt")


def tasks_for(scenario: str) -> dict[str, dict]:
    """The prompting tasks of a scenario by id (c1 to c6 for corkscrew, g1 to g3 for greenhouse)."""
    _check(scenario)
    return {t["id"]: t for t in load_tasks(scenario)}


def build_messages(scenario: str, version: str, task: dict) -> dict:
    """The request pieces for one question: `{"system": "", "history": [one user message]}`.

    `task` is one entry of `tasks_for(scenario)`. Its `context` (the customer record) fills {{customer_context}}
    as indented JSON and its `user_message` fills {{user_message}}. As with Reggie, the whole prompt is one tagged
    user message and the system string is empty.
    """
    text = prompt_path(scenario, version).read_text(encoding="utf-8")
    prompt = render_text(text, customer_context=task["context"], user_message=task["user_message"])
    return {"system": "", "history": [{"role": "user", "text": prompt}]}


def format_answer(answer: str, source: str) -> str:
    """Write a reply in the two-line contract shape (the inverse of extract_answer). Used to build recordings."""
    return f"Answer: {answer}\nSource: {source}"


def extract_answer(text: str, *, contract: bool = True) -> dict:
    """Take a reply apart: `{"answer", "source", "ok", "error"}`.

    contract=False (the versions that ask for no format): the whole text is the answer and `ok` is True when it
    is not empty. contract=True: the answer is the text after "Answer:" up to a "Source:" line, and `ok` is True
    only when both lines are there. When the contract is broken, `answer` is the best fallback (the text after
    "Answer:" if there is one, otherwise the whole text) and `error` is one plain sentence.
    """
    raw = (text or "").strip()
    if not raw:
        return {"answer": "", "source": None, "ok": False, "error": "the model returned no text"}
    if not contract:
        return {"answer": raw, "source": None, "ok": True, "error": None}
    found = _ANSWER.search(raw)
    source = _SOURCE.search(raw)
    if found is None:
        return {"answer": raw, "source": None, "ok": False, "error": "no Answer: line found, so the whole text was used"}
    answer = found.group(1).strip()
    if source is None:
        return {"answer": answer, "source": None, "ok": False, "error": "no Source: line found"}
    return {"answer": answer, "source": source.group(1).strip(), "ok": True, "error": None}


def has_contract(scenario: str, version: str) -> bool:
    """True for the version that asks for Answer and Source lines."""
    _check(scenario, version)
    return version == CONTRACT_VERSION[scenario]


def reply_for_grading(scenario: str, version: str, text: str) -> str:
    """The text the graders read: the Answer part for the contract version, the whole text for the others."""
    return extract_answer(text, contract=has_contract(scenario, version))["answer"]


def grade_reply(scenario: str, version: str, task: dict, text: str) -> list[Grade]:
    """Run the task's graders (tasks/<scenario>.json) on the reply the customer would read."""
    return grade_text(reply_for_grading(scenario, version, text), task["graders"])
