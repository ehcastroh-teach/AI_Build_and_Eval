"""The four homework notebooks of prompting, code graders, agents and human labels, checked against homework-notebook-spec.

WHY: a homework is a worksheet. If a question has no named variable, an expected-output image is missing, or the notebook
carries a lesson's furniture (a rule, a Sources cell), the student cannot tell what to do. These tests read the notebook
files and check the structure the spec asks for. They run no notebook; scripts/run_all_notebooks.py does that.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from build_eval.config import REPO_ROOT

HOMEWORKS = {
    "prompting_with_gemini_homework": "01_prompting_with_gemini",
    "code_graders_and_small_samples_homework": "02_code_graders_and_small_samples",
    "agents_tool_loop_homework": "03_agents_tool_loop",
    "human_labels_and_agreement_homework": "04_human_labels_and_agreement",
}
PREFIX = {"prompting_with_gemini_homework": "hw01", "code_graders_and_small_samples_homework": "hw02",
          "agents_tool_loop_homework": "hw03", "human_labels_and_agreement_homework": "hw04"}
FALLBACK_TITLE = {
    "04_human_labels_and_agreement": "HUMAN LABELS AND AGREEMENT",
}
DASHES = (chr(0x2013), chr(0x2014))
HOST_PATHS = ("/" + "home/", "/" + "tmp/", "C:" + chr(92))  # built from pieces so this file holds no host path itself


def cells(stem: str) -> list[dict]:
    path = REPO_ROOT / f"{stem}.ipynb"
    if not path.is_file():
        pytest.skip(f"{stem}.ipynb is not written yet")
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def source(cell: dict) -> str:
    return "".join(cell["source"])


def lesson_title(lesson: str) -> str | None:
    """The `#` title of the paired lesson (None when the lesson notebook is not in the repo yet)."""
    path = REPO_ROOT / f"{lesson}.ipynb"
    if not path.is_file():
        return FALLBACK_TITLE.get(lesson)
    first = source(json.loads(path.read_text(encoding="utf-8"))["cells"][0])
    return next(line[2:].strip() for line in first.splitlines() if line.startswith("# "))


QUESTION = re.compile(r"^\*\*Q(\d+)([a-z])\) .*\*\*$", re.DOTALL)


def questions(stem: str) -> list[tuple[int, dict, dict]]:
    """(index, question cell, the code cell after it) for every question cell."""
    cs = cells(stem)
    out = []
    for i, cell in enumerate(cs):
        if cell["cell_type"] == "markdown" and source(cell).startswith("**Q"):
            out.append((i, cell, cs[i + 1]))
    return out


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_the_title_equals_the_paired_lesson_exactly(stem):
    first = source(cells(stem)[0])
    title = next(line for line in first.splitlines() if line.startswith("# "))[2:].strip()
    expected = lesson_title(HOMEWORKS[stem])
    assert expected and title == expected, f"{stem}: title {title!r} is not the lesson title {expected!r}"


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_the_title_cell_has_a_numbered_summary_with_matching_anchors(stem):
    cs = cells(stem)
    first = source(cs[0])
    assert "***Summary***" in first and "<hr" not in first and "<img" not in first
    links = re.findall(r"^\d+\. \[[^\]]+\]\(#([\w-]+)\)$", first, flags=re.MULTILINE)
    anchors = [m for c in cs[1:] if c["cell_type"] == "markdown" for m in re.findall(r"<a id='([\w-]+)'></a>", source(c))]
    assert links and links == anchors, f"{stem}: TOC links {links} do not match section anchors {anchors}"


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_sections_start_with_a_triple_asterisk_and_a_numbered_header(stem):
    sections = [source(c) for c in cells(stem) if c["cell_type"] == "markdown" and "<a id='" in source(c)]
    assert len(sections) >= 5, "expected one section per lesson Part plus the Greenhouse transfer"
    for n, text in enumerate(sections, 1):
        lines = text.splitlines()
        assert lines[0] == "***" and re.fullmatch(rf"## {n}\. .+", lines[2]), f"section {n} header is {lines[:3]}"
    assert "greenhouse" in sections[-1].lower(), "the last section is the Greenhouse transfer"


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_every_question_names_its_variable_shows_an_image_and_has_one_code_cell(stem):
    qs = questions(stem)
    assert len(qs) >= 12
    for _, q, code in qs:
        text = source(q)
        assert QUESTION.match(text.split("\n\n")[0] + ""), text[:80]
        first_block = text.split("\n\nExpected output:")[0]
        assert re.search(r"`[A-Za-z_][A-Za-z0-9_]*`", first_block), f"no variable named in: {first_block[:90]}"
        assert "*Hint:*" in text and re.search(r"\]\(https://[^)]+\)", text.split("*Hint:*")[1]), f"hint without a link in: {text[:60]}"
        assert code["cell_type"] == "code" and "### YOUR CODE HERE ###" in source(code), f"no placeholder cell after {text[:40]}"
        assert re.search(r"^\s*(?:\w+ = \.\.\.|\w+ = None)", source(code), flags=re.MULTILINE), f"no ... placeholder after {text[:40]}"


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_expected_images_are_named_by_the_question_and_exist(stem):
    for _, q, _ in questions(stem):
        text = source(q)
        match = re.match(r"\*\*Q(\d+[a-z])\)", text)
        qid = match.group(1)
        wanted = f"assets/{PREFIX[stem]}_q{qid}_expected.png"
        assert f'<img src="{wanted}" width=' in text, f"{stem} Q{qid} should point at {wanted}"
        assert (REPO_ROOT / wanted).is_file(), f"{wanted} is missing: run scripts/make_expected_outputs.py"


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_answer_cells_follow_a_question_with_code(stem):
    cs = cells(stem)
    for i, cell in enumerate(cs):
        if cell["cell_type"] == "markdown" and source(cell).strip() == "*ANSWER HERE*":
            assert cs[i - 1]["cell_type"] == "code" and "### YOUR CODE HERE ###" in source(cs[i - 1])
    assert any(source(c).strip() == "*ANSWER HERE*" for c in cs), "interpretation questions need answer cells"


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_no_lesson_furniture_and_no_solutions(stem):
    cs = cells(stem)
    text = "\n".join(source(c) for c in cs)
    assert "<hr" not in text and "Sources Consulted" not in text
    assert not any(d in text for d in DASHES)
    assert "scripts/expected" not in text and "hw_a" not in text and "make_expected_outputs" not in text
    last = cs[-1]
    assert (last["cell_type"] == "markdown" and source(last).strip() == "*ANSWER HERE*") or last["cell_type"] == "code"
    assert "google.genai" not in text and "!pip" not in text


@pytest.mark.parametrize("stem", HOMEWORKS)
def test_the_notebook_holds_no_outputs_and_no_host_paths(stem):
    for cell in cells(stem):
        if cell["cell_type"] == "code":
            assert not cell.get("outputs") and cell.get("execution_count") is None
            code = source(cell)
            assert not any(bad in code for bad in HOST_PATHS)  # a host path would break the notebook on another machine
            assert "shell=True" not in code and not re.search(r"^\s*[!%]", code, flags=re.MULTILINE)
