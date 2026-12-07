"""The expected-output images of the four later homeworks (skills, judge, hooks, capstone).

Checks that every image a notebook points at exists in assets/, that every one has a renderer in
scripts/expected/hw_b.py, that two renders give the same bytes, and that the notebooks keep the worksheet shape
(one code cell per question, a numbered table of contents whose anchors exist, no horizontal rules).
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

from build_eval.config import REPO_ROOT

SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from expected import hw_b  # noqa: E402
from expected.common import same_image, save_figure  # noqa: E402

NOTEBOOKS = {
    "hw05": "skills_as_folders_homework",
    "hw06": "llm_judge_calibration_homework",
    "hw07": "hooks_and_guardrails_homework",
    "hw08": "eval_suite_capstone_homework",
}
IMAGE_RE = re.compile(r"assets/([A-Za-z0-9_]+_expected\.png)")


def cells(stem: str) -> list[dict]:
    doc = json.loads((REPO_ROOT / f"{stem}.ipynb").read_text(encoding="utf-8"))
    return doc["cells"]


def source(cell: dict) -> str:
    return "".join(cell["source"])


def referenced(stem: str) -> set[str]:
    return set(IMAGE_RE.findall("\n".join(source(c) for c in cells(stem) if c["cell_type"] == "markdown")))


def test_every_stem_has_a_homework_prefix_and_is_unique():
    assert hw_b.RENDERERS
    for stem in hw_b.RENDERERS:
        assert stem.split("_")[0] in NOTEBOOKS, stem


@pytest.mark.parametrize("prefix,stem", sorted(NOTEBOOKS.items()))
def test_referenced_images_exist_and_have_a_renderer(prefix, stem):
    names = referenced(stem)
    assert names, f"{stem} points at no expected images"
    for name in names:
        assert name.startswith(prefix + "_"), f"{name} in {stem} does not carry the prefix {prefix}_"
        assert (REPO_ROOT / "assets" / name).is_file(), f"assets/{name} is missing: run scripts/make_expected_outputs.py"
        assert name[: -len("_expected.png")] in hw_b.RENDERERS, f"{name} has no renderer in scripts/expected/hw_b.py"


@pytest.mark.parametrize("prefix,stem", sorted(NOTEBOOKS.items()))
def test_every_renderer_is_used_by_a_notebook_or_is_a_companion(prefix, stem):
    names = {n[: -len("_expected.png")] for n in referenced(stem)}
    for renderer in (s for s in hw_b.RENDERERS if s.startswith(prefix + "_")):
        # A companion image (suffix _table) is drawn for questions that ask for a table and a figure.
        assert renderer in names or renderer.endswith("_table"), f"{renderer} is never shown in {stem}"


def test_rendering_twice_gives_the_same_bytes():
    with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
        for stem, func in hw_b.RENDERERS.items():
            first = save_figure(func(), Path(one) / f"{stem}_expected.png").read_bytes()
            second = save_figure(func(), Path(two) / f"{stem}_expected.png").read_bytes()
            assert first == second, f"{stem} is not byte-stable"


def test_images_in_assets_are_current():
    with tempfile.TemporaryDirectory() as tmp:
        for stem, func in hw_b.RENDERERS.items():
            fresh = save_figure(func(), Path(tmp) / f"{stem}_expected.png").read_bytes()
            on_disk = REPO_ROOT / "assets" / f"{stem}_expected.png"
            assert on_disk.is_file() and same_image(on_disk.read_bytes(), fresh), f"{stem} is out of date: re-run scripts/make_expected_outputs.py"


@pytest.mark.parametrize("stem", sorted(NOTEBOOKS.values()))
def test_worksheet_shape(stem):
    body = cells(stem)
    first = source(body[0])
    assert first.startswith("# "), "the title cell starts with a # title"
    assert "<hr" not in "\n".join(source(c) for c in body), "no styled hr in a homework"
    anchors = set(re.findall(r"<a id='([^']+)'></a>", "\n".join(source(c) for c in body)))
    toc = re.findall(r"^\d+\. \[[^\]]+\]\(#([^)]+)\)$", first, flags=re.M)
    assert toc, "numbered table of contents"
    assert set(toc) <= anchors, "every TOC link has its anchor"
    for index, cell in enumerate(body):
        text = source(cell)
        if cell["cell_type"] == "markdown" and re.match(r"\*\*Q\d+ [a-z]\)", text):
            assert "Expected output:" in text and "*Hint:*" in text, text[:40]
            assert "https://" in text.split("*Hint:*", 1)[1], f"{text[:20]}: the hint links to no official documentation"
            statement = text.split("Expected output:", 1)[0]
            assert re.search(r"`[a-z_][a-z0-9_]*`", statement), f"{text[:20]} does not name the variable to store"
            nxt = body[index + 1]
            assert nxt["cell_type"] == "code" and "### YOUR CODE HERE ###" in source(nxt), f"{text[:20]} needs one code cell"
            assert body[index + 2]["cell_type"] != "code", f"{text[:20]} is split across two code cells"


@pytest.mark.parametrize("stem", sorted(NOTEBOOKS.values()))
def test_no_dashes_and_no_shell_escapes(stem):
    body = cells(stem)
    text = "\n".join(source(c) for c in body)
    assert chr(0x2014) not in text and chr(0x2013) not in text
    for cell in body:
        if cell["cell_type"] == "code":
            for line in source(cell).splitlines():
                assert not line.lstrip().startswith(("!", "%")), line
