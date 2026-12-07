"""The expected-output images of the homework notebooks (scripts/make_expected_outputs.py and scripts/expected/).

WHY: a homework question points at assets/<stem>_expected.png. If the picture is missing, or is not the one the
solution makes, the student compares their answer with the wrong thing. These tests check that every registered
renderer works, that two runs write the same bytes, that no module is registered twice, and that every image a
homework notebook points at exists (and every image of the hw_a module is used by a notebook).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from build_eval.config import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "make_expected_outputs.py"
ASSETS = REPO_ROOT / "assets"
HOMEWORKS_A = (
    "prompting_with_gemini_homework",
    "code_graders_and_small_samples_homework",
    "agents_tool_loop_homework",
    "human_labels_and_agreement_homework",
)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def maker():
    spec = importlib.util.spec_from_file_location("make_expected_outputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_expected_outputs"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def renderers(maker):
    return maker.collect()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def referenced(stem: str) -> list[str]:
    """Image file names a homework notebook points at (empty when the notebook is not written yet)."""
    notebook = REPO_ROOT / f"{stem}.ipynb"
    if not notebook.is_file():
        return []
    doc = json.loads(notebook.read_text(encoding="utf-8"))
    text = "\n".join("".join(cell.get("source", [])) for cell in doc["cells"])
    return sorted(set(re.findall(r"assets/([A-Za-z0-9_]+_expected\.png)", text, flags=re.IGNORECASE)))


def test_the_registry_loads_and_has_images(renderers):
    assert renderers, "no renderer is registered"
    assert all(callable(f) for f in renderers.values())


def test_stems_are_unique_and_follow_the_pattern(renderers):
    assert len(set(renderers)) == len(renderers)
    for stem in renderers:
        assert re.fullmatch(r"hw\d\d_q\d[a-z]?", stem) or re.fullmatch(r"[a-z0-9_]+", stem), stem


def test_a_second_module_with_the_same_stem_is_refused(maker, monkeypatch):
    import types

    fake = types.ModuleType("expected.hw_clash")
    first = next(iter(maker.collect()))
    fake.RENDERERS = {first: lambda: None}
    monkeypatch.setitem(sys.modules, "expected.hw_clash", fake)
    with pytest.raises(maker.RegistryError):
        maker.collect(("hw_a", "hw_clash"))


def test_every_image_renders_to_a_png(maker, renderers):
    with tempfile.TemporaryDirectory() as tmp:
        written = maker.render_all(Path(tmp), renderers=renderers)
        assert set(written) == set(renderers)
        for file in written.values():
            data = file.read_bytes()
            assert data.startswith(PNG_MAGIC) and len(data) > 2000, file.name


def test_two_runs_write_identical_bytes(maker, renderers):
    with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
        a = maker.render_all(Path(one), renderers=renderers)
        b = maker.render_all(Path(two), renderers=renderers)
        assert {s: sha(f) for s, f in a.items()} == {s: sha(f) for s, f in b.items()}


def test_the_png_holds_no_timestamp_or_software_tag(maker, renderers):
    with tempfile.TemporaryDirectory() as tmp:
        for file in maker.render_all(Path(tmp), renderers=renderers).values():
            raw = file.read_bytes()
            assert b"Software" not in raw and b"tIME" not in raw and b"Creation Time" not in raw, file.name


def test_the_committed_images_are_what_the_solutions_draw(maker, renderers):
    with tempfile.TemporaryDirectory() as tmp:
        for stem, file in maker.render_all(Path(tmp), renderers=renderers).items():
            committed = ASSETS / maker.image_name(stem)
            assert committed.is_file(), f"assets/{committed.name} is missing: run scripts/make_expected_outputs.py"
            assert maker.same_image(committed.read_bytes(), file.read_bytes()), f"assets/{committed.name} is out of date"


@pytest.mark.parametrize("stem", HOMEWORKS_A)
def test_every_image_a_homework_points_at_exists_and_is_registered(stem, maker, renderers):
    names = referenced(stem)
    if not names:
        pytest.skip(f"{stem}.ipynb is not written yet or has no expected-output image")
    registered = {maker.image_name(s) for s in renderers}
    for name in names:
        assert (ASSETS / name).is_file(), f"{stem} points at assets/{name}, which does not exist"
        assert name in registered, f"{stem} points at assets/{name}, but no renderer makes it"


def test_every_registered_image_is_used_by_a_homework(maker, renderers):
    used = {name for stem in HOMEWORKS_A for name in referenced(stem)}
    if not used:
        pytest.skip("no homework notebook is written yet")
    unused = [maker.image_name(s) for s in renderers if s.startswith(("hw01", "hw02", "hw03", "hw04")) and maker.image_name(s) not in used]
    assert not unused, f"images no homework points at: {unused}"


def test_the_script_runs_from_the_command_line():
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run([sys.executable, str(SCRIPT), "--out", tmp], capture_output=True, text=True, encoding="utf-8", check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "=== Verdict ===" in result.stdout and "PASS" in result.stdout
        assert any(Path(tmp).glob("*_expected.png"))


def test_list_and_help_work():
    listing = subprocess.run([sys.executable, str(SCRIPT), "--list"], capture_output=True, text=True, encoding="utf-8", check=False)
    assert listing.returncode == 0 and "_expected.png" in listing.stdout
    helped = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, encoding="utf-8", check=False)
    assert helped.returncode == 0 and "--only" in helped.stdout


def test_check_mode_reports_an_out_of_date_image(maker, renderers):
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run([sys.executable, str(SCRIPT), "--check", "--out", tmp], capture_output=True, text=True, encoding="utf-8", check=False)
        assert result.returncode == 1 and "NEEDS ATTENTION" in result.stdout


def _png(pixels, level):
    import io

    from PIL import Image

    image = Image.new("RGB", (40, 40), "white")
    for xy in pixels:
        image.putpixel(xy, (10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=level)
    return buffer.getvalue()


def test_same_image_ignores_the_compressor_but_not_a_single_pixel(maker):
    """The PNG bytes differ by platform (zlib vs zlib-ng); the pixels must still match exactly."""
    plain, packed = _png([(3, 4)], 0), _png([(3, 4)], 9)
    assert plain != packed  # the premise: same picture, different file bytes
    assert maker.same_image(plain, packed)
    assert not maker.same_image(plain, _png([(3, 5)], 0))  # one pixel moved
    assert not maker.same_image(plain, _png([], 0))  # one pixel missing
