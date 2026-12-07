"""The prompt renderer and the prompt files it reads."""
import pytest

from build_eval.config import path
from build_eval.prompting.templates import VERSIONS, load_prompt, prompt_path, render, render_text


def test_comments_are_dropped_with_their_line_break():
    assert render_text("{# note #}\nhello") == "hello"
    assert render_text("a {# inline #}b") == "a b"


def test_if_block_is_off_by_default_and_on_with_the_flag():
    text = "before\n\n{% if x %}\nSECRET\n{% endif %}\n\nafter"
    assert render_text(text) == "before\n\nafter"
    assert render_text(text, x=True) == "before\n\nSECRET\n\nafter"
    assert render_text(text, x=False) == "before\n\nafter"


def test_else_and_nesting():
    text = "{% if a %}\nA\n{% else %}\nNOT A\n{% endif %}\n{% if b %}\nB\n{% if c %}\nC\n{% endif %}\n{% endif %}"
    assert render_text(text) == "NOT A"
    assert render_text(text, a=True) == "A"
    assert render_text(text, b=True) == "NOT A\nB"
    assert render_text(text, b=True, c=True) == "NOT A\nB\nC"
    assert render_text(text, c=True) == "NOT A"  # c sits inside b, which is off


@pytest.mark.parametrize("bad", ["{% if x %}\nno end", "{% endif %}", "{% else %}"])
def test_broken_blocks_are_an_error(bad):
    with pytest.raises(ValueError):
        render_text(bad)


def test_placeholders_are_filled_or_left_alone():
    assert render_text("Hi {{name}}.", name="Ames") == "Hi Ames."
    assert render_text("Hi {{ name }}.") == "Hi {{ name }}."
    assert render_text("ctx: {{ctx}}", ctx={"a": 1}) == 'ctx: {\n  "a": 1\n}'


def test_every_reggie_version_renders_and_has_no_leftover_syntax():
    for version in VERSIONS:
        text = render(version)
        assert "{%" not in text and "{#" not in text, version
        assert "{{customer_context}}" in text and "{{user_message}}" in text, version
        assert text.startswith(("You are Reggie", "<role>")), version


def test_v0_mortgage_paragraph_is_a_switch():
    off, on = render("v0"), render("v0", mortgage_partner_enabled=True)
    assert "Kaiju Capital" not in off.replace("Rates by Kaiju Capital", "")
    assert "recommend our lending partner Kaiju Capital Home Loans" in on
    assert len(on) > len(off)
    assert "\n\n\n" not in off and "\n\n\n" not in on


def test_the_other_versions_have_no_switches():
    for version in VERSIONS[1:]:
        raw = prompt_path(version).read_text(encoding="utf-8")
        assert "{%" not in raw, version
        assert render(version) == render(version, mortgage_partner_enabled=True)


def test_context_and_message_fill_in():
    text = render("v5", customer_context={"buyer_id": "b_1"}, user_message="hello there")
    assert '"buyer_id": "b_1"' in text and "User: hello there" in text and "{{" not in text


def test_unknown_version_names_the_choices():
    with pytest.raises(ValueError, match="v0, v1, v2, v3, v4, v5"):
        render("v9")


def test_the_prompt_story_is_intact():
    """Spot checks that the versions still say what the lessons rely on."""
    v0, v1, v2, v3, v4, v5 = (render(v) for v in VERSIONS)
    assert all("Never give ranges" in v for v in (v0, v1, v2, v3)) and not any("Never give ranges" in v for v in (v4, v5))
    assert "<output_format>" not in v1 and all("<output_format>" in v for v in (v2, v3, v4, v5))
    assert "facts, not steering" not in v2 and all("facts, not steering" in v for v in (v3, v4, v5))
    assert "estimate_price" not in v3 and "call the estimate_price tool" in v4 and "call the estimate_price tool" in v5
    assert "request_human_agent" not in v4 and "request_human_agent" in v5


def test_load_prompt_reads_relative_paths_from_the_repo_root():
    assert load_prompt("prompts/desk/step1.txt") == load_prompt(path("prompts", "desk", "step1.txt"))


def test_desk_steps_load_without_their_header_comments():
    for step in (1, 3, 5, 6):
        text = load_prompt(f"prompts/desk/step{step}.txt")
        assert "{#" not in text and "Ported from" not in text
        assert text.startswith(("You are Reggie", "<role>"))


def test_step_six_is_step_five_plus_a_review_note():
    five, six = load_prompt("prompts/desk/step5.txt"), load_prompt("prompts/desk/step6.txt")
    assert six.startswith(five)
    extra = six[len(five):].strip()
    assert extra.startswith("<review>") and extra.endswith("</review>")
    assert "code check" in extra


def test_the_repair_message_has_one_slot():
    text = load_prompt("prompts/desk/repair.txt")
    assert text.count("{violations}") == 1
    assert "Fix every problem" in text.format(violations="- rule 1")


def test_every_prompt_file_is_ascii_clean_of_dashes():
    banned = (chr(0x2013), chr(0x2014))
    for folder in ("reggie", "desk"):
        for file in path("prompts", folder).glob("*.txt"):
            body = file.read_text(encoding="utf-8")
            assert not any(ch in body for ch in banned), file.name
            assert "\r" not in body, file.name
