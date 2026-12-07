"""The Reggie output contract, the price tool and the request builder."""
import pytest

from build_eval.data.ames import regression_estimate
from build_eval.data.tasks import load_tasks
from build_eval.prompting import contracts as c
from build_eval.prompting.templates import VERSIONS, load_prompt


# ---------------------------------------------------------------------------------------------
# The contract matches what the prompt files really ask for
# ---------------------------------------------------------------------------------------------

def test_the_prompt_files_ask_for_exactly_the_documented_formats():
    for v in c.REPLY_ONLY_VERSIONS + c.REASONING_VERSIONS:
        text = load_prompt(f"prompts/reggie/{v}.txt")
        assert "<reply>" in text and "</reply>" in text, v
        assert ("<reasoning>" in text) == (v in c.REASONING_VERSIONS), v
    for v in c.FREE_TEXT_VERSIONS:
        text = load_prompt(f"prompts/reggie/{v}.txt")
        assert "<reply>" not in text and "<reasoning>" not in text, v
    assert set(c.FREE_TEXT_VERSIONS + c.REPLY_ONLY_VERSIONS + c.REASONING_VERSIONS) == set(VERSIONS)


@pytest.mark.parametrize("version", VERSIONS)
def test_format_reply_then_extract_reply_round_trips(version):
    out = c.extract_reply(c.format_reply(version, "Homes sold for about $160,000 in 2006-2010."), version=version)
    assert out == {"reply": "Homes sold for about $160,000 in 2006-2010.", "estimate": 160000.0, "ok": True, "error": None}


def test_format_reply_shapes():
    assert c.format_reply("v0", "Hi.") == "Hi."
    assert c.format_reply("v2", "Hi.") == "<reply>\nHi.\n</reply>"
    v4 = c.format_reply("v4", "Hi.", reasoning="Thinking.")
    assert v4 == "<reasoning>\nThinking.\n</reasoning>\n\n<reply>\nHi.\n</reply>"
    with pytest.raises(ValueError):
        c.format_reply("v9", "Hi.")


# ---------------------------------------------------------------------------------------------
# extract_reply
# ---------------------------------------------------------------------------------------------

def test_a_tagged_reply_is_extracted_without_the_hidden_reasoning():
    raw = "<reasoning>Median is in the data. Do not show.</reasoning>\n<reply>\nAbout $229,000 (range $187,000 to $270,000).\n</reply>"
    out = c.extract_reply(raw)
    assert out["ok"] and out["error"] is None
    assert out["reply"] == "About $229,000 (range $187,000 to $270,000)."
    assert out["estimate"] == 229000.0
    assert "Do not show" not in out["reply"]


def test_extract_reply_takes_the_last_closed_block():
    out = c.extract_reply("<reply>First try.</reply> <reply>Final answer: $160,000.</reply>")
    assert out["reply"] == "Final answer: $160,000." and out["ok"]


def test_missing_tags_is_a_soft_failure_with_the_text_as_fallback():
    out = c.extract_reply("<reasoning>hidden</reasoning>The median is $160,000.")
    assert not out["ok"] and "no <reply> block" in out["error"]
    assert out["reply"] == "The median is $160,000." and out["estimate"] == 160000.0


def test_an_unclosed_reply_keeps_the_text_but_is_not_ok():
    out = c.extract_reply("<reply>The median is $160,000.")
    assert not out["ok"] and "never closed" in out["error"]
    assert out["reply"] == "The median is $160,000."


def test_empty_and_blank_answers_never_raise():
    for raw in ("", "   \n", None):
        out = c.extract_reply(raw)
        assert out == {"reply": "", "estimate": None, "ok": False, "error": "the model returned no text"}
    assert not c.extract_reply("<reply>  </reply>")["ok"]


def test_free_text_versions_accept_untagged_text():
    out = c.extract_reply("The median is $160,000.", version="v1")
    assert out["ok"] and out["reply"] == "The median is $160,000."
    assert not c.extract_reply("The median is $160,000.", version="v2")["ok"]  # v2 asked for tags
    with pytest.raises(ValueError):
        c.extract_reply("x", version="v7")


def test_the_estimate_is_the_first_dollar_figure_of_at_least_one_thousand():
    assert c.extract_reply("<reply>A $14 fee. The home is about $229k.</reply>")["estimate"] == 229000.0
    assert c.extract_reply("<reply>No price here, 1,800 sq ft.</reply>")["estimate"] is None
    # A range-only answer gives the lower end, which is why it is a weak contract.
    assert c.extract_reply("<reply>Between $220k and $240k.</reply>")["estimate"] == 220000.0
    # The reasoning is never searched.
    assert c.extract_reply("<reasoning>$999,999</reasoning><reply>No number.</reply>")["estimate"] is None


# ---------------------------------------------------------------------------------------------
# estimate_price
# ---------------------------------------------------------------------------------------------

def test_estimate_price_wraps_the_regression_and_matches_the_task_truth():
    out = c.estimate_price(1800, 7)
    assert {k: out[k] for k in ("estimate", "low", "high", "method")} == {
        k: regression_estimate(1800, 7)[k] for k in ("estimate", "low", "high", "method")
    }
    task = {t["id"]: t for t in load_tasks("prompting")}["t2"]
    assert out["estimate"] == task["expected"]["estimate"]
    assert out["low"] < out["estimate"] < out["high"]
    assert out["caveat"] is None and out["n_similar"] > 100
    assert c.estimate_price(1800, 7) == out  # deterministic


def test_estimate_price_without_quality_uses_the_area_only_fit():
    assert c.estimate_price(1500)["method"] == "area only"


def test_estimate_price_flags_a_thin_neighborhood_of_sales():
    out = c.estimate_price(5000, 10)
    assert out["caveat"] and "few comparable sales" in out["caveat"]
    assert out["n_similar"] < c.THIN_COMPARABLES
    far = c.estimate_price(9000, 10)
    assert "extrapolation" in far["caveat"]


@pytest.mark.parametrize("area, quality", [(0, 5), (-10, 5), (True, 5), ("big", 5), (1500, 0), (1500, 11), (1500, 5.5)])
def test_estimate_price_rejects_nonsense(area, quality):
    with pytest.raises(ValueError):
        c.estimate_price(area, quality)


def test_the_tool_wrapper_returns_errors_as_data_for_the_model():
    result, is_error = c.run_estimate_price({"area_sqft": 1800, "overall_qual": 7})
    assert not is_error and result["estimate"] == c.estimate_price(1800, 7)["estimate"]
    result, is_error = c.run_estimate_price({"area_sqft": -4})
    assert is_error and "positive" in result["error"]
    assert c.run_estimate_price("nope")[1] is True
    assert c.run_estimate_price({})[1] is True  # area is required
    decl = c.ESTIMATE_PRICE_DECLARATION
    assert decl["name"] == "estimate_price" and decl["parameters"]["required"] == ["area_sqft"]


# ---------------------------------------------------------------------------------------------
# build_messages
# ---------------------------------------------------------------------------------------------

def test_build_messages_returns_one_user_message_and_an_empty_system():
    msg = c.build_messages("v4", "what do homes typically sell for?", {"buyer_id": "b_1"})
    assert msg["system"] == ""
    assert [m["role"] for m in msg["history"]] == ["user"]
    text = msg["history"][0]["text"]
    assert "what do homes typically sell for?" in text and '"buyer_id": "b_1"' in text
    assert "{{" not in text  # every placeholder was filled
    assert c.build_messages("v4", "what do homes typically sell for?", {"buyer_id": "b_1"}) == msg  # same bytes every time


@pytest.mark.parametrize("version", VERSIONS)
def test_build_messages_works_for_every_prompt_version(version):
    text = c.build_messages(version, "hello", None)["history"][0]["text"]
    assert "hello" in text and "{{" not in text


def test_precompute_writes_the_tool_result_in_before_the_conversation_as_data():
    task = {t["id"]: t for t in load_tasks("prompting")}["t2"]
    msg = c.build_messages("v4", task["user_message"], task["context"], precompute=True)
    text = msg["history"][0]["text"]
    assert '<precomputed_tool_result name="estimate_price"' in text
    assert text.index("<precomputed_tool_result") < text.index("<conversation>")
    assert str(task["expected"]["estimate"]) in text
    plain = c.build_messages("v4", task["user_message"], task["context"])["history"][0]["text"]
    assert "precomputed_tool_result" not in plain  # off by default
    other = c.build_messages("v4", "what do homes typically sell for?", {}, precompute=True)["history"][0]["text"]
    assert "precomputed_tool_result" not in other  # no specific home in the question


def test_precompute_works_in_the_untagged_prompt_versions_too():
    text = c.build_messages("v0", "a 1,800 sq ft home, quality 7 out of 10?", {}, precompute=True)["history"][0]["text"]
    assert text.index("<precomputed_tool_result") < text.index("Here is the conversation:")


def test_home_from_request_prefers_the_record_then_reads_the_message():
    assert c.home_from_request({"viewing_listing": {"area_sqft": 1350, "overall_qual": 5}}, "a 2,000 sq ft home") == (1350, 5)
    assert c.home_from_request(None, "looking at an 1,800 sq ft house rated quality 7") == (1800, 7)
    assert c.home_from_request({}, "a 5,000 sq ft new build, 9 out of 10") == (5000, 9)
    assert c.home_from_request({}, "what is the median?") == (None, None)
    assert c.home_from_request({}, "a 1,500 sq ft home, quality 12") == (1500, None)  # off the 1-to-10 scale
