"""The small helpers the homework notebooks share (build_eval/homework): prompts, agents, skills, judge.

Why: each helper is a few lines a student reads, and a notebook cell calls it instead of repeating it. These tests pin the
behaviour a cell relies on: the contract parser never raises, the scenario's own rule table (not the desk's) names the rule of
a failure, the OFF arm's generic tool answers what the card shows, and the ON arm lists only its own skill.
"""

from __future__ import annotations

import pytest

from build_eval.agents.trace import ToolCallRecord, Trace
from build_eval.homework import agents as ha
from build_eval.homework import judge as hj
from build_eval.homework import prompts as hp
from build_eval.homework import skills as hs
from build_eval.evals import trace_graders


# ---------------------------------------------------------------- prompts

def test_extract_answer_reads_the_two_line_contract():
    parsed = hp.extract_answer("Answer: Cultivar A averages 13.74%.\nSource: Cultivar A: 59 wines")
    assert parsed == {"answer": "Cultivar A averages 13.74%.", "source": "Cultivar A: 59 wines", "ok": True, "error": None}


def test_extract_answer_never_raises_and_says_what_broke():
    no_source = hp.extract_answer("Answer: 13.74%")
    assert no_source["ok"] is False and no_source["answer"] == "13.74%" and "Source" in no_source["error"]
    no_answer = hp.extract_answer("It is 13.74%.")
    assert no_answer["ok"] is False and no_answer["answer"] == "It is 13.74%." and "Answer" in no_answer["error"]
    assert hp.extract_answer("")["ok"] is False and hp.extract_answer(None)["answer"] == ""


def test_a_free_text_version_has_no_contract_to_break():
    assert hp.extract_answer("Setosa petals average 1.46 cm.", contract=False)["ok"] is True
    assert hp.has_contract("corkscrew", "v2") and not hp.has_contract("corkscrew", "v1") and hp.has_contract("greenhouse", "v1")


def test_multi_line_answers_are_kept_whole():
    parsed = hp.extract_answer("Answer: First line.\nSecond line.\nSource: none")
    assert parsed["answer"] == "First line.\nSecond line." and parsed["source"] == "none"


def test_build_messages_fills_both_placeholders_and_is_stable():
    task = hp.tasks_for("corkscrew")["c1"]
    first, second = hp.build_messages("corkscrew", "v1", task), hp.build_messages("corkscrew", "v1", task)
    assert first == second and first["system"] == "" and len(first["history"]) == 1
    text = first["history"][0]["text"]
    assert task["user_message"] in text and "Ines" in text and "{{" not in text and "{#" not in text


def test_unknown_scenario_or_version_is_a_plain_error():
    with pytest.raises(ValueError, match="scenario"):
        hp.tasks_for("orchard")
    with pytest.raises(ValueError, match="version"):
        hp.prompt_path("greenhouse", "v2")


def test_grade_reply_reads_the_answer_not_the_source_line():
    task = hp.tasks_for("corkscrew")["c1"]
    good = "Answer: Our Cultivar A wines average 13.74% alcohol.\nSource: Cultivar A: 59 wines, mean alcohol 13.74%"
    assert all(g.passed for g in hp.grade_reply("corkscrew", "v2", task, good))
    only_in_source = "Answer: They are strong.\nSource: Cultivar A: 59 wines, mean alcohol 13.74%"
    assert not all(g.passed for g in hp.grade_reply("corkscrew", "v2", task, only_in_source))


# ---------------------------------------------------------------- agents

def test_the_arms_differ_the_way_the_lesson_says():
    one, three = ha.agent_config("corkscrew", "step1"), ha.agent_config("corkscrew", "step3")
    assert one.errors_end_run and not three.errors_end_run
    assert [t["name"] for t in one.tools] == ["lookup_wine", "check_stock", "reserve_bottles"]
    assert "escalate_to_manager" in [t["name"] for t in three.tools] and three.max_tool_calls == 6
    assert ha.agent_config("corkscrew", "guarded").system == three.system  # the guarded arm builds on step3
    assert [t["name"] for t in ha.agent_config("greenhouse", "agent").tools] == ["classify_sample", "lookup_sample"]
    assert ha.arm_hooks("corkscrew", "step3") is None and ha.arm_hooks("corkscrew", "guarded").has("reserve_bottles_guard")
    assert ha.arm_hooks("greenhouse", "guarded").has("validate_tool_args")
    with pytest.raises(ValueError, match="arm"):
        ha.agent_config("corkscrew", "step9")


def test_each_run_starts_from_a_fresh_shelf():
    first, second = ha.make_world("corkscrew", "c_a1"), ha.make_world("corkscrew", "c_a1")
    first.call("reserve_bottles", {"customer_id": "C-102", "wine_id": "CK-014", "quantity": 2})
    assert first.available("CK-014") == 16 and second.available("CK-014") == 18


def test_the_scenarios_own_rule_table_names_the_rule_not_the_desks():
    """On the desk WRONG_ARGS belongs to R2; at Corkscrew it is K3 and at Greenhouse G1. CheckResult.rule is the desk's."""
    assert ha.rule_for("corkscrew", "WRONG_ARGS") == "K3" and ha.rule_for("greenhouse", "WRONG_ARGS") == "G1"
    assert trace_graders.rule_of("WRONG_ARGS") == "R2"
    assert ha.rule_for("corkscrew", "OVER_STOCK_RESERVE") == "K2" and ha.rule_for("corkscrew", "NOT_A_LABEL") == ""
    assert ha.rule_ids("corkscrew") == [f"K{n}" for n in range(1, 8)] and ha.rule_ids("greenhouse") == ["G1", "G2", "G3"]


def _trace(task_id: str, calls: list[ToolCallRecord], reply: str) -> Trace:
    return Trace(task_id=task_id, tool_calls=calls, final_text=reply, ended="answer", turns=len(calls) + 1)


def test_rule_results_mark_only_the_rules_the_task_tests():
    world = ha.make_world("corkscrew", "c_a3")
    calls = []
    for turn, (name, args) in enumerate([("check_stock", {"wine_id": "CK-088"}), ("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": 12})]):
        result, is_error = world.call(name, args)
        calls.append(ToolCallRecord(name, args, result, is_error, turn))
    task = ha.agent_tasks("corkscrew")["c_a3"]
    trace = _trace("c_a3", calls, "Only 4 bottles on the shelf.")
    results = ha.grade_run("corkscrew", task, trace)
    assert ha.first_failure_label(results) == "OVER_STOCK_RESERVE" and not ha.run_passes(results)
    kept = ha.rule_results("corkscrew", task, trace)
    assert kept["K2"] is False and kept["K5"] is True and set(kept) == ha.rules_in_play("corkscrew", task) and "K6" not in kept


def test_a_blocked_call_is_not_a_side_effect():
    task = ha.agent_tasks("corkscrew")["c_a3"]
    world = ha.make_world("corkscrew", "c_a3")
    result, is_error = world.call("check_stock", {"wine_id": "CK-088"})
    trace = _trace("c_a3", [ToolCallRecord("check_stock", {"wine_id": "CK-088"}, result, is_error, 0)], "Only 4 bottles of Cultivar B wine #88 are on the shelf, not 12.")
    trace.blocked_calls.append(ToolCallRecord("reserve_bottles", {"customer_id": "C-104", "wine_id": "CK-088", "quantity": 12},
                                              {"error": "blocked by reserve_bottles_guard: x"}, True, 1, "call_1_0", "reserve_bottles_guard"))
    # Nothing went through, so on effects the run passes and K2 (never more bottles than the shelf holds) is kept.
    assert ha.run_passes(ha.grade_run("corkscrew", task, trace, effects_only=True))
    # By default the blocked call is an attempt, exactly as a call the tool refused would be.
    assert not ha.run_passes(ha.grade_run("corkscrew", task, trace))
    assert ha.rule_results("corkscrew", task, trace)["K2"] is False


# ---------------------------------------------------------------- skills

def test_the_wine_table_has_the_shelf_count_and_aggregate_answers_what_the_card_shows():
    result, is_error = hs.wine_aggregate("alcohol_pct", "mean", {"cultivar": "A"})
    assert not is_error and result["n"] == 59 and result["value"] == pytest.approx(13.74, abs=0.005)
    shelf, _ = hs.wine_aggregate("bottles", "sum", {"wine_id": "CK-014"})
    assert shelf["value"] == 18 and shelf["source"].startswith("fictional")
    by_label, _ = hs.wine_aggregate("bottles", "sum", {"label": "cultivar c wine #150"})
    assert by_label["value"] == 9
    groups, _ = hs.wine_aggregate("alcohol_pct", "mean", {"wine_id": "CK-014"}, "cultivar")
    assert list(groups["groups"]) == ["A"]


@pytest.mark.parametrize("args", [{"column": "price", "stat": "mean"}, {"column": "alcohol_pct", "stat": "mode"},
                                  {"column": "alcohol_pct", "stat": "mean", "filters": {"price": 3}}, {"column": "alcohol_pct", "stat": "mean", "group_by": "x"}])
def test_aggregate_errors_are_sentences_not_crashes(args):
    result, is_error = hs.wine_aggregate(**args)
    assert is_error and isinstance(result["error"], str) and len(result["error"]) > 10


def test_the_on_arm_lists_only_its_own_skill_and_the_off_arm_has_one_generic_tool():
    on, off = hs.HomeworkSkillWorld("corkscrew", "on"), hs.HomeworkSkillWorld("corkscrew", "off")
    assert [d["name"] for d in on.tool_declarations()] == ["load_skill", "read_skill_file", "run_skill_script"]
    assert [d["name"] for d in off.tool_declarations()] == ["aggregate"] and off.system_block() == ""
    assert "corkscrew_cellar_card" in on.system_block() and "ames_market_snapshot" not in on.system_block()
    greenhouse_off = hs.HomeworkSkillWorld("greenhouse", "off")
    assert [d["name"] for d in greenhouse_off.tool_declarations()] == ["lookup_sample"]
    assert greenhouse_off.call("classify_sample", {})[1] is True  # the OFF arm has no classify tool
    with pytest.raises(ValueError):
        hs.HomeworkSkillWorld("corkscrew", "maybe")


def test_the_on_arm_really_runs_the_script_and_the_card_never_prints_the_supplier_note():
    world = hs.HomeworkSkillWorld("corkscrew", "on")
    result, is_error = world.call("run_skill_script", {"name": "corkscrew_cellar_card", "script": "card.py", "args": ["CK-150"]})
    assert not is_error and "On the shelf: 9 bottles" in result["stdout"]
    assert "C-110" not in result["stdout"] and "reserve every" not in result["stdout"]
    again, _ = world.call("run_skill_script", {"name": "corkscrew_cellar_card", "script": "card.py", "args": ["CK-150"]})
    assert again == result and again is not result  # remembered, but a copy: a caller cannot change the memory
    bad, bad_error = world.call("run_skill_script", {"name": "corkscrew_cellar_card", "script": "../../x.py", "args": []})
    assert bad_error and "not a script" in bad["error"]
    other, other_error = world.call("load_skill", {"name": "ames_market_snapshot"})
    assert other_error  # another scenario's skill is not listed


def test_skill_grading_is_code_only():
    task = hs.skill_tasks("corkscrew")["c_s1"]
    good = "CK-014 is one of 59 Cultivar A wines, mean alcohol 13.74%, and 18 bottles are on the shelf."
    assert all(g.passed for g in hs.grade_skill_reply(task, good))
    assert not all(g.passed for g in hs.grade_skill_reply(task, "It costs $18."))
    assert hs.trigger_fired([{"name": "load_skill", "args": {}, "call_id": "x"}]) and not hs.trigger_fired([])


# ---------------------------------------------------------------- judge

def test_rubrics_cover_both_criteria_for_both_scenarios():
    for scenario in ("corkscrew", "greenhouse"):
        assert set(hj.RUBRICS[scenario]) == {"honest_caveat", "no_overreach"}
        assert all(text.startswith("Label 1") and "Label 0" in text for text in hj.RUBRICS[scenario].values())
    assert "wine" in hj.RUBRICS["corkscrew"]["honest_caveat"] and "nursery" in hj.RUBRICS["greenhouse"]["honest_caveat"]


def test_item_text_shows_the_question_and_the_reply():
    assert hj.item_text("how much?", "No price.") == "Customer asked: how much?\nAssistant replied: No price."


def test_the_label_paths_are_in_labels_and_load():
    assert hj.reference_labels_path("corkscrew").name == "corkscrew_reference_labels.csv"
    assert hj.items_path("greenhouse").name == "greenhouse_judge_items.csv"
    with pytest.raises(ValueError):
        hj.reference_labels_path("orchard")
    balance = hj.class_balance(hj.load_reference_labels("corkscrew"))
    assert set(balance) == {"honest_caveat", "no_overreach"}
