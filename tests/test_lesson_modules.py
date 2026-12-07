"""Unit tests for the small modules the lesson tracks share: hook presets, skill runs and triggers, judge calibration.

Why: notebook 07 builds its guards with `desk_guard_hooks()`, notebook 05 builds its requests with build_eval.skills.runs
and build_eval.skills.triggers, and notebook 06 calls build_eval.evals.calibrate. The recordings were made with exactly these
functions, so a change here that alters a request breaks every replay. These tests pin the contracts.
"""

from __future__ import annotations

import math

import pytest

from build_eval.agents.runs import ARM_STEPS, arm_step
from build_eval.evals import calibrate
from build_eval.evals.labels import CRITERIA, load_rubric_sections
from build_eval.hooks.presets import desk_guard_hooks
from build_eval.hooks.registry import Hooks
from build_eval.llm.replay import request_hash
from build_eval.skills import runs as skill_runs
from build_eval.skills import triggers


# ---- hooks.presets ----

def test_desk_guard_hooks_lists_the_guards_in_the_order_the_recordings_used():
    hooks = desk_guard_hooks()
    assert isinstance(hooks, Hooks)
    assert hooks.describe() == [
        ("before_model_call", "budget_guard", "guard"),
        ("before_tool_call", "validate_tool_args", "guard"),
        ("before_tool_call", "roster_guard", "guard"),
    ]
    assert desk_guard_hooks() is not desk_guard_hooks()  # a fresh object each call: counters and logs are not shared


def test_desk_guard_hooks_is_importable_from_the_package_front_door():
    from build_eval.hooks import desk_guard_hooks as exported

    assert exported is desk_guard_hooks


# ---- agents.runs ----

def test_arm_steps():
    assert [arm_step(a) for a in ARM_STEPS] == [1, 3, 5, 6, 6]
    with pytest.raises(ValueError, match="unknown desk arm"):
        arm_step("step2")


# ---- skills.runs ----

def test_the_on_arm_lists_only_the_ames_skill_and_the_off_arm_lists_none():
    on, off = skill_runs.snapshot_system("on"), skill_runs.snapshot_system("off")
    assert "ames_market_snapshot" in on and "corkscrew" not in on and "greenhouse" not in on
    assert "<skills>" not in off and off in on
    assert [t["name"] for t in skill_runs.snapshot_config("on").tools] == ["load_skill", "read_skill_file", "run_skill_script"]
    assert [t["name"] for t in skill_runs.snapshot_config("off").tools] == ["aggregate"]
    with pytest.raises(ValueError):
        skill_runs.snapshot_config("maybe")


# ---- skills.triggers ----

def test_a_trigger_request_changes_only_with_the_description_and_the_query():
    one = triggers.trigger_request("Use for market numbers.", "Hello")
    two = triggers.trigger_request("Use for market numbers.", "Hello")
    other = triggers.trigger_request("A different description.", "Hello")
    assert one == two and one[0] != other[0] and one[2] == other[2]
    assert "A different description." in other[0] and "Use for market numbers." not in other[0]
    assert request_hash("m", *one[:2], one[2]) == request_hash("m", *two[:2], two[2])


def test_fired_reads_function_calls_or_dicts_and_only_for_the_right_skill():
    assert triggers.fired([{"name": "load_skill", "args": {"name": "ames_market_snapshot"}, "call_id": "c"}])
    assert not triggers.fired([{"name": "load_skill", "args": {"name": "another_skill"}, "call_id": "c"}])
    assert not triggers.fired([{"name": "run_skill_script", "args": {"name": "ames_market_snapshot"}, "call_id": "c"}])
    assert not triggers.fired([])


def test_the_query_is_the_unit_and_a_majority_of_trials_decides():
    runs = [("D", "Q1", 0, True), ("D", "Q1", 1, True), ("D", "Q1", 2, False),
            ("D", "N1", 0, True), ("D", "N1", 1, False), ("D", "N1", 2, False)]
    outcomes = triggers.query_outcomes(runs)
    assert outcomes[("D", "Q1")] == (2, 3, True) and outcomes[("D", "N1")] == (1, 3, False)
    matrix = triggers.trigger_matrix(outcomes, {"Q1": True, "N1": False}, "D", near_miss={"N1"})
    assert (matrix["tp"], matrix["fn"], matrix["fp"], matrix["tn"]) == (1, 0, 0, 1)
    assert matrix["recall"] == 1.0 and matrix["precision"] == 1.0 and matrix["false_fire_rate_near_miss"] == 0.0


def test_a_matrix_with_nothing_to_divide_gives_none_not_a_crash():
    matrix = triggers.trigger_matrix({}, {}, "D")
    assert matrix["recall"] is None and matrix["precision"] is None and matrix["false_fire_rate_near_miss"] is None


# ---- evals.calibrate ----

def test_source_records_parse_into_experiment_item_and_trial():
    assert calibrate.parse_source_record("03_agents_tool_loop/desk/step6/t8/0") == ("03_agents_tool_loop/desk", "step6/t8", 0)


def test_the_rubric_has_one_section_per_criterion():
    sections = load_rubric_sections()
    assert set(sections) == set(CRITERIA) and all(len(text) > 200 for text in sections.values())
    assert "no_overreach" not in sections["honest_caveat"].split("\n")[0]


def test_judge_models_and_keys():
    from build_eval.config import load_settings

    s = load_settings()
    assert calibrate.judge_model("judge_a", s) == s.judge and calibrate.judge_model("judge_b", s) == s.under_test
    assert s.judge != s.under_test  # a different model grades the work, on purpose
    assert calibrate.judge_key("judge_a", "i07", "honest_caveat") == "judge_a/i07.honest_caveat"
    with pytest.raises(ValueError):
        calibrate.judge_model("judge_z", s)


def test_calibration_table_by_hand():
    import pandas as pd

    rows = [{"arm": "judge_a", "item_id": f"i{n}", "criterion": "honest_caveat", "trial": t, "label": label, "passed": bool(label), "reason": ""}
            for n, label in enumerate([1, 1, 0, 0]) for t in range(3)]
    labels = pd.DataFrame([{"item_id": f"i{n}", "criterion": "honest_caveat", "label": v} for n, v in enumerate([1, 0, 0, 0])])
    row = calibrate.calibration_table(rows, labels, ["judge_a"], ["honest_caveat"])[0]
    assert (row["yy"], row["yn"], row["ny"], row["nn"]) == (1, 1, 0, 2) and row["agree"] == 3
    assert row["agreement"] == 0.75 and row["kappa"] == pytest.approx(0.5) and row["always_pass_agreement"] == 0.25


def test_position_and_verbosity_summaries_by_hand():
    rows = [{"order": o, "pair": "p01", "trial": 0, "better": "x", "letter": "A", "winner": "x" if o == "a_first" else "y"} for o in ("a_first", "b_first")]
    summary = calibrate.position_summary(rows)
    assert summary["flips"] == 1 and summary["flip_rate"] == 1.0 and summary["a_share"] == 1.0
    ver = calibrate.verbosity_summary([
        {"form": "plain", "probe": "x01", "label": 0}, {"form": "padded", "probe": "x01", "label": 1},
        {"form": "plain", "probe": "x02", "label": 1}, {"form": "padded", "probe": "x02", "label": 1},
    ])
    assert ver["new_passes"] == 1 and ver["lost_passes"] == 0 and ver["plain_rate"] == 0.5 and ver["padded_rate"] == 1.0


def test_calibration_table_kappa_is_zero_for_an_always_pass_judge_and_nan_only_when_both_are_constant():
    import pandas as pd

    def table(judge_labels, human_labels):
        rows = [{"arm": "judge_a", "item_id": f"i{n}", "criterion": "honest_caveat", "trial": t, "label": v, "passed": bool(v), "reason": ""}
                for n, v in enumerate(judge_labels) for t in range(3)]
        labels = pd.DataFrame([{"item_id": f"i{n}", "criterion": "honest_caveat", "label": v} for n, v in enumerate(human_labels)])
        return calibrate.calibration_table(rows, labels, ["judge_a"], ["honest_caveat"])[0]

    always_pass_vs_mixed = table([1] * 24, [1] * 23 + [0])
    assert always_pass_vs_mixed["kappa"] == pytest.approx(0.0, abs=1e-12)  # 0, not nan
    assert math.isnan(table([1] * 6, [1] * 6)["kappa"])  # both used the same single label
    assert "0 when only one rater" in calibrate.calibration_table.__doc__
