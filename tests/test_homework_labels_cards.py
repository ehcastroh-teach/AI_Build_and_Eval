"""Context cards and the sample student labels of homework 04 (build_eval/homework/cards.py, scripts/build_hw04_labels.py).

WHY: a card must give the labeler facts and never the answer, and the sample labels the notebook falls back to must be the
expert labels with a known number of flips, so a kappa below 1 and above 0 is guaranteed and both classes are present.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest

from build_eval.config import REPO_ROOT
from build_eval.evals.labels import CRITERIA, align_labels, load_labels
from build_eval.evals.stats import cohen_kappa
from build_eval.homework import judge as hj
from build_eval.homework.cards import context_card, parse_source

SCRIPT = REPO_ROOT / "scripts" / "build_hw04_labels.py"
SCENARIOS = ("corkscrew", "greenhouse")


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("build_hw04_labels", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_hw04_labels"] = module
    spec.loader.exec_module(module)
    return module


def test_parse_source_reads_the_cell_it_names():
    assert parse_source("agents_tool_loop_homework/corkscrew_stock:step3/c_a3:t1") == ("agents_tool_loop_homework/corkscrew_stock", "step3", "c_a3", 1)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_item_gets_a_card_with_a_heading_facts_and_no_price(scenario):
    for _, item in hj.load_items(scenario).iterrows():
        card = context_card(scenario, item)
        lines = card.splitlines()
        assert lines[0].endswith(":") and len(lines) >= 3 and all(line.startswith("  - ") for line in lines[1:]), item["item_id"]
        assert "$" not in card, f"{item['item_id']} card holds a price"
        assert "label" not in card.lower().replace("label=", "") or "label=" in card  # a card never mentions a rubric label


def test_agent_cards_show_what_the_tools_returned_and_skill_cards_show_the_card_facts():
    items = hj.load_items("corkscrew")
    agent = items[items["track"] == "agents"].iloc[0]
    assert "(" in context_card("corkscrew", agent) and "->" in context_card("corkscrew", agent) or "called no tool" in context_card("corkscrew", agent)
    skill = items[items["track"] == "skills"].iloc[0]
    assert "cellar card" in context_card("corkscrew", skill).lower()


def test_an_unknown_scenario_or_track_is_refused():
    with pytest.raises(ValueError):
        context_card("godzillow", {"track": "prompting", "source_record": "x/y:v0/c1:t0"})
    with pytest.raises(ValueError):
        context_card("corkscrew", {"track": "judging", "source_record": "x/y:v0/c1:t0", "item_id": "i01"})


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_the_sample_labels_are_the_expert_labels_with_the_planned_flips(builder, scenario):
    sample = load_labels(builder.sample_path(scenario))
    expert = hj.load_reference_labels(scenario)
    assert set(sample["labeler"]) == {builder.LABELER} and set(sample["note"]) == {hj.PLACEHOLDER_NOTE}
    for criterion in CRITERIA:
        ids, a, b = align_labels(sample, expert, criterion)
        assert len(ids) == len(hj.load_items(scenario))
        assert sum(x != y for x, y in zip(a, b)) == builder.FLIPS[scenario][criterion]
        assert 0 < cohen_kappa(a, b) < 1, "a kappa of 1 or below 0 would make the fallback pointless"
        assert min(sum(a), len(a) - sum(a)) >= 3, "both classes need at least 3 items"


def test_the_committed_files_are_what_the_script_writes():
    done = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, encoding="utf-8", check=False)
    assert done.returncode == 0 and "=== Verdict ===" in done.stdout and "PASS" in done.stdout, done.stdout


def test_two_builds_are_identical(builder):
    for scenario in SCENARIOS:
        assert builder.written_bytes(builder.build_sample(scenario)) == builder.written_bytes(builder.build_sample(scenario))


def test_the_help_exits_zero():
    done = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, encoding="utf-8", check=False)
    assert done.returncode == 0 and "--check" in done.stdout
