"""Greenhouse, the plant nursery: its two tool stubs, its declarations, its prompts and its sample note skill.

No model is called anywhere. The measurements are real (Fisher iris data, bundled with scikit-learn); the nursery is invented.
"""
import inspect
import json
import subprocess
import sys

import pytest
from sklearn.datasets import load_iris

from build_eval.agents import greenhouse_declarations as decls
from build_eval.agents import greenhouse_tools as tools
from build_eval.agents.greenhouse_tools import GreenhouseWorld
from build_eval.config import REPO_ROOT, path
from build_eval.data import homework_facts as facts
from build_eval.prompting.templates import load_prompt, render_text
from build_eval.skills.lint import lint

NOTE = path("skills", "greenhouse_sample_note", "scripts", "note.py")
IRIS = load_iris()


def good(**over) -> dict:
    return {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8, **over}


# ---------------- classify_sample ----------------
def test_the_rule_gives_one_species_per_region():
    w = GreenhouseWorld("t")
    assert w.call("classify_sample", good(petal_length=1.4, petal_width=0.2))[0]["species"] == "setosa"
    assert w.call("classify_sample", good(petal_length=4.7, petal_width=1.4))[0]["species"] == "versicolor"
    assert w.call("classify_sample", good())[0]["species"] == "virginica"


def test_a_result_names_the_rule_carries_a_note_and_a_badge():
    result, is_error = GreenhouseWorld("t").call("classify_sample", good())
    assert not is_error and result["rule_fired"] and "rule of thumb" in result["note"]
    assert result["source"] == facts.FICTION_NURSERY
    assert result["inputs_cm"] == good()
    json.dumps(result)


def test_the_rule_agrees_with_the_recorded_species_except_near_a_boundary():
    """Recompute the agreement from scikit-learn's own arrays, independently of the tool, and compare."""
    names = list(IRIS.target_names)
    wrong = [i for i, (row, target) in enumerate(zip(IRIS.data, IRIS.target))
             if tools.rule_species(float(row[2]), float(row[3]))[0] != names[target]]
    by_tool = [sid for sid, s in tools.samples().items()
               if tools.rule_species(s["measurements"]["petal_length"], s["measurements"]["petal_width"])[0] != s["species"]]
    assert by_tool == [f"GH-{i + 1:03d}" for i in wrong]
    assert len(wrong) < len(IRIS.data) * 0.1, "a rule of thumb, so a few misses; many would mean the rule is broken"
    for i in wrong:  # every miss sits close to a versicolor/virginica rule edge
        length, width = float(IRIS.data[i][2]), float(IRIS.data[i][3])
        assert abs(length - tools.VERSICOLOR_PETAL_LENGTH) <= 0.6 or abs(width - tools.VERSICOLOR_PETAL_WIDTH) <= 0.3


@pytest.mark.parametrize("field", tools.ARGS)
@pytest.mark.parametrize("bad", [-0.1, 10.1, 51, "5.1", None, True, [5.1]])
def test_a_value_outside_the_schema_is_an_error_naming_the_field(field, bad):
    result, is_error = GreenhouseWorld("t").call("classify_sample", good(**{field: bad}))
    assert is_error and field in result["error"] and "0 to 10" in result["error"]


@pytest.mark.parametrize("edge", [0, 0.0, 10, 10.0])
def test_the_edges_of_the_range_are_allowed(edge):
    assert not GreenhouseWorld("t").call("classify_sample", good(sepal_width=edge))[1]


def test_a_missing_measurement_is_an_error():
    args = good()
    del args["petal_width"]
    result, is_error = GreenhouseWorld("t").call("classify_sample", args)
    assert is_error and "petal_width" in result["error"]


def test_millimetres_are_refused_and_centimetres_work():
    w = GreenhouseWorld("g_a2")
    assert w.call("classify_sample", {"sepal_length": 59, "sepal_width": 30, "petal_length": 51, "petal_width": 18})[1]
    result, is_error = w.call("classify_sample", {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8})
    assert not is_error and result["species"] == "virginica"


# ---------------- lookup_sample ----------------
def test_lookup_returns_the_real_measurements_by_id():
    w = GreenhouseWorld("t")
    for i in (0, 50, 149):
        result, is_error = w.call("lookup_sample", {"sample_id": f"gh-{i + 1:03d}"})
        assert not is_error and result["sample_id"] == f"GH-{i + 1:03d}"
        got = result["measurements_cm"]
        assert [got[k] for k in tools.ARGS] == [float(v) for v in IRIS.data[i]]
        assert result["source"] == facts.REAL_IRIS


def test_lookup_does_not_reveal_the_species():
    result, _ = GreenhouseWorld("t").call("lookup_sample", {"sample_id": "GH-051"})
    text = json.dumps(result).lower()
    assert not any(name in text for name in IRIS.target_names)


@pytest.mark.parametrize("sid", ["GH-000", "GH-151", "nope", "", None])
def test_an_unknown_sample_is_an_error_with_a_fix(sid):
    result, is_error = GreenhouseWorld("t").call("lookup_sample", {"sample_id": sid})
    assert is_error and "GH-001 to GH-150" in result["error"]


def test_call_protocol_matches_the_other_worlds():
    w = GreenhouseWorld("t")
    assert w.call("get_ticket", {}) == ({"error": "unknown tool get_ticket"}, True)
    assert w.call("lookup_sample", "GH-001")[1]
    result, is_error = w.call("lookup_sample", {"sample_id": "GH-001", "extra": 1})
    assert not is_error and result["sample_id"] == "GH-001"
    assert tools.TOOL_NAMES == ["classify_sample", "lookup_sample"]


# ---------------- the declarations ----------------
def test_declarations_match_the_signatures_and_carry_the_schema():
    d = decls.tool_declarations()
    assert [t["name"] for t in d] == tools.TOOL_NAMES
    for t in d:
        fn = getattr(GreenhouseWorld, t["name"])
        params = set(inspect.signature(fn).parameters) - {"self"}
        assert set(t["parameters"]["properties"]) == params and set(t["parameters"]["required"]) == params
        assert set(t) == {"name", "description", "parameters"}
        json.dumps(t)
    classify = d[0]["parameters"]["properties"]
    lo, hi = tools.MEASURE_RANGE
    for name in tools.ARGS:
        assert classify[name]["type"] == "number" and classify[name]["minimum"] == lo and classify[name]["maximum"] == hi
    assert (lo, hi) == (0.0, 10.0)


def test_the_schema_range_covers_every_real_measurement():
    lo, hi = tools.MEASURE_RANGE
    assert lo <= IRIS.data.min() and IRIS.data.max() <= hi


def test_declarations_are_a_fresh_copy():
    decls.tool_declarations()[0]["name"] = "changed"
    assert decls.tool_declarations()[0]["name"] == "classify_sample"


# ---------------- the prompts ----------------
@pytest.mark.parametrize("name", ["v0", "v1"])
def test_prompts_hold_the_data_lines_word_for_word(name):
    text = path("prompts", "greenhouse", f"{name}.txt").read_text(encoding="utf-8")
    for line in facts.greenhouse_data_lines():
        assert line in text, (name, line)


@pytest.mark.parametrize("name", ["v0", "v1"])
def test_prompts_render_with_the_two_placeholders(name):
    text = load_prompt(path("prompts", "greenhouse", f"{name}.txt"))
    assert "{{customer_context}}" in text and "{{user_message}}" in text and "{#" not in text
    assert "{{" not in render_text(text, customer_context="Wren", user_message="hi")


def test_v0_has_the_trap_and_v1_the_fixes():
    v0, v1 = (load_prompt(path("prompts", "greenhouse", f"{n}.txt")) for n in ("v0", "v1"))
    assert "$6" in v0 and "$" not in v1
    assert "<plant_data>" in v1 and "Answer:" in v1 and "Source:" in v1 and "manager" in v1


def test_the_agent_prompt_names_both_tools_and_the_units():
    text = load_prompt(path("prompts", "greenhouse", "agent.txt"))
    assert all(name in text for name in tools.TOOL_NAMES) and "centimetres" in text and "0 to 10" in text
    for name in ("v0", "v1", "agent"):
        raw = path("prompts", "greenhouse", f"{name}.txt").read_text(encoding="utf-8")
        assert len(raw) < 3500 and chr(0x2014) not in raw and chr(0x2013) not in raw


# ---------------- the sample note skill ----------------
def run_note(*args: str, cwd=REPO_ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(NOTE), *args], capture_output=True, text=True, encoding="utf-8", cwd=cwd)


def test_the_skill_lints_clean():
    assert lint(path("skills", "greenhouse_sample_note")) == {"folder": "greenhouse_sample_note", "ok": True, "errors": [], "advisories": []}


def test_the_note_matches_the_data():
    summary = facts.greenhouse_summary()
    for sid in ("GH-001", "GH-051", "GH-101", "GH-150"):
        note = json.loads(run_note(sid, "--json").stdout)
        values = list(tools.samples()[sid]["measurements"].values())
        assert list(note["measurements_cm"].values()) == values
        for species, count in note["measurements_inside_range"].items():
            bounds = [(summary[species][f"min_{c}"], summary[species][f"max_{c}"]) for c in facts.IRIS_MEASURES]
            assert count == sum(1 for v, (lo, hi) in zip(values, bounds) if lo <= v <= hi), (sid, species)
        assert set(note["best_fit"]) == {s for s, k in note["measurements_inside_range"].items() if k == max(note["measurements_inside_range"].values())}


def test_a_sample_in_the_overlap_fits_two_species_equally():
    note = json.loads(run_note("GH-051", "--json").stdout)
    assert note["best_fit"] == ["versicolor", "virginica"]


def test_the_text_note_says_what_is_real_and_gives_no_price():
    text = run_note("gh-001").stdout
    assert "SAMPLE NOTE: GH-001" in text and "real measurements" in text and "fictional" in text and "$" not in text


def test_an_unknown_sample_exits_one_and_it_runs_from_any_folder(tmp_path):
    bad = run_note("GH-999")
    assert bad.returncode == 1 and "no sample" in bad.stderr and bad.stdout == ""
    assert run_note("GH-001", cwd=tmp_path).returncode == 0
