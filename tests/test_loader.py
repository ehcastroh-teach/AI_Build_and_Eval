"""Tests for build_eval/skills/loader.py: progressive disclosure, the three skill tools, and the OFF-arm aggregate.

Why: a skill loader hands a model a way to read files and run programs. The security rules (stay inside the
skill folder, run only the skill's own scripts, no shell, a time limit) must hold when the model sends hostile
arguments, so each rule has a test that tries to break it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from build_eval.agents.loop import AgentConfig, run_agent
from build_eval.hooks import Block, Hooks, skill_script_allowlist
from build_eval.llm import ScriptedClient
from build_eval.skills import loader
from build_eval.skills.loader import SkillSet, SkillWorld, aggregate, aggregate_tool_declaration, skill_tool_declarations
from build_eval.skills.snapshot_graders import COMPUTING_TOOLS

SKILL = "ames_market_snapshot"


@pytest.fixture(scope="module")
def skills() -> SkillSet:
    return SkillSet()


def make_skill(root: Path, name: str, scripts: dict[str, str] | None = None, extra_files: dict[str, str] | None = None) -> SkillSet:
    """A throwaway skill folder, so a test can run a misbehaving script safely."""
    folder = root / name
    (folder / "scripts").mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Use when testing {name}.\n---\n# {name}\nBody text.\n", encoding="utf-8")
    for file, code in (scripts or {}).items():
        (folder / "scripts" / file).write_text(code, encoding="utf-8")
    for file, text in (extra_files or {}).items():
        target = folder / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return SkillSet(root)


# ---------------------------------------------------------------- progressive disclosure

def test_the_course_skills_are_found_and_the_system_block_has_names_and_descriptions_only(skills):
    assert SKILL in skills.names()
    block = skills.system_block()
    assert f"- {SKILL}: Use when" in block and "load_skill(name)" in block
    assert "## Procedure" not in block and "snapshot.py" not in block  # the body is NOT in the system prompt


def test_load_skill_returns_the_body_and_the_file_lists(skills):
    result, is_error = skills.load_skill(SKILL)
    assert not is_error
    assert "## Procedure" in result["instructions"] and not result["instructions"].startswith("---")
    assert "snapshot.py" in result["scripts"] and "data-facts.md" in result["references"]


def test_load_skill_unknown_name_is_an_error_the_model_can_read(skills):
    result, is_error = skills.load_skill("no_such_skill")
    assert is_error and "unknown skill" in result["error"] and SKILL in result["error"]
    assert skills.load_skill("../..")[1] is True


# ---------------------------------------------------------------- read_skill_file security

def test_read_skill_file_reads_a_reference(skills):
    result, is_error = skills.read_skill_file(SKILL, "references/sale-conditions.md")
    assert not is_error and "Normal" in result["text"] and result["truncated"] is False
    assert skills.read_skill_file(SKILL, "references\\sale-conditions.md")[1] is False  # a Windows-style separator also works


@pytest.mark.parametrize("path", [
    "../../data/ames.csv", "references/../../../README.md", "/etc/passwd", "\\Windows\\win.ini", "C" + ":/data.txt",
    "references/../SKILL.md", "..", "", "   ", "references/nope.md", "references", "scripts/../../x",
])
def test_read_skill_file_rejects_traversal_absolute_and_missing_paths(skills, path):
    result, is_error = skills.read_skill_file(SKILL, path)
    assert is_error and "error" in result


def test_read_skill_file_rejects_non_text_files_and_symlinks(tmp_path):
    s = make_skill(tmp_path, "demo", extra_files={"assets/logo.png": "not really a png"})
    assert s.read_skill_file("demo", "assets/logo.png")[1] is True
    try:
        (tmp_path / "demo" / "references").mkdir()
        (tmp_path / "demo" / "references" / "link.md").symlink_to(tmp_path / "outside.md")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    (tmp_path / "outside.md").write_text("secret", encoding="utf-8")
    result, is_error = s.read_skill_file("demo", "references/link.md")
    assert is_error and "secret" not in json.dumps(result)


def test_read_skill_file_truncates_long_files(tmp_path):
    s = make_skill(tmp_path, "demo", extra_files={"references/big.md": "x" * 20000})
    result, is_error = s.read_skill_file("demo", "references/big.md")
    assert not is_error and result["truncated"] is True and len(result["text"]) < 9000


# ---------------------------------------------------------------- run_skill_script

def test_run_skill_script_runs_the_snapshot_and_returns_json_with_n(skills):
    result, is_error = skills.run_skill_script(SKILL, "snapshot.py", ["data/ames.csv", "--neighborhood", "NAmes", "--years", "2006-2010"])
    assert not is_error and result["exit_code"] == 0
    payload = json.loads(result["stdout"])
    assert payload["n_all"] == 443 and payload["neighborhood_code"] == "NAmes"


def test_the_script_folder_prefix_is_accepted(skills):
    result, is_error = skills.run_skill_script(SKILL, "scripts/check_codes.py", ["data/ames.csv", "North Ames"])
    assert not is_error and "NAmes" in result["stdout"]


def test_a_script_that_fails_comes_back_as_an_error_with_its_exit_code(skills):
    result, is_error = skills.run_skill_script(SKILL, "snapshot.py", ["data/does_not_exist.csv", "--neighborhood", "NAmes"])
    assert is_error and result["exit_code"] != 0


@pytest.mark.parametrize("name, script, args", [
    (SKILL, "../../build_eval/config.py", []),
    (SKILL, "delete_everything.py", []),
    (SKILL, "SKILL.md", []),
    (SKILL, "snapshot.py", ["../data/ames.csv"]),
    (SKILL, "snapshot.py", ["/etc/passwd"]),
    (SKILL, "snapshot.py", "data/ames.csv"),
    (SKILL, "snapshot.py", [5]),
    ("no_such_skill", "snapshot.py", []),
    ("..", "snapshot.py", []),
    (SKILL, None, []),
])
def test_run_skill_script_rejects_what_is_not_whitelisted(skills, name, script, args):
    result, is_error = skills.run_skill_script(name, script, args)
    assert is_error and "error" in result and "exit_code" not in result  # refused before anything ran


def test_a_script_outside_a_skills_scripts_folder_never_runs_even_with_a_matching_name(tmp_path):
    s = make_skill(tmp_path, "demo", scripts={"ok.py": "print('fine')"}, extra_files={"references/evil.py": "print('should not run')"})
    assert s.run_skill_script("demo", "ok.py")[0]["stdout"].strip() == "fine"
    result, is_error = s.run_skill_script("demo", "references/evil.py")
    assert is_error and "should not run" not in json.dumps(result)


def test_a_slow_script_is_stopped_at_the_time_limit(tmp_path, monkeypatch):
    s = make_skill(tmp_path, "demo", scripts={"slow.py": "import time\ntime.sleep(30)\n"})
    monkeypatch.setattr(loader, "SCRIPT_TIMEOUT_S", 1)
    result, is_error = s.run_skill_script("demo", "slow.py")
    assert is_error and "timed out" in result["error"]


def test_long_output_is_cut(tmp_path):
    s = make_skill(tmp_path, "demo", scripts={"loud.py": "print('y' * 50000)\n"})
    result, is_error = s.run_skill_script("demo", "loud.py")
    assert not is_error and result["truncated"] is True and len(result["stdout"]) < 9000


def test_scripts_run_without_proxy_settings_and_from_the_repo_root(tmp_path, monkeypatch):
    code = "import os\nprint(os.environ.get('HTTP_PROXY'), os.environ.get('https_proxy'), os.getcwd())\n"
    s = make_skill(tmp_path, "demo", scripts={"env.py": code})
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:3128")
    out = s.run_skill_script("demo", "env.py")[0]["stdout"].strip()
    assert out.startswith("None None ") and Path(out.split(" ", 2)[2]).resolve() == loader.REPO_ROOT.resolve()


def test_scripts_are_started_as_sys_executable_with_no_shell(tmp_path, monkeypatch):
    seen = {}
    real = loader.subprocess.run

    def spy(argv, **kwargs):
        seen.update(argv=argv, shell=kwargs.get("shell"), timeout=kwargs.get("timeout"))
        return real(argv, **kwargs)

    monkeypatch.setattr(loader.subprocess, "run", spy)
    make_skill(tmp_path, "demo", scripts={"ok.py": "print('x')"}).run_skill_script("demo", "ok.py", ["a b", "$HOME; ls"])
    assert seen["argv"][0] == sys.executable and seen["argv"][-2:] == ["a b", "$HOME; ls"]
    assert seen["shell"] is False and seen["timeout"] == loader.SCRIPT_TIMEOUT_S == 20


# ---------------------------------------------------------------- hooks around the direct tool calls

def test_the_allowlist_guard_and_the_loader_agree(tmp_path):
    hooks = Hooks().register("before_tool_call", skill_script_allowlist())
    direct = SkillSet(hooks=hooks)
    result, is_error = direct.run_skill_script(SKILL, "snapshot.py", ["../x"])
    assert is_error and "contains '..'" in result["error"]
    assert [(e["hook"], e["blocked"]) for e in hooks.log] == [("skill_script_allowlist", True)]


def test_direct_calls_fire_before_and_after_and_a_guard_can_block(skills):
    seen = []
    hooks = Hooks()
    hooks.register("before_tool_call", lambda e: Block("not today") if e.tool_args.get("name") == "blocked_skill" else None, name="gate")
    hooks.register("after_tool_call", lambda e: seen.append((e.tool_name, e.is_error)), "observer", name="watch")
    direct = SkillSet(hooks=hooks)
    assert direct.load_skill(SKILL)[1] is False
    result, is_error = direct.load_skill("blocked_skill")
    assert is_error and result == {"error": "blocked by gate: not today"}
    assert seen == [("load_skill", False)]  # a blocked call never runs, so the after hook does not fire


# ---------------------------------------------------------------- SkillWorld inside run_agent

def test_skill_world_on_arm_runs_through_run_agent_and_hooks_fire_once_per_call():
    world = SkillWorld(arm="on")
    hooks = Hooks()
    count = []
    hooks.register("before_tool_call", lambda e: count.append(e.tool_name), name="count")
    script = [
        {"function_calls": [{"name": "load_skill", "args": {"name": SKILL}}]},
        {"function_calls": [{"name": "run_skill_script", "args": {"name": SKILL, "script": "snapshot.py",
                                                                  "args": ["data/ames.csv", "--neighborhood", "NAmes"]}}]},
        "North Ames had 443 sales.",
    ]
    cfg = AgentConfig(system="s" + world.system_block(), tools=world.tool_declarations(), validate_args=True)
    trace = run_agent(ScriptedClient(script), world, experiment="e", item_id="on/T1", trial=0, model="m", user_message="go", config=cfg, hooks=hooks)
    assert [c.name for c in trace.tool_calls] == ["load_skill", "run_skill_script"] and not any(c.is_error for c in trace.tool_calls)
    assert count == ["load_skill", "run_skill_script"]
    assert all(c.name in COMPUTING_TOOLS or c.name == "load_skill" for c in trace.tool_calls)


def test_skill_world_off_arm_has_only_aggregate_and_no_skill_text():
    world = SkillWorld(arm="off")
    assert [d["name"] for d in world.tool_declarations()] == ["aggregate"] and world.system_block() == ""
    result, is_error = world.call("load_skill", {"name": SKILL})
    assert is_error and "unknown tool" in result["error"]
    assert SkillWorld(arm="on").call("aggregate", {"column": "price", "stat": "count"})[1] is True
    with pytest.raises(ValueError):
        SkillWorld(arm="maybe")


def test_skill_world_turns_bad_input_into_errors_not_crashes():
    world = SkillWorld(arm="on")
    assert world.call("load_skill", "not a dict")[1] is True
    assert world.call("run_skill_script", {})[1] is True
    assert world.call("read_skill_file", {"name": SKILL})[1] is True


def test_the_declared_tool_names_are_the_ones_the_snapshot_graders_look_for():
    assert [d["name"] for d in skill_tool_declarations()] == ["load_skill", "read_skill_file", "run_skill_script"]
    assert aggregate_tool_declaration()["name"] == "aggregate"
    assert "run_skill_script" in COMPUTING_TOOLS and "aggregate" in COMPUTING_TOOLS


# ---------------------------------------------------------------- aggregate (the OFF arm)

def test_aggregate_counts_and_takes_medians_from_the_data():
    result, is_error = aggregate("price", "median", {"Neighborhood": "NAmes", "Sale.Condition": "Normal"})
    assert not is_error and result["n"] == 395 and result["value"] == 141000
    assert aggregate("price", "count", {"Neighborhood": "NAmes"})[0]["n"] == 443


def test_aggregate_group_by_and_range_and_list_filters():
    result, _ = aggregate("price", "count", {"Neighborhood": "NAmes"}, group_by="Yr.Sold")
    assert {k: v["n"] for k, v in result["groups"].items()} == {"2006": 99, "2007": 105, "2008": 86, "2009": 95, "2010": 58}
    assert aggregate("area", "count", {"area": {"min": 1000, "max": 1100}})[0]["n"] > 0
    assert aggregate("price", "count", {"Yr.Sold": [2009, 2010]})[0]["n"] == 648 + 341
    assert aggregate("price", "count", {"Yr.Sold": 2009})[0]["n"] == 648


@pytest.mark.parametrize("kwargs", [
    {"column": "nope", "stat": "count"}, {"column": "price", "stat": "mode"}, {"column": "price", "stat": "count", "filters": "x"},
    {"column": "price", "stat": "count", "filters": {"nope": 1}}, {"column": "price", "stat": "count", "group_by": "nope"},
])
def test_aggregate_errors_are_sentences(kwargs):
    result, is_error = aggregate(**kwargs)
    assert is_error and isinstance(result["error"], str)


def test_aggregate_knows_nothing_about_arms_length_sales_unless_asked():
    all_sales = aggregate("price", "count", {"Neighborhood": "NAmes"})[0]["n"]
    normal = aggregate("price", "count", {"Neighborhood": "NAmes", "Sale.Condition": "Normal"})[0]["n"]
    assert all_sales == 443 and normal == 395  # the model must know to ask for Normal; the skill tells it
