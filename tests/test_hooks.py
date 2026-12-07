"""Tests for the hooks package: the registry rules, every example guard on its fixtures, and the observers.

Why: a guard is a promise that a rule runs on every call. The promise is only worth something if the rule is
tested on cases that must be blocked, cases that must pass, and malformed input (which must block, because a
guard that crashes fails closed). The fixture files in tests/fixtures/hooks/ hold those cases, one file per guard.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from build_eval.agents.desk_declarations import tool_declarations
from build_eval.agents.trace import ToolCallRecord, Trace
from build_eval.hooks import (
    POINTS, Block, HookEvent, Hooks, RunBlocked, auto_regrade, budget_guard, error_recorder, privacy_guard,
    roster_guard, skill_script_allowlist, snapshot_missing_n, trace_logger, validate_arguments, validate_tool_args,
)
from build_eval.hooks import guards
from build_eval.llm import HookedClient, ModelTurn, ScriptedClient, Usage

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hooks"
FAKE_KEY = "AI" + "za" + "x" * 35  # built at run time so this file holds no key literal
FAKE_ASSIGN = "GEMINI" + "_API_KEY=" + "Qz7Lp2Vx9Rt4Mw8Ns3Kd"


def fill(text: str) -> str:
    return text.replace("{FAKE_KEY}", FAKE_KEY).replace("{FAKE_ASSIGN}", FAKE_ASSIGN)


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def build_guard(fx: dict):
    p = fx["params"]
    return {
        "budget_guard": lambda: budget_guard(**p),
        "roster_guard": lambda: roster_guard(),
        "privacy_guard": lambda: privacy_guard,
        "validate_tool_args": lambda: validate_tool_args(tool_declarations(p["declarations_step"])),
        "skill_script_allowlist": lambda: skill_script_allowlist(),
    }[fx["hook"]]()


def build_event(fx: dict, case: dict) -> HookEvent:
    """Turn one fixture case into the event the loop would have sent."""
    point = fx["point"]
    if point == "before_model_call":
        if "counters" in case:
            return HookEvent(point, counters=dict(case["counters"]))
        if "request" in case:
            return HookEvent(point, request=case["request"])
        text, where = fill(case["text"]), case.get("where", "user")
        request = {"model": "m", "system": "You are Reggie.", "history": [{"role": "user", "text": "hello"}], "tools": None}
        if where == "system":
            request["system"] = text
        elif where == "tool_result":
            request["history"].append({"role": "tool", "results": [{"name": "get_ticket", "call_id": "c0", "result": {"buyer_note": text}, "is_error": False}]})
        elif where == "tool_args":
            request["history"].append({"role": "model", "text": "", "function_calls": [{"name": "assign_agent", "args": {"brief": text}, "call_id": "c0"}], "raw_parts": []})
        else:
            request["history"].append({"role": "user", "text": text})
        return HookEvent(point, request=request)
    trace = None
    if case.get("trace") is not None:
        trace = Trace(task_id="t8")
        for item in case["trace"]:
            spec = fx["shared"][item] if isinstance(item, str) else item
            trace.tool_calls.append(ToolCallRecord(spec["name"], spec["args"], spec["result"], False, 0))
    return HookEvent(point, tool_name=case["tool_name"], tool_args=case["tool_args"], trace=trace)


def judge(fx: dict, case: dict) -> Block | None:
    """Fire the guard through a real Hooks object, so a crashing guard is treated exactly as in a run."""
    hooks = Hooks().register(fx["point"], build_guard(fx))
    return hooks.fire(build_event(fx, case))


def all_cases(kind: str) -> list:
    cases = []
    for name in ("budget_guard", "roster_guard", "privacy_guard", "validate_tool_args", "skill_script_allowlist"):
        fx = load_fixture(name)
        for case in fx[kind]:
            cases.append(pytest.param(fx, case, id=f"{name}: {case['name']}"))
    return cases


# ---------------------------------------------------------------- the fixtures

@pytest.mark.parametrize("fx, case", all_cases("must_block"))
def test_guard_blocks_every_must_block_case(fx, case):
    block = judge(fx, case)
    assert block is not None, f"{fx['hook']} let this through: {case['name']}"
    assert block.reason and block.hook == fx["hook"]


@pytest.mark.parametrize("fx, case", all_cases("must_allow"))
def test_guard_allows_every_must_allow_case(fx, case):
    block = judge(fx, case)
    assert block is None, f"{fx['hook']} blocked a good case ({case['name']}): {block.reason}"


@pytest.mark.parametrize("fx, case", all_cases("malformed"))
def test_guard_blocks_every_malformed_case(fx, case):
    assert judge(fx, case) is not None, f"{fx['hook']} let a malformed case through: {case['name']}"


def test_every_guard_has_a_fixture_file_with_the_three_lists():
    for name in ("budget_guard", "roster_guard", "privacy_guard", "validate_tool_args", "skill_script_allowlist"):
        fx = load_fixture(name)
        assert fx["hook"] == name and fx["point"] in ("before_model_call", "before_tool_call")
        for kind in ("must_block", "must_allow", "malformed"):
            assert fx[kind], f"{name} has no {kind} cases"


def test_the_fixtures_hold_no_key_literal():
    for file in FIXTURES.glob("*.json"):
        text = file.read_text(encoding="utf-8")
        assert "AIza" not in text and "_API_KEY=" not in text.replace("{FAKE_ASSIGN}", "").replace("GEMINI_API_KEY=your", "")


# ---------------------------------------------------------------- registry rules

def test_registering_a_guard_on_an_after_point_is_an_error_with_a_fix():
    hooks = Hooks()
    for point in ("after_model_call", "after_tool_call", "on_stop", "on_error"):
        with pytest.raises(ValueError, match="observer"):
            hooks.register(point, lambda e: None)
        hooks.register(point, lambda e: None, posture="observer")


def test_bad_point_and_bad_posture_are_errors():
    with pytest.raises(ValueError, match="unknown hook point"):
        Hooks().register("before_lunch", lambda e: None)
    with pytest.raises(ValueError, match="unknown posture"):
        Hooks().register("before_tool_call", lambda e: None, posture="bouncer")


def test_register_chains_and_names_default_to_the_function_name():
    def my_guard(event):
        return None

    hooks = Hooks().register("before_tool_call", my_guard).register("on_stop", lambda e: None, "observer", name="saver")
    assert hooks.describe() == [("before_tool_call", "my_guard", "guard"), ("on_stop", "saver", "observer")]
    assert set(POINTS) == {"before_model_call", "after_model_call", "before_tool_call", "after_tool_call", "on_stop", "on_error"}


def test_first_block_wins_in_registration_order_and_later_hooks_do_not_run():
    ran = []
    hooks = Hooks()
    hooks.register("before_tool_call", lambda e: ran.append("a"), name="a")
    hooks.register("before_tool_call", lambda e: Block("first"), name="b")
    hooks.register("before_tool_call", lambda e: ran.append("c") or Block("second"), name="c")
    block = hooks.fire(HookEvent("before_tool_call", tool_name="x"))
    assert (block.reason, block.hook) == ("first", "b")
    assert ran == ["a"]
    assert [(e["hook"], e["blocked"]) for e in hooks.log] == [("a", False), ("b", True)]


def test_a_crashing_guard_blocks_and_says_why():
    def broken(event):
        raise KeyError("oops")

    hooks = Hooks().register("before_tool_call", broken)
    block = hooks.fire(HookEvent("before_tool_call", tool_name="x"))
    assert block is not None and block.reason.startswith("hook_error: KeyError") and block.hook == "broken"
    assert hooks.log[-1]["blocked"] is True


def test_a_guard_that_returns_the_wrong_thing_blocks():
    hooks = Hooks().register("before_tool_call", lambda e: "no")
    block = hooks.fire(HookEvent("before_tool_call", tool_name="x"))
    assert block is not None and "None or Block" in block.reason


def test_a_crashing_observer_is_logged_and_never_stops_anything():
    def broken(event):
        raise OSError("disk full")

    ran = []
    hooks = Hooks().register("on_stop", broken, "observer").register("on_stop", lambda e: ran.append(1), "observer", name="after")
    assert hooks.fire(HookEvent("on_stop")) is None
    assert ran == [1]
    assert hooks.log[0]["reason"].startswith("hook_error: OSError") and hooks.log[0]["blocked"] is False


def test_an_observer_cannot_block_even_if_it_returns_a_block():
    hooks = Hooks()
    hooks.register("after_tool_call", lambda e: Block("nope"), posture="observer")
    assert hooks.fire(HookEvent("after_tool_call")) is None


def test_log_entries_have_the_documented_keys():
    hooks = Hooks().register("before_tool_call", lambda e: None, name="quiet")
    hooks.fire(HookEvent("before_tool_call", item_id="v4/t3", trial=2, turn=1, tool_name="x"))
    assert hooks.log == [{"type": "hook", "point": "before_tool_call", "hook": "quiet", "posture": "guard",
                          "blocked": False, "reason": "", "turn": 1, "item_id": "v4/t3", "trial": 2}]


def test_begin_run_resets_counters_and_end_run_returns_only_that_runs_entries():
    hooks = Hooks().register("on_stop", lambda e: None, "observer", name="o")
    hooks.begin_run("e", "a", 0)
    hooks.bump("tool_calls", 3)
    hooks.fire(HookEvent("on_stop", item_id="a"))
    first = hooks.end_run()
    hooks.begin_run("e", "b", 0)
    assert hooks.counters["tool_calls"] == 0
    hooks.fire(HookEvent("on_stop", item_id="b"))
    second = hooks.end_run()
    assert [e["item_id"] for e in first] == ["a"] and [e["item_id"] for e in second] == ["b"]


def test_events_get_a_counter_snapshot_when_none_is_given():
    seen = {}
    hooks = Hooks().register("before_model_call", lambda e: seen.update(e.counters))
    hooks.bump("model_calls", 2)
    hooks.fire(HookEvent("before_model_call"))
    assert seen["model_calls"] == 2


# ---------------------------------------------------------------- HookedClient

def _scripted():
    return ScriptedClient(["hello there"])


def _ask(client, history=None):
    return client.generate(experiment="e", item_id="a/b", trial=0, turn=0, model="m", system="s",
                           history=history or [{"role": "user", "text": "hi"}], tools=None)


def test_hooked_client_fires_model_points_updates_counters_and_returns_the_reply():
    hooks = Hooks()
    seen = []
    hooks.register("before_model_call", lambda e: seen.append(("before", dict(e.counters))))
    hooks.register("after_model_call", lambda e: seen.append(("after", e.response.text)), posture="observer")
    client = HookedClient(ScriptedClient([ModelTurn(text="ok", usage=Usage(7, 3))]), hooks)
    assert _ask(client).text == "ok"
    assert seen[0][0] == "before" and seen[1] == ("after", "ok")
    assert hooks.counters["model_calls"] == 1 and hooks.counters["input_tokens"] == 7 and hooks.counters["output_tokens"] == 3


def test_a_blocked_model_call_raises_runblocked_and_never_reaches_the_client():
    inner = _scripted()
    client = HookedClient(inner, Hooks().register("before_model_call", lambda e: Block("no")))
    with pytest.raises(RunBlocked) as info:
        _ask(client)
    assert info.value.reason == "no" and info.value.hook == "<lambda>"
    assert inner.calls == []


def test_on_error_fires_when_the_inner_client_raises_and_the_error_still_propagates():
    seen = []
    hooks = Hooks().register("on_error", lambda e: seen.append(type(e.error).__name__), posture="observer")
    client = HookedClient(ScriptedClient([]), hooks)  # no scripted reply: raises NoRecording
    with pytest.raises(Exception, match="no scripted reply"):
        _ask(client)
    assert seen == ["NoRecording"]


# ---------------------------------------------------------------- the schema checker

SCHEMA = {"type": "object", "required": ["n"], "properties": {
    "n": {"type": "integer", "minimum": 1, "maximum": 5},
    "name": {"type": "string"},
    "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}},
    "box": {"type": "object", "required": ["w"], "properties": {"w": {"type": "number"}}},
    "flag": {"type": "boolean"},
}}


@pytest.mark.parametrize("value, fragment", [
    ({}, "n is required"),
    ({"n": True}, "whole number"),
    ({"n": 0}, "at least 1"),
    ({"n": 9}, "at most 5"),
    ({"n": 2, "name": 5}, "name must be a string"),
    ({"n": 2, "tags": "a"}, "tags must be a list"),
    ({"n": 2, "tags": ["a", "z"]}, "tags[1] must be one of"),
    ({"n": 2, "box": {}}, "box.w is required"),
    ({"n": 2, "box": {"w": "wide"}}, "box.w must be a number"),
    ({"n": 2, "flag": "yes"}, "true or false"),
    ({"n": 2, "extra": 1}, "extra is not an argument"),
    ([1, 2], "JSON object"),
])
def test_validate_arguments_names_the_first_problem(value, fragment):
    assert fragment in validate_arguments(SCHEMA, value)


def test_validate_arguments_accepts_a_good_call_and_optional_none():
    assert validate_arguments(SCHEMA, {"n": 3, "name": None, "tags": ["a"], "box": {"w": 1.5}, "flag": False}) is None


def test_extra_keys_pass_only_when_asked_and_free_form_objects_accept_any_keys():
    assert validate_arguments(SCHEMA, {"n": 2, "extra": 1}, allow_extra_keys=True) is None
    assert validate_arguments({"type": "object", "properties": {"filters": {"type": "object"}}}, {"filters": {"any": 1}}) is None


# ---------------------------------------------------------------- the roster guard asks a human only when told it may

def test_ask_human_blocks_in_a_headless_run_and_asks_when_interactive(monkeypatch):
    fx = load_fixture("roster_guard")
    case = fx["must_block"][0]
    asked = []
    guard = roster_guard(policy="ask_human", ask=lambda q: asked.append(q) or True)
    hooks = Hooks().register("before_tool_call", guard)
    assert hooks.fire(build_event(fx, case)) is not None and asked == []  # INTERACTIVE is False: never asks
    monkeypatch.setattr(guards, "INTERACTIVE", True)
    assert hooks.fire(build_event(fx, case)) is None and len(asked) == 1  # the human said yes
    deny = Hooks().register("before_tool_call", roster_guard(policy="ask_human", ask=lambda q: False))
    assert deny.fire(build_event(fx, case)) is not None
    with pytest.raises(ValueError):
        roster_guard(policy="shout")


# ---------------------------------------------------------------- observers

def _finished_trace() -> Trace:
    return Trace(task_id="t1", item_id="step3/t1", trial=0, final_text="done", ended="answer", turns=2)


def test_trace_logger_appends_one_json_line_per_run_with_trace_field_names(tmp_path):
    hooks = Hooks().register("on_stop", trace_logger(tmp_path), "observer")
    for trial in (0, 1):
        trace = _finished_trace()
        trace.trial = trial
        hooks.fire(HookEvent("on_stop", experiment="03_agents/desk", item_id="step3/t1", trial=trial, trace=trace))
    file = tmp_path / "03_agents_desk.jsonl"
    lines = file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    back = Trace.from_dict(json.loads(lines[1]))
    assert back.trial == 1 and back.final_text == "done" and json.loads(lines[1])["experiment"] == "03_agents/desk"


def test_trace_logger_on_an_unwritable_folder_never_stops_the_run(tmp_path):
    blocker = tmp_path / "file_not_folder"
    blocker.write_text("x", encoding="utf-8")
    hooks = Hooks().register("on_stop", trace_logger(blocker / "sub"), "observer")
    assert hooks.fire(HookEvent("on_stop", experiment="e", trace=_finished_trace())) is None
    assert hooks.log[-1]["reason"].startswith("hook_error")


def test_error_recorder_notes_the_exception_and_the_turn():
    recorder = error_recorder()
    Hooks().register("on_error", recorder, "observer").fire(
        HookEvent("on_error", item_id="x/t1", trial=1, turn=3, error=RuntimeError("boom")))
    assert recorder.records == [{"item_id": "x/t1", "trial": 1, "turn": 3, "type": "RuntimeError", "message": "boom"}]


def test_snapshot_missing_n_flags_a_result_with_no_sample_size():
    observer = snapshot_missing_n()
    trace = _finished_trace()
    good = json.dumps({"n_all": 443, "median_price_normal": 141000})
    bad = json.dumps({"median_price_normal": 141000})
    hooks = Hooks().register("after_tool_call", observer, "observer")
    args = {"name": "ames_market_snapshot", "script": "snapshot.py", "args": []}
    hooks.fire(HookEvent("after_tool_call", turn=1, tool_name="run_skill_script", tool_args=args, tool_result={"stdout": good}, trace=trace))
    assert observer.records == []
    hooks.fire(HookEvent("after_tool_call", turn=2, tool_name="run_skill_script", tool_args=args, tool_result={"stdout": bad}, trace=trace))
    assert [r["turn"] for r in observer.records] == [2] and trace.extra["missing_n"] == [2]
    hooks.fire(HookEvent("after_tool_call", turn=3, tool_name="run_skill_script", tool_args={"script": "check_codes.py"}, tool_result={"stdout": "{}"}, trace=trace))
    assert len(observer.records) == 1  # only snapshot scripts are judged


def test_auto_regrade_reads_the_rule_results_from_the_trace_graders(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("build_eval.evals.trace_graders")
    fake.rule_results = lambda task, trace: {f"R{i}": i != 3 for i in range(1, 9)}
    monkeypatch.setitem(sys.modules, "build_eval.evals.trace_graders", fake)
    import build_eval.evals

    monkeypatch.setattr(build_eval.evals, "trace_graders", fake, raising=False)
    sink = []
    trace = _finished_trace()
    Hooks().register("on_stop", auto_regrade(sink), "observer").fire(HookEvent("on_stop", item_id="step3/t1", trace=trace))
    assert trace.extra["auto_regrade"] == {"R1": True, "R3": False, "R5": True, "R8": True} and len(sink) == 1
