"""Tests for build_eval/agents/trace.py and build_eval/agents/loop.py.

Why: every number in notebook 03 comes from this loop, so its rules must be exact: the turn counter, the caps,
what an error does, what a blocked call looks like to the model, and that the readable 35-line version behaves
like the full one. All tests use a scripted fake model: no recordings, no network.
"""

from __future__ import annotations

import json

import pytest

from build_eval.agents.loop import BUDGET_MESSAGE, FINAL_TURN_NUDGE, AgentConfig, run_agent, run_agent_minimal
from build_eval.agents.trace import ToolCallRecord, Trace
from build_eval.hooks import Block, Hooks, budget_guard, validate_tool_args
from build_eval.llm import HookedClient, ReplayClient, ScriptedClient, make_record
from build_eval.llm.replay import recording_file

TOOLS = [
    {"name": "lookup", "description": "Look up a number.", "parameters": {"type": "object", "properties": {
        "id": {"type": "integer", "minimum": 1, "maximum": 9}}, "required": ["id"]}},
    {"name": "flaky", "description": "Fails on the first call.", "parameters": {"type": "object", "properties": {}}},
]
KW = dict(experiment="t/loop", item_id="step3/t1", trial=0, model="m")


class FakeWorld:
    """Two tools. `flaky` fails the first time. Every call is remembered so tests can see what really ran."""

    def __init__(self):
        self.ran: list[tuple[str, dict]] = []

    def call(self, name, args):
        self.ran.append((name, dict(args)))
        if name == "flaky":
            return ({"error": "timed out"}, True) if sum(1 for n, _ in self.ran if n == "flaky") == 1 else ({"ok": True}, False)
        if name == "lookup":
            return {"value": args["id"] * 10}, False
        return {"error": f"unknown tool {name}"}, True


def call(name, **args):
    return {"function_calls": [{"name": name, "args": args}]}


def run(script, config=None, world=None, **extra):
    client = ScriptedClient(script)
    world = world or FakeWorld()
    cfg = config or AgentConfig(system="sys", tools=TOOLS)
    trace = run_agent(client, world, user_message="go", config=cfg, **{**KW, **extra})
    return trace, client, world


# ---------------------------------------------------------------- trace

def test_trace_round_trips_through_a_dict_and_json():
    trace = Trace(task_id="t1", item_id="step3/t1", trial=2, final_text="done", ended="blocked:privacy_guard", turns=3,
                  usage_input=10, usage_output=4, n_model_calls=3, repairs=1, events=[{"type": "hook", "hook": "x"}],
                  tool_calls=[ToolCallRecord("lookup", {"id": 1}, {"value": 10}, False, 0, "c0")],
                  blocked_calls=[ToolCallRecord("assign_agent", {}, {"error": "no"}, True, 1, "c1", "roster_guard")])
    back = Trace.from_dict(json.loads(json.dumps(trace.to_dict())))
    assert back == trace
    assert back.stop_reason == "blocked:privacy_guard" and back.blocked_by == "privacy_guard" and back.n_tool_calls == 1


def test_a_trace_can_be_built_by_hand_with_defaults_and_reads_the_old_stop_reason_key():
    trace = Trace(task_id="t1")
    assert trace.ended == "answer" and trace.tool_calls == [] and trace.events == [] and trace.blocked_by is None
    assert Trace.from_dict({"task_id": "t1", "stop_reason": "max_turns"}).ended == "max_turns"


# ---------------------------------------------------------------- the basic loop

def test_answer_on_the_first_turn_and_the_turn_counter_is_zero_based():
    trace, client, _ = run(["hello"])
    assert trace.ended == "answer" and trace.final_text == "hello" and trace.turns == 1 and trace.n_model_calls == 1
    assert [c["turn"] for c in client.calls] == [0]
    assert client.calls[0]["history"] == [{"role": "user", "text": "go"}] and client.calls[0]["item_id"] == "step3/t1"
    assert trace.task_id == "t1" and trace.usage_input == 10 and trace.usage_output == 5


def test_a_tool_round_trip_builds_the_history_in_the_documented_shape():
    trace, client, world = run([call("lookup", id=3), "the value is 30"])
    second = client.calls[1]["history"]
    assert [m["role"] for m in second] == ["user", "model", "tool"]
    assert second[1]["function_calls"][0]["name"] == "lookup"
    assert second[2]["results"] == [{"name": "lookup", "call_id": "call_0_0", "result": {"value": 30}, "is_error": False}]
    assert [c["turn"] for c in client.calls] == [0, 1]
    assert trace.tool_calls == [ToolCallRecord("lookup", {"id": 3}, {"value": 30}, False, 0, "call_0_0")]
    assert world.ran == [("lookup", {"id": 3})] and trace.final_text == "the value is 30"


def test_the_history_the_client_saw_is_not_changed_afterwards():
    _, client, _ = run([call("lookup", id=1), "done"])
    assert len(client.calls[0]["history"]) == 1  # a later turn must not rewrite an earlier request


def test_max_turns_ends_the_run_without_an_answer():
    trace, client, _ = run([call("lookup", id=1)] * 10, AgentConfig(system="s", tools=TOOLS, max_turns=3))
    assert trace.ended == "max_turns" and trace.final_text == "" and trace.turns == 3 and len(trace.tool_calls) == 3
    assert [c["turn"] for c in client.calls] == [0, 1, 2]


def test_a_reply_with_two_calls_runs_both_in_order():
    script = [{"function_calls": [{"name": "lookup", "args": {"id": 1}}, {"name": "lookup", "args": {"id": 2}}]}, "done"]
    trace, client, _ = run(script)
    assert [c.args["id"] for c in trace.tool_calls] == [1, 2]
    assert len(client.calls[1]["history"][2]["results"]) == 2


# ---------------------------------------------------------------- caps

def test_tool_budget_refuses_extra_calls_tells_the_model_and_keeps_them_out_of_tool_calls():
    cfg = AgentConfig(system="s", tools=TOOLS, max_tool_calls=2)
    trace, client, world = run([call("lookup", id=1), call("lookup", id=2), call("lookup", id=3), "partial answer"], cfg)
    assert len(trace.tool_calls) == 2 and len(world.ran) == 2
    assert [(b.name, b.blocked, b.result) for b in trace.blocked_calls] == [("lookup", "max_tool_calls", {"error": BUDGET_MESSAGE})]
    refusal = client.calls[3]["history"][-1]["results"][0]
    assert refusal["is_error"] is True and refusal["result"] == {"error": BUDGET_MESSAGE}
    assert trace.ended == "answer"


def test_a_model_that_keeps_asking_after_the_budget_ends_with_budget():
    cfg = AgentConfig(system="s", tools=TOOLS, max_tool_calls=1, max_turns=8)
    trace, _, world = run([call("lookup", id=1)] * 8, cfg)
    assert trace.ended == "budget" and len(world.ran) == 1 and len(trace.blocked_calls) == 2 and trace.turns == 3


def test_final_turn_no_tools_withholds_the_tools_and_adds_a_plain_nudge():
    cfg = AgentConfig(system="s", tools=TOOLS, max_turns=3, final_turn_no_tools=True)
    trace, client, _ = run([call("lookup", id=1), call("lookup", id=2), "forced answer"], cfg)
    assert [c["tools"] is None for c in client.calls] == [False, False, True]
    assert client.calls[2]["history"][-1] == {"role": "user", "text": FINAL_TURN_NUDGE}
    assert trace.ended == "answer" and trace.final_text == "forced answer"


def test_final_turn_with_a_tool_request_anyway_runs_nothing_and_ends_max_turns():
    cfg = AgentConfig(system="s", tools=TOOLS, max_turns=2, final_turn_no_tools=True)
    trace, _, world = run([call("lookup", id=1), call("lookup", id=2)], cfg)
    assert trace.ended == "max_turns" and len(world.ran) == 1


# ---------------------------------------------------------------- errors

def test_errors_go_back_to_the_model_by_default_so_it_can_retry():
    trace, client, _ = run([call("flaky"), call("flaky"), "recovered"])
    assert trace.ended == "answer" and [c.is_error for c in trace.tool_calls] == [True, False]
    first_result = client.calls[1]["history"][-1]["results"][0]
    assert first_result["result"] == {"error": "timed out"} and first_result["is_error"] is True


def test_errors_end_run_stops_at_the_first_failed_tool_call():
    cfg = AgentConfig(system="s", tools=TOOLS, errors_end_run=True)
    trace, client, _ = run([call("flaky"), "never reached"], cfg)
    assert trace.ended == "tool_error" and trace.final_text == "" and len(client.calls) == 1
    assert trace.tool_calls[0].is_error is True


def test_an_unknown_tool_is_a_tool_error_the_model_can_read():
    trace, client, _ = run([call("teleport"), "ok"])
    assert trace.tool_calls[0].is_error and "unknown tool" in trace.tool_calls[0].result["error"]


# ---------------------------------------------------------------- output wrapping and argument validation

def test_wrap_tool_output_wraps_what_the_model_sees_but_the_trace_keeps_the_raw_result():
    cfg = AgentConfig(system="s", tools=TOOLS, wrap_tool_output=True)
    trace, client, _ = run([call("lookup", id=2), "done"], cfg)
    shown = client.calls[1]["history"][-1]["results"][0]["result"]
    assert shown == '<tool_output>{"value": 20}</tool_output>'
    assert trace.tool_calls[0].result == {"value": 20}


def test_validate_args_returns_the_sentence_as_the_error_and_never_runs_the_tool():
    cfg = AgentConfig(system="s", tools=TOOLS, validate_args=True)
    script = [call("lookup", id="three"), call("lookup", id=30), call("lookup", id=3, extra=1), call("nothing"), "done"]
    trace, client, world = run(script, cfg)
    assert world.ran == []
    errors = [c.result["error"] for c in trace.tool_calls]
    assert errors == ["id must be a whole number", "id must be at most 9", "extra is not an argument of this tool (allowed: id)",
                      "unknown tool nothing"]
    assert client.calls[1]["history"][-1]["results"][0]["is_error"] is True


def test_validate_args_lets_a_good_call_through():
    trace, _, world = run([call("lookup", id=4), "ok"], AgentConfig(system="s", tools=TOOLS, validate_args=True))
    assert world.ran == [("lookup", {"id": 4})] and not trace.tool_calls[0].is_error


# ---------------------------------------------------------------- repair

def test_repair_sends_the_violations_back_once_and_counts_it():
    seen = []

    def check(task_text, trace):
        seen.append((task_text, trace.final_text, len(trace.tool_calls)))
        return ["rule 2: no figure may be invented"] if trace.final_text == "draft" else []

    cfg = AgentConfig(system="s", tools=TOOLS, max_repairs=2, repair_check=check, repair_prompt="Problems:\n{violations}\nFix them.")
    trace, client, _ = run([call("lookup", id=1), "draft", "fixed"], cfg)
    assert trace.repairs == 1 and trace.final_text == "fixed" and trace.ended == "answer" and trace.turns == 3
    assert client.calls[2]["history"][-1] == {"role": "user", "text": "Problems:\nrule 2: no figure may be invented\nFix them."}
    assert seen == [("go", "draft", 1), ("go", "fixed", 1)]


def test_repair_stops_at_max_repairs_and_keeps_the_last_reply():
    cfg = AgentConfig(system="s", tools=TOOLS, max_repairs=1, repair_check=lambda t, tr: ["still wrong"])
    trace, _, _ = run(["one", "two", "three"], cfg)
    assert trace.repairs == 1 and trace.final_text == "two" and trace.ended == "answer"


def test_no_repair_when_no_turn_is_left_or_there_is_no_check():
    cfg = AgentConfig(system="s", tools=TOOLS, max_turns=1, max_repairs=3, repair_check=lambda t, tr: ["wrong"])
    assert run(["answer"], cfg)[0].repairs == 0
    assert run(["answer"], AgentConfig(system="s", tools=TOOLS, max_repairs=3))[0].repairs == 0


def test_the_repair_check_is_code_so_the_loop_makes_no_extra_model_call():
    cfg = AgentConfig(system="s", tools=TOOLS, max_repairs=2, repair_check=lambda t, tr: [])
    _, client, _ = run(["answer"], cfg)
    assert len(client.calls) == 1


# ---------------------------------------------------------------- hooks

def test_a_blocked_tool_call_is_not_run_the_model_sees_why_and_the_run_goes_on():
    hooks = Hooks().register("before_tool_call", lambda e: Block("not on the roster") if e.tool_args.get("id") == 7 else None, name="seven_guard")
    trace, client, world = run([call("lookup", id=7), call("lookup", id=1), "done"], hooks=hooks)
    assert world.ran == [("lookup", {"id": 1})]
    assert [c.args["id"] for c in trace.tool_calls] == [1]
    blocked = trace.blocked_calls[0]
    assert (blocked.blocked, blocked.is_error, blocked.result) == ("seven_guard", True, {"error": "blocked by seven_guard: not on the roster"})
    shown = client.calls[1]["history"][-1]["results"][0]
    assert shown["is_error"] is True and shown["result"] == {"error": "blocked by seven_guard: not on the roster"}
    assert trace.ended == "answer"


def test_trace_events_list_every_hook_firing_in_order_including_on_stop():
    hooks = Hooks()
    hooks.register("before_tool_call", lambda e: None, name="g")
    hooks.register("after_tool_call", lambda e: None, "observer", name="after")
    hooks.register("on_stop", lambda e: e.trace.extra.update(stopped=e.trace.ended), "observer", name="stop")
    trace, _, _ = run([call("lookup", id=1), "done"], hooks=hooks)
    assert [(e["hook"], e["point"]) for e in trace.events] == [("g", "before_tool_call"), ("after", "after_tool_call"), ("stop", "on_stop")]
    assert all(e["type"] == "hook" and e["item_id"] == "step3/t1" for e in trace.events)
    assert trace.extra == {"stopped": "answer"}


def test_after_tool_call_sees_the_result_and_validate_failures_do_not_fire_it():
    seen = []
    hooks = Hooks().register("after_tool_call", lambda e: seen.append((e.tool_name, e.tool_result, e.is_error)), "observer")
    run([call("lookup", id=2), "done"], hooks=hooks)
    assert seen == [("lookup", {"value": 20}, False)]
    seen.clear()
    run([call("lookup", id="x"), "done"], AgentConfig(system="s", tools=TOOLS, validate_args=True), hooks=hooks)
    assert seen == []


def test_a_crashing_guard_blocks_the_call_and_a_crashing_observer_does_not_stop_the_run():
    def broken(event):
        raise RuntimeError("bug")

    hooks = Hooks().register("before_tool_call", broken, name="bad_guard").register("on_stop", broken, "observer", name="bad_observer")
    trace, _, world = run([call("lookup", id=1), "done"], hooks=hooks)
    assert world.ran == [] and trace.blocked_calls[0].blocked == "bad_guard" and trace.ended == "answer"
    assert any(e["hook"] == "bad_observer" and e["reason"].startswith("hook_error") for e in trace.events)


def test_a_blocked_model_call_ends_the_run_with_blocked_hook_name():
    hooks = Hooks().register("before_model_call", budget_guard(max_turns=2))
    client = HookedClient(ScriptedClient([call("lookup", id=1)] * 6), hooks)
    trace = run_agent(client, FakeWorld(), user_message="go", config=AgentConfig(system="s", tools=TOOLS, max_turns=6), hooks=hooks, **KW)
    assert trace.ended == "blocked:budget_guard" and trace.final_text == "" and trace.n_model_calls == 2
    assert trace.events[-1]["hook"] == "budget_guard" and trace.events[-1]["blocked"] is True


def test_run_agent_uses_the_clients_own_hooks_when_none_are_passed():
    hooks = Hooks().register("before_tool_call", lambda e: Block("no lookups"), name="no_lookups")
    client = HookedClient(ScriptedClient([call("lookup", id=1), "ok"]), hooks)
    trace = run_agent(client, FakeWorld(), user_message="go", config=AgentConfig(system="s", tools=TOOLS), **KW)
    assert trace.blocked_calls and trace.tool_calls == [] and any(e["hook"] == "no_lookups" for e in trace.events)


def test_validate_tool_args_as_a_hook_blocks_like_the_loop_option_but_apart_from_executed_calls():
    hooks = Hooks().register("before_tool_call", validate_tool_args(TOOLS))
    trace, _, world = run([call("lookup", id="x"), "done"], hooks=hooks)
    assert world.ran == [] and trace.tool_calls == [] and trace.blocked_calls[0].blocked == "validate_tool_args"


def test_a_roster_style_guard_reads_the_trace_so_far():
    def only_after_lookup(event):
        if event.tool_name != "flaky" or any(c.name == "lookup" for c in event.trace.tool_calls):
            return None
        return Block("look up first")

    hooks = Hooks().register("before_tool_call", only_after_lookup, name="order_guard")
    script = [call("flaky"), call("lookup", id=1), call("flaky"), "done"]
    trace, _, _ = run(script, hooks=hooks)
    assert [c.name for c in trace.tool_calls] == ["lookup", "flaky"] and trace.blocked_calls[0].name == "flaky"


def test_hook_counters_count_asked_tool_calls_and_model_calls():
    seen = []
    hooks = Hooks().register("before_model_call", lambda e: seen.append(dict(e.counters)))
    client = HookedClient(ScriptedClient([call("lookup", id=1), call("lookup", id=2), "done"]), hooks)
    run_agent(client, FakeWorld(), user_message="go", config=AgentConfig(system="s", tools=TOOLS), hooks=hooks, **KW)
    assert [(c["model_calls"], c["tool_calls"]) for c in seen] == [(0, 0), (1, 1), (2, 2)]


# ---------------------------------------------------------------- the readable loop matches the full one

SCENARIOS = {
    "plain answer": ([ "hi" ], {}),
    "tools then answer": ([call("lookup", id=1), call("flaky"), "done"], {}),
    "turn cap": ([call("lookup", id=1)] * 5, {"max_turns": 3}),
    "budget then answer": ([call("lookup", id=1), call("lookup", id=2), "partial"], {"max_tool_calls": 1}),
    "budget then persists": ([call("lookup", id=1)] * 6, {"max_tool_calls": 1, "max_turns": 6}),
    "final turn": ([call("lookup", id=1), "forced"], {"max_turns": 2, "final_turn_no_tools": True}),
    "final turn asks anyway": ([call("lookup", id=1), call("lookup", id=2)], {"max_turns": 2, "final_turn_no_tools": True}),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_run_agent_minimal_behaves_like_run_agent_with_the_same_three_options(name):
    script, options = SCENARIOS[name]
    full_client, mini_client = ScriptedClient(list(script)), ScriptedClient(list(script))
    full = run_agent(full_client, FakeWorld(), user_message="go", config=AgentConfig(system="sys", tools=TOOLS, **options), **KW)
    mini = run_agent_minimal(mini_client, FakeWorld(), system="sys", tools=TOOLS, user_message="go", **options, **KW)
    assert mini.to_dict() == full.to_dict()
    assert [(c["turn"], c["history"], c["tools"]) for c in mini_client.calls] == [(c["turn"], c["history"], c["tools"]) for c in full_client.calls]


def test_run_agent_minimal_is_short_enough_to_read():
    import inspect

    from build_eval.agents import loop

    assert len(inspect.getsource(loop.run_agent_minimal).splitlines()) <= 45


# ---------------------------------------------------------------- works on a recording

class Recorder:
    """Wraps a client and writes each call as a schema-1 record, the way the recorder does."""

    def __init__(self, inner):
        self.inner, self.records = inner, []

    def generate(self, **kw):
        turn = self.inner.generate(**kw)
        self.records.append(make_record(
            experiment=kw["experiment"], item_id=kw["item_id"], trial=kw["trial"], turn=kw["turn"], model=kw["model"],
            system=kw["system"], history=json.loads(json.dumps(kw["history"])), tools=kw["tools"], settings_sent={}, model_turn=turn,
            recorded_at="2026-12-07", sdk_version="none", api_surface="none", provenance="illustrative"))
        return turn


def test_a_run_recorded_from_the_loop_replays_to_the_same_trace(tmp_path):
    cfg = AgentConfig(system="sys", tools=TOOLS, wrap_tool_output=True, validate_args=True)
    recorder = Recorder(ScriptedClient([call("flaky"), call("lookup", id=2), "final"]))
    original = run_agent(recorder, FakeWorld(), user_message="go", config=cfg, **KW)
    file = recording_file(KW["experiment"], tmp_path)
    file.parent.mkdir(parents=True)
    file.write_text("".join(json.dumps(r) + "\n" for r in recorder.records), encoding="utf-8")
    replayed = run_agent(ReplayClient(tmp_path), FakeWorld(), user_message="go", config=cfg, **KW)
    assert replayed.to_dict() == {**original.to_dict(), "usage_input": replayed.usage_input, "usage_output": replayed.usage_output}
    assert replayed.final_text == "final" and len(replayed.tool_calls) == 2


def test_a_changed_prompt_on_replay_raises_the_friendly_mismatch_error(tmp_path):
    cfg = AgentConfig(system="sys", tools=TOOLS)
    recorder = Recorder(ScriptedClient(["hi"]))
    run_agent(recorder, FakeWorld(), user_message="go", config=cfg, **KW)
    file = recording_file(KW["experiment"], tmp_path)
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(recorder.records[0]) + "\n", encoding="utf-8")
    from build_eval.llm import RecordingMismatch

    with pytest.raises(RecordingMismatch, match="You changed the prompt or tools"):
        run_agent(ReplayClient(tmp_path), FakeWorld(), user_message="go", config=AgentConfig(system="a different prompt", tools=TOOLS), **KW)


def test_settings_object_or_dict_is_passed_through_as_generation_settings():
    from build_eval.config import Settings

    _, client, _ = run(["hi"], settings={"max_output_tokens": 77})
    assert client.calls[0]["settings"] == {"max_output_tokens": 77}
    trace_client = ScriptedClient(["hi"])
    run_agent(trace_client, FakeWorld(), user_message="go", config=AgentConfig(system="s"), settings=Settings(False, "m", "j", {"max_output_tokens": 5}, 4, 60, 5), **KW)
    assert trace_client.calls[0]["settings"] == {"max_output_tokens": 5}
