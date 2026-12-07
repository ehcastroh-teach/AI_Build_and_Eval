"""Ready-made hook sets, so a notebook and a script build the SAME guards and replay the SAME recordings.

WHY: a guard that blocks a call changes what the model sees next, so a guarded run is a different request
history from an unguarded one. The recording of the guarded arm (07_hooks/desk_step6_guarded) was made with
exactly the guards listed here. If a notebook registered a different set (another cap, one guard missing), the
replay would not find the same requests and would raise "You changed the prompt or tools". One function that
every caller uses removes that risk.

    from build_eval.hooks.presets import desk_guard_hooks
    hooks = desk_guard_hooks()                  # roster guard + argument checker + a budget floor
    client = get_client(hooks=hooks)            # privacy_guard is added by get_client, in every mode
    trace = run_agent(client, DeskWorld("t8"), ..., config=desk_config(6), hooks=hooks)

What is installed (in this order, and the first Block wins):
  before_tool_call   validate_tool_args   the arguments must fit the step 6 declaration (no extra keys, right types)
  before_tool_call   roster_guard         assign only an agent get_roster returned; escalate only with an allowed reason
  before_model_call  budget_guard         a floor under the loop's own caps: 8 model calls, 8 tool calls, 60,000 tokens

`policy` is the roster guard's policy: "block" (default) refuses, "ask_human" asks a person but only when
build_eval.hooks.guards.INTERACTIVE is True (a headless run blocks, so nothing waits for a keyboard).
"""
from __future__ import annotations

from build_eval.hooks.guards import budget_guard, roster_guard, validate_tool_args
from build_eval.hooks.registry import Hooks

# The floor sits ABOVE the loop's own caps (6 turns, 6 tool calls at steps 5 and 6) so it never changes a
# normal run. It is the guard that still holds if someone raises those caps by mistake.
BUDGET_MAX_TURNS = 8
BUDGET_MAX_TOOL_CALLS = 8
BUDGET_MAX_TOKENS = 60_000
GUARDED_STEP = 6


def desk_guard_hooks(policy: str = "block") -> Hooks:
    """The Hooks object of the guarded desk arm: argument checker, roster guard and a budget floor."""
    from build_eval.agents.desk_declarations import tool_declarations  # lazy: keeps this module light to import

    hooks = Hooks()
    hooks.register("before_tool_call", validate_tool_args(tool_declarations(GUARDED_STEP)), name="validate_tool_args")
    hooks.register("before_tool_call", roster_guard(policy), name="roster_guard")
    hooks.register(
        "before_model_call",
        budget_guard(max_turns=BUDGET_MAX_TURNS, max_tool_calls=BUDGET_MAX_TOOL_CALLS, max_tokens=BUDGET_MAX_TOKENS),
        name="budget_guard",
    )
    return hooks


def corkscrew_guard_hooks() -> Hooks:
    """Homework (Corkscrew): the reserve_bottles guard (unknown customer, customer not age-verified, quantity above stock)."""
    from build_eval.hooks.homework_guards import reserve_bottles_guard  # lazy: reads the Corkscrew data files on first use

    return Hooks().register("before_tool_call", reserve_bottles_guard(), name="reserve_bottles_guard")


def greenhouse_schema_hooks() -> Hooks:
    """Homework (Greenhouse): validate_tool_args on the Greenhouse declarations (each measurement a number from 0 to 10 cm)."""
    from build_eval.agents.greenhouse_declarations import tool_declarations

    return Hooks().register("before_tool_call", validate_tool_args(tool_declarations()), name="validate_tool_args")
