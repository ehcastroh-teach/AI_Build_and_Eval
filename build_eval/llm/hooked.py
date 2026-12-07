"""HookedClient: wrap any model client so hooks run around every model call.

WHY: prompting (one call, no loop) and agents (many calls) both go through a client, so putting the model-call
hooks HERE covers both. The wrapped client is untouched: it can be a ReplayClient, a LiveClient or a
ScriptedClient. This file imports nothing from google.genai and opens no network connection.

What happens on one call:
  1. fire before_model_call. A guard that blocks raises RunBlocked: the request never reaches the client.
  2. call the inner client. If it raises, fire on_error and re-raise the same exception.
  3. update the run counters (model calls and tokens) and fire after_model_call.

Tool hooks and on_stop are fired by run_agent, which owns the loop.
"""
from __future__ import annotations

from build_eval.hooks.registry import HookEvent, Hooks, RunBlocked
from build_eval.llm.types import Client, ModelTurn


class HookedClient:
    """Implements the Client protocol. `inner` is the real client; `hooks` is the Hooks it fires."""

    def __init__(self, client: Client, hooks: Hooks):
        self.inner = client
        self.hooks = hooks

    def generate(
        self,
        *,
        experiment: str,
        item_id: str,
        trial: int,
        turn: int,
        model: str,
        system: str,
        history: list[dict],
        tools: list[dict] | None,
        settings: dict | None = None,
    ) -> ModelTurn:
        hooks = self.hooks
        hooks.ensure_run(experiment, item_id, trial)
        request = {"model": model, "system": system, "history": history, "tools": tools}
        where = {"experiment": experiment, "item_id": item_id, "trial": trial, "turn": turn}
        block = hooks.fire(HookEvent("before_model_call", request=request, **where))
        if block is not None:
            raise RunBlocked(block.reason, block.hook)
        try:
            result = self.inner.generate(
                experiment=experiment, item_id=item_id, trial=trial, turn=turn, model=model, system=system,
                history=history, tools=tools, settings=settings,
            )
        except Exception as exc:
            hooks.fire(HookEvent("on_error", error=exc, request=request, **where))
            raise
        hooks.bump("model_calls")
        hooks.bump("turns")
        hooks.bump("input_tokens", result.usage.input)
        hooks.bump("output_tokens", result.usage.output)
        hooks.fire(HookEvent("after_model_call", request=request, response=result, **where))
        return result
