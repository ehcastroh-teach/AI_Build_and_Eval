"""Replay the desk agent runs in the recordings, through the real loop. No model call, no network.

WHY: a recording stores every MODEL call of a run. The tool results are not stored, because the tools are plain
code: running the same tool calls over the same fake desk gives the same answers. So to get a run's Trace (what the
graders need) we run the real loop again with a replay client that answers every model call from the file. If the
loop, the tools or the prompt changed since the recording was made, a model call finds a different request and the
replay stops with "You changed the prompt or tools". That is the check that a recording still matches the code.

    trace = replay_desk_run("03_agents_tool_loop/desk", "step3", "t8", trial=0)
    traces = replay_desk_runs("03_agents_tool_loop/desk", ["step1", "step6"], ["t1", "t8"], trials=4)

The guarded arm needs the same hooks it was recorded with: pass `hooks=desk_guard_hooks()`
(build_eval.hooks.presets), or use `hooks_factory`. Arms are "step1", "step3", "step5", "step6" and "step6_guarded".
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from build_eval.agents.desk_tools import DeskWorld
from build_eval.agents.ladder import desk_config
from build_eval.agents.loop import run_agent
from build_eval.agents.trace import Trace
from build_eval.config import Settings, load_settings
from build_eval.data.tasks import load_tasks
from build_eval.hooks.guards import privacy_guard
from build_eval.hooks.registry import Hooks
from build_eval.llm.hooked import HookedClient
from build_eval.llm.replay import ReplayClient

DESK_EXPERIMENT = "03_agents_tool_loop/desk"
GUARDED_EXPERIMENT = "07_hooks/desk_step6_guarded"
GUARDED_ARM = "step6_guarded"
ARM_STEPS = {"step1": 1, "step3": 3, "step5": 5, "step6": 6, GUARDED_ARM: 6}


def arm_step(arm: str) -> int:
    """The ladder step of an arm name: "step3" gives 3, "step6_guarded" gives 6."""
    if arm not in ARM_STEPS:
        raise ValueError(f"unknown desk arm {arm!r}; choose one of {', '.join(ARM_STEPS)}")
    return ARM_STEPS[arm]


def desk_tasks() -> dict[str, dict]:
    """tasks/desk.json as {task id: task}."""
    return {t["id"]: t for t in load_tasks("desk")}


class RecordsReplay(ReplayClient):
    """A replay client that answers from records already in memory (regrade.py has read the file once)."""

    def __init__(self, experiment: str, records: list[dict]):
        super().__init__()
        self._index[experiment] = {(r["item_id"], int(r["trial"]), int(r["turn"])): r for r in records}


def replay_client(recordings_dir: Path | None = None, hooks: Hooks | None = None, experiment: str | None = None,
                  records: list[dict] | None = None) -> HookedClient:
    """A replay client wrapped like get_client() wraps it (privacy guard first), but never live, whatever the settings say.

    Give `experiment` and `records` to replay from records already in memory instead of reading the file.
    """
    chosen = hooks if hooks is not None else Hooks()
    if not chosen.has("privacy_guard"):
        chosen.register("before_model_call", privacy_guard, name="privacy_guard", first=True)
    inner = RecordsReplay(experiment, records) if records is not None and experiment else ReplayClient(recordings_dir)
    return HookedClient(inner, chosen)


def replay_desk_run(experiment: str, arm: str, task_id: str, trial: int, recordings_dir: Path | None = None,
                    hooks: Hooks | None = None, client: HookedClient | None = None, settings: Settings | None = None) -> Trace:
    """Run one recorded desk run again with a replay client and return its Trace."""
    s = settings if settings is not None else load_settings()
    task = desk_tasks()[task_id]
    use = client if client is not None else replay_client(recordings_dir, hooks)
    return run_agent(
        use, DeskWorld(task_id), experiment=experiment, item_id=f"{arm}/{task_id}", trial=trial, model=s.under_test,
        user_message=task["user_message"], config=desk_config(arm_step(arm)), settings=s.generation,
        hooks=hooks if hooks is not None else getattr(use, "hooks", None),
    )


def replay_desk_runs(experiment: str, arms: Iterable[str], tasks: Iterable[str], trials: int, recordings_dir: Path | None = None,
                     hooks_factory: Callable[[], Hooks] | None = None, settings: Settings | None = None,
                     records: list[dict] | None = None) -> list[Trace]:
    """Every (arm, task, trial) of an experiment, in that order. One client (and one Hooks object) serves them all.

    `records` (optional) are the experiment's records already read from the file; without them the file is read.
    """
    hooks = hooks_factory() if hooks_factory is not None else None
    client = replay_client(recordings_dir, hooks, experiment, records)
    out = []
    for arm in arms:
        for task_id in tasks:
            for trial in range(trials):
                out.append(replay_desk_run(experiment, arm, task_id, trial, hooks=client.hooks, client=client, settings=settings))
    return out
