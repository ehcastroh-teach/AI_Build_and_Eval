"""Shared pieces of the illustrative-recordings generator: the plan, the registry, the record helper.

WHY this file exists: scripts/make_illustrative_recordings.py fills every planned cell of
recordings/plan.toml with made-up (illustrative) model replies, so the course runs offline before the
owner has recorded real ones. Each experiment has one small "builder" function that makes its records.
Builders live in scripts/illustrative/<track>.py and register themselves here, so a new track never
touches the generator itself.

Nothing in this folder calls a model or a network. Every record is marked provenance "illustrative".

How to add a builder (this is the whole recipe):

    from illustrative.core import PlanEntry, cell_rng, register, illustrative_record

    @register("01_prompting_with_gemini/reggie")
    def build_reggie(entry: PlanEntry) -> list[dict]:
        records = []
        for arm, task, trial in entry.cells():
            rng = cell_rng(entry.id, arm, task, trial)        # same numbers on every run
            ...
            records.append(illustrative_record(entry, item_id=f"{arm}/{task}", trial=trial, turn=0,
                                               model=..., system=..., history=[...], tools=None,
                                               settings_sent={...}, text=reply, rng=rng))
        return records
"""

from __future__ import annotations

import importlib
import random
from collections.abc import Callable
from pathlib import Path

from build_eval.llm.replay import make_record
from build_eval.llm.types import FunctionCall, ModelTurn, Usage
from recplan import TRACKS, PlanEntry, load_plan  # noqa: F401  (re-exported: builders import them from here)

SEED = 20261207  # the date of the build; change it and every illustrative number changes
RECORDED_AT = "2026-12-07"  # a fixed date, so the generator is byte-stable on every day it runs
PROVENANCE = "illustrative"
MODEL_ID = "ILLUSTRATIVE-NOT-A-MODEL"
SDK_VERSION = "none"
API_SURFACE = "illustrative"


# ---------------------------------------------------------------------------------------------
# The registry: experiment id -> builder
# ---------------------------------------------------------------------------------------------

Builder = Callable[[PlanEntry], list[dict]]
REGISTRY: dict[str, Builder] = {}


def register(experiment: str) -> Callable[[Builder], Builder]:
    """Decorator: `@register("01_prompting_with_gemini/reggie")` makes the function that builds that file."""

    def wrap(builder: Builder) -> Builder:
        if experiment in REGISTRY:
            raise ValueError(f"A builder is already registered for {experiment!r}.")
        REGISTRY[experiment] = builder
        return builder

    return wrap


def load_builders() -> None:
    """Import scripts/illustrative/<track>.py for every track that has a file (so its builders register)."""
    folder = Path(__file__).resolve().parent
    for track in TRACKS:
        if (folder / f"{track}.py").is_file():
            importlib.import_module(f"illustrative.{track}")


# ---------------------------------------------------------------------------------------------
# Helpers for builders
# ---------------------------------------------------------------------------------------------

def cell_rng(*keys: object) -> random.Random:
    """A random generator that depends only on SEED and the keys, never on the order cells are built in.

    random.Random(str) seeds from the text with SHA-512, so it does not depend on PYTHONHASHSEED and
    gives the same numbers on every machine and every run.
    """
    return random.Random("|".join([str(SEED), *(str(k) for k in keys)]))


def rough_tokens(text: str) -> int:
    """About 4 characters per token (a rule of thumb, good enough for made-up usage numbers)."""
    return max(1, round(len(text) / 4))


def plausible_latency_ms(rng: random.Random, output_tokens: int) -> int:
    """A believable latency: a fixed start-up cost, a per-token cost, and some jitter."""
    return 280 + 7 * output_tokens + rng.randint(0, 220)


def illustrative_record(
    entry: PlanEntry,
    *,
    item_id: str,
    trial: int,
    turn: int,
    model: str,
    system: str,
    history: list[dict],
    tools: list[dict] | None,
    settings_sent: dict | None,
    text: str,
    rng: random.Random,
    function_calls: list[dict] | None = None,
    finish_reason: str = "STOP",
) -> dict:
    """Build one schema-version-1 record, marked illustrative, through build_eval.llm.replay.make_record.

    The request hash comes from the same function the replay client uses, so a notebook that sends
    this exact request finds this exact reply. Usage and latency are made up from the text lengths
    and `rng` (deterministic).
    """
    prompt_tokens = rough_tokens(system) + sum(
        rough_tokens(str(message.get("text") or message.get("results") or "")) for message in history
    )
    output_tokens = rough_tokens(text) + sum(rough_tokens(str(fc.get("args"))) + 6 for fc in function_calls or [])
    usage = Usage(input=prompt_tokens + rng.randint(-12, 12), output=max(1, output_tokens + rng.randint(-4, 4)), thinking=None)
    turn_obj = ModelTurn(
        text=text,
        function_calls=[FunctionCall.from_dict(fc) for fc in function_calls or []],
        raw_parts=[],
        finish_reason=finish_reason,
        usage=usage,
        latency_ms=plausible_latency_ms(rng, usage.output),
        model_id=MODEL_ID,
        provenance=PROVENANCE,
    )
    return make_record(
        experiment=entry.id,
        item_id=item_id,
        trial=trial,
        turn=turn,
        model=model,
        system=system,
        history=history,
        tools=tools,
        settings_sent=settings_sent,
        model_turn=turn_obj,
        recorded_at=RECORDED_AT,
        sdk_version=SDK_VERSION,
        api_surface=API_SURFACE,
        provenance=PROVENANCE,
    )
