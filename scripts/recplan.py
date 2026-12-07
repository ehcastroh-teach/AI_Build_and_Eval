"""Read recordings/plan.toml: what the owner records, and what the illustrative generator fills.

WHY a module of its own: the generator, regrade.py, run_eval.py and the tests all need the plan, and
none of them should need the others. Scripts put the repo root and scripts/ on sys.path, then
`from recplan import load_plan`.

An entry (one [[experiment]] table) has the fields of PlanEntry. A record's item_id is
"<arm>/<task>", for example "v4/t2", and trials are numbered from 0.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from build_eval.config import path as repo_path

PLAN_RELATIVE = ("recordings", "plan.toml")
STATUSES = ("planned", "implemented")
TRACKS = ("prompting", "agents", "skills", "judge", "hooks", "homework")


@dataclass(frozen=True)
class PlanEntry:
    """One [[experiment]] table of recordings/plan.toml."""

    id: str
    notebook: str
    track: str
    scenario: str
    arms: tuple[str, ...]
    tasks: tuple[str, ...]
    trials: int
    turns: int
    calls: int
    status: str

    @property
    def n_cells(self) -> int:
        """Number of (arm, task) cells."""
        return len(self.arms) * len(self.tasks)

    @property
    def implemented(self) -> bool:
        return self.status == "implemented"

    def cells(self) -> Iterator[tuple[str, str, int]]:
        """Every (arm, task, trial) in a fixed order: arm, then task, then trial (trial is 0-based)."""
        for arm in self.arms:
            for task in self.tasks:
                for trial in range(self.trials):
                    yield arm, task, trial

    @staticmethod
    def item_id(arm: str, task: str) -> str:
        """The item_id used in records: "<arm>/<task>", for example "v4/t2"."""
        return f"{arm}/{task}"


def _entry_from_table(table: dict) -> PlanEntry:
    needed = ("id", "notebook", "track", "scenario", "arms", "tasks", "trials", "turns", "calls", "status")
    missing = [key for key in needed if key not in table]
    if missing:
        raise ValueError(f"plan.toml entry {table.get('id', '?')!r} is missing: {', '.join(missing)}")
    if table["status"] not in STATUSES:
        raise ValueError(f"plan.toml entry {table['id']!r}: status must be one of {STATUSES}")
    if table["track"] not in TRACKS:
        raise ValueError(f"plan.toml entry {table['id']!r}: track must be one of {TRACKS}")
    return PlanEntry(
        id=table["id"], notebook=table["notebook"], track=table["track"], scenario=table["scenario"],
        arms=tuple(table["arms"]), tasks=tuple(table["tasks"]), trials=int(table["trials"]),
        turns=int(table["turns"]), calls=int(table["calls"]), status=table["status"],
    )


def load_plan(plan_path: Path | None = None) -> list[PlanEntry]:
    """Read recordings/plan.toml (or the file given) into PlanEntry objects, in file order."""
    target = Path(plan_path) if plan_path is not None else repo_path(*PLAN_RELATIVE)
    with target.open("rb") as handle:
        raw = tomllib.load(handle)
    entries = [_entry_from_table(table) for table in raw.get("experiment", [])]
    ids = [entry.id for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("plan.toml has a duplicated experiment id")
    return entries
