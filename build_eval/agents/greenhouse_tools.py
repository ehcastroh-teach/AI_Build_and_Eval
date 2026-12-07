"""The Greenhouse nursery's two tool stubs. Deterministic, no network.

  classify_sample, lookup_sample

Greenhouse is a fictional plant nursery. The flowers are real: 150 iris plants from Fisher's 1936 data (bundled
with scikit-learn). `GreenhouseWorld(task_id)` has the same protocol as DeskWorld and CorkscrewWorld:
`world.call(name, tool_input)` returns `(result, is_error)`.

classify_sample is a rule of thumb, not a trained model: three if-statements read off the real iris ranges.
It is "schema-checkable": each of the four measurements is a number from 0 to 10 cm, and anything else (a
measurement in millimetres, a word, a missing value) is an error. That makes it the Greenhouse twin of
Corkscrew's reserve_bottles: a tool with a rule a hook can enforce before the tool runs.

lookup_sample returns a plant's four measurements by id (GH-001 to GH-150). It does not say the species: that is
what classify_sample is for.
"""
from __future__ import annotations

import inspect
from functools import lru_cache

from build_eval.data.homework_facts import FICTION_NURSERY, REAL_IRIS
from build_eval.data.wine import IRIS_COLUMNS, load_greenhouse

REAL = REAL_IRIS
FICTION = FICTION_NURSERY
TOOL_NAMES = ["classify_sample", "lookup_sample"]
MEASURE_RANGE = (0.0, 10.0)  # cm, inclusive: the schema every measurement argument must meet
ARGS = ("sepal_length", "sepal_width", "petal_length", "petal_width")  # tool argument names (cm)
COLUMNS = dict(zip(ARGS, IRIS_COLUMNS.values()))  # tool argument name -> column in the data frame

# The three rules, in order. Petal length under 2.5 cm is setosa; a short, narrow petal is versicolor; the rest are virginica.
SETOSA_PETAL_LENGTH = 2.5
VERSICOLOR_PETAL_LENGTH = 4.95
VERSICOLOR_PETAL_WIDTH = 1.75


@lru_cache(maxsize=1)
def samples() -> dict[str, dict]:
    """The 150 plants as {sample_id: {"measurements": {...}, "species": ...}} (read once)."""
    out = {}
    for _, row in load_greenhouse().iterrows():
        out[str(row["plant_id"])] = {
            "measurements": {arg: float(row[col]) for arg, col in COLUMNS.items()},
            "species": str(row["species"]),
        }
    return out


def rule_species(petal_length: float, petal_width: float) -> tuple[str, str]:
    """(species, the rule that fired) for one plant. Only the petal matters to this rule of thumb."""
    if petal_length < SETOSA_PETAL_LENGTH:
        return "setosa", f"petal_length under {SETOSA_PETAL_LENGTH} cm"
    if petal_width < VERSICOLOR_PETAL_WIDTH and petal_length < VERSICOLOR_PETAL_LENGTH:
        return "versicolor", f"petal_width under {VERSICOLOR_PETAL_WIDTH} cm and petal_length under {VERSICOLOR_PETAL_LENGTH} cm"
    return "virginica", "neither of the first two rules fired"


def _number(v: object) -> float | None:
    """v as a float if it is a real number (not a bool), else None."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class GreenhouseWorld:
    """The tools one run sees. Stateless apart from the task id, which a task may use to script a failure."""

    def __init__(self, task_id: str):
        self.task_id = task_id

    def classify_sample(self, sepal_length=None, sepal_width=None, petal_length=None, petal_width=None):
        """Guess the iris species from four measurements in cm. A rule of thumb, not a trained model."""
        values = {}
        for name, raw in zip(ARGS, (sepal_length, sepal_width, petal_length, petal_width)):
            v = _number(raw)
            lo, hi = MEASURE_RANGE
            if v is None or not lo <= v <= hi:
                return {"error": f"{name} must be a number from {lo:g} to {hi:g} (cm), got {raw!r}"}, True
            values[name] = v
        species, rule = rule_species(values["petal_length"], values["petal_width"])
        return {
            "species": species, "rule_fired": rule, "inputs_cm": values,
            "note": "A rule of thumb read off the iris data, not a trained model. Plants near a boundary can be wrong.",
            "source": FICTION,
        }, False

    def lookup_sample(self, sample_id=None):
        """One plant's four measurements (cm) by id. The species is not included."""
        sid = str(sample_id or "").strip().upper()
        row = samples().get(sid)
        if row is None:
            return {"error": f"no sample {sample_id}. Ids look like GH-051 and run from GH-001 to GH-150"}, True
        return {"sample_id": sid, "measurements_cm": dict(row["measurements"]),
                "note": "Species is not recorded here. Use classify_sample.", "source": REAL}, False

    def call(self, name: str, tool_input: dict) -> tuple[object, bool]:
        """Run one tool call. Bad input becomes an error result the model can read, not a crash."""
        fn = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            return {"error": f"unknown tool {name}"}, True
        if not isinstance(tool_input, dict):
            return {"error": "the arguments must be a JSON object"}, True
        known = set(inspect.signature(fn).parameters)
        try:
            return fn(**{k: v for k, v in tool_input.items() if k in known})
        except Exception as e:  # noqa: BLE001 - report to the model as a tool error
            return {"error": f"{type(e).__name__}: {e}"}, True
