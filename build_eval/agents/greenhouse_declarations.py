"""Function declarations for the Greenhouse tool stubs (classify_sample and lookup_sample).

Same plain-dict format as the Corkscrew and desk declarations: {"name", "description", "parameters"}.

The four measurements carry `minimum` and `maximum` (0 and 10, in cm). That is the schema a guard checks before
the tool runs: a petal length of 51 (someone typed millimetres) is outside it.
"""
from __future__ import annotations

import copy

from build_eval.agents.greenhouse_tools import ARGS, MEASURE_RANGE

_WHAT = {
    "sepal_length": "Sepal length in centimetres.",
    "sepal_width": "Sepal width in centimetres.",
    "petal_length": "Petal length in centimetres.",
    "petal_width": "Petal width in centimetres.",
}


def _declarations() -> list[dict]:
    lo, hi = MEASURE_RANGE
    props = {
        arg: {"type": "number", "minimum": lo, "maximum": hi, "description": _WHAT[arg] + f" From {lo:g} to {hi:g}."}
        for arg in ARGS
    }
    return [
        {
            "name": "classify_sample",
            "description": "Guesses the iris species (setosa, versicolor or virginica) from four measurements in centimetres, "
                           "using a simple rule of thumb. Each measurement must be a number from 0 to 10; a value in "
                           "millimetres is an error. Returns the species and the rule that fired.",
            "parameters": {"type": "object", "properties": props, "required": list(ARGS)},
        },
        {
            "name": "lookup_sample",
            "description": "Returns the four measurements, in centimetres, of one plant by sample id (GH-001 to GH-150). "
                           "It does not say the species: use classify_sample for that.",
            "parameters": {
                "type": "object",
                "properties": {"sample_id": {"type": "string", "description": "A sample id such as GH-051."}},
                "required": ["sample_id"],
            },
        },
    ]


def tool_declarations() -> list[dict]:
    """Both Greenhouse tools. A fresh copy each call, so a caller may edit it."""
    return copy.deepcopy(_declarations())
