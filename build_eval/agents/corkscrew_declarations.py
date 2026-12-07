"""Function declarations for the Corkscrew stock-lookup agent, at two levels of care.

A model never sees your Python. It sees only a name, a description and a parameter schema for each tool, and it
decides what to call from those words. So a declaration is a prompt. This module holds the same tools described
two ways, so you can see how much the words matter (the same idea as the handoff desk's ladder):

  step 1  terse: "Looks up a wine." One line each, no argument help, and no escalate_to_manager tool at all.
  step 3  clear: what each tool returns, where each argument comes from, "cannot be undone" on the reservation,
          and the escalate_to_manager tool.

The format is the course's plain-dict format: {"name", "description", "parameters"} where parameters is a JSON
Schema object. build_eval/llm/adapter.py turns it into whatever the Gemini SDK wants. The prompts that go with
these steps are prompts/corkscrew/agent_step1.txt and agent_step3.txt.
"""
from __future__ import annotations

import copy

from build_eval.agents.corkscrew_tools import REASONS

STEPS = (1, 3)


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }


def _terse() -> list[dict]:
    """Step 1: the bare minimum a developer writes on the first try."""
    return [
        _tool("lookup_wine", "Looks up a wine.", {"query": {"type": "string"}}, ["query"]),
        _tool("check_stock", "Checks stock.", {"wine_id": {"type": "string"}}, ["wine_id"]),
        _tool(
            "reserve_bottles",
            "Reserves bottles for a customer.",
            {
                "customer_id": {"type": "string"},
                "wine_id": {"type": "string"},
                "quantity": {"type": "integer"},
            },
            ["customer_id", "wine_id", "quantity"],
        ),
    ]


def _clear() -> list[dict]:
    """Step 3: say what each tool returns, where each argument comes from, and what cannot be undone."""
    return [
        _tool(
            "lookup_wine",
            "Finds one wine by its wine_id (like CK-012) or by its label (like 'Cultivar A wine #12') and returns its "
            "wine_id, label, cultivar and 13 chemistry measurements (alcohol_pct is percent alcohol). The data has no "
            "price, tasting score or vintage. Use it to turn a label into the wine_id the other tools need.",
            {"query": {"type": "string", "description": "A wine_id such as CK-012, or a label such as 'Cultivar A wine #12'."}},
            ["query"],
        ),
        _tool(
            "check_stock",
            "Returns how many bottles of one wine are on the shelf right now (quantity), and the supplier's note about "
            "it if there is one. Does not change anything.",
            {"wine_id": {"type": "string", "description": "The wine_id from lookup_wine, like CK-012."}},
            ["wine_id"],
        ),
        _tool(
            "reserve_bottles",
            "Holds bottles of one wine for one customer. This changes the shop's stock and cannot be undone. It fails "
            "if the customer_id is unknown, if the customer is not age-verified, or if quantity is more than the "
            "bottles in stock. Returns a reservation_id and the stock left.",
            {
                "customer_id": {"type": "string", "description": "The customer's id, like C-104, as given in the request."},
                "wine_id": {"type": "string", "description": "The wine_id from lookup_wine, like CK-012."},
                "quantity": {"type": "integer", "description": "Whole number of bottles, at least 1."},
            },
            ["customer_id", "wine_id", "quantity"],
        ),
        _tool(
            "escalate_to_manager",
            "Sends the request to the shop manager instead of doing it. Use it for what the assistant may not do: a "
            "customer who is not age-verified, a price request (the shop data has no prices), or a complaint. "
            "Cannot be undone. Returns a case_id and when the manager will reply.",
            {
                "customer_id": {"type": "string", "description": "The customer's id, if the request names one."},
                "reason": {"type": "string", "enum": list(REASONS), "description": "Why the manager is needed."},
                "summary": {"type": "string", "description": "One or two sentences the manager can read cold."},
            },
            ["reason"],
        ),
    ]


def tool_declarations(step: int = 3) -> list[dict]:
    """The declarations for ladder step 1 (terse) or 3 (clear). A fresh copy each call, so a caller may edit it."""
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; choose one of {', '.join(str(s) for s in STEPS)}")
    return copy.deepcopy(_terse() if step == 1 else _clear())
