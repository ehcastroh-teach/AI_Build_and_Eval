"""Read the agent's final reply: a <narrative> block and a <claims> block of JSON.

WHY: the contract (skills/ames_market_dashboard/references/narrative-contract.md) is a REQUEST to the model.
This parser is the GUARANTEE: it runs every time and says plainly when the request was not honored. The same
idea as build_eval.prompting.contracts.extract_reply, for this reply's shape.
"""
from __future__ import annotations

import json
import re

_BLOCK = {name: re.compile(rf"<{name}>(.*?)</{name}>", re.DOTALL) for name in ("narrative", "claims")}
METRICS = (
    "n_sales", "median_price", "median_price_ci", "median_price_per_sqft", "highest", "lowest", "r_squared",
    "typical_error", "per_100_sqft", "per_quality_point", "estimate", "prediction_interval", "last_month",
)


def parse_reply(text: str) -> dict:
    """{"narrative": str, "claims": [dict], "ok": bool, "problems": [str]}. Never raises."""
    text = text or ""
    problems: list[str] = []
    found = {name: pattern.search(text) for name, pattern in _BLOCK.items()}
    narrative = found["narrative"].group(1).strip() if found["narrative"] else ""
    if not narrative:
        problems.append("no <narrative> block: the whole reply is shown as the narrative")
        narrative = _BLOCK["claims"].sub("", text).strip()
    claims: list[dict] = []
    if not found["claims"]:
        problems.append("no <claims> block: nothing in the reply can be checked automatically")
    else:
        try:
            parsed = json.loads(found["claims"].group(1))
        except ValueError as exc:
            parsed = None
            problems.append(f"the <claims> block is not valid JSON ({exc.msg})")
        if parsed is not None and not isinstance(parsed, list):
            problems.append("the <claims> block must be a JSON list")
        for index, claim in enumerate(parsed if isinstance(parsed, list) else []):
            if not isinstance(claim, dict):
                problems.append(f"claim {index + 1} is not a JSON object")
                continue
            if claim.get("metric") not in METRICS:
                problems.append(f"claim {claim.get('id', index + 1)} has an unknown metric {claim.get('metric')!r}")
            if not isinstance(claim.get("text"), str) or not claim["text"].strip():
                problems.append(f"claim {claim.get('id', index + 1)} has no text")
            claims.append({**claim, "id": str(claim.get("id") or f"c{index + 1}")})
    return {"narrative": narrative, "claims": claims, "ok": not problems, "problems": problems}
