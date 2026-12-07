"""Check each claim the agent made against the numbers the skill's script computed.

WHY: the agent writes sentences; the script computed numbers. A claim is trustworthy only if the two agree.
This is the build-time check (Python, against analyze.py's output). The dashboard runs a second, independent
check in the browser, recomputing every claim from the raw sales rows in JavaScript. Two implementations that
agree are much harder to fool than one.

Each result has a verdict:
  verified       the stated value matches the script's value within the tolerance
  contradicted   it does not: the agent said something the data do not support
  unanchored     the claim's text is not in the narrative, so a reader never sees what was checked
  unknown        the claim names a metric or neighborhood the script did not compute
"""
from __future__ import annotations

import re

# How far a stated value may sit from the computed one and still count as the same number.
TOLERANCE = {
    "n_sales": 0, "median_price": 500, "median_price_ci": 500, "median_price_per_sqft": 0.5, "r_squared": 0.005,
    "typical_error": 500, "per_100_sqft": 50, "per_quality_point": 50, "estimate": 500,
    "prediction_interval": 500, "last_month": 0,
}
# Which dashboard panel shows the evidence for each metric ("show me" scrolls there).
PANEL = {
    "n_sales": "years", "median_price": "compare", "median_price_ci": "compare", "median_price_per_sqft": "compare",
    "highest": "compare", "lowest": "compare", "r_squared": "scatter", "typical_error": "scatter",
    "per_100_sqft": "scatter", "per_quality_point": "scatter", "estimate": "scatter",
    "prediction_interval": "scatter", "last_month": "years",
}
_FIELD = {
    ("n_sales", "normal"): "n_normal", ("n_sales", "all"): "n_all",
    ("median_price", "normal"): "median_price_normal", ("median_price", "all"): "median_price_all",
    ("median_price_ci", "normal"): "median_price_normal_ci95",
    ("median_price_per_sqft", "normal"): "median_price_per_sqft_normal",
}
_MODEL_FIELD = {"r_squared": "r_squared", "typical_error": "typical_error", "per_100_sqft": "per_100_sqft",
                "per_quality_point": "per_quality_point"}


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _close(stated, actual, tol) -> bool:
    if isinstance(actual, list):
        return isinstance(stated, list) and len(stated) == len(actual) and all(
            _close(s, a, tol) for s, a in zip(stated, actual))
    if isinstance(stated, bool) or not isinstance(stated, (int, float)) or actual is None:
        return False
    return abs(stated - actual) <= tol


def actual_value(claim: dict, bundle: dict):
    """The script's value for a claim, or (None, reason) when the script did not compute it."""
    summary = bundle["summary"]
    hoods = {h["code"]: h for h in summary["neighborhoods"]}
    metric, basis = claim.get("metric"), claim.get("basis", "normal")
    if metric in _MODEL_FIELD:
        return summary["price_model"][_MODEL_FIELD[metric]], ""
    if metric in ("estimate", "prediction_interval"):
        home = summary["price_model"].get("home") or {}
        if (home.get("area"), home.get("quality")) != (claim.get("area"), claim.get("quality")):
            return None, "the script priced no home with that area and quality"
        return (home["estimate"] if metric == "estimate" else home["prediction_interval_95"]), ""
    if metric == "last_month":
        rows = bundle["rows"]
        months = [m for y, m in zip(rows["year"], rows["month"]) if y == claim.get("year")]
        return (max(months) if months else None), ("" if months else "no sales in that year")
    if metric in ("highest", "lowest"):
        field = _FIELD.get((claim.get("of"), basis))
        if field is None:
            return None, f"cannot rank on {claim.get('of')!r} with basis {basis!r}"
        ranked = sorted((h for h in hoods.values() if h.get(field) is not None), key=lambda h: h[field])
        if not ranked:
            return None, "nothing to rank"
        return (ranked[-1] if metric == "highest" else ranked[0])["code"], ""
    field = _FIELD.get((metric, basis))
    if field is None:
        return None, f"the script has no {metric} on basis {basis!r}"
    if claim.get("hood") not in hoods:
        return None, f"the script did not analyze {claim.get('hood')!r}"
    return hoods[claim["hood"]][field], ""


def check_claim(claim: dict, bundle: dict, narrative: str) -> dict:
    metric = claim.get("metric")
    out = {k: claim.get(k) for k in ("id", "text", "metric", "hood", "basis", "of", "area", "quality", "year")
           if claim.get(k) is not None}
    out["stated"] = claim.get("hood") if metric in ("highest", "lowest") else claim.get("value")
    out["panel"] = PANEL.get(metric, "compare")
    actual, reason = actual_value(claim, bundle)
    out["actual"] = actual
    if actual is None:
        out.update(verdict="unknown", detail=reason)
    elif metric in ("highest", "lowest"):
        good = actual == claim.get("hood")
        out.update(verdict="verified" if good else "contradicted",
                   detail=f"{metric} on {claim.get('of')} is {actual}" + ("" if good else f", not {claim.get('hood')}"))
    else:
        tol = TOLERANCE.get(metric, 0)
        good = _close(claim.get("value"), actual, tol)
        out["tolerance"] = tol
        out.update(verdict="verified" if good else "contradicted",
                   detail=f"script says {actual}" + (f" (tolerance {tol})" if tol else "") + ("" if good else f"; the claim says {claim.get('value')}"))
    if _squash(claim.get("text", "")) not in _squash(narrative):
        out.update(verdict="unanchored", detail="the claim's text does not appear in the narrative")
    return out


def check_claims(claims: list[dict], bundle: dict, narrative: str) -> list[dict]:
    return [check_claim(c, bundle, narrative) for c in claims]
