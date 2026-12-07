"""The Ames sales file, and the facts the course quotes from it.

WHY this module exists: every number in a task (the median price, the estimate for 1,800 sq ft, a
neighborhood's median) must come from the data, not from memory. The functions here compute them, and
tests compare them with the numbers written in tasks/*.json, so the two cannot drift apart.

Ames, Iowa, 2006-2010: 2,930 sales, 82 columns (De Cock 2011). See data/DATA_NOTICE.md.

Only the standard library is imported at the top, so the desk tools stay stdlib-only. pandas and numpy are
imported inside the two functions that need them.
"""
from __future__ import annotations

import csv
import hashlib
import statistics
from functools import lru_cache
from pathlib import Path

from build_eval.config import path

AMES_SHA256 = "e4da1dc91445cb6b798a7dcd6fdfe0a225659d10be7b298fd62513678fc0f5ab"
N_ROWS = 2930
N_COLUMNS = 82


def ames_path() -> Path:
    """Where data/ames.csv lives, found from the repo root (never from the current folder)."""
    return path("data", "ames.csv")


def file_sha256(csv_path: Path | None = None) -> str:
    """SHA-256 of the file's bytes. A different hash means someone edited the data."""
    target = csv_path or ames_path()
    return hashlib.sha256(target.read_bytes()).hexdigest()


def verify_ames() -> bool:
    """True when data/ames.csv is exactly the file the course was written against."""
    return file_sha256() == AMES_SHA256


def load_ames():
    """The whole file as a pandas DataFrame (2,930 rows, 82 columns).

    Column names are the file's own, such as "Overall.Qual" and "Yr.Sold". The two focal columns are
    called "price" and "area".
    """
    import pandas as pd

    return pd.read_csv(ames_path(), encoding="utf-8")


@lru_cache(maxsize=1)
def _sales_tuple() -> tuple[dict, ...]:
    with ames_path().open(encoding="utf-8", newline="") as handle:
        return tuple(
            {
                "pid": int(r["PID"]),
                "hood": r["Neighborhood"],
                "area": int(r["area"]),
                "price": int(r["price"]),
                "year_built": int(r["Year.Built"]),
                "yr_sold": int(r["Yr.Sold"]),
                "mo_sold": int(r["Mo.Sold"]),
                "sale_condition": r["Sale.Condition"],
                "overall_qual": int(r["Overall.Qual"]),
            }
            for r in csv.DictReader(handle)
        )


def sales_rows() -> list[dict]:
    """The file as plain dicts with the columns the desk tools use (read once, then cached).

    Keys: pid, hood, area, price, year_built, yr_sold, mo_sold, sale_condition, overall_qual.
    Treat the rows as read-only.
    """
    return list(_sales_tuple())


# ---------------------------------------------------------------------------------------------
# Facts the tasks quote. Each one is computed here, never typed.
# ---------------------------------------------------------------------------------------------

def median_price() -> int:
    """The median sale price over all 2,930 sales."""
    return int(statistics.median(r["price"] for r in _sales_tuple()))


def median_area() -> int:
    """The median living area in square feet over all sales."""
    return int(statistics.median(r["area"] for r in _sales_tuple()))


def median_price_per_sqft() -> float:
    """The median of price divided by area, one value per sale."""
    return statistics.median(r["price"] / r["area"] for r in _sales_tuple())


def median_price_by_year() -> dict[int, int]:
    """Median sale price for each sale year. The file ends in July 2010, so 2010 is a partial year."""
    years = sorted({r["yr_sold"] for r in _sales_tuple()})
    return {y: int(statistics.median(r["price"] for r in _sales_tuple() if r["yr_sold"] == y)) for y in years}


def neighborhood_stats(code: str) -> dict:
    """Number of sales and median sale price for one neighborhood code, such as "NridgHt"."""
    prices = [r["price"] for r in _sales_tuple() if r["hood"] == code]
    if not prices:
        raise KeyError(f"no sales for neighborhood code {code!r}")
    return {"code": code, "n": len(prices), "median_price": int(statistics.median(prices))}


def count_where(**filters) -> int:
    """How many sales match every key=value filter, e.g. count_where(sale_condition="Partial")."""
    return sum(1 for r in _sales_tuple() if all(r[k] == v for k, v in filters.items()))


def count_over_area(sqft: int) -> int:
    """How many sales have a living area above sqft."""
    return sum(1 for r in _sales_tuple() if r["area"] > sqft)


def missing_lot_frontage() -> int:
    """How many rows have no recorded lot frontage (the file writes NA)."""
    with ames_path().open(encoding="utf-8", newline="") as handle:
        return sum(1 for r in csv.DictReader(handle) if r["Lot.Frontage"].strip() in ("", "NA"))


def price_model(with_quality: bool = True) -> dict:
    """Ordinary least squares fit of price on area (and overall quality), done with numpy.

    Returns the coefficients plus rse, the residual standard error: the typical size of a miss, in dollars.
    This is the "pricing model" the playbook calls estimate_price; it uses size and quality only.
    """
    return dict(_fit(with_quality))


@lru_cache(maxsize=2)
def _fit(with_quality: bool) -> dict:
    import numpy as np

    rows = _sales_tuple()
    y = np.array([r["price"] for r in rows], dtype=float)
    columns = [np.ones(len(rows)), np.array([r["area"] for r in rows], dtype=float)]
    if with_quality:
        columns.append(np.array([r["overall_qual"] for r in rows], dtype=float))
    design = np.column_stack(columns)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    df = len(rows) - design.shape[1]
    rse = float(np.sqrt(resid @ resid / df))
    r2 = float(1.0 - (resid @ resid) / float(((y - y.mean()) ** 2).sum()))
    out = {"b0": float(beta[0]), "area": float(beta[1]), "rse": rse, "r2": r2}
    if with_quality:
        out["qual"] = float(beta[2])
    return out


def regression_estimate(area: float, quality: int | None = None) -> dict:
    """The model's estimate for a home, with a typical-error range (estimate +/- one rse).

    With quality given, uses the area + quality fit; otherwise the area-only fit. Values are whole dollars.
    """
    fit = price_model(with_quality=quality is not None)
    est = fit["b0"] + fit["area"] * area + (fit["qual"] * quality if quality is not None else 0.0)
    return {
        "estimate": round(est),
        "low": round(est - fit["rse"]),
        "high": round(est + fit["rse"]),
        "typical_error": round(fit["rse"]),
        "method": "area + overall quality" if quality is not None else "area only",
    }
