"""Every number on the dashboard, recomputed independently with numpy and scipy (the course's own dependencies).

analyze.py uses only the standard library (hand-written OLS on centered sums, exact integer binomials). These
tests share no code with it: numpy's least squares, scipy's t and binomial distributions, numpy medians.
"""
from __future__ import annotations

import csv

import numpy as np
import pytest
from conftest import E2E
from scipy import stats

from build_eval.data.ames import price_model


@pytest.fixture(scope="module")
def sales():
    with (E2E / "data" / "ames.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "hood": np.array([r["Neighborhood"] for r in rows]),
        "price": np.array([float(r["price"]) for r in rows]),
        "area": np.array([float(r["area"]) for r in rows]),
        "quality": np.array([float(r["Overall.Qual"]) for r in rows]),
        "normal": np.array([r["Sale.Condition"] == "Normal" for r in rows]),
        "year": np.array([int(r["Yr.Sold"]) for r in rows]),
        "month": np.array([int(r["Mo.Sold"]) for r in rows]),
    }


def _median_ci(values: np.ndarray) -> tuple[float, float]:
    """The order-statistic interval, with j from scipy's binomial CDF."""
    x = np.sort(values)
    n = len(x)
    j = 0
    while j < n // 2 and stats.binom.cdf(j, n, 0.5) <= 0.025:
        j += 1
    return x[j - 1], x[n - j]


def test_data_file_is_the_course_copy():
    import hashlib

    digest = hashlib.sha256((E2E / "data" / "ames.csv").read_bytes()).hexdigest()
    assert digest == "e4da1dc91445cb6b798a7dcd6fdfe0a225659d10be7b298fd62513678fc0f5ab"


def test_neighborhood_figures(outputs, sales):
    for h in outputs["bundle"]["summary"]["neighborhoods"]:
        mine = sales["hood"] == h["code"]
        normal = mine & sales["normal"]
        assert h["n_all"] == int(mine.sum()) and h["n_normal"] == int(normal.sum())
        assert h["median_price_normal"] == pytest.approx(np.median(sales["price"][normal]), abs=0.5)
        assert h["median_price_all"] == pytest.approx(np.median(sales["price"][mine]), abs=0.5)
        ppsf = np.median(sales["price"][normal] / sales["area"][normal])
        assert h["median_price_per_sqft_normal"] == pytest.approx(ppsf, abs=0.05)
        assert h["median_price_normal_ci95"] == list(_median_ci(sales["price"][normal]))
        for row in h["sales_by_year"]:
            assert row["n_all"] == int((mine & (sales["year"] == row["year"])).sum())


def test_price_model_matches_numpy_and_the_course_package(outputs, sales):
    pm = outputs["bundle"]["summary"]["price_model"]
    X = np.column_stack([np.ones_like(sales["area"]), sales["area"], sales["quality"]])
    y = sales["price"]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(y) - 3
    s = np.sqrt(resid @ resid / df)
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    assert pm["r_squared"] == pytest.approx(r2, abs=5e-4)
    assert pm["typical_error"] == pytest.approx(s, abs=1)
    assert pm["per_100_sqft"] == pytest.approx(100 * beta[1], abs=1)
    assert pm["per_quality_point"] == pytest.approx(beta[2], abs=1)
    cov = s ** 2 * np.linalg.inv(X.T @ X)
    t = stats.t.ppf(0.975, df)
    lo, hi = 100 * (beta[1] - t * np.sqrt(cov[1, 1])), 100 * (beta[1] + t * np.sqrt(cov[1, 1]))
    assert pm["per_100_sqft_ci95"] == [pytest.approx(lo, abs=1), pytest.approx(hi, abs=1)]
    home = pm["home"]
    x0 = np.array([1.0, home["area"], home["quality"]])
    est = x0 @ beta
    half = t * s * np.sqrt(1 + x0 @ np.linalg.inv(X.T @ X) @ x0)
    assert home["estimate"] == pytest.approx(est, abs=1)
    assert home["prediction_interval_95"] == [pytest.approx(est - half, abs=1), pytest.approx(est + half, abs=1)]
    package = price_model()  # the course's own numpy fit (build_eval/data/ames.py), as used in lesson 01
    assert pm["r_squared"] == pytest.approx(package["r2"], abs=5e-4)
    assert pm["typical_error"] == pytest.approx(package["rse"], abs=1)


def test_partial_year(outputs, sales):
    last_year = sales["year"].max()
    assert outputs["bundle"]["summary"]["source"]["last_sale"] == f"{last_year}-{sales['month'][sales['year'] == last_year].max():02d}"


def test_every_claim_the_dashboard_marks_verified_is_true(outputs, sales):
    """The build-time claims check agrees with numpy on every claim it calls verified, and the one it rejects is false."""
    by = {h["code"]: h for h in outputs["bundle"]["summary"]["neighborhoods"]}
    for c in outputs["run"]["claims"]:
        if c["metric"] == "median_price" and c["basis"] == "normal":
            truth = np.median(sales["price"][(sales["hood"] == c["hood"]) & sales["normal"]])
            assert (abs(c["stated"] - truth) <= 500) == (c["verdict"] == "verified"), c
        if c["metric"] == "n_sales":
            mask = sales["hood"] == c["hood"]
            if c["basis"] == "normal":
                mask &= sales["normal"]
            assert (c["stated"] == int(mask.sum())) == (c["verdict"] == "verified"), c
        if c["metric"] in ("highest", "lowest") and c["of"] == "median_price":
            ranked = sorted(by, key=lambda code: by[code]["median_price_normal"])
            assert c["actual"] == (ranked[-1] if c["metric"] == "highest" else ranked[0])
