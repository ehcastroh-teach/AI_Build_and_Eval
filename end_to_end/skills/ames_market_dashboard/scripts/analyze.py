#!/usr/bin/env python3
"""Every number on the Monday market dashboard, computed from the Ames sales file. Standard library only.

Usage:
    python analyze.py end_to_end/data/ames.csv --hoods NAmes,OldTown,... --home 1800 7 --out end_to_end/out/work/bundle.json

What it computes (and why each is done this way):
  per neighborhood   sales counts (all and arm's-length), the arm's-length median price with a 95% interval,
                     the median price per square foot, the median living area, the median year built and
                     sales by year. Arm's-length means Sale.Condition is Normal: a sale between strangers on
                     the open market. Medians, not means, because a few huge sales drag a mean around.
  median interval    distribution-free, from order statistics: the interval runs from the j-th smallest to the
                     j-th largest price, with j picked from the Binomial(n, 1/2) distribution so the interval
                     covers the true median at least 95% of the time. It needs no bell-curve assumption, and it
                     is exact: the arithmetic uses whole numbers only.
  price model        ordinary least squares (OLS) of price on living area and overall quality (1 to 10), fit on
                     all 2,930 sales, the same model as build_eval.data.ames.price_model. It reports R-squared,
                     the typical error (the residual standard error, in dollars), each slope with a 95%
                     interval, and a 95% prediction interval for one home.

Output:
  stdout     a compact JSON summary for the agent to quote (well under the loader's 8,000 character cap)
  --out      the full data bundle for build_dashboard.py: the summary, the model's matrices for the
             prediction band, and the sales rows the dashboard plots and re-checks in the browser

Every printed number is rounded on purpose (dollars to whole dollars, shares to 3 decimals), so the output is
the same, byte for byte, on Windows, macOS and Linux. No exp, log or random numbers are used.

Exit codes: 0 done, 1 a neighborhood code is unknown, 2 bad usage or unreadable file.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

ARMS_LENGTH = "Normal"
NAMES = Path(__file__).resolve().parent.parent / "references" / "neighborhood-names.csv"
Z975 = 1.959963984540054  # the 97.5th percentile of the standard normal distribution
SCHEMA = "ames_market_dashboard/bundle/1"


# ---------------------------------------------------------------- small, exact helpers

def median(values):
    """The middle value, or the mean of the two middle ones."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return None
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def median_interval(values, tail=0.025):
    """A distribution-free 95% interval for the median, from order statistics.

    Sort the n values. The number of values below the true median is Binomial(n, 1/2). Pick the largest j with
    P(B <= j - 1) <= 0.025; then [x_(j), x_(n-j+1)] covers the median with probability 1 - 2 P(B <= j - 1),
    which is at least 95%. Everything is whole-number arithmetic (math.comb), so it is exact on every machine.
    Returns (low, high, j, coverage) or None when n is too small for a 95% interval (n < 6).
    """
    ordered = sorted(values)
    n = len(ordered)
    total = 2 ** n
    cumulative, j = 0, 0
    # walk up while the lower tail, including the next term, stays at or below 2.5%
    while j < n // 2 and (cumulative + math.comb(n, j)) * 1000 <= int(tail * 1000) * total:
        cumulative += math.comb(n, j)
        j += 1
    if j == 0:
        return None
    coverage = 1 - 2 * cumulative / total
    return ordered[j - 1], ordered[n - j], j, coverage


def t_quantile(df):
    """The 97.5th percentile of Student's t with df degrees of freedom (Cornish-Fisher expansion).

    Accurate to better than 1e-6 for df above 30. Our model has df = 2,927, where t is almost exactly 1.96.
    """
    z = Z975
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3


def money(x):
    return round(x)


# ---------------------------------------------------------------- the data

def load_rows(csv_path):
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    rows = []
    for r in raw:
        rows.append({
            "hood": r["Neighborhood"], "price": int(r["price"]), "area": int(r["area"]),
            "quality": int(r["Overall.Qual"]), "normal": r["Sale.Condition"] == ARMS_LENGTH,
            "condition": r["Sale.Condition"], "year": int(r["Yr.Sold"]), "month": int(r["Mo.Sold"]),
            "year_built": int(r["Year.Built"]),
        })
    return rows


def neighborhood_names():
    with NAMES.open(newline="", encoding="utf-8") as f:
        return {row["code"]: row["name"] for row in csv.DictReader(f)}


# ---------------------------------------------------------------- per neighborhood

def summarize_hood(code, name, rows, years):
    mine = [r for r in rows if r["hood"] == code]
    normal = [r for r in mine if r["normal"]]
    prices = [r["price"] for r in normal]
    interval = median_interval(prices)
    by_year = []
    for year in years:
        in_year = [r for r in mine if r["year"] == year]
        by_year.append({"year": year, "n_all": len(in_year), "n_normal": sum(r["normal"] for r in in_year)})
    return {
        "code": code,
        "name": name,
        "n_all": len(mine),
        "n_normal": len(normal),
        "median_price_normal": money(median(prices)) if prices else None,
        "median_price_normal_ci95": [interval[0], interval[1]] if interval else None,
        "median_price_all": money(median([r["price"] for r in mine])) if mine else None,
        "median_price_per_sqft_normal": round(median([r["price"] / r["area"] for r in normal]), 1) if normal else None,
        "median_area_normal": money(median([r["area"] for r in normal])) if normal else None,
        "median_year_built_normal": money(median([r["year_built"] for r in normal])) if normal else None,
        "sales_by_year": by_year,
        "_interval_detail": {"j": interval[2], "coverage": round(interval[3], 4)} if interval else None,
    }


# ---------------------------------------------------------------- the price model

def fit_price_model(rows):
    """OLS of price on area and quality, written out by hand on centered variables.

    Centering (subtracting the means) keeps the 2-by-2 system small and well conditioned:
        S = [[Sxx, Sxq], [Sxq, Sqq]],  slopes = S^-1 [Sxy, Sqy],  intercept = ybar - b_area xbar - b_qual qbar.
    The prediction band for a home (x0, q0) uses var = s^2 (1 + 1/n + d' S^-1 d), d = (x0 - xbar, q0 - qbar).
    """
    n = len(rows)
    xbar = sum(r["area"] for r in rows) / n
    qbar = sum(r["quality"] for r in rows) / n
    ybar = sum(r["price"] for r in rows) / n
    sxx = sxq = sqq = sxy = sqy = syy = 0.0
    for r in rows:
        dx, dq, dy = r["area"] - xbar, r["quality"] - qbar, r["price"] - ybar
        sxx += dx * dx
        sxq += dx * dq
        sqq += dq * dq
        sxy += dx * dy
        sqy += dq * dy
        syy += dy * dy
    det = sxx * sqq - sxq * sxq
    inv = [[sqq / det, -sxq / det], [-sxq / det, sxx / det]]
    b_area = inv[0][0] * sxy + inv[0][1] * sqy
    b_qual = inv[1][0] * sxy + inv[1][1] * sqy
    b0 = ybar - b_area * xbar - b_qual * qbar
    sse = 0.0
    for r in rows:
        resid = r["price"] - (b0 + b_area * r["area"] + b_qual * r["quality"])
        sse += resid * resid
    df = n - 3
    s = math.sqrt(sse / df)
    t = t_quantile(df)
    se_area = s * math.sqrt(inv[0][0])
    se_qual = s * math.sqrt(inv[1][1])
    return {
        "n": n, "df": df, "b0": b0, "b_area": b_area, "b_qual": b_qual, "s": s, "t": t,
        "r2": 1 - sse / syy, "xbar": xbar, "qbar": qbar, "s_inv": inv, "se_area": se_area, "se_qual": se_qual,
    }


def predict(fit, area, quality):
    d0, d1 = area - fit["xbar"], quality - fit["qbar"]
    inv = fit["s_inv"]
    quad = d0 * (inv[0][0] * d0 + inv[0][1] * d1) + d1 * (inv[1][0] * d0 + inv[1][1] * d1)
    estimate = fit["b0"] + fit["b_area"] * area + fit["b_qual"] * quality
    half = fit["t"] * fit["s"] * math.sqrt(1 + 1 / fit["n"] + quad)
    return estimate, half


# ---------------------------------------------------------------- putting it together

def analyze(rows, codes, home, csv_label):
    names = neighborhood_names()
    unknown = [c for c in codes if c not in names]
    if unknown:
        return None, f"unknown neighborhood code(s): {', '.join(unknown)}. Run resolve.py on the names first."
    years = list(range(min(r["year"] for r in rows), max(r["year"] for r in rows) + 1))
    last_year = years[-1]
    last_month = max(r["month"] for r in rows if r["year"] == last_year)
    hoods = [summarize_hood(c, names[c], rows, years) for c in codes]
    ranked = sorted((h for h in hoods if h["median_price_normal"] is not None), key=lambda h: h["median_price_normal"])
    fit = fit_price_model(rows)
    summary = {
        "source": {
            "file": csv_label, "rows": len(rows), "years": f"{years[0]}-{last_year}",
            "last_sale": f"{last_year}-{last_month:02d}",
            "partial_year": f"{last_year} is a partial year: the file stops in month {last_month}",
            "arms_length": "Sale.Condition is Normal",
        },
        "neighborhoods": [{k: v for k, v in h.items() if not k.startswith("_")} for h in hoods],
        "highest_median_normal": ranked[-1]["code"] if ranked else None,
        "lowest_median_normal": ranked[0]["code"] if ranked else None,
        "price_model": {
            "formula": "price ~ area + quality (OLS)",
            "fit_on": f"all {len(rows):,} sales",
            "n": fit["n"],
            "r_squared": round(fit["r2"], 3),
            "typical_error": money(fit["s"]),
            "per_sqft": round(fit["b_area"], 2),
            "per_100_sqft": money(100 * fit["b_area"]),
            "per_100_sqft_ci95": [money(100 * (fit["b_area"] - fit["t"] * fit["se_area"])),
                                  money(100 * (fit["b_area"] + fit["t"] * fit["se_area"]))],
            "per_quality_point": money(fit["b_qual"]),
            "per_quality_point_ci95": [money(fit["b_qual"] - fit["t"] * fit["se_qual"]),
                                       money(fit["b_qual"] + fit["t"] * fit["se_qual"])],
        },
    }
    if home is not None:
        estimate, half = predict(fit, home[0], home[1])
        summary["price_model"]["home"] = {
            "area": home[0], "quality": home[1], "estimate": money(estimate),
            "prediction_interval_95": [money(estimate - half), money(estimate + half)],
        }
    names_list = sorted(names)
    index = {c: i for i, c in enumerate(names_list)}
    bundle = {
        "schema": SCHEMA,
        "summary": summary,
        "interval_detail": {h["code"]: h["_interval_detail"] for h in hoods},
        "model": {k: (round(v, 10) if isinstance(v, float) else v) for k, v in fit.items() if k != "s_inv"}
        | {"s_inv": [[round(v, 16) for v in row] for row in fit["s_inv"]]},
        "codes": names_list,
        "names": [names[c] for c in names_list],
        "rows": {
            "hood": [index[r["hood"]] for r in rows],
            "price": [r["price"] for r in rows],
            "area": [r["area"] for r in rows],
            "quality": [r["quality"] for r in rows],
            "normal": [int(r["normal"]) for r in rows],
            "year": [r["year"] for r in rows],
            "month": [r["month"] for r in rows],
        },
    }
    return bundle, None


def main():
    parser = argparse.ArgumentParser(description="Every number on the Monday market dashboard.")
    parser.add_argument("csv_path")
    parser.add_argument("--hoods", required=True, help="comma-separated neighborhood codes from resolve.py")
    parser.add_argument("--home", nargs=2, type=int, metavar=("AREA", "QUALITY"),
                        help="one home to price with the model: living area in sq ft and overall quality 1-10")
    parser.add_argument("--out", help="where to write the full data bundle (JSON)")
    try:
        args = parser.parse_args()
    except SystemExit:
        return 2
    try:
        rows = load_rows(args.csv_path)
    except (OSError, KeyError, ValueError) as exc:
        print(json.dumps({"error": f"could not read {args.csv_path}: {exc}"}))
        return 2
    codes = [c.strip() for c in args.hoods.split(",") if c.strip()]
    bundle, problem = analyze(rows, codes, tuple(args.home) if args.home else None, args.csv_path.replace("\\", "/"))
    if problem:
        print(json.dumps({"error": problem}))
        return 1
    summary = dict(bundle["summary"])
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
        summary["bundle_written_to"] = args.out.replace("\\", "/")
    print(json.dumps(summary, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
