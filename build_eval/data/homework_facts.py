"""Facts computed from the homework datasets (Corkscrew wine, Greenhouse iris).

WHY: a task file or a prompt must never hold a number somebody typed from memory. Every figure the
homework tasks use comes from one of these functions, and tests/test_homework_tasks.py recomputes the
task files and the prompts against them, so a task and the data cannot drift apart.

All results are plain dicts of numbers and strings. Rounding is stated in each docstring, because a
rounded number in a prompt must be the same rounded number in the grader that checks the reply.
"""
from __future__ import annotations

from functools import lru_cache

from build_eval.data.wine import load_corkscrew, load_greenhouse

# The badge every table and tool result carries, so a student always knows which facts are real.
REAL_WINE = "real: UCI wine data (bundled with scikit-learn)"
FICTION_SHOP = "fictional: Corkscrew shop data"
REAL_IRIS = "real: Fisher iris data (bundled with scikit-learn)"
FICTION_NURSERY = "fictional: Greenhouse nursery data"

CULTIVARS = ("A", "B", "C")
SPECIES = ("setosa", "versicolor", "virginica")
IRIS_MEASURES = ("sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm")
STRONG_THRESHOLD = 13.5  # percent alcohol: the cut used by "how many wines are over 13.5%?"


@lru_cache(maxsize=1)
def corkscrew_frame():
    """The 178 wines (read once)."""
    return load_corkscrew()


@lru_cache(maxsize=1)
def greenhouse_frame():
    """The 150 iris plants (read once)."""
    return load_greenhouse()


def _tidy(value: float) -> int | float:
    """1095.0 -> 1095, 627.5 -> 627.5, so a median prints the way a person would write it."""
    return int(value) if value == int(value) else value


def corkscrew_summary() -> dict[str, dict]:
    """Per cultivar: n, mean and median alcohol (2 decimals), alcohol range, median proline, mean flavanoids (2 decimals)."""
    frame = corkscrew_frame()
    out = {}
    for cultivar in CULTIVARS:
        sub = frame[frame["cultivar"] == cultivar]
        out[cultivar] = {
            "n": int(len(sub)),
            "mean_alcohol": round(float(sub["alcohol_pct"].mean()), 2),
            "median_alcohol": round(float(sub["alcohol_pct"].median()), 2),
            "min_alcohol": round(float(sub["alcohol_pct"].min()), 2),
            "max_alcohol": round(float(sub["alcohol_pct"].max()), 2),
            "median_proline": _tidy(float(sub["proline"].median())),
            "mean_flavanoids": round(float(sub["flavanoids"].mean()), 2),
        }
    return out


def corkscrew_totals() -> dict:
    """Whole-shop figures: number of wines, how many are over 13.5% alcohol, and the strongest and mildest wine."""
    frame = corkscrew_frame()
    strongest = frame.loc[frame["alcohol_pct"].idxmax()]
    return {
        "n_wines": int(len(frame)),
        "n_over_threshold": int((frame["alcohol_pct"] > STRONG_THRESHOLD).sum()),
        "threshold": STRONG_THRESHOLD,
        "max_alcohol": round(float(strongest["alcohol_pct"]), 2),
        "max_alcohol_wine": str(strongest["wine_id"]),
        "min_alcohol": round(float(frame["alcohol_pct"].min()), 2),
    }


def corkscrew_data_lines() -> list[str]:
    """The lines of the shop-data block in prompts/corkscrew/v*.txt, word for word. A test checks each prompt holds them."""
    summary, totals = corkscrew_summary(), corkscrew_totals()
    lines = [
        f"Cultivar {c}: {r['n']} wines, mean alcohol {r['mean_alcohol']:.2f}%, median alcohol {r['median_alcohol']:.2f}%, "
        f"alcohol range {r['min_alcohol']:.2f}% to {r['max_alcohol']:.2f}%, median proline {r['median_proline']:g}"
        for c, r in summary.items()
    ]
    lines.append(f"All wines: {totals['n_wines']}, of which {totals['n_over_threshold']} are over {totals['threshold']}% alcohol.")
    return lines


def greenhouse_data_lines() -> list[str]:
    """The lines of the plant-data block in prompts/greenhouse/v*.txt, word for word."""
    return [
        f"{sp}: {r['n']} plants, mean petal length {r['mean_petal_length_cm']:.2f} cm, mean petal width {r['mean_petal_width_cm']:.2f} cm, "
        f"petal length range {r['min_petal_length_cm']:.1f} to {r['max_petal_length_cm']:.1f} cm"
        for sp, r in greenhouse_summary().items()
    ]


def alcohol_gap(high: str = "A", low: str = "C") -> float:
    """Mean alcohol of cultivar `high` minus cultivar `low`, from the rounded means the prompt shows (2 decimals)."""
    summary = corkscrew_summary()
    return round(summary[high]["mean_alcohol"] - summary[low]["mean_alcohol"], 2)


def wine_ids_for(cultivar: str) -> list[str]:
    """Wine ids of one cultivar, in order."""
    frame = corkscrew_frame()
    return [str(v) for v in frame.loc[frame["cultivar"] == cultivar, "wine_id"]]


def greenhouse_summary() -> dict[str, dict]:
    """Per species: n, mean of each measurement (2 decimals), and min and max of each measurement (cm)."""
    frame = greenhouse_frame()
    out = {}
    for species in SPECIES:
        sub = frame[frame["species"] == species]
        row: dict = {"n": int(len(sub))}
        for col in IRIS_MEASURES:
            row[f"mean_{col}"] = round(float(sub[col].mean()), 2)
            row[f"min_{col}"] = round(float(sub[col].min()), 2)
            row[f"max_{col}"] = round(float(sub[col].max()), 2)
        out[species] = row
    return out


def iris_ranges() -> dict[str, tuple[float, float]]:
    """The overall (min, max) of each measurement across all 150 plants, in cm."""
    frame = greenhouse_frame()
    return {col: (round(float(frame[col].min()), 2), round(float(frame[col].max()), 2)) for col in IRIS_MEASURES}
