"""Small-sample statistics for eval results.

WHY: an eval gives you "k passes out of n trials" with n small (3 to 12). Raw
percentages hide how little that tells you, so everything here is about saying
how unsure a small count really is.

Terms used below:
  proportion  the share of trials that pass, p = k / n
  interval    a range of plausible true pass rates (95% means: built by a recipe that
              covers the true rate in about 95 of 100 repeated experiments)
  kappa       agreement between two labelers after removing the agreement luck would give
Sources (retrieved 2026-12-07):
  Wilson interval: Brown, Cai and DasGupta (2001), Statistical Science 16(2), "Interval Estimation for a Binomial Proportion".
  Cohen's kappa: Cohen (1960), Educational and Psychological Measurement 20(1).
  pass^k and pass@k: Anthropic, "Demystifying evals" and the tau-bench paper (arXiv 2406.12045).  # TODO: verify both links 2026-12-07
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from math import comb, sqrt

import numpy as np
from scipy import stats as sps


def _check_counts(k: int, n: int) -> None:
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Need 0 <= k <= n, got k={k}, n={n}.")


def _z(conf: float) -> float:
    if not 0.0 < conf < 1.0:
        raise ValueError("conf must be between 0 and 1, for example 0.95.")
    return float(sps.norm.ppf(1.0 - (1.0 - conf) / 2.0))


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for k passes in n trials. Returns (low, high).

    WHY Wilson: it stays inside 0 and 1 and does not collapse to a point at 0/n or n/n.
    With n = 0 there is no information, so the interval is the whole range (0, 1).
    """
    _check_counts(k, n)
    if n == 0:
        return (0.0, 1.0)
    z = _z(conf)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, center - half)  # at k = 0 the true low end is exactly 0
    high = 1.0 if k == n else min(1.0, center + half)  # at k = n the true high end is exactly 1
    return (low, high)


def wald(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """The textbook interval p +/- z*sqrt(p(1-p)/n), clipped to [0, 1].

    WHY it is here: to show it fails. At k = n or k = 0 it has zero width, which claims
    certainty from a handful of trials. With n = 0 it returns (0, 1).
    """
    _check_counts(k, n)
    if n == 0:
        return (0.0, 1.0)
    z = _z(conf)
    p = k / n
    half = z * sqrt(p * (1 - p) / n)
    return (max(0.0, p - half), min(1.0, p + half))


def pass_hat_k(p: float, k: int) -> float:
    """pass^k: chance that ALL k independent tries pass, p**k. Measures reliability."""
    return p ** k


def pass_at_k(p: float, k: int) -> float:
    """pass@k: chance that AT LEAST ONE of k independent tries passes, 1 - (1-p)**k."""
    return 1.0 - (1.0 - p) ** k


def _counts(results_by_task_trial: Mapping[str, Sequence[bool]]) -> list[tuple[int, int]]:
    """(passes, trials) for each task."""
    if not results_by_task_trial:
        raise ValueError("Need at least one task.")
    pairs = []
    for task, trials in results_by_task_trial.items():
        if len(trials) == 0:
            raise ValueError(f"Task {task!r} has no trials.")
        pairs.append((sum(bool(t) for t in trials), len(trials)))
    return pairs


def empirical_pass_all_k(results_by_task_trial: Mapping[str, Sequence[bool]], k: int | None = None) -> float:
    """Measured pass^k: average over tasks of the chance that k tries drawn from its trials all pass.

    For a task with c passes in n trials the chance is comb(c, k) / comb(n, k). With
    k = None each task uses all of its own trials, so a task counts only if every trial passed.
    """
    total = 0.0
    pairs = _counts(results_by_task_trial)
    for c, n in pairs:
        kk = n if k is None else k
        if kk > n or kk < 1:
            raise ValueError(f"k={kk} needs 1 <= k <= {n} trials per task.")
        total += comb(c, kk) / comb(n, kk)
    return total / len(pairs)


def empirical_pass_at_k(results_by_task_trial: Mapping[str, Sequence[bool]], k: int) -> float:
    """Measured pass@k: average chance that at least one of k tries drawn from a task's trials passes."""
    total = 0.0
    pairs = _counts(results_by_task_trial)
    for c, n in pairs:
        if k > n or k < 1:
            raise ValueError(f"k={k} needs 1 <= k <= {n} trials per task.")
        total += 1.0 - comb(n - c, k) / comb(n, k)
    return total / len(pairs)


def fisher_exact_2x2(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Fisher's exact test (two-sided) comparing k1/n1 with k2/n2. Returns (odds_ratio, p_value).

    WHY exact: with 6 trials per arm the usual chi-square approximation is not trustworthy.
    """
    _check_counts(k1, n1)
    _check_counts(k2, n2)
    if n1 == 0 or n2 == 0:
        raise ValueError("Each arm needs at least one trial.")
    odds, p = sps.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    return float(odds), float(p)


def _as_binary(values: Sequence) -> list[int]:
    out = []
    for v in values:
        if v in (0, 1, True, False):
            out.append(int(v))
        else:
            raise ValueError(f"Labels must be 0/1 or True/False, got {v!r}.")
    return out


def confusion_2x2(a: Sequence, b: Sequence) -> dict:
    """Count how two binary raters (a and b) line up.

    Keys: yy (both 1), yn (a=1, b=0), ny (a=0, b=1), nn (both 0), n (total).
    """
    xs, ys = _as_binary(a), _as_binary(b)
    if len(xs) != len(ys):
        raise ValueError("The two label lists must have the same length.")
    table = {"yy": 0, "yn": 0, "ny": 0, "nn": 0}
    for x, y in zip(xs, ys):
        table[("y" if x else "n") + ("y" if y else "n")] += 1
    table["n"] = len(xs)
    return table


def percent_agreement(a: Sequence, b: Sequence) -> float:
    """Share of items where the two raters gave the same label (0 to 1)."""
    t = confusion_2x2(a, b)
    if t["n"] == 0:
        raise ValueError("Need at least one item.")
    return (t["yy"] + t["nn"]) / t["n"]


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two binary raters, computed by hand from the 2x2 table.

    kappa = (po - pe) / (1 - pe)
      po = observed agreement
      pe = agreement expected if each rater labeled at random with their own yes-rate
    Returns nan when pe = 1 (both raters used one label for everything), because the
    formula divides by zero; sklearn also returns nan there.
    """
    t = confusion_2x2(a, b)
    n = t["n"]
    if n == 0:
        raise ValueError("Need at least one item.")
    po = (t["yy"] + t["nn"]) / n
    a_yes = (t["yy"] + t["yn"]) / n
    b_yes = (t["yy"] + t["ny"]) / n
    pe = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    if math.isclose(pe, 1.0):
        return float("nan")
    kappa = (po - pe) / (1.0 - pe)
    return 0.0 if abs(kappa) < 1e-12 else kappa  # a rater that never varies gives exactly 0, not -7.9e-17


def simulate_binomial(p: float, n: int, reps: int, seed: int) -> np.ndarray:
    """Draw `reps` experiments of n trials each with true pass rate p; return the k of each."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1.")
    rng = np.random.default_rng(seed)
    return rng.binomial(n, p, size=reps)


def power_two_proportions(p1: float, p2: float, n: int, reps: int, seed: int, alpha: float = 0.05) -> float:
    """Chance Fisher's test calls two arms different when the true rates are p1 and p2.

    Simulation: draw both arms `reps` times, test each draw, report the share with p < alpha.
    This is "power": how often a real difference of that size is detected with n trials per arm.
    """
    k1 = simulate_binomial(p1, n, reps, seed)
    k2 = simulate_binomial(p2, n, reps, seed + 1)
    cache: dict[tuple[int, int], bool] = {}
    hits = 0
    for a, b in zip(k1.tolist(), k2.tolist()):
        key = (a, b)
        if key not in cache:
            cache[key] = fisher_exact_2x2(a, n, b, n)[1] < alpha
        hits += cache[key]
    return hits / reps


def bonferroni(pvals: Sequence[float]) -> list[float]:
    """Bonferroni adjustment: multiply each p-value by the number of tests (cap at 1)."""
    m = len(pvals)
    return [min(1.0, p * m) for p in pvals]


def familywise_error(alpha: float, m: int) -> float:
    """Chance of at least one false alarm across m independent tests, each run at level alpha."""
    return 1.0 - (1.0 - alpha) ** m
