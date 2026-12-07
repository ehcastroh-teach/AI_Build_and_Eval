"""Statistics: Wilson against statsmodels, kappa against sklearn, and the small helpers."""

import math
import random

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

from build_eval.evals import stats


@pytest.mark.parametrize("k,n", [(6, 6), (0, 6), (4, 6), (3, 10), (1, 6), (50, 100)])
def test_wilson_matches_statsmodels(k, n):
    lo, hi = stats.wilson(k, n)
    ref_lo, ref_hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert lo == pytest.approx(ref_lo, abs=1e-9)
    assert hi == pytest.approx(ref_hi, abs=1e-9)


def test_wilson_other_confidence_level_matches_statsmodels():
    lo, hi = stats.wilson(4, 6, conf=0.90)
    ref = proportion_confint(4, 6, alpha=0.10, method="wilson")
    assert (lo, hi) == pytest.approx(ref, abs=1e-9)


def test_six_of_six_has_a_lower_bound_near_061():
    lo, hi = stats.wilson(6, 6)
    assert lo == pytest.approx(0.61, abs=0.005)
    assert hi == 1.0


def test_wilson_with_no_trials_is_the_whole_range():
    assert stats.wilson(0, 0) == (0.0, 1.0)


def test_wilson_edges_are_exact_and_inside_zero_one():
    assert stats.wilson(0, 6)[0] == 0.0
    assert stats.wilson(6, 6)[1] == 1.0


def test_wald_collapses_at_the_edges_and_wilson_does_not():
    assert stats.wald(6, 6) == (1.0, 1.0)
    assert stats.wald(0, 6) == (0.0, 0.0)
    assert stats.wilson(6, 6)[0] < 0.7
    assert stats.wald(0, 0) == (0.0, 1.0)


def test_bad_counts_are_rejected():
    for k, n in [(7, 6), (-1, 6), (0, -1)]:
        with pytest.raises(ValueError):
            stats.wilson(k, n)
    with pytest.raises(ValueError):
        stats.wilson(1, 2, conf=1.5)


def test_pass_hat_and_pass_at():
    assert stats.pass_hat_k(0.9, 3) == pytest.approx(0.729)
    assert stats.pass_at_k(0.9, 3) == pytest.approx(0.999)
    assert stats.pass_hat_k(0.5, 1) == stats.pass_at_k(0.5, 1) == 0.5


def test_empirical_pass_all_k():
    results = {"t1": [True, True, True], "t2": [True, False, True], "t3": [False, False, False]}
    assert stats.empirical_pass_all_k(results) == pytest.approx(1 / 3)  # only t1 passes every trial
    # drawing k=2 of 3: t1 -> 1, t2 -> C(2,2)/C(3,2) = 1/3, t3 -> 0
    assert stats.empirical_pass_all_k(results, k=2) == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert stats.empirical_pass_all_k(results, k=1) == pytest.approx((1 + 2 / 3 + 0) / 3)
    assert stats.empirical_pass_at_k(results, k=1) == pytest.approx((1 + 2 / 3 + 0) / 3)
    assert stats.empirical_pass_at_k(results, k=3) == pytest.approx((1 + 1 + 0) / 3)
    with pytest.raises(ValueError):
        stats.empirical_pass_all_k(results, k=4)
    with pytest.raises(ValueError):
        stats.empirical_pass_all_k({})


def test_fisher_exact_matches_a_known_case():
    odds, p = stats.fisher_exact_2x2(6, 6, 1, 6)
    assert p == pytest.approx(0.0152, abs=0.0005)
    assert odds == math.inf or odds > 1
    _, same = stats.fisher_exact_2x2(3, 6, 3, 6)
    assert same == pytest.approx(1.0)
    with pytest.raises(ValueError):
        stats.fisher_exact_2x2(1, 0, 1, 2)


def test_confusion_table_and_percent_agreement():
    a = [1, 1, 0, 0, 1]
    b = [1, 0, 0, 1, 1]
    assert stats.confusion_2x2(a, b) == {"yy": 2, "yn": 1, "ny": 1, "nn": 1, "n": 5}
    assert stats.percent_agreement(a, b) == pytest.approx(3 / 5)
    with pytest.raises(ValueError):
        stats.confusion_2x2([1], [1, 0])
    with pytest.raises(ValueError):
        stats.confusion_2x2([2], [1])


def test_kappa_matches_sklearn_on_random_labels():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(4, 40)
        p_a, p_b = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
        a = [int(rng.random() < p_a) for _ in range(n)]
        b = [int(rng.random() < p_b) for _ in range(n)]
        if len(set(a)) == 1 and len(set(b)) == 1 and a[0] == b[0]:
            continue  # kappa is undefined here; tested separately
        assert stats.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b), abs=1e-12)


def test_kappa_perfect_and_undefined_cases():
    assert stats.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert math.isnan(stats.cohen_kappa([1, 1, 1], [1, 1, 1]))
    with pytest.raises(ValueError):
        stats.cohen_kappa([], [])


def test_prevalence_paradox_high_agreement_kappa_near_zero():
    a = [1] * 23 + [0]
    b = [1] * 22 + [0, 1]  # 22 of 24 agree
    assert stats.percent_agreement(a, b) == pytest.approx(22 / 24)
    assert abs(stats.cohen_kappa(a, b)) < 0.1
    assert stats.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_simulate_binomial_is_seeded_and_centered():
    first = stats.simulate_binomial(0.9, 6, 10_000, seed=1)
    again = stats.simulate_binomial(0.9, 6, 10_000, seed=1)
    assert np.array_equal(first, again)
    assert first.min() >= 0 and first.max() <= 6
    assert first.mean() == pytest.approx(5.4, abs=0.05)
    with pytest.raises(ValueError):
        stats.simulate_binomial(1.5, 6, 10, seed=0)


def test_power_grows_with_trials_and_is_reproducible():
    small = stats.power_two_proportions(0.7, 0.9, n=6, reps=400, seed=3)
    large = stats.power_two_proportions(0.7, 0.9, n=60, reps=400, seed=3)
    assert 0.0 <= small < large <= 1.0
    assert stats.power_two_proportions(0.7, 0.9, n=6, reps=400, seed=3) == small
    null = stats.power_two_proportions(0.8, 0.8, n=20, reps=400, seed=3)
    assert null < 0.15  # no true difference: false alarms stay rare


def test_bonferroni_and_familywise_error():
    assert stats.bonferroni([0.01, 0.04, 0.5]) == pytest.approx([0.03, 0.12, 1.0])
    assert stats.familywise_error(0.05, 21) == pytest.approx(0.659, abs=0.001)
    assert stats.familywise_error(0.05, 1) == pytest.approx(0.05)


def test_kappa_is_zero_not_undefined_when_only_one_rater_uses_a_single_label():
    """p_e = the other rater's yes-rate = p_o, so kappa = 0 (sklearn agrees). Both orders."""
    mixed = [1] * 23 + [0]
    always = [1] * 24
    never = [0] * 24
    for a, b in ((always, mixed), (mixed, always), (never, [0] * 20 + [1] * 4), ([0] * 20 + [1] * 4, never)):
        assert stats.cohen_kappa(a, b) == pytest.approx(0.0, abs=1e-12)
        assert stats.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b), abs=1e-12)


def test_kappa_is_undefined_only_when_both_raters_use_the_same_single_label():
    assert math.isnan(stats.cohen_kappa([1] * 5, [1] * 5))
    assert math.isnan(stats.cohen_kappa([0] * 5, [0] * 5))
    # two raters that are each constant but with different labels: p_e = 0, kappa is defined and is -0 / 1 = 0 agreement
    assert stats.cohen_kappa([1] * 5, [0] * 5) == pytest.approx(0.0, abs=1e-12)


def test_no_course_text_calls_kappa_undefined_for_one_constant_rater():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    wrong = ("undefined when a labeler uses one label", "nan when either rater used one label", "kappa undefined: one rater used one label")
    files = list(root.glob("*.ipynb")) + [root / "build_eval" / "evals" / "calibrate.py", root / "build_eval" / "evals" / "stats.py"]
    for file in files:
        text = file.read_text(encoding="utf-8")
        for phrase in wrong:
            assert phrase not in text, f"{file.name} still says: {phrase}"


def test_a_constant_rater_gives_exactly_zero_not_a_rounding_residue():
    assert stats.cohen_kappa([1] * 5 + [0] * 5, [0] * 10) == 0.0
    assert stats.cohen_kappa([0] * 10, [1] * 5 + [0] * 5) == 0.0
