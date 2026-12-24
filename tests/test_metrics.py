import pytest

from judgecal.metrics import (
    agreement,
    bootstrap_ci,
    brier,
    cohen_kappa,
    expected_calibration_error,
    pearson,
    quadratic_weighted_kappa,
    reliability_bins,
    spearman,
)


def test_agreement():
    assert agreement(["A", "B", "tie"], ["A", "A", "tie"]) == pytest.approx(2 / 3)


def test_kappa_perfect():
    assert cohen_kappa(["A", "B", "A"], ["A", "B", "A"]) == 1.0


def test_kappa_known_value():
    # classic 2x2 example: po = 0.7, pe = 0.5 -> 0.4
    pred = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
    gold = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(pred, gold) == pytest.approx(0.4)


def test_kappa_constant_raters():
    assert cohen_kappa(["A", "A"], ["A", "A"]) == 1.0


def test_kappa_below_zero_when_systematically_wrong():
    assert cohen_kappa(["A", "B", "A", "B"], ["B", "A", "B", "A"]) < 0


def test_qwk_perfect():
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)


def test_qwk_penalises_big_misses_more():
    gold = [1, 2, 3, 4, 5, 3]
    near = [2, 2, 3, 4, 5, 3]
    far = [5, 2, 3, 4, 5, 3]
    assert quadratic_weighted_kappa(near, gold) > quadratic_weighted_kappa(far, gold)


def test_pearson_and_spearman():
    x = [1, 2, 3, 4, 5]
    assert pearson(x, [2, 4, 6, 8, 10]) == pytest.approx(1.0)
    assert pearson(x, [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman(x, [1, 4, 9, 16, 25]) == pytest.approx(1.0)
    assert pearson(x, [3, 3, 3, 3, 3]) == 0.0


def test_spearman_handles_ties():
    assert spearman([1, 1, 2, 3], [1, 1, 2, 3]) == pytest.approx(1.0)


def test_ece_zero_when_calibrated():
    conf = [0.8] * 10
    correct = [True] * 8 + [False] * 2
    assert expected_calibration_error(conf, correct) == pytest.approx(0.0)


def test_ece_overconfident():
    conf = [0.99] * 10
    correct = [True] * 6 + [False] * 4
    assert expected_calibration_error(conf, correct) == pytest.approx(0.39)


def test_ece_empty():
    assert expected_calibration_error([], []) == 0.0


def test_reliability_bins_include_one():
    bins = reliability_bins([1.0, 0.55], [True, False])
    assert sum(b.count for b in bins) == 2
    assert bins[-1].hi == 1.0


def test_brier():
    assert brier([1.0, 0.0], [True, False]) == 0.0
    assert brier([0.5, 0.5], [True, False]) == pytest.approx(0.25)


def test_bootstrap_ci_contains_estimate_and_is_deterministic():
    pred = ["A"] * 70 + ["B"] * 30
    gold = ["A"] * 100
    lo, hi = bootstrap_ci(pred, gold)
    assert lo < 0.7 < hi
    assert (lo, hi) == bootstrap_ci(pred, gold)


@pytest.mark.parametrize("fn", [agreement, cohen_kappa, pearson])
def test_length_mismatch_raises(fn):
    with pytest.raises(ValueError):
        fn([1, 2], [1])


def test_empty_raises():
    with pytest.raises(ValueError):
        agreement([], [])
