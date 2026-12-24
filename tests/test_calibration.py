import random

import pytest

from judgecal.calibration import PlattScaler, isotonic_fit, isotonic_predict


def _synthetic(n=2000, a=1.5, b=-0.5, seed=0):
    import math

    rng = random.Random(seed)
    margins, correct = [], []
    for _ in range(n):
        m = rng.uniform(0, 3)
        p = 1 / (1 + math.exp(-(a * m + b)))
        margins.append(m)
        correct.append(rng.random() < p)
    return margins, correct


def test_platt_recovers_parameters():
    m, c = _synthetic()
    s = PlattScaler.fit(m, c)
    assert s.a == pytest.approx(1.5, abs=0.25)
    assert s.b == pytest.approx(-0.5, abs=0.25)


def test_platt_uses_absolute_margin():
    s = PlattScaler(1.0, 0.0)
    assert s(-2.0) == s(2.0)


def test_platt_monotone_for_positive_slope():
    m, c = _synthetic()
    s = PlattScaler.fit(m, c)
    assert s(0.1) < s(1.0) < s(2.5)


def test_platt_stays_finite_on_separable_data():
    s = PlattScaler.fit([0.1, 0.2, 2.0, 3.0], [False, False, True, True])
    assert 0 < s(1.0) < 1
    assert abs(s.a) < 1e4


def test_platt_rejects_bad_input():
    with pytest.raises(ValueError):
        PlattScaler.fit([], [])
    with pytest.raises(ValueError):
        PlattScaler.fit([1.0], [True, False])


def test_isotonic_known_example():
    steps = isotonic_fit([1, 2, 3, 4], [True, False, True, True])
    assert [acc for _, acc in steps] == [0.5, 1.0]
    assert isotonic_predict(steps, 1) == 0.5
    assert isotonic_predict(steps, 4) == 1.0
    assert isotonic_predict(steps, 99) == 1.0


def test_isotonic_is_non_decreasing():
    m, c = _synthetic(500, seed=4)
    steps = isotonic_fit(m, c)
    accs = [acc for _, acc in steps]
    assert accs == sorted(accs)


def test_isotonic_rejects_bad_input():
    with pytest.raises(ValueError):
        isotonic_fit([], [])
