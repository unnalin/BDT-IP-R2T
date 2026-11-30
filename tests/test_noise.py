"""Noise calibration tests (implementation.md SS6.4)."""
import numpy as np
import pytest

from src import r2t


def test_laplace_moments():
    lam = 3.5
    rng = np.random.default_rng(42)
    n = 200_000
    x = rng.laplace(0.0, lam, size=n)
    assert abs(x.mean()) <= 4 * lam / np.sqrt(n)
    assert x.var() == pytest.approx(2 * lam ** 2, rel=0.05)


@pytest.mark.parametrize("t_mult", [1.0, 2.0, 4.0])
def test_laplace_tail(t_mult):
    lam = 2.0
    rng = np.random.default_rng(43)
    n = 200_000
    x = rng.laplace(0.0, lam, size=n)
    t = t_mult * lam
    empirical = float((x > t).mean())
    theoretical = 0.5 * np.exp(-t / lam)
    assert empirical == pytest.approx(theoretical, rel=0.05)


def test_reproducibility():
    a = np.random.default_rng(123).laplace(0.0, 5.0, size=10)
    b = np.random.default_rng(123).laplace(0.0, 5.0, size=10)
    np.testing.assert_array_equal(a, b)
    c = np.random.default_rng(124).laplace(0.0, 5.0, size=10)
    assert not np.allclose(a, c)


def test_scale_is_multiplicative():
    """lambda * Lap(1) consumes the same uniform stream as Lap(lambda):
    this is what makes r2t_many bit-compatible with r2t (same seed)."""
    lam = 7.0
    a = np.random.default_rng(9).laplace(0.0, 1.0, size=5) * lam
    b = np.random.default_rng(9).laplace(0.0, lam, size=5)
    np.testing.assert_allclose(a, b)


def test_formula_guards():
    """The classic bugs (implementation.md SS9): forgetting the factor k in
    the scale, or mixing up log bases in the shift."""
    k, tau, eps, beta = 20, 8, 0.8, 0.1
    assert r2t.noise_scale(k, tau, eps) == pytest.approx(200.0)  # 20*8/0.8
    # shift = (k * ln(k/beta) / eps) * tau = 20*ln(200)*10
    expected_shift = 20 * np.log(20 / 0.1) * 8 / 0.8
    assert r2t.shift(k, tau, eps, beta) == pytest.approx(expected_shift)
    assert r2t.shift(k, tau, eps, beta) == pytest.approx(1059.66, rel=1e-3)
    # and it is NOT the base-2 log version:
    assert r2t.shift(k, tau, eps, beta) != pytest.approx(
        20 * np.log2(20 / 0.1) * 8 / 0.8)


def test_theorem51_bound_value():
    """Theorem 5.1 error bound for the default config: 4k ln(k/beta) tau*/eps
    with k=20, beta=0.1, tau*=7, eps=0.8  (implementation.md SS6.7)."""
    k, beta, tau_star, eps = 20, 0.1, 7, 0.8
    bound = 4 * k * np.log(k / beta) * tau_star / eps
    assert bound == pytest.approx(3708.8, rel=1e-3)
