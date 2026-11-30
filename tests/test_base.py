"""Threshold-grid base parameter tests (official repo comparison).

The paper's Eq. (7) uses base 2 (tau^(j) = 2^j); the authors' official code
(github.com/hkustDB/Race-to-the-Top) uses base 5.5 (~2e) with the comment
that any constant base preserves the theory and e is the optimal one for
Theorem 5.1's bound. Our default is base 2 (the paper); this test verifies
the base knob mechanics and that the DP arithmetic stays consistent for a
non-integer base.
"""
import math

import numpy as np
import pytest

from src import config, r2t


def test_default_grid_is_base_2():
    taus = config.thresholds(2 ** 20)
    assert taus == [float(2 ** j) for j in range(1, 21)]
    assert config.num_thresholds(2 ** 20) == 20


def test_grid_reaches_B_for_any_base():
    for base in (2.0, math.e, 5.5, 10.0):
        for B in (2 ** 12, 2 ** 20, 10 ** 6):
            taus = config.thresholds(B, base)
            k = config.num_thresholds(B, base)
            assert len(taus) == k
            assert taus[-1] >= B          # ceil: largest threshold covers B
            assert all(taus[i] < taus[i + 1] for i in range(k - 1))


def test_official_base_55_grid():
    # B = 2^20 with base 5.5: k = ceil(log_5.5 2^20) = 9, tau grid 5.5^1..5.5^9
    k = config.num_thresholds(2 ** 20, 5.5)
    taus = config.thresholds(2 ** 20, 5.5)
    assert k == 9
    assert taus[0] == pytest.approx(5.5)
    assert taus[-1] == pytest.approx(5.5 ** 9)
    assert taus[-1] >= 2 ** 20


def _slice_q_of_tau(base):
    """q_of_tau on the 5000-slice for a given base, via the closed form."""
    from src.load_data import build_db, connect
    from src.lp import q_from_delta
    from src import reporting as rep
    build_db(1.0, 5000)
    conn = connect(1.0, 5000)
    try:
        refkeys, deltas, _ = rep.fetch_delta_table(conn)
    finally:
        conn.close()
    return q_from_delta(refkeys, deltas, config.thresholds(2 ** 20, base))


@pytest.mark.parametrize("base", [2.0, math.e, 5.5])
def test_r2t_with_base_matches_manual(base):
    """r2t(base) equals an in-test re-implementation of Eqs. (7)+(8) with the
    same draws, and the noise scale uses ONE k = number of candidates for
    every candidate (the composition arithmetic stays consistent)."""
    q = _slice_q_of_tau(base)
    eps, beta, B, seed = 0.8, 0.1, 2 ** 20, 77
    k = config.num_thresholds(B, base)
    taus = config.thresholds(B, base)
    rng = np.random.default_rng(seed)
    expected = 0.0
    for t in taus:
        noise = rng.laplace(0.0, k * t / eps)
        sh = (k * np.log(k / beta) / eps) * t
        expected = max(expected, q[t] + noise - sh)
    got = r2t.r2t(q, eps, beta, B, rng=np.random.default_rng(seed), base=base)
    assert got == pytest.approx(expected, rel=1e-12)


def test_early_stop_with_base_equivalent():
    q = _slice_q_of_tau(math.e)
    eps, beta, B, seed = 0.8, 0.1, 2 ** 20, 5
    base = math.e
    k = config.num_thresholds(B, base)
    taus = config.thresholds(B, base)
    T = r2t.sample_T(k, taus, eps, beta, np.random.default_rng(seed))
    plain = r2t.r2t(q, eps, beta, B, T=dict(T), base=base)
    out, solved, skipped = r2t.r2t_early_stop(
        lambda t: q[t], eps, beta, B, T=dict(T), base=base)
    assert out == pytest.approx(plain, rel=1e-12)
    assert len(solved) + len(skipped) == len(taus)
