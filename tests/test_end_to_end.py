"""End-to-end deterministic tests (implementation.md SS6.5) and the
early-stop equivalence (SS7.4)."""
import numpy as np
import pytest

from src import config, r2t
from src.load_data import build_db, connect
from src.lp import LPData, q_from_delta
from src import reporting as rep

SLICE = 5000
EPS, BETA, B = 0.8, 0.1, 2 ** 20
SEED = 2024


@pytest.fixture(scope="module")
def q_of_tau():
    build_db(1.0, SLICE)
    conn = connect(1.0, SLICE)
    try:
        refkeys, deltas, _ = rep.fetch_delta_table(conn, "q12")
        taus = config.thresholds(B)
        q = q_from_delta(refkeys, deltas, taus)
        q[0] = 0.0
        return q
    finally:
        conn.close()


def test_r2t_fixed_seed_exact(q_of_tau):
    """The pipeline output for a fixed seed equals an independent in-test
    re-implementation of Eqs. (7)+(8) using the same draws."""
    rng = np.random.default_rng(SEED)
    k = config.num_thresholds(B)
    taus = config.thresholds(B)
    expected = 0.0  # Q(I, 0), unnoised
    for t in taus:
        noise = rng.laplace(0.0, k * t / EPS)
        sh = (k * np.log(k / BETA) / EPS) * t
        expected = max(expected, q_of_tau[t] + noise - sh)
    got = r2t.r2t(q_of_tau, EPS, BETA, B, rng=np.random.default_rng(SEED))
    assert got == pytest.approx(expected, rel=1e-12)


def test_r2t_many_matches_r2t(q_of_tau):
    """Vectorised path is bit-compatible with the sequential path (same seed,
    same draw order)."""
    for seed in (0, 1, 42):
        single = r2t.r2t(q_of_tau, EPS, BETA, B,
                         rng=np.random.default_rng(seed))
        many = r2t.r2t_many(q_of_tau, EPS, BETA, B, n=1, seed=seed)
        assert many[0] == pytest.approx(single, rel=1e-12)


def test_early_stop_identical_output(q_of_tau):
    """Early stop returns EXACTLY the same output as plain R2T given the same
    noise draws (the skip rule only drops candidates that cannot win)."""
    for seed in range(50):
        rng = np.random.default_rng(seed)
        k = config.num_thresholds(B)
        taus = config.thresholds(B)
        T = r2t.sample_T(k, taus, EPS, BETA, rng)
        plain = r2t.r2t(q_of_tau, EPS, BETA, B, T=T)
        calls = []

        def solve_fn(tau, _q=q_of_tau, _c=calls):
            _c.append(tau)
            return _q[tau]

        out, solved, skipped = r2t.r2t_early_stop(
            solve_fn, EPS, BETA, B, T=dict(T))
        assert out == pytest.approx(plain, rel=1e-12)
        assert len(solved) + len(skipped) == len(taus)
        # monotonicity of the solve order (largest tau first)
        assert solved == sorted(solved, reverse=True)


def test_early_stop_solves_fewer_lps(q_of_tau):
    """At SF-1 tau* = 7, so only the small-tau LPs can win: early stop should
    solve ~4-5 of the 20 LPs."""
    rng = np.random.default_rng(99)
    k = config.num_thresholds(B)
    taus = config.thresholds(B)
    counts = []
    for seed in range(20):
        T = r2t.sample_T(k, taus, EPS, BETA,
                         np.random.default_rng(seed))
        solve_calls = []

        def solve_fn(tau, _q=q_of_tau, _c=solve_calls):
            _c.append(tau)
            return _q[tau]

        out, solved, skipped = r2t.r2t_early_stop(solve_fn, EPS, BETA, B,
                                                  T=dict(T))
        counts.append(len(solved))
    assert max(counts) <= 8, counts
    assert np.mean(counts) <= 6.0, counts


def test_output_within_theorem51_bound(q_of_tau):
    """SS6.7 / Theorem 5.1: with beta = 0.1, at least 90% of runs satisfy
    Q(I) - 4k ln(k/beta) tau*/eps <= ~Q(I) <= Q(I)."""
    # recompute the exact answer on the slice and tau* from the delta table
    conn = connect(1.0, SLICE)
    try:
        q_exact = rep.exact_answer(conn, "q12")
        refkeys, deltas, _ = rep.fetch_delta_table(conn, "q12")
    finally:
        conn.close()
    tau_star = float(np.max(deltas))
    k = config.num_thresholds(B)
    bound = 4 * k * np.log(k / BETA) * tau_star / EPS
    n = 1000
    out = r2t.r2t_many(q_of_tau, EPS, BETA, B, n, seed=5)
    inside = np.mean((out >= q_exact - bound) & (out <= q_exact))
    # Theorem 5.1's joint guarantee: >= 1 - beta = 0.90.
    assert inside >= 0.90, inside
    upper = np.mean(out <= q_exact)
    # Each one-sided guarantee is >= 1 - beta/2 = 0.95 in expectation; allow
    # ~3 sigma of binomial sampling noise (sigma ~ 0.7% at n = 1000).
    assert upper >= 0.93, upper
