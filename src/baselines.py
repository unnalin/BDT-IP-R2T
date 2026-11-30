"""Baseline mechanisms for the accuracy comparison (implementation.md SS5.6).

1. naive Laplace : Q(I) + Lap(B / eps)            -- the "before" story
2. LP-fixed-tau  : Q(I, tau) + Lap(tau / eps)      -- needs a hand-picked tau
3. naive truncation with random tau (optional)    -- the paper's "LP random"
"""
import numpy as np


def naive_laplace_many(q_exact, B, eps, n, seed):
    """n runs of Q(I) + Lap(B/eps)."""
    rng = np.random.default_rng(seed)
    return q_exact + rng.laplace(0.0, float(B) / eps, size=n)


def lp_fixed_tau_many(q_tau_value, tau, eps, n, seed):
    """n runs of Q(I, tau) + Lap(tau/eps) for a fixed threshold tau."""
    rng = np.random.default_rng(seed)
    return q_tau_value + rng.laplace(0.0, float(tau) / eps, size=n)


def lp_random_tau_many(q_of_tau, taus, eps, n, seed):
    """n runs of the LP mechanism with tau chosen uniformly from taus
    (the paper's 'LP with random threshold' row: with constant probability
    the chosen tau is far from optimal, which hurts badly)."""
    rng = np.random.default_rng(seed)
    tau_arr = list(taus)
    chosen = rng.choice(len(tau_arr), size=n)
    q = np.array([q_of_tau[t] for t in tau_arr])
    lam = np.array([float(t) / eps for t in tau_arr])
    draws = rng.laplace(0.0, 1.0, size=n)  # scale applied per chosen tau
    return q[chosen] + draws * lam[chosen]


def trimmed_mean(x, trim=20):
    """Paper SS10.1 protocol: drop the 20 best and 20 worst values, average
    the middle 60 (of 100)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    if trim and len(x) > 2 * trim:
        x = x[trim:-trim]
    return float(x.mean())
