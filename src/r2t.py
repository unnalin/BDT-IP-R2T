"""The R2T mechanism (paper SS5, Eqs. 7-8; implementation.md SS5.5).

For k = ceil(log2 B) and thresholds tau^(j) = 2^j, j = 1..k:

    ~Q(I, tau^j) = Q(I, tau^j) + Lap(k * tau^j / eps)
                            - (k * ln(k / beta) / eps) * tau^j      (Eq. 7)
    ~Q(I) = max{ max_j ~Q(I, tau^j), Q(I, 0) }                      (Eq. 8)

Q(I, 0) = 0 for the LP truncation (tau = 0 forces all u_k = 0) and needs no
noise (sensitivity 0). Privacy: each candidate is a Laplace mechanism with
sensitivity tau^j and budget eps/k (=> eps/k-DP); the k candidates compose to
eps-DP; the max is post-processing.

Also implements the early-stop schedule (paper Algorithm 1, adapted with
monotonicity-based upper bounds -- implementation.md SS7.4): solve largest
tau first; skip LP j entirely when (upper bound on Q(I, tau_j)) + T_j cannot
beat the running best. Skipped candidates provably cannot win, so the output
is bit-identical to plain R2T given the same noise draws.
"""
import numpy as np

from . import config


def noise_scale(k, tau, eps):
    """Laplace scale lambda = k * tau / eps (Eq. 7)."""
    return k * float(tau) / eps


def shift(k, tau, eps, beta):
    """Deterministic downward shift = (k * ln(k/beta) / eps) * tau (Eq. 7)."""
    return (k * np.log(k / beta) / eps) * float(tau)


def sample_T(k, taus, eps, beta, rng):
    """Pre-generate the noise+shift terms T_j = Lap(lambda) - shift, one fresh
    independent draw per candidate, in ascending-tau order (deterministic
    given the rng state). Returns {tau: T}."""
    out = {}
    for t in taus:
        out[t] = rng.laplace(0.0, noise_scale(k, t, eps)) - shift(k, t, eps, beta)
    return out


def r2t(q_of_tau, eps, beta, B, rng=None, T=None, base=config.DEFAULT_BASE):
    """One R2T run (Eq. 7 + 8). q_of_tau: {tau: Q(I, tau)} for tau in
    {base^1, ..., base^k}. If T (pre-generated noise+shift terms, see
    sample_T) is given, no rng draws happen (used to share draws with
    r2t_early_stop)."""
    k = config.num_thresholds(B, base)
    taus = config.thresholds(B, base)
    if T is None:
        if rng is None:
            raise ValueError("need rng or pre-generated T")
        T = sample_T(k, taus, eps, beta, rng)
    best = 0.0  # Q(I, 0) = 0, unnoised (sensitivity 0)
    for t in taus:
        cand = q_of_tau[t] + T[t]
        if cand > best:
            best = cand
    return best


def r2t_many(q_of_tau, eps, beta, B, n, seed, base=config.DEFAULT_BASE):
    """Vectorised: n independent runs. Returns np.ndarray of length n.

    The (n, k) Laplace block is drawn in ascending-tau order, matching
    sample_T's stream order, so r2t_many(..., n=1) reproduces r2t() with the
    same seed exactly (verified in tests).
    """
    k = config.num_thresholds(B, base)
    taus = np.array(config.thresholds(B, base), dtype=np.float64)
    rng = np.random.default_rng(seed)
    lam = np.array([noise_scale(k, t, eps) for t in taus])
    sh = np.array([shift(k, t, eps, beta) for t in taus])
    q = np.array([q_of_tau[t] for t in config.thresholds(B, base)])
    noise = rng.laplace(0.0, 1.0, size=(n, k)) * lam  # scale via multiplication
    cands = q[None, :] + noise - sh[None, :]
    return np.maximum(cands.max(axis=1), 0.0)


def r2t_early_stop(solve_fn, eps, beta, B, T=None, rng=None,
                    base=config.DEFAULT_BASE):
    """R2T with early stop (paper Algorithm 1, monotonicity-UB variant).

    solve_fn: callable tau -> Q(I, tau) that ACTUALLY solves the LP (it is
    only called for candidates that can still win). Returns
    (output, solved_taus, skipped_taus).

    Soundness: ub = min value over SOLVED LPs. For any unsolved tau_j < all
    solved taus, monotonicity gives Q(I, tau_j) <= ub, so if ub + T_j <= best
    then candidate j cannot be the max; skipping it cannot change the output.
    """
    k = config.num_thresholds(B, base)
    taus = config.thresholds(B, base)
    if T is None:
        if rng is None:
            raise ValueError("need rng or pre-generated T")
        T = sample_T(k, taus, eps, beta, rng)
    best = 0.0      # Q(I, 0)
    ub = np.inf     # upper bound on Q(I, tau) for every unsolved tau
    solved, skipped = [], []
    for t in sorted(taus, reverse=True):     # largest tau first (Algorithm 1)
        if ub + T[t] <= best:
            skipped.append(t)
            continue
        val = solve_fn(t)
        ub = min(ub, val)         # monotonicity: smaller tau => Q <= val
        best = max(best, val + T[t])
        solved.append(t)
    return best, solved, skipped
