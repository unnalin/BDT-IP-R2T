"""LP-based truncation Q(I, tau) (paper SS6, implementation.md SS5.4).

The LP, exactly as in the paper:

    maximize     Q(I, tau) = sum_k u_k
    subject to   sum_{k in C_j(I)} u_k <= tau     for every primary tuple j
                 0 <= u_k <= psi(q_k(I))          for every join result k

Internal representation: an *incidence* structure -- one entry
(row j, column k, weight psi_k) per (join result, referenced primary tuple)
pair. For self-join-free queries each column has exactly one entry; for
self-joins (e.g. the graph Example 6.2) a column may appear in several rows.

Three solve modes:
  'solver' -- build the sparse LP and solve it with HiGHS (scipy linprog);
              the faithful path required by the assignment
  'block'  -- exploit the block-diagonal structure (valid only when the query
              is self-join-free w.r.t. R_P): the LP splits into one tiny LP per
              primary tuple with optimum min(tau, S_Q(I, t))
  'closed' -- Q(I, tau) = sum_t min(tau, delta_t) directly on the delta table

For 'solver', columns with psi = 0 are dropped (u_k <= 0 forces u_k = 0 in
every optimal solution), and variables are normalised v_k = u_k / psi_k so all
bounds are the uniform (0, 1): the row coefficients and objective coefficients
become psi_k. This is mathematically identical to the paper's LP.
"""
import time
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix

MAX_SOLVER_COLUMNS = 20_000_000  # guard against materialising absurd LPs


class LPData(object):
    """Incidence representation of the truncation LP.

    row_idx / col_idx : parallel int64 arrays; entry i says column col_idx[i]
                        appears in constraint row row_idx[i].
    psis              : float64 array; upper bound of column k is psi_k.
    n_rows            : number of distinct primary tuples (constraint rows).
    self_join_free    : True iff every column appears in exactly one row
                        (then and only then block/closed modes are valid).
    """

    def __init__(self, row_idx, col_idx, psis, n_rows, self_join_free):
        self.row_idx = np.asarray(row_idx, dtype=np.int64)
        self.col_idx = np.asarray(col_idx, dtype=np.int64)
        self.psis = np.asarray(psis, dtype=np.float64)
        self.n_rows = int(n_rows)
        self.self_join_free = bool(self_join_free)

    # ------------------------------------------------------------------ #
    # constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def from_join_rows(cls, refkeys, psis):
        """Self-join-free: join result k references primary tuple refkeys[k]."""
        refkeys = np.asarray(refkeys, dtype=np.int64)
        psis = np.asarray(psis, dtype=np.float64)
        uniq, row_idx = np.unique(refkeys, return_inverse=True)
        col_idx = np.arange(len(refkeys))
        return cls(row_idx, col_idx, psis, len(uniq), True)

    @classmethod
    def from_incidence(cls, refs_per_col, psis):
        """General (self-join) case: refs_per_col[k] = array of row keys
        (values of the primary key attribute) referenced by join result k."""
        psis = np.asarray(psis, dtype=np.float64)
        rows, cols, keys = [], [], []
        for k, refs in enumerate(refs_per_col):
            for r in refs:
                keys.append(r)
                rows.append(0)      # filled after factorising keys
                cols.append(k)
        keys = np.asarray(keys, dtype=np.int64)
        uniq, row_idx = np.unique(keys, return_inverse=True)
        return cls(row_idx, np.asarray(cols, dtype=np.int64), psis,
                   len(uniq), False)

    @classmethod
    def from_delta(cls, refkeys, deltas):
        """Compressed form: expand one column per psi=1 join result of each
        primary tuple (valid because psi is constant within a group for the
        project query). deltas must be non-negative integers for this to make
        sense; a guard rejects absurdly large expansions."""
        refkeys = np.asarray(refkeys, dtype=np.int64)
        deltas = np.asarray(deltas, dtype=np.float64)
        if np.any(deltas < 0) or not np.all(np.equal(np.mod(deltas, 1), 0)):
            raise ValueError("from_delta requires non-negative integer deltas")
        total = int(deltas.sum())
        if total > MAX_SOLVER_COLUMNS:
            raise ValueError(
                "expanding the delta table would create {0} LP columns; use "
                "block/closed mode (or a smaller slice)".format(total))
        uniq, row_idx = np.unique(refkeys, return_inverse=True)
        cols = np.repeat(row_idx, deltas.astype(np.int64))
        psis = np.ones(total, dtype=np.float64)
        return cls(cols, np.arange(total, dtype=np.int64), psis, len(uniq), True)

    # ------------------------------------------------------------------ #
    # derived quantities
    # ------------------------------------------------------------------ #
    def delta(self):
        """S_Q(I, t) per primary tuple = sum of psi over its referenced join
        results (paper Eq. 4). Requires self-join-free semantics."""
        if not self.self_join_free:
            raise ValueError(
                "delta()/block/closed modes are only defined for self-join-free "
                "queries (this is exactly why the LP is needed for self-joins)")
        return np.bincount(self.row_idx, weights=self.psis[self.col_idx],
                           minlength=self.n_rows)

    def q_closed(self, tau):
        """Q(I, tau) = sum_t min(tau, delta_t)  (self-join-free only)."""
        return float(np.minimum(float(tau), self.delta()).sum())

    # ------------------------------------------------------------------ #
    # faithful LP solve
    # ------------------------------------------------------------------ #
    def _solver_arrays(self):
        """Drop psi=0 columns, remap rows/cols, normalise bounds to (0, 1).

        Returns (A, b_rows, c) such that
            linprog(c, A_ub=A, b_ub=tau * ones) maximises sum_k u_k.
        Row coefficients / objective coefficients are psi_k because the
        variables are v_k = u_k / psi_k.
        """
        keep = self.psis > 0
        if not keep.any():
            return None
        col_map = np.full(len(self.psis), -1, dtype=np.int64)
        col_map[keep] = np.arange(int(keep.sum()))
        entry_keep = col_map[self.col_idx] >= 0
        r = self.row_idx[entry_keep]
        c = col_map[self.col_idx[entry_keep]]
        w = self.psis[self.col_idx[entry_keep]]
        used_rows, r_dense = np.unique(r, return_inverse=True)
        n_cols = int(keep.sum())
        A = csr_matrix((w, (r_dense, c)),
                       shape=(len(used_rows), n_cols))
        obj = -self.psis[keep]  # linprog minimises -> negate the objective
        return A, len(used_rows), obj

    def q_solver(self, tau, return_info=False):
        """Solve the paper's LP for this tau with HiGHS; returns Q(I, tau)."""
        t0 = time.perf_counter()
        arrs = self._solver_arrays()
        if arrs is None:
            val = 0.0
            info = {"status": 0, "n_vars": 0, "n_rows": self.n_rows,
                    "nnz": 0, "seconds": 0.0}
        else:
            A, n_rows_eff, obj = arrs
            with warnings.catch_warnings():
                # scipy 1.6 warns about sparse A_ub and about the internal
                # 'sparse' option it then sets itself; both are benign.
                warnings.simplefilter("ignore", OptimizeWarning)
                res = linprog(c=obj, A_ub=A,
                              b_ub=np.full(n_rows_eff, float(tau)),
                              bounds=(0, 1), method="highs")
            if res.status != 0:
                raise RuntimeError("LP solve failed (status {0}): {1}".format(
                    res.status, res.message))
            val = float(-res.fun)
            info = {"status": res.status, "n_vars": A.shape[1],
                    "n_rows": int(n_rows_eff), "nnz": int(A.nnz),
                    "seconds": time.perf_counter() - t0,
                    "x_max_violation": None}
            if return_info and res.x is not None:
                viol = float(np.maximum(A @ res.x - float(tau), 0.0).max()) \
                    if A.shape[0] else 0.0
                info["x_max_violation"] = viol
        if return_info:
            return val, info
        return val

    # ------------------------------------------------------------------ #
    # dispatch
    # ------------------------------------------------------------------ #
    def q(self, tau, mode="closed"):
        if mode == "solver":
            return self.q_solver(tau)
        if mode in ("block", "closed"):
            return self.q_closed(tau)
        raise ValueError("unknown LP mode {0!r}".format(mode))

    def q_all(self, taus, mode="closed", with_timing=False):
        """Q(I, tau) for every tau in taus. Returns {tau: value}, and if
        with_timing, also per-tau solver timings for the efficiency report."""
        out, times = {}, {}
        for tau in taus:
            if mode == "solver":
                v, info = self.q_solver(tau, return_info=True)
                times[tau] = info
            else:
                t0 = time.perf_counter()
                v = self.q(tau, mode)
                times[tau] = {"seconds": time.perf_counter() - t0}
            out[tau] = v
        if with_timing:
            return out, times
        return out


def q_from_delta(refkeys, deltas, taus):
    """Convenience: closed-form Q(I, tau) for each tau directly from a delta
    table (no LPData construction)."""
    d = np.asarray(deltas, dtype=np.float64)
    return {float(t): float(np.minimum(float(t), d).sum()) for t in taus}
