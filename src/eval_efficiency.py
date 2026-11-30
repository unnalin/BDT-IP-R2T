"""Efficiency and speedup experiments (implementation.md SS7.4).

  1. stage breakdown   : db build / fetch (join-level & delta) / exact /
                         LP stage / noise, at a given scale
  2. solver-mode LPs   : sequential (all k) vs early stop (Algorithm 1 with
                         monotonicity upper bounds) vs parallel
                         (ProcessPoolExecutor) -- wall clock + LPs solved,
                         and output-identity checks
  3. mode comparison   : solver vs block vs closed per tau
  4. scalability       : total closed-mode pipeline time vs data size

    python -m src.eval_efficiency [--sf 1] [--max-orderkey N]
        [--do-solver] [--do-parallel] [--workers W] [--slices 5000,20000,...]
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src import config, r2t
from src.load_data import build_db, connect
from src.lp import LPData, q_from_delta
from src import reporting as rep

# ---- parallel worker state (initialised once per process) ----
_WORKER = {}


def _init_worker(refkeys, vals, psi01):
    # psi in {0,1}: build from the light delta table (integer deltas,
    # one column per psi=1 join result); real-valued psi: the faithful LP
    # must be built from the join-level export.
    if psi01:
        _WORKER["lp"] = LPData.from_delta(refkeys, vals)
    else:
        _WORKER["lp"] = LPData.from_join_rows(refkeys, vals)


def _solve_tau(tau):
    t0 = time.perf_counter()
    val = _WORKER["lp"].q_solver(tau)
    return tau, val, time.perf_counter() - t0


def stage_breakdown(conn, B, eps, beta, seed, query=None):
    """Timed stages of one full pipeline run (closed mode) + fetch variants."""
    if query is None:
        query = config.DEFAULT_QUERY
    out = {}
    t0 = time.perf_counter()
    refkeys, deltas, _ = rep.fetch_delta_table(conn, query)
    out["t_fetch_delta_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    rk, psis = rep.fetch_join_rows(conn, query)
    out["t_fetch_join_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_exact = rep.exact_answer(conn, query)
    out["t_exact_s"] = time.perf_counter() - t0
    taus = config.thresholds(B)
    t0 = time.perf_counter()
    q = q_from_delta(refkeys, deltas, taus)
    out["t_lp_closed_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    r2t.r2t_many(q, eps, beta, B, n=100, seed=seed)
    out["t_noise_100runs_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    LPData.from_join_rows(rk, psis)
    out["t_lp_build_s"] = time.perf_counter() - t0
    out["n_join_results"] = len(rk)
    out["n_primary_tuples"] = len(refkeys)
    out["Q_exact"] = q_exact
    return out


def solver_sequential(lp_data, taus):
    t0 = time.perf_counter()
    q, times = lp_data.q_all(taus, mode="solver", with_timing=True)
    wall = time.perf_counter() - t0
    return q, wall, {t: times[t]["seconds"] for t in taus}


def solver_early_stop(lp_data, q_ref, taus, eps, beta, B, seed):
    """Algorithm 1 (monotonicity-UB variant). q_ref must be the values of the
    SAME solve path (the sequential solver results), so the output-identity
    check is exact: solving all k LPs vs the early-stop subset must return
    the same maximum (skipped candidates provably cannot win)."""
    k = config.num_thresholds(B)
    rng = np.random.default_rng(seed)
    T = r2t.sample_T(k, taus, eps, beta, rng)
    plain = r2t.r2t(q_ref, eps, beta, B, T=dict(T))
    calls = []

    def solve_fn(tau):
        calls.append(tau)
        return lp_data.q_solver(tau)

    t0 = time.perf_counter()
    out, solved, skipped = r2t.r2t_early_stop(solve_fn, eps, beta, B, T=T)
    wall = time.perf_counter() - t0
    return {"output": out, "plain_output": plain,
            "identical": abs(out - plain) <= 1e-9 * max(1.0, abs(plain)),
            "solved": solved, "skipped": skipped, "wall_s": wall}


def solver_parallel(refkeys, vals, taus, workers, psi01):
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(refkeys, vals, psi01)) as ex:
        results = list(ex.map(_solve_tau, taus))
    wall = time.perf_counter() - t0
    q = {tau: val for tau, val, _ in results}
    per_tau = {tau: secs for tau, _, secs in results}
    return q, wall, per_tau


def mode_comparison(conn, query=None):
    """solver vs block vs closed per tau on the (smaller) instance."""
    rk, psis = rep.fetch_join_rows(conn, query)
    data = LPData.from_join_rows(rk, psis)
    taus = [2, 8, 32, 128]
    rows = {}
    for tau in taus:
        t0 = time.perf_counter()
        v_solver = data.q_solver(tau)
        t_solver = time.perf_counter() - t0
        t0 = time.perf_counter()
        v_block = data.q_closed(tau)
        t_block = time.perf_counter() - t0
        assert abs(v_solver - v_block) <= 1e-6 * max(1.0, abs(v_solver))
        rows[tau] = {"solver_s": t_solver, "closed_s": t_block,
                     "value": v_solver}
    return rows


def scalability(slices, B, eps, beta, runs, seed, query=None):
    """Total closed-mode pipeline wall clock vs data size (slices of SF-1)."""
    if query is None:
        query = config.DEFAULT_QUERY
    rows = []
    for sl in slices:
        t0 = time.perf_counter()
        conn = connect(1.0, sl)
        refkeys, deltas, _ = rep.fetch_delta_table(conn, query)
        q_exact = rep.exact_answer(conn, query)
        conn.close()
        t_mid = time.perf_counter()
        q = q_from_delta(refkeys, deltas, config.thresholds(B))
        r2t.r2t_many(q, eps, beta, B, n=runs, seed=seed)
        t_end = time.perf_counter()
        rows.append({"slice": sl, "n_primary": len(refkeys),
                     "t_data_s": t_mid - t0, "t_lp_noise_s": t_end - t_mid,
                     "t_total_s": t_end - t0})
    return rows


def run(args):
    config.ensure_dirs()
    build_db(args.sf, args.max_orderkey)
    conn = connect(args.sf, args.max_orderkey)
    query = args.query
    B, eps, beta, seed = args.B, args.eps, args.beta, args.seed
    taus = config.thresholds(B)
    k = len(taus)

    print("== 1. stage breakdown (query={0}) ==".format(query))
    sb = stage_breakdown(conn, B, eps, beta, seed, query)
    for key, val in sb.items():
        if key == "Q_exact":
            print("  {0:26s} {1:,.0f}".format(key, val))
        elif isinstance(val, float):
            print("  {0:26s} {1:10.3f} s".format(key, val))
        else:
            print("  {0:26s} {1:,}".format(key, val))

    if args.do_solver:
        print("== 2. solver-mode LPs: sequential (all {0}) ==".format(k))
        refkeys, deltas, _ = rep.fetch_delta_table(conn, query)
        lp_data = LPData.from_join_rows(*rep.fetch_join_rows(conn, query))
        q_seq, wall_seq, per_tau = solver_sequential(lp_data, taus)
        print("  sequential wall: {0:.1f} s".format(wall_seq))
        slowest = max(per_tau.items(), key=lambda kv: kv[1])
        print("  slowest LP: tau={0} ({1:.1f} s)".format(*slowest))
        # cross-check against closed form (sanity at full scale)
        q_closed = q_from_delta(refkeys, deltas, taus)
        bad = [t for t in taus
               if abs(q_seq[t] - q_closed[t]) > 1e-6 * max(1, q_closed[t])]
        print("  solver == closed form for all taus: {0}".format(not bad))

        print("== 2b. solver-mode with early stop ==")
        # reference = the sequential SOLVER results (same solve path), so the
        # identity check is exact rather than tolerance-limited
        es = solver_early_stop(lp_data, q_seq, taus, eps, beta, B, seed)
        print("  LPs solved {0}/{1} (skipped: {2})".format(
            len(es["solved"]), k,
            ["2^{0}".format(int(np.log2(t))) for t in es["skipped"]]))
        print("  wall: {0:.1f} s   speedup vs sequential: {1:.2f}x".format(
            es["wall_s"], wall_seq / es["wall_s"]))
        print("  output identical to plain R2T: {0}".format(es["identical"]))

        if args.do_parallel:
            print("== 2c. solver-mode parallel ({0} workers) ==".format(
                args.workers))
            psi01 = rep.QUERIES[query]["psi01"]
            if psi01:
                rk, vals = refkeys, deltas  # already fetched; light path
            else:
                rk, vals = rep.fetch_join_rows(conn, query)
            q_par, wall_par, per_tau_par = solver_parallel(
                rk, vals, taus, args.workers, psi01)
            same = all(abs(q_par[t] - q_seq[t]) < 1e-6 * max(1, q_seq[t])
                       for t in taus)
            print("  parallel wall: {0:.1f} s   speedup vs sequential: "
                  "{1:.2f}x   (values identical: {2})".format(
                      wall_par, wall_seq / wall_par, same))

    conn.close()

    if args.slices:
        print("== 3. mode comparison (solver vs closed, current instance) ==")
        conn = connect(args.sf, args.max_orderkey)
        for tau, row in mode_comparison(conn, query).items():
            print("  tau={0:>6}: solver {1:8.3f} s   closed {2:9.6f} s   "
                  "speedup {3:>9,.0f}x   Q={4:,.0f}".format(
                      tau, row["solver_s"], row["closed_s"],
                      row["solver_s"] / max(row["closed_s"], 1e-9),
                      row["value"]))
        conn.close()

        print("== 4. scalability (closed-mode pipeline) ==")
        for row in scalability(args.slices, B, eps, beta, args.runs, seed,
                               query):
            print("  slice<={0:>7}: primary_tuples={1:>8,}   data {2:6.1f} s"
                  "   lp+noise {3:7.4f} s   total {4:6.1f} s".format(
                      row["slice"], row["n_primary"], row["t_data_s"],
                      row["t_lp_noise_s"], row["t_total_s"]))
    print("done.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sf", type=float, default=1.0)
    p.add_argument("--query", choices=sorted(rep.QUERIES),
                   default=config.DEFAULT_QUERY)
    p.add_argument("--max-orderkey", type=int, default=None)
    p.add_argument("--eps", type=float, default=config.DEFAULT_EPS)
    p.add_argument("--beta", type=float, default=config.DEFAULT_BETA)
    p.add_argument("--B", type=int, default=config.DEFAULT_B)
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--do-solver", action="store_true")
    p.add_argument("--do-parallel", action="store_true")
    p.add_argument("--workers", type=int, default=min(8, __import__("os")
                                                      .cpu_count() or 4))
    p.add_argument("--slices", type=str, default="",
                   help="comma-separated slice keys for scalability, "
                        "e.g. 5000,20000,80000")
    args = p.parse_args()
    args.slices = [int(s) for s in args.slices.split(",") if s.strip()] \
        if args.slices else []
    run(args)


if __name__ == "__main__":
    main()
