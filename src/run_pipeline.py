"""End-to-end CLI pipeline (implementation.md SS5.7).

    python -m src.run_pipeline --sf 1 --query q19 --eps 0.8 --beta 0.1 \
        --B 1048576 --lp-mode closed --seed 7 [--early-stop] \
        [--max-orderkey N] [--fetch auto|join|delta] [--base 2] \
        [--out results/run.csv]

Queries: 'q19' (default; Q19-derived discounted revenue, R_P = part),
'q19s' (strict Q19, matches answers/q19.out), 'q12' (proposal's original,
R_P = orders, cross-join variant available via --join cross).

Stages, individually timed: db build (cached) -> reporting query (J(I) export
or delta table) -> exact answer -> the k LPs (or early-stop schedule) ->
noise + max (Eq. 7/8). Writes one CSV row per run and prints a summary.
At SF-1 (full) the documented ground truths (implementation.md SS3.3 and the
Q19 verification values) are asserted automatically.
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src import config, reporting as rep, r2t
from src.load_data import build_db, connect
from src.lp import LPData, q_from_delta

# Verified ground truths for the local SF-1 data.
# q12 (implementation.md SS3.3) -- psi in {0,1}, so Q(I, 2^j) are integral.
SF1_TRUTH_Q12 = {
    "n_orders": 1_500_000,
    "n_lineitem": 6_001_215,          # also |J(I)|
    "n_high_orders": 600_434,
    "Q_exact": 2_404_071.0,
    "tau_star": 7.0,
    "Q(I,2)": 1_115_285.0,
    "Q(I,4)": 1_887_892.0,
    "Q(I,8)": 2_404_071.0,
}
# q19 (computed directly from the local dbgen output, 2026-11-30).
SF1_TRUTH_Q19 = {
    "n_parts": 200_000,
    "n_lineitem": 6_001_215,          # also |J(I)|: every lineitem matches a part
    "Q_exact": 15_572_230_439.59,
    "tau_star": 659_215.42,
    "Q(I,2^18)": 15_450_137_098.17,
    "Q(I,2^20)": 15_572_230_439.59,
}
# q19s (strict Q19) == the TPC-H benchmark's own answers/q19.out.
SF1_TRUTH_Q19S = {
    "Q_exact": 3_083_843.06,          # exactly matches answers/q19.out
    "tau_star": 103_104.32,           # 103 contributing parts
}


def _check(truth, computed, label):
    """Assert every truth value that the current run actually computed (keys
    absent from `computed`, e.g. Q(I, tau) in early-stop mode, are skipped)."""
    bad = []
    checked = 0
    for name, expected in truth.items():
        if name not in computed or computed[name] is None:
            continue
        checked += 1
        actual = computed[name]
        if abs(float(actual) - float(expected)) > \
                1e-6 * max(1.0, abs(float(expected))):
            bad.append((name, actual, expected))
    if bad:
        raise AssertionError(
            "SF-1 ground-truth mismatch ({0}): {1}".format(label, bad))
    return checked


def check_sf1_ground_truth(query, conn, q_of_tau, q_exact, stats):
    if query == "q12":
        truth = {k: v for k, v in SF1_TRUTH_Q12.items() if k != "tau_star"}
        computed = {"n_orders": stats["n_orders"],
                    "n_lineitem": stats["n_lineitem"],
                    "n_high_orders": stats["n_high_orders"],
                    "Q_exact": q_exact}
        for t in (2, 4, 8):
            computed["Q(I,{0})".format(t)] = q_of_tau.get(t)
        return _check(truth, computed, "q12")
    if query in ("q19", "q19s"):
        truth = SF1_TRUTH_Q19 if query == "q19" else SF1_TRUTH_Q19S
        computed = {"n_parts": stats.get("n_parts"),
                    "n_lineitem": stats["n_lineitem"],
                    "Q_exact": q_exact}
        for key, tau in (("Q(I,2^18)", 2 ** 18), ("Q(I,2^20)", 2 ** 20)):
            if key in truth and q_of_tau is not None:
                computed[key] = q_of_tau.get(float(tau))
        return _check(truth, computed, query)
    return 0


def run(args):
    result = {"args": vars(args)}
    path, t_build = build_db(args.sf, args.max_orderkey)
    conn = connect(args.sf, args.max_orderkey)
    result["t_build_db_s"] = t_build

    stats = rep.table_stats(conn)
    result.update(stats)

    if args.query != "q12" and args.join != "fk":
        raise SystemExit("--join cross is only supported with --query q12")

    # ---- reporting query (J(I) export or delta table) ----
    t0 = time.perf_counter()
    fetch = args.fetch
    if fetch == "auto":
        # solver/block want the join-level export (faithful LP columns);
        # closed mode only needs the delta table (scalable path)
        fetch = "delta" if args.lp_mode == "closed" else "join"
    psi01 = rep.QUERIES[args.query]["psi01"]
    if fetch == "delta" and args.lp_mode == "solver" and not psi01:
        # real-valued psi cannot be re-expanded from the delta table
        fetch = "join"
    lp_data = None
    q_of_tau = None
    if args.query == "q12" and args.join == "cross":
        if fetch == "join":
            raise SystemExit("cross join cannot be materialised; "
                             "use --fetch delta")
        if args.lp_mode == "solver":
            raise SystemExit("cross join LP cannot be materialised; "
                             "use --lp-mode closed or block")
        refkeys, deltas, cnts = rep.fetch_delta_table_cross(conn)
        q_of_tau = q_from_delta(refkeys, deltas,
                                config.thresholds(args.B, args.base))
    elif fetch == "delta":
        refkeys, deltas, cnts = rep.fetch_delta_table(conn, args.query)
        q_of_tau = q_from_delta(refkeys, deltas,
                                config.thresholds(args.B, args.base))
        if args.lp_mode == "solver" and psi01:
            # expand the compressed form back to the faithful LP (identical
            # optimum; valid only for psi in {0,1}; verified in tests)
            lp_data = LPData.from_delta(refkeys, deltas)
    else:
        refkeys, psis = rep.fetch_join_rows(conn, args.query)
        lp_data = LPData.from_join_rows(refkeys, psis)
    result["t_fetch_s"] = time.perf_counter() - t0
    result["fetch_level"] = fetch

    # ---- exact answer ----
    t0 = time.perf_counter()
    q_exact = rep.exact_answer(conn, args.query, args.join)
    result["t_exact_s"] = time.perf_counter() - t0
    result["Q_exact"] = q_exact

    k = config.num_thresholds(args.B, args.base)
    taus = config.thresholds(args.B, args.base)
    result["k"] = k

    # ---- the k LPs ----
    t0 = time.perf_counter()
    n_solved = k
    if args.early_stop:
        def solve_fn(tau):
            if lp_data is not None:
                return lp_data.q(tau, args.lp_mode)
            return q_of_tau[tau]
        # pre-generate the noise+shift terms (Algorithm 1 line 3)
        rng = np.random.default_rng(args.seed)
        T = r2t.sample_T(k, taus, args.eps, args.beta, rng)
        out, solved, skipped = r2t.r2t_early_stop(
            solve_fn, args.eps, args.beta, args.B, T=T, base=args.base)
        n_solved = len(solved)
        result["t_lp_s"] = time.perf_counter() - t0
        result["n_lp_solved"] = n_solved
        private_answer = out
        t_noise = 0.0  # noise was pre-generated inside the LP stage
    else:
        if lp_data is not None and (args.lp_mode != "closed" or q_of_tau is None):
            q_of_tau, times = lp_data.q_all(taus, mode=args.lp_mode,
                                             with_timing=True)
            result["lp_times"] = {str(t): times[t]["seconds"] for t in taus}
        result["t_lp_s"] = time.perf_counter() - t0
        # ---- R2T: noise + shift + max (Eq. 7/8) ----
        t0 = time.perf_counter()
        private_answer = r2t.r2t(
            q_of_tau, args.eps, args.beta, args.B,
            rng=np.random.default_rng(args.seed), base=args.base)
        t_noise = time.perf_counter() - t0
    result["t_noise_s"] = t_noise
    result["Q_private"] = private_answer
    result["abs_err"] = abs(private_answer - q_exact)
    result["rel_err"] = abs(private_answer - q_exact) / max(q_exact, 1.0)

    # ---- SF-1 ground-truth assertions (documented base-2 configuration) ----
    if (args.sf == 1 and args.max_orderkey is None and args.join == "fk"
            and abs(args.base - 2.0) < 1e-12):
        n_checked = check_sf1_ground_truth(args.query, conn, q_of_tau,
                                           q_exact, stats)
        result["sf1_ground_truth"] = "OK ({0} values verified)".format(
            n_checked)

    conn.close()

    # ---- report ----
    print("R2T run: sf={sf} slice={slice} query={query} join={join} "
          "lp-mode={mode} fetch={fetch} eps={eps} beta={beta} B={B} "
          "base={base} (k={k}) seed={seed}".format(
              sf=args.sf, slice=args.max_orderkey or "-", query=args.query,
              join=args.join, mode=args.lp_mode, fetch=fetch, eps=args.eps,
              beta=args.beta, B=args.B, base=args.base, k=k, seed=args.seed))
    print("  instance: " + " ".join("{0}={1:,}".format(kk, vv)
                                    for kk, vv in sorted(stats.items())))
    print("  Q(I) = {0:,.2f}   ~Q(I) = {1:,.2f}   "
          "abs_err={2:,.2f} rel_err={3:.5%}".format(
              q_exact, private_answer, result["abs_err"], result["rel_err"]))
    print("  timings: db_build={0:.1f}s fetch={1:.1f}s exact={2:.1f}s "
          "LPs={3:.1f}s noise={4:.4f}s  (LPs solved: {5}/{6})".format(
              result["t_build_db_s"], result["t_fetch_s"],
              result["t_exact_s"], result["t_lp_s"], result["t_noise_s"],
              n_solved, k))
    if "sf1_ground_truth" in result:
        print("  SF-1 ground truth: {0}".format(result["sf1_ground_truth"]))
    if "lp_times" in result:
        slowest = max(result["lp_times"].items(), key=lambda kv: kv[1])
        print("  slowest LP: tau={0} ({1:.2f}s)".format(slowest[0], slowest[1]))

    # ---- CSV row ----
    if args.out:
        row = dict(timestamp=datetime.now().isoformat(timespec="seconds"),
                   sf=args.sf, slice=args.max_orderkey, query=args.query,
                   join=args.join, lp_mode=args.lp_mode, fetch=fetch,
                   eps=args.eps, beta=args.beta, B=args.B, base=args.base,
                   k=k, seed=args.seed, runs=1, Q_exact=q_exact,
                   Q_private=private_answer, abs_err=result["abs_err"],
                   rel_err=result["rel_err"],
                   t_build_db_s=round(result["t_build_db_s"], 3),
                   t_fetch_s=round(result["t_fetch_s"], 3),
                   t_exact_s=round(result["t_exact_s"], 3),
                   t_lp_s=round(result["t_lp_s"], 3),
                   t_noise_s=round(result["t_noise_s"], 6),
                   n_lp_solved=n_solved)
        config.RESULTS_DIR.mkdir(exist_ok=True)
        new = not args.out.exists()
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sf", type=float, default=1.0)
    p.add_argument("--query", choices=sorted(rep.QUERIES),
                   default=config.DEFAULT_QUERY)
    p.add_argument("--max-orderkey", type=int, default=None,
                   help="slice: keep orders with o_orderkey <= N")
    p.add_argument("--eps", type=float, default=config.DEFAULT_EPS)
    p.add_argument("--beta", type=float, default=config.DEFAULT_BETA)
    p.add_argument("--B", type=int, default=config.DEFAULT_B,
                   help="global-sensitivity bound (power of 2 recommended)")
    p.add_argument("--base", type=float, default=config.DEFAULT_BASE,
                   help="geometric base of the tau grid (paper Eq. 7: 2)")
    p.add_argument("--join", choices=["fk", "cross"], default="fk")
    p.add_argument("--lp-mode", choices=["solver", "block", "closed"],
                   default="closed")
    p.add_argument("--fetch", choices=["auto", "join", "delta"],
                   default="auto")
    p.add_argument("--early-stop", action="store_true",
                   help="Algorithm 1 schedule (largest tau first + monotonicity "
                        "upper bounds); output identical to plain R2T")
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
