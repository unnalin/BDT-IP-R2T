"""Accuracy evaluation experiments (implementation.md SS7.1-7.3).

  1. error vs eps        : R2T / naive Laplace / LP-fixed-tau (tau = 8)
  2. error vs B          : R2T grows O(log B), naive Laplace grows O(B)
  3. fixed-tau sweep     : bias-variance picture; the optimum tau is
                           query-dependent (2^19 for q19, 8 for q12); R2T
                           lands within a small factor of the optimum

Protocol (paper SS10.1): R = 100 runs per configuration, drop the 20 best and
20 worst, average the middle 60. Q(I, tau) does not depend on eps, so it is
computed once (closed form) and only the noise is re-drawn.

    python -m src.eval_accuracy [--max-orderkey N] [--runs 100] [--sf 1]
"""
import argparse
import csv

import numpy as np

from src import baselines, config, r2t
from src.load_data import build_db, connect
from src.lp import q_from_delta
from src import reporting as rep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_instance(sf, max_orderkey, query=None):
    build_db(sf, max_orderkey)
    conn = connect(sf, max_orderkey)
    try:
        refkeys, deltas, _ = rep.fetch_delta_table(conn, query)
        q_exact = rep.exact_answer(conn, query)
        tau_star = float(deltas.max())
    finally:
        conn.close()
    # all thresholds any experiment may need, computed once (the q19 B-grid
    # reaches 2^30)
    taus = [2 ** j for j in range(1, 31)]
    q = q_from_delta(refkeys, deltas, taus)
    return q, q_exact, tau_star


def trimmed_stats(x, q_exact, trim=config.TRIM):
    abs_err = np.abs(np.asarray(x) - q_exact)
    order = np.argsort(abs_err)
    keep = order[trim:len(order) - trim] if len(order) > 2 * trim else order
    ae = abs_err[keep]
    return {"abs_err": float(ae.mean()),
            "rel_err": float(ae.mean() / q_exact),
            "median_abs": float(np.median(abs_err)),
            "p90_abs": float(np.percentile(abs_err, 90)),
            "std_abs": float(ae.std())}


def sweep_eps(q, q_exact, eps_grid, runs, B, beta, tau_fixed, seed=0):
    rows = []
    for i, eps in enumerate(eps_grid):
        out = r2t.r2t_many(q, eps, beta, B, runs, seed=seed + 1000 * i)
        naive = baselines.naive_laplace_many(q_exact, B, eps, runs,
                                             seed=seed + 2000 + 1000 * i)
        fixed = baselines.lp_fixed_tau_many(q[tau_fixed], tau_fixed, eps,
                                            runs, seed=seed + 3000 + 1000 * i)
        rows.append({"eps": eps,
                     "r2t": trimmed_stats(out, q_exact),
                     "naive": trimmed_stats(naive, q_exact),
                     "fixed_tau": trimmed_stats(fixed, q_exact)})
    return rows


def sweep_B(q, q_exact, B_grid, runs, eps, beta, seed=0):
    rows = []
    for i, B in enumerate(B_grid):
        out = r2t.r2t_many(q, eps, beta, B, runs, seed=seed + 1000 * i)
        naive = baselines.naive_laplace_many(q_exact, B, eps, runs,
                                             seed=seed + 2000 + 1000 * i)
        k = config.num_thresholds(B)
        rows.append({"B": B, "k": k,
                     "r2t": trimmed_stats(out, q_exact),
                     "naive": trimmed_stats(naive, q_exact)})
    return rows


def sweep_tau(q, q_exact, taus, runs, eps, beta, seed=0):
    rows = []
    for i, tau in enumerate(taus):
        fixed = baselines.lp_fixed_tau_many(q[tau], tau, eps, runs,
                                            seed=seed + 1000 * i)
        st = trimmed_stats(fixed, q_exact)
        st["bias"] = abs(q_exact - q[tau])
        st["noise_scale"] = tau / eps
        st["tau"] = tau
        rows.append(st)
    return rows


def _write_csv(path, rows, fields):
    with open(str(path), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def plot_eps(rows, q_exact, path):
    eps = [r["eps"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for key, label in (("r2t", "R2T"),
                       ("naive", "naive Laplace (B/eps)"),
                       ("fixed_tau",
                        "LP fixed tau = 2^ceil(log2 tau*) (oracle-tuned, "
                        "NOT DP)")):
        ax.plot(eps, [100 * r[key]["rel_err"] for r in rows], "o-",
                label=label)
    ax.axhline(100.0, color="gray", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("privacy budget eps")
    ax.set_ylabel("relative error (%)  [trimmed mean of 100 runs]")
    ax.set_title("Accuracy vs eps  (Q(I) = {0:,.0f})".format(q_exact))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=130)
    plt.close(fig)


def plot_B(rows, q_exact, path):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    B = [r["B"] for r in rows]
    ax.plot(B, [100 * r["r2t"]["rel_err"] for r in rows], "o-",
            label="R2T  (error ~ O(log B))")
    ax.plot(B, [100 * r["naive"]["rel_err"] for r in rows], "s-",
            label="naive Laplace  (error ~ O(B))")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("sensitivity bound B (policy parameter)")
    ax.set_ylabel("relative error (%)")
    ax.set_title("Effect of the bound B (eps = 0.8): R2T barely grows")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=130)
    plt.close(fig)


def plot_tau(rows, q_exact, r2t_row, path, eps):
    taus = [r["tau"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6.4), sharex=True)
    ax1.plot(taus, [100 * r["rel_err"] for r in rows], "o-",
             label="LP mechanism, fixed tau")
    ax1.axhline(100 * r2t_row["rel_err"], color="red", ls="--",
                label="R2T (adaptive, no tuning)")
    best = min(rows, key=lambda r: r["rel_err"])
    ax1.scatter([best["tau"]], [100 * best["rel_err"]], marker="*", s=180,
                color="green", zorder=5,
                label="optimal fixed tau = {0}".format(best["tau"]))
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylabel("relative error (%)")
    ax1.set_title("Threshold selection: fixed tau vs R2T (eps = {0})".format(eps))
    ax1.legend()
    ax1.grid(alpha=0.3)
    # bias-variance decomposition
    ax2.plot(taus, [r["bias"] for r in rows], "o-", color="tab:blue",
             label="bias: |Q(I) - Q(I,tau)|")
    ax2.plot(taus, [r["noise_scale"] for r in rows], "s-", color="tab:orange",
             label="noise scale: tau/eps (std ~ sqrt(2) tau/eps)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("fixed threshold tau")
    ax2.set_ylabel("absolute magnitude")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(path), dpi=130)
    plt.close(fig)


def run(sf=1.0, max_orderkey=None, runs=100, seed=0, query=None):
    if query is None:
        query = config.DEFAULT_QUERY
    config.ensure_dirs()
    q, q_exact, tau_star = load_instance(sf, max_orderkey, query)
    B = config.DEFAULT_B
    beta = config.DEFAULT_BETA
    eps_default = config.DEFAULT_EPS
    b_grid = config.B_GRID_Q19 if query == "q19" else config.B_GRID
    # first power of two >= tau* (the near-optimal fixed threshold)
    tau_fixed = 1
    while tau_fixed < tau_star:
        tau_fixed *= 2
    print("instance: query={0} Q(I) = {1:,.2f}, tau* = {2:,.0f}, "
          "fixed-tau baseline = {3}".format(query, q_exact, tau_star,
                                            tau_fixed))

    # ---- 1. error vs eps ----
    rows = sweep_eps(q, q_exact, config.EPS_GRID, runs, B, beta, tau_fixed,
                     seed=seed)
    flat = []
    for r in rows:
        flat.append({"eps": r["eps"], **{"r2t_" + k: v for k, v in
                                         r["r2t"].items()},
                     **{"naive_" + k: v for k, v in r["naive"].items()},
                     **{"fixed_" + k: v for k, v in r["fixed_tau"].items()}})
    _write_csv(config.RESULTS_DIR / ("accuracy_eps_{0}.csv".format(query)), flat,
               list(flat[0].keys()))
    plot_eps(rows, q_exact,
             config.RESULTS_DIR / ("accuracy_eps_{0}.png".format(query)))
    for r in rows:
        print("  eps={eps:>6}: R2T {r:8.4%}   naive {n:10.3%}   "
              "fixed-tau {f:8.4%}".format(eps=r["eps"],
                                          r=r["r2t"]["rel_err"],
                                          n=r["naive"]["rel_err"],
                                          f=r["fixed_tau"]["rel_err"]))

    # ---- 2. error vs B ----
    rows_b = sweep_B(q, q_exact, b_grid, runs, eps_default, beta,
                     seed=seed)
    flat_b = [{"B": r["B"], "k": r["k"],
               **{"r2t_" + k: v for k, v in r["r2t"].items()},
               **{"naive_" + k: v for k, v in r["naive"].items()}}
              for r in rows_b]
    _write_csv(config.RESULTS_DIR / ("accuracy_B_{0}.csv".format(query)), flat_b,
               list(flat_b[0].keys()))
    plot_B(rows_b, q_exact,
             config.RESULTS_DIR / ("accuracy_B_{0}.png".format(query)))
    for r in rows_b:
        print("  B=2^{lg:>2} (k={k:>2}): R2T {r:8.4%}   naive {n:10.2%}"
              .format(lg=int(np.log2(r["B"])), k=r["k"],
                      r=r["r2t"]["rel_err"], n=r["naive"]["rel_err"]))

    # ---- 3. fixed-tau sweep (bias-variance) ----
    taus = config.thresholds(B)
    rows_t = sweep_tau(q, q_exact, taus, runs, eps_default, beta, seed=seed)
    _write_csv(config.RESULTS_DIR / ("accuracy_tau_{0}.csv".format(query)), rows_t,
               list(rows_t[0].keys()))
    r2t_row = trimmed_stats(
        r2t.r2t_many(q, eps_default, beta, B, runs, seed=seed), q_exact)
    plot_tau(rows_t, q_exact, r2t_row,
             config.RESULTS_DIR / ("accuracy_tau_{0}.png".format(query)),
             eps_default)
    best = min(rows_t, key=lambda r: r["rel_err"])
    print("  fixed-tau optimum: tau = {0} ({1:.4%}); R2T = {2:.4%} "
          "(ratio {3:.2f}x)".format(
              best["tau"], best["rel_err"], r2t_row["rel_err"],
              r2t_row["rel_err"] / best["rel_err"]))
    print("wrote results/accuracy_*_{0}.csv and results/accuracy_*_{0}.png".format(query))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sf", type=float, default=1.0)
    p.add_argument("--query", choices=sorted(rep.QUERIES),
                   default=config.DEFAULT_QUERY)
    p.add_argument("--max-orderkey", type=int, default=None)
    p.add_argument("--runs", type=int, default=config.DEFAULT_RUNS)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    run(sf=args.sf, max_orderkey=args.max_orderkey, runs=args.runs,
        seed=args.seed, query=args.query)


if __name__ == "__main__":
    main()
