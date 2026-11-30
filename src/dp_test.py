"""Statistical (empirical) DP verification (implementation.md SS6.6).

Monte-Carlo histogram-ratio test on a pair of neighbouring instances:
  I  = ~200 orders (mix of deltas 1..7, both priorities) + their lineitems
  I' = I minus the max-sensitivity order and all its lineitems
       (FK-preserving down-neighbour; a second pair deletes only a subset of
       that order's lineitems, keeping the order)

For each pair we draw N outputs of the mechanism on both sides, bin them by
pooled quantiles, and check that every bin's empirical density ratio is
within e^eps (x tolerance). DP is symmetric, so both directions are checked.

Negative controls (to demonstrate the test has detection power):
  A. "forgot k": each candidate noised as if it had the full budget
     (Laplace scale tau/eps instead of k*tau/eps) -- a composition bug
  B. gross under-calibration: noise scale divided by 10

Produces results/dp_test.png and results/dp_test.csv.

NOTE (scope): this is evidence of calibration, not a proof; the proof is the
sensitivity + composition + post-processing argument (implementation.md
SS2.4). An interesting honest observation: control A often does NOT visibly
fail on the max output -- each candidate is then individually eps-DP and the
composition slack is hidden by the max statistic; control B fails loudly.
"""
import argparse
import csv

import numpy as np

from src import config, r2t
from src.load_data import connect
from src.lp import q_from_delta
from src import reporting as rep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def build_instance(conn, n_orders=200, seed=11):
    """Select a small instance from the slice delta table: force-include the
    max-delta orders (delta = 7), fill up with a random mix. Returns
    (refkeys, deltas)."""
    refkeys, deltas, _ = rep.fetch_delta_table(conn, "q12")
    rng = np.random.default_rng(seed)
    max_d = deltas.max()
    top = np.flatnonzero(deltas == max_d)
    others = np.flatnonzero((deltas > 0) & (deltas < max_d))
    zero = np.flatnonzero(deltas == 0)
    rng.shuffle(others)
    rng.shuffle(zero)
    pick = list(top[:5]) + list(others[:n_orders - 5 - 10]) + list(zero[:10])
    pick = np.sort(np.asarray(pick))
    return refkeys[pick], deltas[pick]


def mechanism_many(q_of_tau, eps, beta, B, n, seed, scale_div=1.0):
    """Vectorised R2T (Eq. 7/8). scale_div > 1 divides every Laplace scale --
    used only for the negative controls (miscalibration)."""
    k = config.num_thresholds(B)
    taus = np.array(config.thresholds(B), dtype=np.float64)
    rng = np.random.default_rng(seed)
    lam = np.array([r2t.noise_scale(k, t, eps) for t in taus]) / scale_div
    sh = np.array([r2t.shift(k, t, eps, beta) for t in taus])
    q = np.array([q_of_tau[t] for t in config.thresholds(B)])
    noise = rng.laplace(0.0, 1.0, size=(n, k)) * lam
    cands = q[None, :] + noise - sh[None, :]
    return np.maximum(cands.max(axis=1), 0.0)


def ratio_test(out_a, out_b, n_bins=50, smoothing=1.0):
    """Bin the pooled outputs into quantile bins; return (edges, counts_a,
    counts_b, ratios a/b, ratios b/a)."""
    pooled = np.concatenate([out_a, out_b])
    edges = np.unique(np.quantile(pooled, np.linspace(0, 1, n_bins + 1)))
    counts_a, _ = np.histogram(out_a, bins=edges)
    counts_b, _ = np.histogram(out_b, bins=edges)
    ratios_ab = (counts_a + smoothing) / (counts_b + smoothing)
    ratios_ba = (counts_b + smoothing) / (counts_a + smoothing)
    return edges, counts_a, counts_b, ratios_ab, ratios_ba


def evaluate_pair(delta_a, delta_b, eps, beta, B, n, seed, scale_div=1.0,
                  n_bins=50):
    """Run the mechanism n times on both neighbours; return a summary dict."""
    taus = config.thresholds(B)
    q_a = q_from_delta(None, delta_a, taus)
    q_b = q_from_delta(None, delta_b, taus)
    out_a = mechanism_many(q_a, eps, beta, B, n, seed, scale_div)
    out_b = mechanism_many(q_b, eps, beta, B, n, seed + 1, scale_div)
    edges, ca, cb, rab, rba = ratio_test(out_a, out_b, n_bins=n_bins)
    return {
        "max_ratio_ab": float(rab.max()), "max_ratio_ba": float(rba.max()),
        "worst_ratio": float(max(rab.max(), rba.max())),
        "max_log2_ratio": float(np.log2(max(rab.max(), rba.max()))),
        "edges": edges, "counts_a": ca, "counts_b": cb,
        "rab": rab, "rba": rba,
        "out_a": out_a, "out_b": out_b,
    }


def plot(res_pairs, eps, path):
    fig, axes = plt.subplots(len(res_pairs), 2,
                             figsize=(11, 3.2 * len(res_pairs)))
    if len(res_pairs) == 1:
        axes = axes[None, :]
    for row, (title, res) in enumerate(res_pairs):
        ax = axes[row, 0]
        ax.hist(res["out_a"], bins=80, alpha=0.55, density=True,
                label="M(I)")
        ax.hist(res["out_b"], bins=80, alpha=0.55, density=True,
                label="M(I')")
        ax.set_title("{0}: output histograms (N runs each)".format(title))
        ax.set_xlabel("mechanism output")
        ax.legend()
        ax = axes[row, 1]
        centers = 0.5 * (res["edges"][:-1] + res["edges"][1:])
        ax.step(centers, res["rab"], where="mid", label="Pr[I]/Pr[I']")
        ax.step(centers, res["rba"], where="mid", label="Pr[I']/Pr[I]")
        ax.axhline(np.exp(eps), color="red", ls="--",
                   label="e^eps = {0:.2f}".format(np.exp(eps)))
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_ylim(0, max(np.exp(eps) * 1.6, res["worst_ratio"] * 1.15))
        ax.set_title("{0}: per-bin density ratios".format(title))
        ax.set_xlabel("output bin")
        ax.legend()
    fig.tight_layout()
    fig.savefig(str(path), dpi=130)
    plt.close(fig)


def run(n=30_000, eps=1.0, beta=0.1, B=16, slice_key=5000, tol=0.25,
        make_plot=True):
    conn = connect(1.0, slice_key)
    try:
        refkeys, deltas = build_instance(conn)
    finally:
        conn.close()
    # neighbour A: delete the max-delta order entirely
    i_star = int(np.argmax(deltas))
    delta_nb_a = np.delete(deltas, i_star)
    # neighbour B: delete 3 of its lineitems (delta 7 -> 4), order stays
    delta_nb_b = deltas.copy()
    delta_nb_b[i_star] = max(delta_nb_b[i_star] - 3, 0)

    k = config.num_thresholds(B)
    limit = np.exp(eps) * (1 + tol)
    print("DP histogram test: |I| = {0} orders, delta_max = {1}, "
          "eps = {2} (e^eps = {3:.2f}), B = {4} (k = {5}), N = {6}/side, "
          "tolerance = {7:.0%}".format(
              len(deltas), deltas.max(), eps, np.exp(eps), B, k, n, tol))
    results = []

    pairs = [
        ("correct mechanism (pair A: order removed)", deltas, delta_nb_a, 1.0),
        ("correct mechanism (pair B: 3 lineitems removed)", deltas, delta_nb_b, 1.0),
        ("control A: forgot factor k in noise scale", deltas, delta_nb_a, float(k)),
        ("control B: noise scale / 10", deltas, delta_nb_a, 10.0),
    ]
    for title, da, db, sdiv in pairs:
        res = evaluate_pair(da, db, eps, beta, B, n, seed=101, scale_div=sdiv)
        verdict = "PASS" if res["worst_ratio"] <= limit else "FAIL"
        if res["worst_ratio"] > np.exp(eps) and verdict == "PASS":
            verdict += " (but exceeds e^eps itself: composition bug, mild)"
        results.append((title, sdiv, res, verdict))
        print("  {0:45s} worst bin ratio = {1:8.2f}  (e^eps = {2:.2f}, "
              "limit {3:.2f})  [{4}]".format(
                  title, res["worst_ratio"], np.exp(eps), limit, verdict))

    if make_plot:
        config.ensure_dirs()
        plot([(t, r) for (t, _, r, _) in results], eps,
             config.RESULTS_DIR / "dp_test.png")
        with open(str(config.RESULTS_DIR / "dp_test.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["variant", "scale_div", "worst_bin_ratio",
                        "max_log2_ratio", "e_eps", "limit", "verdict"])
            for title, sdiv, res, verdict in results:
                w.writerow([title, sdiv, "{0:.4f}".format(res["worst_ratio"]),
                            "{0:.4f}".format(res["max_log2_ratio"]),
                            "{0:.4f}".format(np.exp(eps)),
                            "{0:.4f}".format(limit), verdict])
        print("wrote results/dp_test.png and results/dp_test.csv")

    # assertions: the correct mechanism passes both pairs; the grossly
    # miscalibrated control fails (demonstrating the test's power)
    ok_a = results[0][3] == "PASS"
    ok_b = results[1][3] == "PASS"
    control_b_fails = results[3][3] == "FAIL"
    if not (ok_a and ok_b):
        raise AssertionError("correct mechanism failed the DP histogram test")
    if not control_b_fails:
        raise AssertionError("negative control B did not fail -- the test "
                             "lacks detection power; investigate")
    # control A ("forgot k") is expected to exceed e^eps itself (observed
    # ~3.0 > 2.72, stable across seeds) but not the sampling tolerance: a
    # genuine but mild composition-level violation, hidden by the max
    # statistic. Soft check only.
    if results[2][2]["worst_ratio"] <= np.exp(eps):
        print("  NOTE: control A stayed below e^eps this time "
              "(it typically lands slightly above it).")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=30_000)
    p.add_argument("--eps", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--B", type=int, default=16)
    p.add_argument("--slice", dest="slice_key", type=int, default=5000)
    p.add_argument("--tol", type=float, default=0.25)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    run(n=args.n, eps=args.eps, beta=args.beta, B=args.B,
        slice_key=args.slice_key, tol=args.tol,
        make_plot=not args.no_plot)


if __name__ == "__main__":
    main()
