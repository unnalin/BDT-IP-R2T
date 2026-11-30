# R2T on TPC-H — Differentially Private Join Query Evaluation

Course project: implement **R2T** (Dong et al., SIGMOD'22 — *Instance-optimal
Truncation for Differentially Private Query Evaluation with Foreign Keys*) for
a TPC-H join-based SUM query, verify correctness, and evaluate accuracy and
efficiency.

## Main query (TPC-H Q19-derived, R_P = part)

```sql
SELECT SUM(CASE WHEN l.l_shipmode IN ('AIR', 'REG AIR')
                 AND l.l_shipinstruct = 'DELIVER IN PERSON'
            THEN l.l_extendedprice * (1 - l.l_discount) ELSE 0 END) AS revenue
FROM lineitem l JOIN part p ON l.l_partkey = p.p_partkey;   -- |J| = 6,001,215
```

Discounted revenue of air-shipped, deliver-in-person line items — Q19's
signature selection with the brand/size/quantity blocks dropped (the
project's filter-stripping convention). Primary private relation
`R_P = part` (each join result references exactly one part); psi is
**real-valued** (money) and depends on **lineitem** attributes, so the
faithful LP uses the join-level export with normalised variables
(`v_k = u_k / psi_k`). Ground truth on the local SF-1 data:
**Q(I) = 15,572,230,439.59**, tau* = 659,215.42, 176,609 contributing parts,
428,501 qualifying join results. R2T (eps=0.8, B=2^20) answers it with
~**0.25–0.43% relative error**.

Secondary configurations (same pipeline, `--query` flag):

* `q19s` — the strict, unmodified Q19 (brand blocks, standard substitution):
  **Q(I) = 3,083,843.06, exactly TPC-H's own `answers/q19.out`** (external
  ground truth). Only 121 tuples qualify, so it is far too selective for any
  DP mechanism (~60% error) — kept for verification, not experiments.
* `q12` — the proposal's original query (orders x lineitem, psi = 0/1,
  R_P = orders): Q(I) = 2,404,071, R2T error ~0.04% at eps=0.8.

## Layout

```text
src/            config, loader, reporting queries, LP (3 modes), R2T core,
                baselines, CLI pipeline, DP test, accuracy/efficiency evals
tests/          80 tests incl. the paper's Example 6.2 replication and the
                Q19 / q19s / q12 ground truths
data/           cached SQLite dbs (tpch_sf1.db, slice dbs) -- built on demand
results/        csv + png outputs of every experiment
```

## Quick start (Python 3.8, numpy/scipy/pandas/matplotlib — already in Anaconda)

```bash
# 1. all tests (SF-1 db is built on demand by the pipeline; run any command
#    below once first, or set R2T_BUILD_SF1=1)
python -m pytest tests/ -v

# 2. one end-to-end R2T run (default query q19; verifies the documented
#    SF-1 ground truths automatically)
python -m src.run_pipeline --sf 1 --lp-mode closed --seed 7 --out results/run.csv   

#    faithful mode: the real LP (428,501 variables) per threshold (k = 20 LPs)
python -m src.run_pipeline --sf 1 --lp-mode solver --seed 7

#    with early stop (Algorithm 1; solves only the LPs that can still win)
python -m src.run_pipeline --sf 1 --lp-mode solver --early-stop --seed 7

#    other queries / configurations
python -m src.run_pipeline --sf 1 --query q19s      # strict Q19 (paper answer)
python -m src.run_pipeline --sf 1 --query q12       # proposal's original query

# 3. DP verification (histogram ratio test + negative controls + figure)
python -m src.dp_test

# 4. experiments
python -m src.eval_accuracy --sf 1 --runs 100       # error vs eps / B / tau
python -m src.eval_accuracy --sf 1 --query q12      # same, q12 configuration
python -m src.eval_efficiency --sf 1 --do-solver --do-parallel \
    --slices 5000,20000,80000,320000                # timings + speedups
```

Fast iterations during development: add `--max-orderkey 5000` (a ~1.2k-order
slice; FK-consistent).

## Verification summary (all green)

| Test | What it proves |
|---|---|
| `test_example_6_2.py` | the LP reproduces the paper's published Example 6.2 values **exactly** (7222 / 9444 / 9888 / 9976 / 9992), incl. self-join + fractional weights; property (1) on a graph neighbour |
| `test_q19.py` | q19 ground truths; **q19s == TPC-H's own answer file (3,083,843.06)**; the real-valued-psi LP (normalised variables) == closed form; from_delta correctly refuses real psi; properties (1)(2)(3) on parts, incl. through the real LP |
| `test_lp.py` | solver == block == closed modes (0/1 psi); delta-table == join export; the 3 truncation properties incl. both neighbour types |
| `test_noise.py` | Laplace moments/tails; Eq. (7) scale = k·tau/eps and shift = k·ln(k/beta)·tau/eps exactly |
| `test_end_to_end.py` | fixed-seed output == independent re-implementation; early stop **bit-identical** to plain R2T; Theorem 5.1 coverage ≥ 90% |
| `test_sf1.py` | q12 full-data ground truths: Q(I) = 2,404,071, Q(I,2) = 1,115,285, Q(I,4) = 1,887,892, tau* = 7, S_Q histogram |
| `src/dp_test.py` | empirical DP: worst bin ratio 1.7 < e^eps = 2.72 on both neighbour types; negative controls demonstrate detection power |

## Key results

**Q19 (main query, SF-1, defaults eps = 0.8, beta = 0.1, B = 2^20, 100 runs,
trimmed mean):**

* **Accuracy vs eps**: R2T 2.45% @ eps=0.1 → 0.029% @ eps=12.8 (error ∝ 1/eps,
  a clean line on log-log).
* **Accuracy vs B — the crossover figure** (the paper's headline claim, made
  visible): as B grows 2^20 → 2^30 (1000x), R2T's error grows only
  0.43% → 0.70% (logarithmic) while naive Laplace explodes 0.01% → 5.74%
  (linear in B). They cross at B ≈ 2^26–2^27 ≈ k·ln(k/beta)·tau* — with a
  tight, well-tuned bound the naive mechanism suffices, but a DBA who must
  set B conservatively (the realistic case, and the paper's argument) is
  2.6–8x better off with R2T.
* Threshold selection: the fixed-tau optimum is tau = 2^19 (0.004%,
  oracle-tuned and NOT DP); R2T lands within ~100x of it without any tuning
  — the price of the O(log B·loglog B) guarantee.
* **Efficiency** (SF-1, 8 workers): the faithful q19 LP has 428,501
  variables / 176,609 constraints; HiGHS solves each in 2–9 s and all 20
  solver LPs equal the closed form. LP-stage wall clock: sequential 119.4 s
  → **early stop 2.5 s (48x — only 3/20 LPs solved, output bit-identical;
  it skips the 17 slow small-tau LPs that cannot win)** → parallel 46.3 s
  (2.6x). The closed form is ~220x faster per LP and provably equal. Log:
  `results/efficiency_q19_sf1.log`.

**q12 (secondary configuration)**, for comparison:

* eps sweep: R2T 0.356% @ 0.1 → 0.003% @ 12.8; naive Laplace 3 orders of
  magnitude worse at every eps (291% → 2%).
* B sweep: R2T 0.007% → 0.05% over 2^5 → 2^23 (logarithmic) vs naive
  0% → 373% (linear) — R2T dominates at every B (tau* = 7 is tiny).
* Efficiency: 2,404,071-variable LP, 2–47 s each; sequential 20 LPs 108.3 s →
  early stop 42.4 s (2.6x, 11/20 solved, output bit-identical) → closed form
  62–698x faster per LP.

DP verification: worst histogram bin ratio 1.73 / 1.25 < e^eps = 2.72;
negative controls 3.1 (forgot factor k — exceeds e^eps) and 10.7 (scale/10 —
fails outright). Full outputs: `results/*.csv`, `results/*.png`,
`results/efficiency_*.log`.
