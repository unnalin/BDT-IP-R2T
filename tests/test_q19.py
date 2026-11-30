"""Q19 (the project's main query) ground-truth and correctness tests.

Verified values were computed directly from the local dbgen output:
  q19  (relaxed, ship-mode/instruction selection): Q(I) = 15,572,230,439.59,
       428,501 qualifying line items, 176,609 contributing parts,
       tau* = 659,215.42, Q(I, 2^18) = 15,450,137,098.17
  q19s (strict, official Q19 with the standard substitution):
       Q(I) = 3,083,843.06 == TPC-H's own answers/q19.out (external anchor),
       103 contributing parts, tau* = 103,104.32
"""
import os

import numpy as np
import pytest

from src import config
from src.load_data import build_db, connect
from src.lp import LPData, q_from_delta
from src import reporting as rep

pytestmark = pytest.mark.skipif(
    not config.db_path(1.0).exists()
    and os.environ.get("R2T_BUILD_SF1") != "1",
    reason="SF-1 database not built yet (run any pipeline command once, or "
           "set R2T_BUILD_SF1=1 to build it here)")


@pytest.fixture(scope="module")
def sf1():
    if os.environ.get("R2T_BUILD_SF1") == "1" and not config.db_path(1.0).exists():
        build_db(1.0)
    conn = connect(1.0)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def join_rows_q19(sf1):
    return rep.fetch_join_rows(sf1, "q19")


@pytest.fixture(scope="module")
def delta_q19(sf1):
    return rep.fetch_delta_table(sf1, "q19")


@pytest.fixture(scope="module")
def lp_q19(join_rows_q19):
    # NOTE: real-valued psi -> the faithful LP is built from the join-level
    # export (the delta table cannot be re-expanded; see lp.from_delta)
    return LPData.from_join_rows(*join_rows_q19)


# --------------------------------------------------------------------- #
# ground truths (SF-1)
# --------------------------------------------------------------------- #
def test_q19_instance(sf1, join_rows_q19):
    stats = rep.table_stats(sf1)
    assert stats["n_parts"] == 200_000
    assert stats["n_lineitem"] == 6_001_215
    # |J(I)|: every line item joins exactly one part
    assert len(join_rows_q19[0]) == 6_001_215
    assert rep.QUERIES["q19"]["primary"] == "part"


def test_q19_exact_answer(sf1):
    assert rep.exact_answer(sf1, "q19") == pytest.approx(
        15_572_230_439.59, rel=1e-9)


def test_q19_exact_equals_sum_psi(join_rows_q19):
    assert float(np.sum(join_rows_q19[1])) == pytest.approx(
        15_572_230_439.59, rel=1e-9)
    assert int((join_rows_q19[1] > 0).sum()) == 428_501


def test_q19_tau_star_and_q_tau(delta_q19):
    refkeys, deltas, cnts = delta_q19
    assert len(refkeys) == 200_000
    assert int((deltas > 0).sum()) == 176_609
    assert deltas.max() == pytest.approx(659_215.42, rel=1e-6)
    q = q_from_delta(refkeys, deltas, [2 ** 18, 2 ** 20])
    assert q[float(2 ** 18)] == pytest.approx(15_450_137_098.17, rel=1e-9)
    assert q[float(2 ** 20)] == pytest.approx(15_572_230_439.59, rel=1e-9)


def test_q19s_matches_official_tpc_h_answer(sf1):
    """The strict Q19 variant must reproduce the TPC-H benchmark's own
    answers/q19.out (external ground truth, independent of the R2T paper)."""
    assert rep.exact_answer(sf1, "q19s") == pytest.approx(3_083_843.06,
                                                          rel=1e-9)
    refkeys, deltas, _ = rep.fetch_delta_table(sf1, "q19s")
    assert int((deltas > 0).sum()) == 103
    assert deltas.max() == pytest.approx(103_104.32, rel=1e-6)


# --------------------------------------------------------------------- #
# LP correctness for REAL-VALUED psi (money weights)
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("tau", [2 ** 12, 2 ** 16, 2 ** 18, 2 ** 20])
def test_solver_equals_closed_real_psi(lp_q19, delta_q19, tau):
    """The faithful LP (normalised variables v = u/psi) equals the closed
    form even with real-valued weights -- the q19 case."""
    refkeys, deltas, _ = delta_q19
    expected = float(np.minimum(float(tau), deltas).sum())
    assert lp_q19.q_solver(tau) == pytest.approx(expected, rel=1e-9)


def test_delta_table_matches_join_export_q19(join_rows_q19, delta_q19):
    refkeys, psis = join_rows_q19
    d_ref, d_delta, _ = delta_q19
    delta_from_join = np.bincount(
        np.unique(refkeys, return_inverse=True)[1], weights=psis,
        minlength=len(d_ref))
    np.testing.assert_allclose(delta_from_join, d_delta, rtol=1e-9)


def test_from_delta_rejects_real_psi(delta_q19):
    """Documents the limitation: the compressed delta table cannot be
    re-expanded into the faithful LP when psi is real-valued (each join
    result has its own weight). Solver mode must use the join-level export."""
    refkeys, deltas, _ = delta_q19
    with pytest.raises(ValueError):
        LPData.from_delta(refkeys, deltas)


# --------------------------------------------------------------------- #
# truncation properties on q19 (paper SS5 / Lemma 6.1, R_P = part)
# --------------------------------------------------------------------- #
def test_properties_q19(lp_q19, delta_q19, sf1):
    q_exact = rep.exact_answer(sf1, "q19")
    refkeys, deltas, _ = delta_q19
    tau_star = deltas.max()
    # property (2): underestimate
    for tau in (2 ** 12, 2 ** 16, 2 ** 20):
        assert lp_q19.q_closed(tau) <= q_exact * (1 + 1e-12)
    # property (3): converges at tau >= tau*
    assert lp_q19.q_closed(2 ** 20) == pytest.approx(q_exact, rel=1e-9)
    assert lp_q19.q_closed(int(tau_star)) == pytest.approx(q_exact, rel=1e-9)
    # monotonicity
    vals = [lp_q19.q_closed(t) for t in (2 ** 12, 2 ** 14, 2 ** 16, 2 ** 20)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("tau", [2 ** 14, 2 ** 18, 2 ** 20])
def test_property1_delete_part(delta_q19, tau):
    """Property (1) (DP-critical): deleting the max-sensitivity part (and
    all its line items) changes Q(I, tau) by at most tau."""
    refkeys, deltas, _ = delta_q19
    i_star = int(np.argmax(deltas))
    d_nb = np.delete(deltas, i_star)
    q_i = float(np.minimum(float(tau), deltas).sum())
    q_n = float(np.minimum(float(tau), d_nb).sum())
    assert abs(q_i - q_n) <= tau + 1e-6


def test_property1_with_real_lp(lp_q19, join_rows_q19, delta_q19):
    """Same property through the actual HiGHS LP (not just the closed form)
    for the max-delta part."""
    refkeys, psis = join_rows_q19
    _, deltas, _ = delta_q19
    i_star = int(np.argmax(deltas))
    star_key = refkeys[i_star]
    keep = refkeys != star_key
    lp_nb = LPData.from_join_rows(refkeys[keep], psis[keep])
    for tau in (2 ** 14, 2 ** 18):
        assert abs(lp_q19.q_solver(tau) - lp_nb.q_solver(tau)) <= tau * (1 + 1e-9)
