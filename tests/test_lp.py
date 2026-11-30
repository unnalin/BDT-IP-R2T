"""Correctness tests on TPC-H slice data (implementation.md SS6.2-6.3).

Verifies: (a) the faithful LP (HiGHS) equals the block/closed forms;
(b) the delta-table export equals the join-level export; (c) the three
truncation properties from paper SS5, including property (1) (sensitivity
<= tau, the DP-critical one) on BOTH neighbour types; (d) internal
consistency of stats (|J|, H, Q(I)) computed via independent SQL paths.
"""
import shutil

import numpy as np
import pytest

from src import config
from src.load_data import build_db, connect
from src.lp import LPData
from src import reporting as rep

SLICE = 5000  # o_orderkey <= 5000  (~1255 orders at SF-1: dbgen key spacing)
TAUS = [1, 2, 4, 8, 16]


@pytest.fixture(scope="module")
def conn():
    build_db(1.0, SLICE)
    c = connect(1.0, SLICE)
    yield c
    c.close()


@pytest.fixture(scope="module")
def join_rows(conn):
    return rep.fetch_join_rows(conn, "q12")


@pytest.fixture(scope="module")
def delta_table(conn):
    return rep.fetch_delta_table(conn, "q12")


@pytest.fixture(scope="module")
def lp_join(join_rows):
    return LPData.from_join_rows(*join_rows)


# --------------------------------------------------------------------- #
# consistency of the two export paths + stats
# --------------------------------------------------------------------- #
def test_fk_integrity_and_join_size(conn):
    stats = rep.table_stats(conn)
    join_count = conn.execute(
        "SELECT COUNT(*) FROM orders o JOIN lineitem l "
        "ON o.o_orderkey = l.l_orderkey").fetchone()[0]
    assert join_count == stats["n_lineitem"]  # every lineitem finds its order
    assert join_count == len(rep.fetch_join_rows(conn, "q12")[0])


def test_q_exact_equals_sum_psi(conn, join_rows):
    q_sql = rep.exact_answer(conn, "q12")
    q_export = float(np.sum(join_rows[1]))
    assert q_sql == pytest.approx(q_export, rel=1e-12)


def test_delta_table_matches_join_export(join_rows, delta_table):
    refkeys, psis = join_rows
    d_ref, d_delta, cnt = delta_table
    # join-level psi sums grouped by refkey == delta column
    delta_from_join = {}
    for k, p in zip(refkeys.tolist(), psis.tolist()):
        delta_from_join[k] = delta_from_join.get(k, 0.0) + p
    assert len(delta_from_join) == len(d_ref)
    for k, v in zip(d_ref.tolist(), d_delta.tolist()):
        assert delta_from_join[k] == pytest.approx(v, rel=1e-12)
    # cnt = number of join results per order
    cnt_from_join = {}
    for k in refkeys.tolist():
        cnt_from_join[k] = cnt_from_join.get(k, 0) + 1
    for k, v in zip(d_ref.tolist(), cnt.tolist()):
        assert cnt_from_join[k] == v


# --------------------------------------------------------------------- #
# LP mode equivalence (SS6.2)
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("tau", TAUS)
def test_solver_equals_closed(lp_join, tau):
    assert lp_join.q_solver(tau) == pytest.approx(lp_join.q_closed(tau),
                                                  rel=1e-9)


@pytest.mark.parametrize("tau", TAUS)
def test_from_delta_expands_to_same_lp(delta_table, lp_join, tau):
    """The compressed delta table, expanded back to one column per psi=1
    join result, yields the SAME faithful LP optimum."""
    refkeys, deltas, _ = delta_table
    lp_from_delta = LPData.from_delta(refkeys, deltas)
    assert lp_from_delta.q_solver(tau) == pytest.approx(lp_join.q_solver(tau),
                                                        rel=1e-9)


def test_q_from_delta_helper(delta_table, lp_join):
    vals = config  # noqa
    from src.lp import q_from_delta
    refkeys, deltas, _ = delta_table
    out = q_from_delta(refkeys, deltas, TAUS)
    for tau in TAUS:
        assert out[float(tau)] == pytest.approx(lp_join.q_closed(tau),
                                                rel=1e-12)


# --------------------------------------------------------------------- #
# truncation properties (paper SS5 / Lemma 6.1)
# --------------------------------------------------------------------- #
def test_property2_underestimate(lp_join, conn):
    q_exact = rep.exact_answer(conn, "q12")
    for tau in TAUS + [32, 64]:
        assert lp_join.q_closed(tau) <= q_exact + 1e-9


def test_property3_converges(lp_join, conn):
    delta = lp_join.delta()
    tau_star = delta.max()
    q_exact = rep.exact_answer(conn, "q12")
    for tau in (int(tau_star), int(tau_star) + 1, 64):
        assert lp_join.q_closed(tau) == pytest.approx(q_exact, rel=1e-12)


def test_monotone_in_tau(lp_join):
    vals = [lp_join.q_closed(t) for t in (0, 1, 2, 3, 4, 8, 16, 32, 64)]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


# --------------------------------------------------------------------- #
# property (1): |Q(I, tau) - Q(I', tau)| <= tau on neighbours (SS6.3)
# --------------------------------------------------------------------- #
def _neighbour_conn(conn, tmp_path, drop_order=None, drop_lineitems_of=None,
                    n_lineitems=0):
    """Copy the slice db and produce a neighbour instance:
    * drop_order: remove that order AND all its lineitems (FK-preserving
      down-neighbour, paper SS3.2);
    * drop_lineitems_of + n_lineitems: remove only n of that order's
      lineitems, keeping the order (the other neighbour type)."""
    dst = tmp_path / ("nbr_{0}_{1}_{2}.db".format(
        drop_order, drop_lineitems_of, n_lineitems))
    src = config.db_path(1.0, SLICE)
    shutil.copy(str(src), str(dst))
    c = connect(1.0, SLICE)
    c.close()
    c2 = __import__("sqlite3").connect(str(dst))
    if drop_order is not None:
        c2.execute("DELETE FROM orders WHERE o_orderkey = ?", (drop_order,))
        c2.execute("DELETE FROM lineitem WHERE l_orderkey = ?", (drop_order,))
    if drop_lineitems_of is not None:
        c2.execute(
            "DELETE FROM lineitem WHERE rowid IN (SELECT rowid FROM lineitem "
            "WHERE l_orderkey = ? LIMIT ?)",
            (drop_lineitems_of, n_lineitems))
    c2.commit()
    return c2


def _q_tau_of_conn(c, tau, mode="closed"):
    refkeys, psis = rep.fetch_join_rows(c, "q12")
    data = LPData.from_join_rows(refkeys, psis)
    return data.q(tau, mode)


@pytest.mark.parametrize("tau", [1, 2, 4, 8, 16, 32])
def test_property1_delete_order(conn, tmp_path, tau):
    """Neighbour type A: delete an order and all its lineitems."""
    # pick the max-delta order and a few random ones
    refkeys, psis = rep.fetch_join_rows(conn, "q12")
    data = LPData.from_join_rows(refkeys, psis)
    delta = data.delta()
    order_keys, _ = np.unique(refkeys, return_inverse=True)
    max_order = int(order_keys[int(np.argmax(delta))])
    rng = np.random.default_rng(7)
    random_orders = [int(order_keys[i]) for i in
                     rng.choice(len(order_keys), size=5, replace=False)]
    for omega in [max_order] + random_orders:
        c2 = _neighbour_conn(conn, tmp_path, drop_order=omega)
        try:
            q_i = data.q_closed(tau)
            q_n = _q_tau_of_conn(c2, tau)
            assert abs(q_i - q_n) <= tau + 1e-9, (omega, tau, q_i, q_n)
        finally:
            c2.close()


@pytest.mark.parametrize("tau", [1, 2, 4, 8])
def test_property1_delete_lineitem_subset(conn, tmp_path, tau):
    """Neighbour type B: delete only SOME of an order's lineitems (keeping
    the order) -- also a valid neighbour under the FK policy."""
    refkeys, psis = rep.fetch_join_rows(conn, "q12")
    data = LPData.from_join_rows(refkeys, psis)
    delta = data.delta()
    order_keys, _ = np.unique(refkeys, return_inverse=True)
    max_order = int(order_keys[int(np.argmax(delta))])
    for n_drop in (1, 2):
        c2 = _neighbour_conn(conn, tmp_path, drop_lineitems_of=max_order,
                             n_lineitems=n_drop)
        try:
            q_i = data.q_closed(tau)
            q_n = _q_tau_of_conn(c2, tau)
            # deleting n lineitems of the max order removes min(tau, ...) <= n
            assert abs(q_i - q_n) <= tau + 1e-9, (n_drop, tau, q_i, q_n)
        finally:
            c2.close()


def test_property1_with_real_lp_solver(conn, tmp_path):
    """Same property, checked through the actual HiGHS LP (not just the
    closed form), on the max-delta neighbour."""
    refkeys, psis = rep.fetch_join_rows(conn, "q12")
    data = LPData.from_join_rows(refkeys, psis)
    delta = data.delta()
    order_keys, _ = np.unique(refkeys, return_inverse=True)
    max_order = int(order_keys[int(np.argmax(delta))])
    c2 = _neighbour_conn(conn, tmp_path, drop_order=max_order)
    try:
        for tau in (2, 8):
            q_i = data.q_solver(tau)
            q_n = _q_tau_of_conn(c2, tau, mode="solver")
            assert abs(q_i - q_n) <= tau + 1e-9
    finally:
        c2.close()
