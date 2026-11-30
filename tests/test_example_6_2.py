"""Flagship correctness test: reproduce the paper's Example 6.2 exactly.

Edge counting under node-DP (paper SS6, Example 6.2). Graph = 1000 triangles +
1000 4-cliques + 100 8-stars + 10 16-stars + one 32-star (8103 nodes, 9992
undirected edges). The query has a SELF-JOIN of Node, so the LP is genuinely
non-trivial (at tau=2 each 4-clique's edges get weight 2/3). Expected values
are the numbers published in the paper:

    Q(I, 0) = 0,  Q(I, 2) = 7222,  Q(I, 4) = 9444,  Q(I, 8) = 9888,
    Q(I, 16) = 9976,  Q(I, tau >= 32) = 9992 = Q(I)
"""
import numpy as np
import pytest

from src.load_data import build_graph_db
from src.lp import LPData
from src import reporting as rep  # noqa: F401  (reporting SQL used below)

GRAPH_SQL = (
    "SELECT e.src AS src, e.dst AS dst, "
    "CASE WHEN e.src < e.dst THEN 1 ELSE 0 END AS psi "
    "FROM edge e "
    "JOIN node n1 ON n1.id = e.src "
    "JOIN node n2 ON n2.id = e.dst"
)


def build_example_graph():
    """Return (node_count, undirected edge list) for Example 6.2."""
    edges = []
    nid = 1
    # 1000 triangles
    for _ in range(1000):
        a, b, c = nid, nid + 1, nid + 2
        nid += 3
        edges += [(a, b), (b, c), (a, c)]
    # 1000 4-cliques
    for _ in range(1000):
        a, b, c, d = nid, nid + 1, nid + 2, nid + 3
        nid += 4
        edges += [(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)]
    # 100 8-stars
    for _ in range(100):
        center = nid
        leaves = list(range(nid + 1, nid + 9))
        nid += 9
        edges += [(center, x) for x in leaves]
    # 10 16-stars
    for _ in range(10):
        center = nid
        leaves = list(range(nid + 1, nid + 17))
        nid += 17
        edges += [(center, x) for x in leaves]
    # one 32-star
    center = nid
    leaves = list(range(nid + 1, nid + 33))
    nid += 33
    edges += [(center, x) for x in leaves]
    assert nid - 1 == 8103, nid  # nid points past the last used id (8103)
    assert len(edges) == 9992, len(edges)
    return nid - 1, edges


def build_lp_data(edges, node_count, drop_node=None, drop_edge_fraction=0.0):
    """Run the join in SQLite, extract (psi, referenced nodes) per join result,
    and build the LP incidence data. drop_node removes a node and all its
    edges (a down-neighbour); drop_edge_fraction randomly drops undirected
    edges (used to vary the instance)."""
    kept = []
    rng = np.random.default_rng(12345)
    for (a, b) in edges:
        if drop_node is not None and drop_node in (a, b):
            continue
        if drop_edge_fraction and rng.random() < drop_edge_fraction:
            continue
        kept.append((a, b))
    conn = build_graph_db(kept, node_count)
    cur = conn.execute(GRAPH_SQL)
    refs, psis = [], []
    while True:
        rows = cur.fetchmany(100_000)
        if not rows:
            break
        for src, dst, psi in rows:
            psis.append(psi)
            refs.append((src, dst))
    conn.close()
    # keep psi > 0 join results (psi = 0 columns are provably zero)
    keep = [i for i, p in enumerate(psis) if p > 0]
    refs_per_col = [refs[i] for i in keep]
    psis_kept = [float(psis[i]) for i in keep]
    return LPData.from_incidence(refs_per_col, psis_kept)


# paper-published expected LP values
EXPECTED = {0: 0.0, 2: 7222.0, 4: 9444.0, 8: 9888.0, 16: 9976.0, 32: 9992.0,
            64: 9992.0}


@pytest.fixture(scope="module")
def lp_data():
    node_count, edges = build_example_graph()
    return build_lp_data(edges, node_count), edges, node_count


def test_graph_shape(lp_data):
    data, edges, node_count = lp_data
    assert node_count == 8103
    assert len(edges) == 9992
    # Q(I) = number of undirected edges = 9992 (each counted once via psi)
    assert data.psis.sum() == 9992.0
    # every join result references exactly 2 nodes (self-join of Node)
    assert not data.self_join_free
    # tau*(I) = max degree = 32 (the 32-star center)
    deg = np.bincount(data.row_idx, minlength=data.n_rows)
    assert deg.max() == 32


@pytest.mark.parametrize("tau,expected", sorted(EXPECTED.items()))
def test_lp_matches_paper(lp_data, tau, expected):
    """Q(I, tau) from the real LP solver equals the paper's published values."""
    data, _, _ = lp_data
    if tau == 0:
        # tau = 0 forces every u_k = 0
        assert data.q_solver(0) == 0.0
        return
    val, info = data.q_solver(tau, return_info=True)
    assert info["status"] == 0
    assert val == pytest.approx(expected, rel=1e-9), (tau, val, expected)


def test_lp_monotone_in_tau(lp_data):
    data, _, _ = lp_data
    vals = [data.q_solver(t) for t in (1, 2, 4, 8, 16, 32, 64)]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_lp_primal_feasible(lp_data):
    data, _, _ = lp_data
    for tau in (2, 8):
        _, info = data.q_solver(tau, return_info=True)
        assert info["x_max_violation"] == pytest.approx(0.0, abs=1e-7)


def test_closed_form_invalid_for_self_joins(lp_data):
    """For self-join queries the closed form is NOT the LP optimum (naive
    truncation fails -- the very reason the LP is needed, paper SS6/Example
    1.2). The module refuses block/closed modes; and the hypothetical
    sum_t min(tau, delta_t) would give 15214 != 7222 at tau=2."""
    data, _, _ = lp_data
    with pytest.raises(ValueError):
        data.q_closed(2)
    # what naive truncation *would* compute (sensitivity per node = degree):
    deg = np.bincount(data.row_idx, minlength=data.n_rows).astype(float)
    naive = float(np.minimum(2.0, deg).sum())
    assert naive == 15214.0
    assert naive != 7222.0


def test_property1_sensitivity_on_neighbor(lp_data):
    """Property (1): deleting the max-degree node (the 32-star center) and all
    its edges changes Q(I, tau) by at most tau (paper Lemma 6.1)."""
    data, edges, node_count = lp_data
    # find the 32-star center: node with degree 32
    deg = np.bincount(data.row_idx, minlength=data.n_rows)
    center = int(np.argmax(deg)) + 1  # +1: node ids are 1-based row labels
    neighbor = build_lp_data(edges, node_count, drop_node=center)
    for tau in (1, 2, 4, 8, 16, 32, 64):
        q_i = data.q_solver(tau)
        q_n = neighbor.q_solver(tau)
        assert abs(q_i - q_n) <= tau + 1e-9, (tau, q_i, q_n)
