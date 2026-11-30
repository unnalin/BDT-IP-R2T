"""SF-1 full-data ground-truth tests (implementation.md SS3.3 / SS6.2).

These run the pipeline paths against the numbers verified directly from the
local dbgen output. Skipped automatically if the SF-1 database has not been
built yet (build it with `python -m src.load_data`-style: any pipeline run,
or `from src.load_data import build_db; build_db(1.0)`).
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
           "set R2T_BUILD_SF1=1 to build it here (~20 s))")


@pytest.fixture(scope="module")
def sf1():
    if os.environ.get("R2T_BUILD_SF1") == "1" and not config.db_path(1.0).exists():
        build_db(1.0)
    conn = connect(1.0)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def delta(sf1):
    return rep.fetch_delta_table(sf1, "q12")


def test_instance_stats(sf1):
    stats = rep.table_stats(sf1)
    assert stats["n_orders"] == 1_500_000
    assert stats["n_lineitem"] == 6_001_215          # = |J(I)|
    assert stats["n_high_orders"] == 600_434


def test_exact_answer(sf1):
    assert rep.exact_answer(sf1, "q12") == pytest.approx(2_404_071.0)


def test_delta_table_shape(delta):
    refkeys, deltas, cnts = delta
    assert len(refkeys) == 1_500_000
    # tau* = max S_Q(I, t) = 7 (max lineitems over high-priority orders)
    assert deltas.max() == 7.0
    # sum of deltas = Q(I)
    assert deltas.sum() == pytest.approx(2_404_071.0, rel=1e-12)
    # distribution of S_Q over the high-priority orders (doc SS3.3 table)
    expected_hist = {1: 85_583, 2: 85_678, 3: 85_739, 4: 85_655,
                     5: 85_442, 6: 86_274, 7: 86_063}
    hist = np.bincount(deltas.astype(np.int64), minlength=8)
    for d, c in expected_hist.items():
        assert hist[d] == c, (d, hist[d], c)
    assert hist[0] == 1_500_000 - 600_434  # low-priority orders have delta 0


def test_q_tau_ground_truth(delta):
    refkeys, deltas, _ = delta
    q = q_from_delta(refkeys, deltas, [1, 2, 4, 8, 16])
    assert q[1.0] == pytest.approx(600_434.0)
    assert q[2.0] == pytest.approx(1_115_285.0)
    assert q[4.0] == pytest.approx(1_887_892.0)
    assert q[8.0] == pytest.approx(2_404_071.0)
    assert q[16.0] == pytest.approx(2_404_071.0)


@pytest.mark.skipif(os.environ.get("R2T_SF1_SOLVER") != "1",
                    reason="slow (~1 min): set R2T_SF1_SOLVER=1 to run the "
                           "2.4M-variable LP against the ground truth")
def test_solver_lp_matches_ground_truth(delta):
    """The faithful 2,404,071-variable LP at tau=2 must equal the closed-form
    ground truth 1,115,285 (already verified interactively; kept as the
    full-scale solver check)."""
    refkeys, deltas, _ = delta
    lp = LPData.from_delta(refkeys, deltas)
    assert lp.q_solver(2) == pytest.approx(1_115_285.0, rel=1e-9)
    assert lp.q_solver(8) == pytest.approx(2_404_071.0, rel=1e-9)
