"""Reporting queries: extract J(I), psi and the referencing structure (paper SS9,
implementation.md SS5.3).

Supported queries (all: group-by/order-by removed, single primary private
relation, self-join-free, SJA):

  'q19' (DEFAULT, the project's main query): TPC-H Q19-derived -- discounted
        revenue of air-shipped, deliver-in-person line items over
        lineitem JOIN part; R_P = part; psi = l_extendedprice*(1-l_discount)
        for qualifying join results (a REAL-valued psi: exercises the
        normalised LP bounds) and depends on LINEITEM attributes (requires
        the join-level export). Q19 is NOT among the paper's 10 TPC-H
        queries. Q(I) = 15,572,230,439.59, tau* = 659,215.42, 176,609
        contributing parts. Note: the official 19.sql writes shipmode
        'AIR REG', which matches nothing (the data value is 'REG AIR');
        we match both real air modes.

  'q19s' (strict, unmodified Q19 with the brand blocks and the standard
        substitution Brand#12/23/34, quantities 1/10/20): kept as a
        verification variant -- its exact answer 3,083,843.06 equals the
        TPC-H benchmark's own answers/q19.out. Only 121 tuples qualify, so
        it is far too selective for a DP showcase (error ~ 100% for any
        mechanism); not used for experiments.

  'q12' (the proposal's original choice): orders JOIN lineitem, psi =
        1[o_orderpriority in ('1-URGENT','2-HIGH')], R_P = orders.
        Q(I) = 2,404,071. Supported as a secondary configuration; the
        paper's own Q12 is this join with COUNT(*) (psi == 1).

The aggregate is "unpacked" into a query that outputs, per join result, the
primary-private tuple it references and its weight psi. Two export levels:

  * join-level  : one row per join result  (refkey, psi)   -- the general form
  * delta-table : one row per primary tuple (refkey, delta, cnt) -- compressed
    (the GROUP BY here is an *internal* compression of identical LP inputs,
    NOT the removed output-level GROUP BY). Note: the delta table is only
    enough to REBUILD the faithful LP when psi in {0, 1} (q12); for
    real-valued psi (q19) solver mode must use the join-level export.
"""
import numpy as np

from . import config

# ---- q19: lineitem JOIN part, R_P = part ------------------------------- #
# Q19's signature selection (ship mode / ship instruction), predicates on
# LINEITEM attributes; brand/container/size/quantity blocks dropped (the
# proposal's own convention is to strip filters; the strict variant 'q19s'
# keeps them and matches the official answer file).
_Q19_PSI = (
    "CASE WHEN l.l_shipmode IN ('AIR', 'REG AIR') "
    "AND l.l_shipinstruct = 'DELIVER IN PERSON' "
    "THEN l.l_extendedprice * (1 - l.l_discount) ELSE 0 END"
)
_Q19_JOIN = (
    "SELECT p.p_partkey AS refkey, {psi} AS psi "
    "FROM part p JOIN lineitem l ON l.l_partkey = p.p_partkey"
).format(psi=_Q19_PSI)
_Q19_EXACT = (
    "SELECT SUM({psi}) FROM part p "
    "JOIN lineitem l ON l.l_partkey = p.p_partkey"
).format(psi=_Q19_PSI)

# ---- q19s: strict Q19 (official 19.sql, standard substitution) --------- #
_Q19S_PSI = (
    "CASE WHEN l.l_shipmode IN ('AIR', 'AIR REG') "
    "AND l.l_shipinstruct = 'DELIVER IN PERSON' "
    "AND ( (p.p_brand = 'Brand#12' AND p.p_container IN "
    "('SM CASE','SM BOX','SM PACK','SM PKG') "
    "AND l.l_quantity >= 1 AND l.l_quantity <= 11 "
    "AND p.p_size BETWEEN 1 AND 5) "
    "OR (p.p_brand = 'Brand#23' AND p.p_container IN "
    "('MED BAG','MED BOX','MED PKG','MED PACK') "
    "AND l.l_quantity >= 10 AND l.l_quantity <= 20 "
    "AND p.p_size BETWEEN 1 AND 10) "
    "OR (p.p_brand = 'Brand#34' AND p.p_container IN "
    "('LG CASE','LG BOX','LG PACK','LG PKG') "
    "AND l.l_quantity >= 20 AND l.l_quantity <= 30 "
    "AND p.p_size BETWEEN 1 AND 15) ) "
    "THEN l.l_extendedprice * (1 - l.l_discount) ELSE 0 END"
)
_Q19S_JOIN = (
    "SELECT p.p_partkey AS refkey, {psi} AS psi "
    "FROM part p JOIN lineitem l ON l.l_partkey = p.p_partkey"
).format(psi=_Q19S_PSI)
_Q19S_EXACT = (
    "SELECT SUM({psi}) FROM part p "
    "JOIN lineitem l ON l.l_partkey = p.p_partkey"
).format(psi=_Q19S_PSI)

# ---- q12: orders JOIN lineitem, R_P = orders ---------------------------- #
_Q12_PSI = (
    "CASE WHEN o.o_orderpriority IN ('1-URGENT','2-HIGH') "
    "THEN 1 ELSE 0 END"
)
_Q12_JOIN = (
    "SELECT o.o_orderkey AS refkey, {psi} AS psi "
    "FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"
).format(psi=_Q12_PSI)
_Q12_EXACT = (
    "SELECT SUM({psi}) FROM orders o "
    "JOIN lineitem l ON o.o_orderkey = l.l_orderkey"
).format(psi=_Q12_PSI)

QUERIES = {
    "q19": {"join": _Q19_JOIN, "exact": _Q19_EXACT, "primary": "part",
            "psi01": False},
    "q19s": {"join": _Q19S_JOIN, "exact": _Q19S_EXACT, "primary": "part",
             "psi01": False},
    "q12": {"join": _Q12_JOIN, "exact": _Q12_EXACT, "primary": "orders",
            "psi01": True},
}

_FETCH_BATCH = 200_000


def _fetch_arrays(conn, sql):
    """Run sql, stream rows in batches, return (int64 array, float64 array)."""
    cur = conn.execute(sql)
    keys, vals = [], []
    while True:
        rows = cur.fetchmany(_FETCH_BATCH)
        if not rows:
            break
        for r in rows:
            keys.append(r[0])
            vals.append(r[1] if r[1] is not None else 0.0)
    return np.asarray(keys, dtype=np.int64), np.asarray(vals, dtype=np.float64)


def fetch_join_rows(conn, query=None):
    """Join-level export: (refkeys, psis), one entry per join result = J(I)."""
    if query is None:
        query = config.DEFAULT_QUERY
    return _fetch_arrays(conn, QUERIES[query]["join"])


def fetch_delta_table(conn, query=None):
    """Compressed delta table: (refkeys, deltas, cnts), one row per primary
    tuple. delta = S_Q(I, t) = sum of psi over the join results referencing t
    (paper Eq. 4); cnt = number of such join results (NOT the number with
    psi > 0)."""
    if query is None:
        query = config.DEFAULT_QUERY
    sql = ("SELECT refkey, SUM(psi) AS delta, COUNT(*) AS cnt "
           "FROM ({join}) GROUP BY refkey").format(join=QUERIES[query]["join"])
    cur = conn.execute(sql)
    keys, deltas, cnts = [], [], []
    while True:
        rows = cur.fetchmany(_FETCH_BATCH)
        if not rows:
            break
        for r in rows:
            keys.append(r[0])
            deltas.append(r[1] if r[1] is not None else 0.0)
            cnts.append(r[2])
    return (np.asarray(keys, dtype=np.int64),
            np.asarray(deltas, dtype=np.float64),
            np.asarray(cnts, dtype=np.int64))


def fetch_delta_table_cross(conn):
    """Cross-join variant of q12 (proposal's literal SQL), never materialised:
    every high-priority order references ALL lineitems, so
    delta_o = N_L * psi(o) and Q(I, tau) = sum_o min(tau, delta_o) (SS3.1).
    Only closed/block LP modes are admissible here (the LP has N_L columns per
    order -- cannot be materialised either)."""
    n_line = conn.execute("SELECT COUNT(*) FROM lineitem").fetchone()[0]
    sql = ("SELECT o.o_orderkey AS refkey, {psi} * {n} AS delta, {n} AS cnt "
           "FROM orders o").format(psi=_Q12_PSI, n=n_line)
    cur = conn.execute(sql)
    keys, deltas, cnts = [], [], []
    while True:
        rows = cur.fetchmany(_FETCH_BATCH)
        if not rows:
            break
        for r in rows:
            keys.append(r[0])
            deltas.append(float(r[1]))
            cnts.append(r[2])
    return (np.asarray(keys, dtype=np.int64),
            np.asarray(deltas, dtype=np.float64),
            np.asarray(cnts, dtype=np.int64))


def exact_answer(conn, query=None, join_mode="fk"):
    """The exact non-private answer Q(I) (ground truth)."""
    if query is None:
        query = config.DEFAULT_QUERY
    if query == "q12" and join_mode == "cross":
        n_line = conn.execute("SELECT COUNT(*) FROM lineitem").fetchone()[0]
        sql = ("SELECT SUM({psi}) * {n} FROM orders o").format(
            psi=_Q12_PSI, n=n_line)
    else:
        sql = QUERIES[query]["exact"]
    v = conn.execute(sql).fetchone()[0]
    return float(v)


def table_stats(conn):
    """Basic instance statistics (for test assertions / logging)."""
    n_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    n_line = conn.execute("SELECT COUNT(*) FROM lineitem").fetchone()[0]
    n_high = conn.execute(
        "SELECT COUNT(*) FROM orders WHERE o_orderpriority IN "
        "('1-URGENT','2-HIGH')").fetchone()[0]
    n_cust = conn.execute("SELECT COUNT(*) FROM customer").fetchone()[0]
    n_parts = conn.execute("SELECT COUNT(*) FROM part").fetchone()[0]
    return {"n_orders": n_orders, "n_lineitem": n_line,
            "n_high_orders": n_high, "n_customers": n_cust,
            "n_parts": n_parts}
