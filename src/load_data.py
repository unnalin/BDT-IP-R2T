"""Load TPC-H .tbl data into SQLite (implementation.md SS5.2).

Loaded columns (superset over the supported queries):
  orders  : o_orderkey (PK), o_custkey, o_orderdate, o_orderpriority
  lineitem: l_orderkey (FK->orders), l_partkey (FK->part), l_quantity,
            l_extendedprice, l_discount, l_shipinstruct, l_shipmode
  part    : p_partkey (PK), p_brand, p_size, p_container
  customer: c_custkey (PK)

The SQLite database is built once and cached in data/; slices
(o_orderkey <= N) are separate cached db files. If a cache with an older,
narrower schema is found, it is rebuilt automatically. part.tbl /
partsupp.tbl were generated with `dbgen -s 1 -T p` (the other tables were
already present and are not touched).
"""
import sqlite3
import time

import pandas as pd

from . import config

_SCHEMA = """
CREATE TABLE customer(c_custkey INTEGER PRIMARY KEY);
CREATE TABLE part(p_partkey INTEGER PRIMARY KEY, p_brand TEXT,
                  p_size INTEGER, p_container TEXT);
CREATE TABLE orders(o_orderkey INTEGER PRIMARY KEY, o_custkey INTEGER,
                    o_orderdate TEXT, o_orderpriority TEXT);
CREATE TABLE lineitem(l_orderkey INTEGER, l_partkey INTEGER,
                      l_quantity REAL, l_extendedprice REAL,
                      l_discount REAL, l_shipinstruct TEXT, l_shipmode TEXT);
CREATE INDEX idx_lineitem_orderkey ON lineitem(l_orderkey);
CREATE INDEX idx_lineitem_partkey ON lineitem(l_partkey);
CREATE INDEX idx_orders_custkey ON orders(o_custkey);
"""


def _read_tbl(path, usecols, dtypes):
    """Read a pipe-delimited dbgen .tbl file (trailing '|' -> one extra empty
    field, which pandas materialises as an all-NaN column we never select)."""
    if not path.exists():
        raise FileNotFoundError(
            "{0} not found -- generate TPC-H data with dbgen first "
            "(for part: `dbgen -s 1 -T p`)".format(path))
    with open(path, "r") as f:
        nfields = f.readline().rstrip("\n").split("|")
    n = len(nfields) - 1 if nfields and nfields[-1] == "" else len(nfields)
    if max(usecols) >= n:
        raise ValueError("column index {0} out of range ({1} fields)".format(max(usecols), n))
    return pd.read_csv(path, sep="|", header=None, usecols=usecols, dtype=dtypes)


def _schema_ok(conn):
    """True iff the cached db already has the full (current) schema."""
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(orders)")}
        if not {"o_orderkey", "o_custkey", "o_orderdate", "o_orderpriority"} <= cols:
            return False
        cols = {r[1] for r in conn.execute("PRAGMA table_info(lineitem)")}
        if not {"l_orderkey", "l_partkey", "l_extendedprice", "l_discount",
                "l_shipinstruct", "l_shipmode"} <= cols:
            return False
        conn.execute("SELECT COUNT(*) FROM part").fetchone()
        conn.execute("SELECT COUNT(*) FROM customer").fetchone()
        return True
    except sqlite3.Error:
        return False


def build_db(sf=1.0, max_orderkey=None, force=False):
    """Build (or reuse) the cached SQLite db; returns (path, build_seconds).

    Only SF-1 is supported (that is what dbgen generated locally). For smaller
    data use slices via max_orderkey, or regenerate other SFs with dbgen in a
    separate directory (implementation.md SS5.2).
    """
    config.ensure_dirs()
    path = config.db_path(sf, max_orderkey)
    if path.exists() and not force:
        conn = sqlite3.connect(str(path))
        try:
            if _schema_ok(conn):
                conn.close()
                return path, 0.0
        finally:
            conn.close()
    if sf != 1.0:
        raise NotImplementedError(
            "only SF-1 .tbl files exist locally; use max_orderkey slices or "
            "run dbgen -s <sf> in a copied directory (see implementation.md SS5.2)")
    t0 = time.perf_counter()
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    conn.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;"
                       + _SCHEMA)
    # orders: 0=o_orderkey, 1=o_custkey, 4=o_orderdate, 5=o_orderpriority
    o = _read_tbl(config.ORDERS_TBL, usecols=[0, 1, 4, 5],
                  dtypes={0: "int64", 1: "int64"})
    if max_orderkey is not None:
        o = o[o[0] <= max_orderkey]
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)",
                     list(o.itertuples(index=False, name=None)))
    # lineitem: 0=l_orderkey, 1=l_partkey, 4=l_quantity, 5=l_extendedprice,
    #           6=l_discount, 13=l_shipinstruct, 14=l_shipmode
    l = _read_tbl(config.LINEITEM_TBL, usecols=[0, 1, 4, 5, 6, 13, 14],
                  dtypes={0: "int64", 1: "int64", 4: "float64",
                          5: "float64", 6: "float64"})
    if max_orderkey is not None:
        l = l[l[0] <= max_orderkey]
    conn.executemany("INSERT INTO lineitem VALUES (?, ?, ?, ?, ?, ?, ?)",
                     list(l.itertuples(index=False, name=None)))
    # part: 0=p_partkey, 3=p_brand, 5=p_size, 6=p_container
    p = _read_tbl(config.DBGEN_DIR / "part.tbl", usecols=[0, 3, 5, 6],
                  dtypes={0: "int64", 5: "int64"})
    conn.executemany("INSERT INTO part VALUES (?, ?, ?, ?)",
                     list(p.itertuples(index=False, name=None)))
    # customer: 0=c_custkey
    c = _read_tbl(config.DBGEN_DIR / "customer.tbl", usecols=[0],
                  dtypes={0: "int64"})
    conn.executemany("INSERT INTO customer VALUES (?)",
                     [(int(v),) for v in c[0].tolist()])
    conn.commit()
    conn.close()
    return path, time.perf_counter() - t0


def connect(sf=1.0, max_orderkey=None, build=True):
    """Return an open sqlite3 connection to the (cached) db for this slice.

    Always routes through build_db so an existing cache with an older schema
    is detected and rebuilt (the check costs one extra sqlite open)."""
    path = config.db_path(sf, max_orderkey)
    if not path.exists():
        if not build:
            raise FileNotFoundError(str(path))
    build_db(sf, max_orderkey)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA cache_size=-400000")  # ~400MB page cache
    return conn


def build_graph_db(node_edges, node_count):
    """In-memory SQLite for the paper's Example 6.2 (edge counting, node-DP).

    node_edges: iterable of undirected edges (a, b). Stored as BOTH directions
    in Edge(src, dst) because the graph is undirected; the query predicate
    psi = 1[src < dst] then counts every undirected edge exactly once
    (implementation.md SS6.1).
    """
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE node(id INTEGER PRIMARY KEY);
        CREATE TABLE edge(src INTEGER, dst INTEGER);
        CREATE INDEX idx_edge_src ON edge(src);
        CREATE INDEX idx_edge_dst ON edge(dst);
        """)
    nodes = [(i,) for i in range(1, node_count + 1)]
    edges = []
    for a, b in node_edges:
        edges.append((a, b))
        edges.append((b, a))
    conn.executemany("INSERT INTO node VALUES (?)", nodes)
    conn.executemany("INSERT INTO edge VALUES (?, ?)", edges)
    conn.commit()
    return conn
