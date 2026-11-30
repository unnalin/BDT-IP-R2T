"""Central configuration for the R2T project.

All knobs live here (implementation.md SS3.4). Notation follows the paper:
B (a.k.a. GS_Q) = assumed global-sensitivity bound; k = ceil(log2 B) thresholds
tau^(j) = 2^j, j = 1..k; eps = privacy budget; beta = failure probability.
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DBGEN_DIR = ROOT / "TPC-H_V3.0.1" / "dbgen"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ORDERS_TBL = DBGEN_DIR / "orders.tbl"
LINEITEM_TBL = DBGEN_DIR / "lineitem.tbl"

# High-priority order-priority values counted by the query (TPC-H Q12 CASE WHEN).
HIGH_PRIORITIES = ("1-URGENT", "2-HIGH")

# The SQL predicate used as psi in every reporting query.
PRIORITY_CASE = (
    "CASE WHEN o.o_orderpriority IN ('1-URGENT','2-HIGH') THEN 1 ELSE 0 END"
)

# Default experiment parameters (implementation.md SS3.4).
DEFAULT_EPS = 0.8          # paper default
DEFAULT_BETA = 0.1         # paper experimental setting
DEFAULT_B = 2 ** 20        # ~ the paper's 1e6 at SF-1; power of two keeps k integral
DEFAULT_SEED = 0

# Geometric base of the threshold grid. The paper's Eq. (7) uses base 2
# (tau^(j) = 2^j), so that is our default. The authors' official code
# (github.com/hkustDB/Race-to-the-Top, Code/R2T.py) uses base = 5.5 (~2e)
# instead: any constant base preserves the asymptotic theory, e is provably
# optimal for Theorem 5.1's bound, and a larger base means fewer LPs
# (k = ceil(log_base B)) and less noise. Trade-off: a coarser grid may
# overshoot tau* (e.g. on our data tau* = 7 sits just below 2^3 = 8 but far
# below 5.5^2 = 30.25, so base 2 happens to win HERE). Configurable to
# reproduce either calibration.
DEFAULT_BASE = 2.0

# The project's main query. 'q19' = TPC-H Q19-derived (discounted revenue of
# air-shipped, deliver-in-person line items over lineitem x part, R_P = part)
# -- NOT among the paper's 10 TPC-H queries. 'q12' (the proposal's original
# choice, orders x lineitem, R_P = orders) and 'q19s' (the strict, unmodified
# Q19 with the brand blocks -- matches the official answers/q19.out) are
# supported as secondary configurations.
DEFAULT_QUERY = "q19"

# B sweep grids per query (B must stay >= tau*(I) for the instance to be
# admissible). q19 grid extends high enough to show where naive Laplace's
# linear-in-B error crosses R2T's logarithmic one.
B_GRID_Q19 = [2 ** 20, 2 ** 22, 2 ** 24, 2 ** 26, 2 ** 28, 2 ** 30]

# Sweep grids used by the evaluation scripts (implementation.md SS7).
EPS_GRID = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8]
B_GRID = [2 ** 5, 2 ** 8, 2 ** 11, 2 ** 14, 2 ** 17, 2 ** 20, 2 ** 23]
DEFAULT_RUNS = 100         # paper SS10.1 protocol: 100 runs, trim best/worst 20
TRIM = 20


def num_thresholds(B: int, base: float = None) -> int:
    """k = ceil(log_base B): number of R2T candidate thresholds (paper
    Eq. 7; base 2 by default, see DEFAULT_BASE)."""
    if base is None:
        base = DEFAULT_BASE
    return int(math.ceil(math.log(float(B), base)))


def thresholds(B: int, base: float = None):
    """Candidate thresholds tau^(j) = base^j for j = 1..k (base^k >= B)."""
    if base is None:
        base = DEFAULT_BASE
    k = num_thresholds(B, base)
    return [float(base) ** j for j in range(1, k + 1)]


def db_path(sf: float = 1.0, max_orderkey: int = None) -> Path:
    """Path of the (cached) SQLite database for a scale factor / slice.

    max_orderkey: keep only orders with o_orderkey <= N and their lineitems
    (FK integrity preserved) -- used for fast tests.
    """
    name = "tpch_sf{0:g}".format(sf)
    if max_orderkey is not None:
        name += "_slice{0}".format(max_orderkey)
    return DATA_DIR / (name + ".db")


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
