"""Describe the Training snapshot cohort, column coverage, and calendar/tenure proxies.

Reads only the Training snapshot table, its sidecar, and the Training Common sessions (for
tenure and history counts). Validation and Internal Test are touched only through the row and
account counts in their sidecars. Labels are used only for positives per week, SE vs non-SE
row counts per week, the lead time of catchable cases (protocol section 3.5), and to select
never-SE rows for the proxy screen. No input column is related to a label.

Outputs hold aggregates only:

- `reports/training-cohort.md`, the report;
- `reports/training-cohort-columns.csv`, per-column profile and proxy correlations;
- `reports/figures/cohort-*.png`.

Disclosure control: no published number may reveal a cell of fewer than `K_MIN` accounts,
directly or by subtraction. Counts linked by published sums (weeks, months, quarters, years,
and the totals; the catchable-case counts) are modeled as sums of disjoint atoms. Small cells
are hidden, then more cells until no hidden cell, no pair of small hidden cells, and no hidden
part of a published sum can be derived as a linear combination of the published numbers.
Accounts are counted as distinct accounts, never summed across cells.

Run: `uv run python -m ante.reports.cohort`
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
import json
from pathlib import Path
from typing import Annotated

from loguru import logger
import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm
import typer

from ante.cohort import (
    STATISTICS,
    catchable_cases,
    column_profile,
    days_since,
    duplicate_groups,
    parse_column,
    present_part_small,
    sessions_ended_by,
    small_cell_mask,
    spearman_screen,
)
from ante.config import FIGURES_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from ante.disclosure import (
    K_MIN,
    SUPPRESSED,
    CellBuilder,
    CellSystem,
    Relation,
    count_text,
    format_count,
    members_by,
    protect,
    publish_in_order,
    small_label,
    suppress,
)
from ante.ml_release import file_sha256, git_state, read_common
from ante.reports.common import Markdown, pct, relative_link, write_public_text
from ante.snapshots import LOCKED_TRAIN_SHA256, NS_PER_DAY

# Proxy screen
THRESHOLDS = (0.3, 0.5)  # |rho| levels counted in the proxy screen, low then high
TOP_N = 30  # rows per "top columns" list
TOP_NULL_PATTERNS = 15  # rows in the list of null patterns most related to tenure
MIN_ROWS = 50  # minimum non-null rows for a correlation
# Null indicators are screened only for columns null on this share range of never-SE rows;
# a nearly constant indicator carries no ranking information.
PARTIAL_NULL_RANGE = (0.005, 0.995)
WEAK_RHO = 0.1  # |rho| below this between the two proxies counts as nearly unrelated

# Column chunks: Parquet columns read at once, and columns copied per never-SE screen step.
READ_CHUNK = 400
SCREEN_CHUNK = 300

# Burst weeks: cutoffs with at least this many rows and this multiple of the centered rolling
# median of eligible rows over this many calendar weeks.
BURST_MIN_ROWS = 100
BURST_MIN_RATIO = 2.0
BURST_WINDOW_WEEKS = 9
BURST_MIN_PERIODS = 3

LARGEST_GROUPS = 8  # duplicate groups listed by size
TOP_LISTED = 3  # columns or statistics named in the findings

# Catchable cases (protocol section 3.5): window and minimum lead of `catchable_cases`, and the
# left edges of the lead-time bins (the last bin runs to the window end).
CATCH_WINDOW_DAYS = 30
CATCH_MIN_LEAD_DAYS = 7
LEAD_EDGES = (0, 7, 14, 21, 28)

SESSION_EDGES = (1, 2, 3, 4, 5, 6, 8, 11, 16, 21, 31)  # left edges; the last bin is open

# Reference values the computed numbers are compared with.
PROTOCOL_FIRST_ACTIVATIONS = 696  # Training first activations, protocol section 11
# Catchable counts: A and B, with and without the follow-up requirement. Protocol section 11
# states A; `docs/power-analysis.md` states all four.
REFERENCE_CATCHABLE = {"A": 257, "B": 151, "A_nf": 266, "B_nf": 157}

# Light-mode palette: categorical blue and orange, recessive inks, and a sequential blue ramp.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, MISSING = "#191919", "#666666", "#e3e3e3", "#f5f5f5"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

GROUP_ORDER = {"act": 0, "f0": 1, "f1": 2}
STAT_ORDER = {s: i for i, s in enumerate(["act", *STATISTICS])}
PROXY_KEYS = ("rho_cutoff", "rho_tenure")
PROXY_NAMES = {"rho_cutoff": "cutoff date", "rho_tenure": "tenure"}
FEW_REF = "chg_few_ref"

app = typer.Typer(help=__doc__.splitlines()[0], add_completion=False)


# --------------------------------------------------------------------------------------------
# Disclosure helpers
# --------------------------------------------------------------------------------------------


def count_cell(count: int, hidden: bool, accounts: int) -> str:
    """A table cell: the count, `<5` when the cell is small, or `suppressed` when it is hidden
    only to protect a small cell."""
    return format_count(count, hidden=bool(hidden), small=0 < accounts < K_MIN)


def private_share(mask: np.ndarray, player_id: np.ndarray, k: int = K_MIN) -> float:
    """Share of rows in `mask`, or NaN when either side covers 1 to `k - 1` accounts."""
    for part in (mask, ~mask):
        n = len(np.unique(player_id[part]))
        if 0 < n < k:
            return np.nan
    return float(mask.mean()) if len(mask) else np.nan


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------


def style() -> None:
    """Matplotlib defaults for the report figures: light grid, left titles, no top spines."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_2,
            "axes.edgecolor": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
        }
    )


def fmt_rho(x: float) -> str:
    """A correlation with sign and three decimals, or `n/a`."""
    return "n/a" if pd.isna(x) else f"{x:+.3f}"


def fmt_share(x: float) -> str:
    """A share as a percentage, or `-` when it is withheld or missing."""
    return "-" if pd.isna(x) else pct(x)


def display_path(path: Path) -> str:
    """`path` relative to the project root when it lies inside it, else as given."""
    try:
        return Path(path).resolve().relative_to(PROJ_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def exceed(frame: pd.DataFrame, key: str) -> dict[float, int]:
    """Number of rows with `|frame[key]|` at or above each threshold."""
    a = frame[key].abs()
    return {t: int((a >= t).sum()) for t in THRESHOLDS}


def quantiles(series: pd.Series, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> str:
    a = series.dropna()
    return "n/a" if a.empty else " / ".join(f"{v:+.3f}" for v in a.quantile(list(qs)))


def by_group_stat(counts: pd.Series) -> str:
    """`group/stat n` pairs from a Series indexed by (group, stat)."""
    return ", ".join(f"{g}/{s} {n:,}" for (g, s), n in counts.items())


def load_features(path: Path, names: list[str], chunk: int = READ_CHUNK) -> np.ndarray:
    """Feature matrix as float64 in column-major order (each column contiguous)."""
    pf = pq.ParquetFile(path)
    x = np.empty((pf.metadata.num_rows, len(names)), dtype="float64", order="F")
    for start in tqdm(range(0, len(names), chunk), desc="read features", unit="chunk"):
        part = pf.read(columns=names[start : start + chunk])
        for i, col in enumerate(part.columns):
            x[:, start + i] = col.to_numpy()
        del part
    return x


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


@dataclass
class Inputs:
    """The Training snapshot rows (ids, flags, labels, tenure) and the sidecar metadata."""

    snapshots: Path
    sidecar: Path
    meta: dict
    feats: list[str]
    dtype_table: pd.DataFrame
    n_columns: int
    on_disk: int
    train_sha: str
    base: pd.DataFrame
    history: dict[int, np.ndarray]
    other_partitions: dict[str, tuple[int, int]]

    @property
    def config(self) -> dict:
        return self.meta["config"]

    @property
    def never(self) -> np.ndarray:
        return ~self.base["se_account"].to_numpy()

    @property
    def recency_column(self) -> str:
        return f"feat__act__n_sessions_{self.config['recency_days']}d"


def column_roles(names: list[str], meta: dict) -> dict[str, str]:
    roles = {}
    for c in names:
        if c in meta["feature_columns"]:
            roles[c] = "input (feature)"
        elif c in meta["id_columns"]:
            roles[c] = "identifier"
        elif c in meta["followup_columns"]:
            roles[c] = "follow-up flag"
        elif c in meta["label_columns"]:
            roles[c] = "label"
        else:
            roles[c] = "other"
    return roles


def other_partition_counts(snapshots: Path) -> dict[str, tuple[int, int]]:
    """Rows and accounts of Validation and Internal Test, from their sidecars when present."""
    out = {}
    for part in ("validation", "internal_test"):
        name = snapshots.name.replace("_train_", f"_{part}_")
        path = snapshots.with_name(name).with_suffix(".json")
        if path != snapshots.with_suffix(".json") and path.is_file():
            meta = json.loads(path.read_text())
            out[part] = (meta["rows"], meta["accounts"])
    return out


def load_base(snapshots: Path, meta: dict) -> pd.DataFrame:
    """Ids, follow-up flags, and labels, with SE status and calendar periods per row."""
    cols = [*meta["id_columns"], *meta["followup_columns"], *meta["label_columns"]]
    base = pq.read_table(snapshots, columns=cols).to_pandas()
    if base.empty:
        raise ValueError("The snapshot table has no rows")
    if len(base) != meta["rows"] or base["player_id"].nunique() != meta["accounts"]:
        raise ValueError("Row or account count differs from the sidecar")
    # Rows per cutoff are reported as accounts per cutoff, and the disclosure checks count a
    # weekly cell's rows as its accounts.
    if base.duplicated(["player_id", "cutoff"]).any():
        raise ValueError("Some account has more than one row at one cutoff")

    se_ids = base.loc[base["days_to_first_se"].notna(), "player_id"].unique()
    base["se_account"] = base["player_id"].isin(se_ids)
    naive = base["cutoff"].dt.tz_localize(None)
    base["month"] = naive.dt.to_period("M")
    base["quarter"] = naive.dt.to_period("Q")
    for col in ("y_30", "y_7"):
        base[col] = base[col].eq(1).fillna(False).astype(bool)
    base["followup_complete_30d"] = base["followup_complete_30d"].fillna(False).astype(bool)
    return base


def load_inputs(snapshots: Path) -> Inputs:
    """Read the sidecar, schema, row-level ids and labels, and Common-session history counts."""
    sidecar = snapshots.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    if meta["partition"] != "train":
        raise ValueError("This report describes the Training partition only")
    if meta["config"]["cadence"] != "weekly":
        raise ValueError("This report expects weekly cutoffs")
    needed = {"y_30", "y_7", "days_to_first_se", "followup_complete_30d"}
    missing = needed - set(meta["label_columns"]) - set(meta["followup_columns"])
    if missing:
        raise ValueError(f"The sidecar lacks the columns {sorted(missing)}")

    feats: list[str] = meta["feature_columns"]
    schema = pq.ParquetFile(snapshots).schema_arrow
    roles = column_roles(schema.names, meta)
    extra = sorted(c for c, r in roles.items() if r == "other")
    missing_feats = sorted(set(feats) - set(schema.names))
    if extra or missing_feats:
        raise ValueError(f"Unexpected columns {extra} or missing features {missing_feats}")
    dtypes = Counter((roles[f.name], str(f.type)) for f in schema)
    dtype_table = pd.DataFrame(
        [{"Role": r, "Arrow type": t, "Columns": n} for (r, t), n in sorted(dtypes.items())]
    )

    logger.info("Hashing the snapshot table")
    train_sha = file_sha256(snapshots)
    base = load_base(snapshots, meta)

    logger.info("Reading Training Common sessions")
    sess = read_common("train", "sessions", ["player_id", "start_utc", "last_activity_utc"])
    sess = sess[sess["player_id"].isin(base["player_id"].unique())]
    base["tenure_days"] = days_since(sess.groupby("player_id")["start_utc"].min(), base)
    if (base["tenure_days"] <= 0).any():
        raise ValueError("Tenure must be positive at every eligible cutoff")
    ends = sess.rename(columns={"last_activity_utc": "end_utc"})[["player_id", "end_utc"]]
    history = {
        w: sessions_ended_by(base, ends, pd.Timedelta(days=w))
        for w in meta["config"]["lookback_days"]
    }

    return Inputs(
        snapshots=snapshots,
        sidecar=sidecar,
        meta=meta,
        feats=feats,
        dtype_table=dtype_table,
        n_columns=len(schema.names),
        on_disk=snapshots.stat().st_size,
        train_sha=train_sha,
        base=base,
        history=history,
        other_partitions=other_partition_counts(snapshots),
    )


# --------------------------------------------------------------------------------------------
# Column profile and proxy screens
# --------------------------------------------------------------------------------------------


@dataclass
class ColumnResults:
    """Per-column profile and screens, with every disclosure mask already applied."""

    cols: pd.DataFrame
    groups: list[list[str]]
    few_check: pd.DataFrame
    chg_null: dict
    hist_ref: pd.DataFrame
    proxy_corr: float
    mem64: int
    sessions: np.ndarray
    hours_since: np.ndarray


def few_ref_check(
    x: np.ndarray,
    parsed: pd.DataFrame,
    history: dict[int, np.ndarray],
    min_ref: int,
    conditional: set[str],
    player_id: np.ndarray,
) -> pd.DataFrame:
    """Per window, how many always-defined `chg_few_ref` columns equal `history < min_ref`.

    For a feature defined in every session, the flag should be exactly that thresholded
    history length. The flagged share is withheld when either side is small.
    """
    full_base = parsed["group"] + "__" + parsed["base"]
    out = []
    for w, hist in history.items():
        indicator = (hist < min_ref).astype("float64")
        idx = np.flatnonzero(
            (parsed["stat"] == FEW_REF) & (parsed["window"] == w) & ~full_base.isin(conditional)
        )
        out.append(
            {
                "window": w,
                "always_defined_columns": len(idx),
                "equal_to_indicator": sum(np.array_equal(x[:, j], indicator) for j in idx),
                "share_rows_flagged": private_share(indicator == 1, player_id),
            }
        )
    return pd.DataFrame(out)


def chg_null_check(x: np.ndarray, parsed: pd.DataFrame) -> dict:
    """How many `chg` columns are null wherever their `chg_few_ref` flag is 1."""
    key = ["group", "base", "window"]
    chg = parsed[parsed["stat"] == "chg"].reset_index()
    few = parsed[parsed["stat"] == FEW_REF].reset_index()
    pairs = chg.merge(few, on=key, suffixes=("_chg", "_few"))
    holds = sum(
        bool(np.isnan(x[x[:, f] == 1, c]).all())
        for c, f in zip(pairs["index_chg"], pairs["index_few"])
    )
    return {"pairs": len(pairs), "null_when_flagged": int(holds)}


def proxy_screen(
    x: np.ndarray,
    feats: list[str],
    never_idx: np.ndarray,
    se_idx: np.ndarray,
    player_id: np.ndarray,
    proxies: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Spearman screen on never-SE rows, with the small-cell flags for both row subsets.

    A correlation is withheld when its non-null rows cover fewer than `K_MIN` accounts. The
    non-null count on never-SE rows is withheld when either part of the never-SE rows, or of
    the SE rows, is small: with the all-row null share, it would give the SE part away.
    """
    parts = []
    for start in tqdm(range(0, len(feats), SCREEN_CHUNK), desc="spearman", unit="chunk"):
        cols = np.arange(start, min(start + SCREEN_CHUNK, len(feats)))
        names = [feats[j] for j in cols]
        sub = x[np.ix_(never_idx, cols)]
        frame = spearman_screen(sub, names, proxies, MIN_ROWS)
        frame["small_cell_never_se"] = small_cell_mask(sub, player_id[never_idx])
        frame["present_small"] = present_part_small(sub, player_id[never_idx])
        se_sub = x[np.ix_(se_idx, cols)]
        frame["small_cell_se"] = small_cell_mask(se_sub, player_id[se_idx])
        parts.append(frame)
    rho = pd.concat(parts, ignore_index=True).rename(columns={"n_rows": "n_rows_never_se"})

    n = rho["n_rows_never_se"]
    reason = np.select(
        [
            n == 0,
            n < MIN_ROWS,
            rho["present_small"],
            rho[list(PROXY_KEYS)].isna().all(axis=1),
        ],
        [
            "no non-null value on never-SE rows",
            f"fewer than {MIN_ROWS} non-null rows",
            f"fewer than {K_MIN} accounts",
            "constant on never-SE rows",
        ],
        default="",
    )
    rho["not_scored_reason"] = reason
    rho.loc[rho["present_small"], list(PROXY_KEYS)] = np.nan
    return rho.drop(columns="present_small")


def missingness_screen(
    x: np.ndarray,
    feats: list[str],
    never_idx: np.ndarray,
    null_share_never: np.ndarray,
    proxies: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Spearman screen of the null indicators of partly null columns on never-SE rows.

    Logistic regression gets missing-value indicators and LightGBM routes nulls, so a null
    pattern can act as a proxy even when the values do not.
    """
    lo, hi = PARTIAL_NULL_RANGE
    partial = np.flatnonzero((null_share_never >= lo) & (null_share_never <= hi))
    names = [feats[j] for j in partial]
    ind = np.isnan(x[np.ix_(never_idx, partial)]).astype("float64")
    rep = {c: c for c in names}
    for g in duplicate_groups(np.asfortranarray(ind), names):
        for c in g:
            rep[c] = g[0]
    miss = spearman_screen(ind, names, proxies, MIN_ROWS).drop(columns="n_rows")
    miss = miss.rename(columns={k: f"null_{k}" for k in PROXY_KEYS})
    miss["null_pattern_representative"] = miss["column"].map(rep)
    miss["null_pattern_group_size"] = miss["null_pattern_representative"].map(
        miss["null_pattern_representative"].value_counts()
    )
    return miss


def history_reference(
    history: dict[int, np.ndarray], rows: np.ndarray, proxies: dict, cap: int
) -> pd.DataFrame:
    """The capped history counts themselves, screened like an input, as a reference."""
    matrix = np.column_stack([np.minimum(h[rows], cap) for h in history.values()])
    names = [f"sessions ended by c - {w}d (capped at {cap})" for w in history]
    return spearman_screen(matrix.astype(float), names, proxies)


def analyze_columns(x: np.ndarray, inputs: Inputs) -> ColumnResults:
    """Profile every input column, screen it against the proxies, and apply the masks."""
    feats, base, config = inputs.feats, inputs.base, inputs.config
    pid = pd.factorize(base["player_id"])[0]
    never_idx = np.flatnonzero(inputs.never)
    se_idx = np.flatnonzero(~inputs.never)
    if not len(never_idx):
        raise ValueError("The proxy screen needs never-SE rows")
    parsed = pd.DataFrame([parse_column(c) for c in feats])

    logger.info("Profiling columns")
    prof = column_profile(x, feats)
    logger.info("Finding exact duplicate columns")
    groups = duplicate_groups(x, feats)
    dup_of = {c: g for g in groups for c in g}
    prof["dup_group_size"] = prof["column"].map(lambda c: len(dup_of.get(c, [c])))
    prof["dup_representative"] = prof["column"].map(lambda c: dup_of.get(c, [c])[0])
    prof["small_cell"] = small_cell_mask(x, pid)

    few_check = few_ref_check(
        x,
        parsed,
        inputs.history,
        config["min_reference_sessions"],
        set(inputs.meta["conditional_base_features"]),
        pid,
    )
    chg_null = chg_null_check(x, parsed)

    logger.info("Spearman screen on never-SE rows")
    cutoff_days = pd.DatetimeIndex(base["cutoff"]).as_unit("ns").asi8 / NS_PER_DAY
    tenure = base["tenure_days"].to_numpy()
    proxies = {"cutoff": cutoff_days[never_idx], "tenure": tenure[never_idx]}
    rho = proxy_screen(x, feats, never_idx, se_idx, pid, proxies)
    logger.info("Missingness screen on never-SE rows")
    null_share_never = 1 - rho["n_rows_never_se"].to_numpy() / len(never_idx)
    miss = missingness_screen(x, feats, never_idx, null_share_never, proxies)

    corr = spearman_screen(tenure[never_idx, None], ["tenure"], {"cutoff": proxies["cutoff"]})
    hist_ref = history_reference(inputs.history, never_idx, proxies, config["reference_sessions"])
    if inputs.recency_column not in feats:
        raise ValueError(f"Missing the recency session count {inputs.recency_column}")
    sessions = x[:, feats.index(inputs.recency_column)].copy()
    hours_since = x[:, feats.index("feat__act__hours_since_last_session")].copy()

    cols = parsed.merge(prof, on="column").merge(rho, on="column")
    cols = cols.merge(miss, on="column", how="left")
    # Every published number about a column comes from these masked values. A null share
    # gives away both its null and its non-null part, so either being small hides it. The
    # never-SE non-null count, with the all-row null share, also gives the SE part away.
    cols.loc[cols["small_cell"], "null_share"] = np.nan
    withheld = cols["small_cell_never_se"] | cols["small_cell_se"]
    cols["n_rows_never_se"] = cols["n_rows_never_se"].astype("float64").mask(withheld)
    cols.loc[cols["small_cell_never_se"], [f"null_{k}" for k in PROXY_KEYS]] = np.nan

    return ColumnResults(
        cols=cols,
        groups=groups,
        few_check=few_check,
        chg_null=chg_null,
        hist_ref=hist_ref,
        proxy_corr=float(corr.at[0, "rho_cutoff"]),
        mem64=x.nbytes,
        sessions=sessions,
        hours_since=hours_since,
    )


# --------------------------------------------------------------------------------------------
# Calendar counts
# --------------------------------------------------------------------------------------------


@dataclass
class Bursts:
    """Cutoffs whose eligible rows jump above their calendar neighbors."""

    table: pd.DataFrame  # rows, ratio, new, sessions per burst cutoff
    new_shown: pd.Series  # "First eligible" as published


def weekly_grid(cutoffs: pd.Series) -> pd.DatetimeIndex:
    """Every weekly cutoff from the first to the last, including weeks without rows."""
    observed = pd.DatetimeIndex(cutoffs.unique()).sort_values()
    grid = pd.date_range(observed[0], observed[-1], freq="7D")
    if not observed.isin(grid).all():
        raise ValueError("Cutoffs are not on one weekly grid")
    return grid


def burst_weeks(base: pd.DataFrame, sessions: np.ndarray) -> Bursts:
    """Burst cutoffs: many rows, and a multiple of the centered rolling median of rows.

    The median runs over calendar weeks, so a week without eligible rows counts as zero.
    """
    per_cut = base.groupby("cutoff").size()
    full = per_cut.reindex(weekly_grid(base["cutoff"]), fill_value=0)
    median = full.rolling(BURST_WINDOW_WEEKS, center=True, min_periods=BURST_MIN_PERIODS).median()
    median = median.reindex(per_cut.index)
    first = base.groupby("player_id")["cutoff"].min().value_counts()
    table = pd.DataFrame(
        {
            "rows": per_cut,
            "ratio": per_cut / median.where(median > 0),
            "new": first.reindex(per_cut.index, fill_value=0),
            "sessions": pd.Series(sessions, index=base.index).groupby(base["cutoff"]).mean(),
        }
    )
    table = table[(table["rows"] >= BURST_MIN_ROWS) & (table["ratio"] >= BURST_MIN_RATIO)]
    table = table.sort_index()
    return Bursts(table=table, new_shown=suppress(table["new"]))


@dataclass
class CalendarCounts:
    """Weekly, monthly, quarterly, and yearly counts with their disclosure masks."""

    quarters: list[pd.Period]
    quarter_table: pd.DataFrame
    weeks: pd.DatetimeIndex
    week_counts: pd.DataFrame  # columns False (never-SE) and True (SE)
    week_hidden: pd.DataFrame
    months: pd.PeriodIndex
    month_counts: pd.Series  # y_30 rows
    month_hidden: pd.Series
    years: list[int]
    year_se: dict[int, int | None]  # None when withheld
    year_rows: dict[int, int | None]
    last_full: pd.Timestamp | None


def status_system(
    base: pd.DataFrame, quarters: list, last_full, bursts: pd.DatetimeIndex
) -> tuple[CellSystem, dict, pd.DatetimeIndex]:
    """Cells over (week, SE status) atoms: weeks, quarters, follow-up rows, and years.

    Published sums: each quarter's weeks, `Rows = Non-SE rows + SE rows` per quarter, each
    burst week's rows, each year's quarters, and the column totals.
    """
    codes = pd.factorize(base["player_id"])[0]
    weeks = pd.DatetimeIndex(base["cutoff"].unique()).sort_values()
    atom = weeks.get_indexer(base["cutoff"]) * 2 + base["se_account"].to_numpy(dtype=int)
    n_atoms = 2 * len(weeks)
    cells = CellBuilder(np.bincount(atom, minlength=n_atoms), members_by(atom, codes, n_atoms))
    ix = cells.index
    relations: list[Relation] = []

    # Atom 2w + s is week w with SE status s (0 never-SE, 1 SE).
    for w in range(len(weeks)):
        for s in (0, 1):
            cells.add(("week", w, s), [2 * w + s], priority=3)

    # Quarters: each status is the sum of its weeks, and Rows is the sum of both statuses.
    # Follow-up rows are the weeks up to the last follow-up cutoff; they join no published
    # sum, but the leak check still sees them, and they are hidden first when needed.
    week_q = weeks.tz_localize(None).to_period("Q")
    for q in quarters:
        in_q = np.flatnonzero(week_q == q)
        for s in (0, 1):
            total = cells.add(("quarter", q, s), 2 * in_q + s, priority=2)
            relations.append(Relation(tuple(ix[("week", w, s)] for w in in_q), total))
        rows = cells.add(("rows", q), [*(2 * in_q), *(2 * in_q + 1)], priority=2)
        relations.append(Relation((ix[("quarter", q, 0)], ix[("quarter", q, 1)]), rows))
        done = in_q[:0] if last_full is None else in_q[weeks[in_q] <= last_full]
        cells.add(("followup", q), [*(2 * done), *(2 * done + 1)], priority=0)

    # Years: SE rows and all rows, as sums of quarters. A year with a hidden quarter is
    # hidden itself rather than hiding more quarters.
    years = sorted({q.year for q in quarters})
    for y in years:
        in_y = [q for q in quarters if q.year == y]
        for kind, keys in (
            ("year_se", [("quarter", q, 1) for q in in_y]),
            ("year_rows", [("rows", q) for q in in_y]),
        ):
            parts = tuple(ix[key] for key in keys)
            atoms = np.flatnonzero(np.logical_or.reduce([cells.rows[p] for p in parts]))
            total = cells.add((kind, y), atoms, priority=1)
            relations.append(Relation(parts, total, prefer_total=True))

    # Totals published in the text, and the rows of each burst week (burst table).
    for s in (0, 1):
        relations.append(Relation(tuple(ix[("quarter", q, s)] for q in quarters)))
    relations.append(Relation(tuple(ix[("rows", q)] for q in quarters)))
    for kind in ("year_se", "year_rows"):
        relations.append(Relation(tuple(ix[(kind, y)] for y in years)))
    for cutoff in bursts:
        w = weeks.get_loc(cutoff)
        relations.append(Relation((ix[("week", w, 0)], ix[("week", w, 1)])))
    return cells.build(relations), ix, weeks


def label_system(
    base: pd.DataFrame, label: str, quarters: list, months: pd.PeriodIndex | None
) -> tuple[CellSystem, dict]:
    """Cells for one label's positive rows: quarters, months within them, and the total."""
    pos = base[base[label]]
    codes = pd.factorize(pos["player_id"])[0]
    if months is None:
        atom = pd.Index(quarters).get_indexer(pos["quarter"])
        n_atoms = len(quarters)
    else:
        atom = months.get_indexer(pos["month"])
        n_atoms = len(months)
    cells = CellBuilder(np.bincount(atom, minlength=n_atoms), members_by(atom, codes, n_atoms))
    relations = []
    if months is None:
        for i, q in enumerate(quarters):
            cells.add(("quarter", q), [i], priority=2)
    else:
        month_q = months.asfreq("Q")
        for i, m in enumerate(months):
            cells.add(("month", m), [i], priority=3)
        for q in quarters:
            in_q = np.flatnonzero(month_q == q)
            total = cells.add(("quarter", q), in_q, priority=2)
            relations.append(
                Relation(tuple(cells.index[("month", months[i])] for i in in_q), total)
            )
    relations.append(Relation(tuple(cells.index[("quarter", q)] for q in quarters)))
    return cells.build(relations), cells.index


def calendar_counts(base: pd.DataFrame, bursts: pd.DatetimeIndex) -> CalendarCounts:
    """Rows by SE status per week, quarter, and year, and positives per month and quarter."""
    quarters = sorted(base["quarter"].unique())
    full = base.loc[base["followup_complete_30d"], "cutoff"]
    last_full = full.max() if len(full) else None

    status, idx, weeks = status_system(base, quarters, last_full, bursts)
    hidden_status = protect(status)
    months = pd.period_range(base["month"].min(), base["month"].max(), freq="M")
    y30, idx30 = label_system(base, "y_30", quarters, months)
    hidden_30 = protect(y30)
    y7, idx7 = label_system(base, "y_7", quarters, None)
    hidden_7 = protect(y7)

    def cell(system, hidden, index, key) -> str:
        i = index[key]
        return count_cell(system.counts[i], hidden[i], system.accounts[i])

    table = pd.DataFrame(
        {
            "Quarter of cutoff": [str(q) for q in quarters],
            "Cutoffs": base.groupby("quarter")["cutoff"].nunique().reindex(quarters).to_numpy(),
            "Rows": [cell(status, hidden_status, idx, ("rows", q)) for q in quarters],
            "Non-SE rows": [cell(status, hidden_status, idx, ("quarter", q, 0)) for q in quarters],
            "SE rows": [cell(status, hidden_status, idx, ("quarter", q, 1)) for q in quarters],
            "y_30 = 1 rows": [cell(y30, hidden_30, idx30, ("quarter", q)) for q in quarters],
            "y_7 = 1 rows": [cell(y7, hidden_7, idx7, ("quarter", q)) for q in quarters],
            "Rows with 30-day follow-up": [
                cell(status, hidden_status, idx, ("followup", q)) for q in quarters
            ],
        }
    )

    def weekly(values) -> pd.DataFrame:
        return pd.DataFrame(
            {
                s: [values[idx[("week", w, int(s))]] for w in range(len(weeks))]
                for s in (False, True)
            },
            index=weeks,
        )

    def yearly(kind) -> dict:
        out = {}
        for y in sorted({q.year for q in quarters}):
            i = idx[(kind, y)]
            out[y] = None if hidden_status[i] else int(status.counts[i])
        return out

    month_index = [idx30[("month", m)] for m in months]
    return CalendarCounts(
        quarters=quarters,
        quarter_table=table,
        weeks=weeks,
        week_counts=weekly(status.counts),
        week_hidden=weekly(hidden_status),
        months=months,
        month_counts=pd.Series(y30.counts[month_index], index=months),
        month_hidden=pd.Series(hidden_30[month_index], index=months),
        years=sorted({q.year for q in quarters}),
        year_se=yearly("year_se"),
        year_rows=yearly("year_rows"),
        last_full=last_full,
    )


# --------------------------------------------------------------------------------------------
# Catchable cases and sessions per account-week
# --------------------------------------------------------------------------------------------


def lead_labels(edges: Sequence[float] = LEAD_EDGES, window: float = CATCH_WINDOW_DAYS) -> list:
    """Bin labels: `(0, e1)`, then `[a, b)`, and `[e_last, window]` for the closed last bin."""
    labels = [f"[{a}, {b})" for a, b in pairwise(edges)]
    labels[0] = f"({edges[0]}, {edges[1]})"
    return [*labels, f"[{edges[-1]}, {window}]"]


def lead_bin(lead: np.ndarray, edges: Sequence[float] = LEAD_EDGES) -> np.ndarray:
    """Index of each lead's bin (left-closed, so a lead equal to an edge starts a bin)."""
    return np.searchsorted(np.asarray(edges, dtype=float), lead, side="right") - 1


def cumulative_name(i: int) -> str:
    """Name of the count of A cases with best lead at least `LEAD_EDGES[i]` (A and B included)."""
    if i == 0:
        return "A"
    if LEAD_EDGES[i] == CATCH_MIN_LEAD_DAYS:
        return "B"
    return f"lead >= {LEAD_EDGES[i]}"


@dataclass
class CaseCounts:
    """Catchable-case counts and which of them can be published."""

    values: dict[str, int]
    published: set[str]
    lead_labels: list[str]
    counted_values: list[int]
    lead: pd.Series
    lead_nf: pd.Series

    def text(self, name: str) -> str:
        """The count, or the hidden marker when it can't be published."""
        value = self.values[name]  # a count of cases, so also of accounts
        return count_cell(value, name not in self.published, value)

    def cumulative(self, i: int) -> str:
        """`l = d: count (share of A)` for the recall upper bound, or `withheld`."""
        name = cumulative_name(i)
        if name not in self.published:
            return f"l = {LEAD_EDGES[i]}: withheld"
        share = ""
        if "A" in self.published and self.values["A"]:
            share = f" ({pct(self.values[name] / self.values['A'])})"
        return f"l = {LEAD_EDGES[i]}: {self.values[name]:,}{share}"


def case_counts(base: pd.DataFrame) -> CaseCounts:
    """Catchable counts A and B (with and without follow-up), lead bins, counted cutoffs.

    These numbers are linked: A and B are sums of the lead bins, the cumulative counts are
    suffix sums, every count of A is part of the same count without follow-up, and the
    counted cutoffs of A add up to the published `y_30` rows. Each is a sum of disjoint
    atoms (cases), so the published set is chosen greedily: a number is published only if,
    with everything before it, it determines no set of fewer than `K_MIN` cases.
    """
    if CATCH_MIN_LEAD_DAYS not in LEAD_EDGES:
        raise ValueError("B must be a sum of lead bins")
    cases = catchable_cases(base, CATCH_WINDOW_DAYS, CATCH_MIN_LEAD_DAYS)
    cases_nf = catchable_cases(base, CATCH_WINDOW_DAYS, CATCH_MIN_LEAD_DAYS, followup_column=None)
    if not cases.index.isin(cases_nf.index).all():
        raise ValueError("A case with follow-up is missing without the follow-up requirement")

    frame = pd.DataFrame(index=cases_nf.index)
    in_a = frame.index.isin(cases.index)
    lead = cases["best_lead_days"].reindex(frame.index).to_numpy()
    frame["in_a"] = in_a
    frame["bin"] = np.where(in_a, lead_bin(np.nan_to_num(lead, nan=1.0)), -1)
    frame["counted"] = cases["counted_cutoffs"].reindex(frame.index).fillna(0).astype(int)
    frame["b_nf"] = cases_nf["catchable_b"].to_numpy()
    atoms = frame.value_counts().rename("cases").reset_index()

    a = atoms["in_a"].to_numpy()
    b_idx = LEAD_EDGES.index(CATCH_MIN_LEAD_DAYS)
    vectors = {
        "A": a,
        "B": a & (atoms["bin"] >= b_idx).to_numpy(),
        "A_nf": np.ones(len(atoms), dtype=bool),
        "B_nf": atoms["b_nf"].to_numpy(dtype=bool),
    }
    labels = lead_labels()
    for i, label in enumerate(labels):
        vectors[f"bin {label}"] = a & (atoms["bin"] == i).to_numpy()
    counted_values = sorted(int(c) for c in atoms.loc[a, "counted"].unique())
    for c in counted_values:
        vectors[f"counted {c}"] = a & (atoms["counted"] == c).to_numpy()
    for i in range(1, len(LEAD_EDGES)):
        if i != b_idx:
            vectors[cumulative_name(i)] = a & (atoms["bin"] >= i).to_numpy()

    counts = atoms["cases"].to_numpy()
    values = {name: int(counts[v].sum()) for name, v in vectors.items()}
    by_size = sorted(
        (n for n in vectors if n.startswith(("bin ", "counted "))), key=lambda n: -values[n]
    )
    order = ["A", "B", "A_nf", "B_nf", *by_size, *(n for n in vectors if n.startswith("lead"))]
    y30_rows = atoms["counted"].to_numpy(dtype=float)  # the counted cutoffs are the y_30 rows
    published = publish_in_order(
        counts, [(n, vectors[n].astype(float)) for n in order], [y30_rows]
    )
    return CaseCounts(
        values=values,
        published=published,
        lead_labels=labels,
        counted_values=counted_values,
        lead=cases["best_lead_days"],
        lead_nf=cases_nf["best_lead_days"],
    )


@dataclass
class SessionBins:
    labels: list[str]
    counts: np.ndarray
    accounts: np.ndarray
    hidden: np.ndarray
    n_rows: int

    def share(self, i: int) -> float:
        return np.nan if self.hidden[i] else self.counts[i] / self.n_rows


def session_labels(edges: Sequence[int] = SESSION_EDGES) -> list[str]:
    labels = [str(a) if b == a + 1 else f"{a}-{b - 1}" for a, b in pairwise(edges)]
    return [*labels, f"{edges[-1]}+"]


def session_bins(sessions: np.ndarray, player_id: np.ndarray) -> SessionBins:
    """Rows per bin of sessions in the recency window; the bins add up to all rows."""
    codes = pd.factorize(player_id)[0]
    labels = session_labels()
    bins = np.searchsorted(np.asarray(SESSION_EDGES, dtype=float), sessions, side="right") - 1
    if (bins < 0).any() or np.isnan(sessions).any():
        raise ValueError("Every eligible row has at least one session in the recency window")
    n = len(labels)
    cells = CellBuilder(np.bincount(bins, minlength=n), members_by(bins, codes, n))
    for i in range(n):
        cells.add(i, [i])
    system = cells.build([Relation(tuple(range(n)))])
    return SessionBins(labels, system.counts, system.accounts, protect(system), len(sessions))


# --------------------------------------------------------------------------------------------
# Coverage and proxy aggregates
# --------------------------------------------------------------------------------------------


def coverage_table(cols: pd.DataFrame) -> pd.DataFrame:
    """Null-share summary per group and statistic, from the masked null shares."""
    cov = (
        cols.groupby(["group", "stat"])
        .agg(
            columns=("column", "size"),
            withheld=("null_share", lambda s: int(s.isna().sum())),
            mean_null=("null_share", "mean"),
            median_null=("null_share", "median"),
            min_null=("null_share", "min"),
            max_null=("null_share", "max"),
            all_null=("all_null", "sum"),
            constant=("constant", "sum"),
        )
        .reset_index()
    )
    order = cov["group"].map(GROUP_ORDER) * 100 + cov["stat"].map(STAT_ORDER)
    return cov.iloc[np.argsort(order.to_numpy(), kind="stable")]


def window_coverage(cols: pd.DataFrame, windows: Sequence[int]) -> pd.DataFrame:
    """Mean masked null share per group, statistic, and lookback window."""
    sub = cols[cols["window"].isin(windows)]
    table = sub.groupby(["group", "stat", "window"])["null_share"].mean().unstack("window")
    table = table.reindex(columns=list(windows)).reset_index()
    order = table["group"].map(GROUP_ORDER) * 100 + table["stat"].map(STAT_ORDER)
    return table.iloc[np.argsort(order.to_numpy(), kind="stable")]


def heatmap_values(cols: pd.DataFrame, windows: Sequence[int]) -> tuple[list[str], np.ndarray]:
    """Mean masked null share per (group, window) row and statistic column, F0 and F1."""
    labels, values = [], []
    for g in ("f0", "f1"):
        for w in (None, *windows):
            in_w = cols["window"].isna() if w is None else cols["window"] == w
            sub = cols[(cols["group"] == g) & in_w]
            if sub.empty:
                continue
            labels.append(f"{g.upper()} {'no window' if w is None else f'{w}-day'}")
            values.append([sub.loc[sub["stat"] == s, "null_share"].mean() for s in STATISTICS])
    return labels, np.array(values, dtype=float).reshape(len(labels), len(STATISTICS))


@dataclass
class ProxySummary:
    scored: pd.DataFrame
    reps: pd.DataFrame
    not_scored: pd.Series  # columns per reason
    mcols: pd.DataFrame
    mreps: pd.DataFrame

    def top(self, key: str, exclude_flags: bool = False) -> pd.DataFrame:
        frame = self.reps[self.reps["stat"] != FEW_REF] if exclude_flags else self.reps
        frame = frame.assign(a=frame[key].abs()).sort_values("a", ascending=False)
        return frame.head(TOP_N)


def proxy_summary(cols: pd.DataFrame) -> ProxySummary:
    scored = cols[cols[list(PROXY_KEYS)].notna().any(axis=1)]
    reasons = cols.loc[cols["not_scored_reason"] != "", "not_scored_reason"]
    mcols = cols[cols[[f"null_{k}" for k in PROXY_KEYS]].notna().any(axis=1)]
    return ProxySummary(
        scored=scored,
        reps=scored[scored["column"] == scored["dup_representative"]],
        not_scored=reasons.value_counts(),
        mcols=mcols,
        mreps=mcols[mcols["column"] == mcols["null_pattern_representative"]],
    )


def exceed_by_stat(scored: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per statistic: scored columns, median and max `|rho|`, and counts above each threshold."""
    rows = []
    for stat, sub in scored.groupby("stat"):
        a = sub[key].abs()
        row = {
            "Statistic": stat,
            "Scored columns": len(sub),
            "Median abs rho": f"{a.median():.3f}",
        }
        row |= {f"|rho| >= {t}": int((a >= t).sum()) for t in THRESHOLDS}
        rows.append(row | {"Max abs rho": f"{a.max():.3f}"})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.iloc[np.argsort(frame["Statistic"].map(STAT_ORDER).to_numpy(), kind="stable")]


def top_table(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """A "top columns" table for `key`, with the other proxy's correlation alongside."""
    other = next(k for k in PROXY_KEYS if k != key)
    return pd.DataFrame(
        {
            "Column": [f"`{c}`" for c in frame["column"]],
            "Statistic": frame["stat"],
            "rho": frame[key].map(fmt_rho),
            f"rho ({PROXY_NAMES[other]})": frame[other].map(fmt_rho),
            "Identical columns": frame["dup_group_size"] - 1,
            "Non-null rows": frame["n_rows_never_se"].map(
                lambda v: "-" if pd.isna(v) else f"{int(v):,}"
            ),
        }
    )


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------


def figure_weekly(cal: CalendarCounts, path: Path) -> Path:
    """Weekly eligible accounts by SE status (own scales) and `y_30` rows per month."""
    fig, (ax0, ax1, ax2) = plt.subplots(
        3, 1, figsize=(9, 7.2), sharex=True, gridspec_kw={"height_ratios": [3, 2, 2]}
    )
    idx = cal.weeks.tz_localize(None)
    never = cal.week_counts[False].astype(float).mask(cal.week_hidden[False])
    ax0.plot(idx, never.to_numpy(), color=BLUE, lw=1.4)
    ax0.set_ylabel("Accounts per cutoff")
    ax0.set_title("Eligible never-SE accounts per weekly cutoff (gaps: suppressed)")

    se, hidden = cal.week_counts[True], cal.week_hidden[True].to_numpy()
    shown = ~hidden & (se > 0).to_numpy()
    ax1.plot(idx[shown], se[shown].to_numpy(), "o", ms=2.5, color=ORANGE)
    ax1.plot(idx[hidden], np.zeros(int(hidden.sum())), "|", ms=6, color=INK_2)
    ax1.set_ylabel("Accounts per cutoff")
    ax1.set_title("Eligible SE accounts per weekly cutoff (gray ticks: suppressed)")

    mid = cal.months.to_timestamp() + pd.Timedelta(days=14)
    bars = cal.month_counts.where(~cal.month_hidden, 0)
    ax2.bar(mid, bars.to_numpy(), width=24, color=ORANGE)
    month_hidden = cal.month_hidden.to_numpy()
    ax2.plot(mid[month_hidden], np.zeros(int(month_hidden.sum())), "|", ms=6, color=INK_2)
    if cal.last_full is not None:
        last_full = cal.last_full.tz_localize(None)
        ax2.axvline(last_full, color=INK_2, lw=0.8, ls="--")
        ax2.text(
            last_full,
            0.95,
            "last cutoff with 30-day follow-up ",
            transform=ax2.get_xaxis_transform(),  # x in dates, y as a share of the axes
            fontsize=7,
            color=INK_2,
            va="top",
            ha="right",
        )
    ax2.set_ylabel("Rows per month")
    ax2.set_xlabel("Cutoff date (UTC)")
    ax2.set_title("Rows with y_30 = 1, per calendar month of cutoff (gray ticks: suppressed)")
    return save(fig, path)


def figure_nulls(labels: list[str], values: np.ndarray, path: Path) -> Path:
    """Heatmap of the mean (masked) null share by group, window, and statistic."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ).with_extremes(bad=MISSING)
    im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        dark = not np.isnan(v) and v > 0.55  # white text on the darker half of the ramp
        text = "-" if np.isnan(v) else f"{100 * v:.0f}%"
        ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white" if dark else INK)
    ax.set_xticks(range(len(STATISTICS)), STATISTICS)
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    ax.set_title("Mean share of null values per column, Training rows")
    ax.set_xlabel("Statistic")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Mean null share")
    cb.outline.set_visible(False)
    return save(fig, path)


def figure_lead_sessions(
    cases: CaseCounts, bins: SessionBins, recency_days: int, path: Path
) -> Path:
    """Best lead time of catchable cases, and rows per sessions-in-window bin."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    names = [f"bin {label}" for label in cases.lead_labels]
    shown = [n in cases.published for n in names]
    heights = [cases.values[n] if s else 0 for n, s in zip(names, shown)]
    ax1.bar(range(len(names)), heights, color=BLUE, width=0.7)
    for i, n in enumerate(names):
        ax1.text(i, heights[i], cases.text(n), ha="center", va="bottom", fontsize=8, color=INK)
    ax1.set_xticks(range(len(names)), cases.lead_labels)
    ax1.set_xlabel("Best lead time, days before first activation")
    ax1.set_ylabel("Catchable cases (accounts)")
    ax1.set_title(f"Best lead time, {cases.text('A')} catchable cases (A)")
    ax1.grid(axis="x", visible=False)

    heights = np.where(bins.hidden, 0, bins.counts) / 1000
    ax2.bar(range(len(bins.labels)), heights, color=BLUE, width=0.7)
    for i in np.flatnonzero(bins.hidden):
        ax2.text(i, 0, small_label(), ha="center", va="bottom", fontsize=7, color=INK_2)
    ax2.set_xticks(range(len(bins.labels)), bins.labels, rotation=45)
    ax2.set_xlabel(f"Sessions in the {recency_days}-day window")
    ax2.set_ylabel("Eligible rows (thousands)")
    ax2.set_title("Sessions per account-week")
    ax2.grid(axis="x", visible=False)
    return save(fig, path)


def figure_proxy(scored: pd.DataFrame, path: Path) -> Path:
    """Correlation with each proxy by statistic: one dot per column, median tick."""
    cats = ["act", *STATISTICS]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, key in zip(axes, PROXY_KEYS):
        for i, s in enumerate(cats):
            v = scored.loc[scored["stat"] == s, key].dropna().to_numpy()
            if v.size == 0:
                continue
            # Deterministic low-discrepancy jitter (golden-ratio sequence); no seed needed.
            jitter = 0.6 * (np.mod(np.arange(v.size) * 0.6180339887, 1.0) - 0.5)
            ax.scatter(v, i + jitter, s=4, color=BLUE, alpha=0.35, linewidths=0)
            ax.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color=INK, lw=1.4)
        for t in THRESHOLDS:
            color = ORANGE if t == max(THRESHOLDS) else INK_2
            for sign in (-1, 1):
                ax.axvline(sign * t, color=color, lw=0.8, ls="--")
        ax.axvline(0, color=INK_2, lw=0.6)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("Spearman rho on never-SE rows")
        ax.set_title(f"Correlation with {PROXY_NAMES[key]}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(cats)), cats)
    axes[0].set_ylabel("Statistic")
    axes[0].invert_yaxis()
    lines = " and ".join(
        f"{t} ({'orange' if t == max(THRESHOLDS) else 'gray'})" for t in THRESHOLDS
    )
    note = f"One dot per input column; black tick = median. Dashed lines at |rho| = {lines}."
    fig.text(0.01, -0.02, note, fontsize=7, color=INK_2)
    return save(fig, path)


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------------
# Report sections
# --------------------------------------------------------------------------------------------


@dataclass
class ReportData:
    """Everything the report sections render, computed before any text is written."""

    inputs: Inputs
    columns: ColumnResults
    calendar: CalendarCounts
    bursts: Bursts
    cases: CaseCounts
    bins: SessionBins
    proxy: ProxySummary
    figures: dict[str, Path]
    report: Path
    columns_csv: Path
    git: dict  # state of this repo when the run started, before any output was written

    def link(self, path: Path) -> str:
        return relative_link(path, self.report)


def render_intro(md: Markdown, d: ReportData) -> None:
    md.heading("Training cohort and feature coverage", 1)
    md.paragraph(
        f"Descriptive report on the Training weekly snapshot table "
        f"({d.inputs.config['recency_days']}-day recency), for model design and the deck. It "
        "changes no inputs. Generated by `ante/reports/cohort.py`; every number below comes "
        f"from that script. Aggregates only: any cell that covers fewer than {K_MIN} accounts "
        f"is shown as `{small_label()}` or left out, and any other cell that would let such a "
        f"cell be recovered by subtraction is shown as `{SUPPRESSED}`."
    )
    md.paragraph(
        "Label use is limited to positives per week, SE vs non-SE row counts per week, the "
        "lead time of catchable cases (protocol §3.5), and selecting never-SE rows for the "
        "proxy screen. No input column is related to a label (that is the pre-registered "
        "exploratory tests' work)."
    )


def render_provenance(md: Markdown, d: ReportData) -> None:
    meta, inp = d.inputs.meta, d.inputs
    built = meta["provenance"]
    snap_py_sha = built["code"]["sha256"]["snapshots.py"]
    train_match = "matches" if inp.train_sha == LOCKED_TRAIN_SHA256 else "DIFFERS FROM"
    build_git = built["code"]["git"]
    git = d.git
    md.heading("Provenance")
    md.bullets(
        [
            (
                f"Snapshot table: `{display_path(inp.snapshots)}`, sha256 `{inp.train_sha}` "
                f"({train_match} the locked hash)."
            ),
            (
                f"Sidecar: `{display_path(inp.sidecar)}`, built {built['build_finished_utc']} "
                f"from commit `{build_git['commit']}` (dirty: {build_git['dirty']}), "
                f"`snapshots.py` sha256 `{snap_py_sha}`."
            ),
            (
                f"Release inputs: Common manifest sha256 "
                f"`{built['inputs']['common_manifest_sha256']}`, final index "
                f"`{built['inputs']['final_index_sha256']}`."
            ),
            f"Snapshot configuration: `{json.dumps(meta['config'])}`.",
            (
                "Tenure and history counts: Training Common sessions (`start_utc`, "
                "`last_activity_utc`), read through `ante.ml_release.read_common` with checksum "
                "verification."
            ),
            (
                f"Code: ante-research HEAD `{git['commit']}` (uncommitted changes: "
                f"{git['dirty']}). "
                f"Script parameters: disclosure threshold {K_MIN} accounts, minimum {MIN_ROWS} "
                f"non-null rows per correlation, top {TOP_N} per list."
            ),
            "Seeds: none. No step draws random numbers.",
        ]
    )


def render_shape(md: Markdown, d: ReportData) -> None:
    inp, cols = d.inputs, d.columns.cols
    n_feats = len(cols)
    by_group = cols["group"].value_counts()
    n_f32 = int(cols["float32_exact"].sum())
    f32_bad = cols.loc[~cols["float32_exact"]].groupby(["group", "stat"]).size()
    deposit = cols["column"].str.startswith("feat__act__deposit_eur")
    deposit_exact = bool(cols.loc[deposit, "float32_exact"].all())
    others = ", ".join(
        f"{k.replace('_', ' ').title()} {r:,} rows / {a:,} accounts"
        for k, (r, a) in inp.other_partitions.items()
    )
    float_text = (
        f"{n_f32:,} columns survive a float32 round trip exactly; the other "
        f"{n_feats - n_f32:,} would change in at least one value"
        + (f" (by group and statistic: {by_group_stat(f32_bad)})" if len(f32_bad) else "")
        + ". float32 keeps about 7 significant digits"
    )
    if deposit_exact:
        float_text += ", and every `feat__act__deposit_eur_*` column survives it exactly."
    else:
        float_text += (
            ", which matters for exact threshold comparisons such as the EUR 2,000 deposit "
            "rule, so keep `feat__act__deposit_eur_*` in float64 for rules."
        )
    md.heading("1. Table shape, dtypes, and memory (label-free)")
    md.bullets(
        [
            (
                f"Training: {len(inp.base):,} rows, {inp.base['player_id'].nunique():,} accounts, "
                f"{inp.n_columns:,} columns, of which {n_feats:,} are inputs "
                f"({by_group.get('act', 0):,} activity, {by_group.get('f0', 0):,} F0, "
                f"{by_group.get('f1', 0):,} F1)."
            ),
            (
                f"Other partitions (label-free sidecar counts only): {others or 'none found'}. "
                "Internal Test rows still include post-activation weeks; they are removed at the "
                "Internal Test evaluation (protocol §9.2)."
            ),
            (
                f"On disk: {inp.on_disk / 2**20:,.0f} MiB (Parquet, zstd). In memory, the inputs "
                f"take {d.columns.mem64 / 2**30:.2f} GiB as float64 and "
                f"{d.columns.mem64 / 2 / 2**30:.2f} GiB as float32."
            ),
            (
                f"{int(cols['integer_valued'].sum()):,} of {n_feats:,} input columns hold only "
                f"whole numbers. {float_text}"
            ),
        ]
    )
    md.table(inp.dtype_table, "llr")


def year_line(cal: CalendarCounts) -> tuple[str, bool]:
    """SE rows and share per cutoff year, and whether the shown shares fall year on year."""
    items, shares = [], []
    for y in cal.years:
        se, rows = cal.year_se[y], cal.year_rows[y]
        if se is None or rows is None:
            items.append(f"{y} suppressed")
        else:
            share = se / rows if rows else np.nan
            shares.append(share)
            items.append(f"{y} {pct(share)} ({se:,} rows)")
    shares = [s for s in shares if not np.isnan(s)]
    falling = len(shares) >= 2 and all(b < a for a, b in pairwise(shares))
    return ", ".join(items), falling


def render_calendar(md: Markdown, d: ReportData) -> None:
    base, cal, never = d.inputs.base, d.calendar, d.inputs.never
    weekly = base.groupby("cutoff").size()
    se_rows, se_acc = int((~never).sum()), base.loc[~never, "player_id"].nunique()
    never_acc = base.loc[never, "player_id"].nunique()
    years, falling = year_line(cal)
    year_text = f"SE rows as a share of all rows, by cutoff year: {years}."
    if falling:
        year_text += (
            " The share falls from year to year, consistent with SE accounts being sampled "
            "from an earlier period (protocol §2)."
        )
    no_row = PROTOCOL_FIRST_ACTIVATIONS - se_acc
    if no_row >= K_MIN:
        act_text = (
            f"{count_text(se_acc)} of the {PROTOCOL_FIRST_ACTIVATIONS} Training first "
            "activations (protocol §11) have an eligible row before activation; the other "
            f"{no_row:,} have no eligible cutoff before it."
        )
    else:
        act_text = f"{count_text(se_acc)} first activations have an eligible row before it."
    act_text += (
        " Accounts with an SE file suffix but no recorded activation count as never-SE here."
    )

    pos = base[base["y_30"]]
    per_week = pos.groupby("cutoff").size()
    small_weeks = ((per_week > 0) & (per_week < K_MIN)).mean() if len(per_week) else 0.0
    last = "none" if cal.last_full is None else f"{cal.last_full:%Y-%m-%d}"
    pos_text = (
        f"Positives (`y_30` = 1): {count_text(len(pos), pos['player_id'].nunique())} rows from "
        f"{count_text(pos['player_id'].nunique())} accounts, over "
        f"{base.loc[base['followup_complete_30d'], 'cutoff'].nunique()} cutoffs with complete "
        f"30-day follow-up (last: {last}). {len(per_week)} cutoffs have at least one positive"
    )
    if len(per_week):
        pos_text += f"; the most in one week is {count_text(int(per_week.max()))}"
    pos7 = base[base["y_7"]]
    pos_text += f". `y_7` = 1: {count_text(len(pos7), pos7['player_id'].nunique())} rows."
    if small_weeks > 0.5:
        pos_text += (
            f" Most weeks with a positive have fewer than {K_MIN}, so the table and figure use "
            "quarters and months."
        )
    bullets = [
        (
            f"Cutoffs: {weekly.size} weekly cutoffs, the first in "
            f"{weekly.index.min().tz_localize(None).to_period('Q')} and the last on "
            f"{weekly.index.max():%Y-%m-%d}. Rows per cutoff equal accounts per cutoff (checked). "
            f"Median {count_text(int(weekly.median()))}, maximum {count_text(int(weekly.max()))}."
        ),
        (
            f'"SE account" here means an account with a recorded first activation after at least '
            f"one of its eligible cutoffs (`days_to_first_se` not null): {count_text(se_acc)} "
            f"accounts, {count_text(se_rows, se_acc)} rows. Never-SE: {count_text(never_acc)} "
            f"accounts, {count_text(len(base) - se_rows, never_acc)} rows."
        ),
        year_text,
        act_text,
        pos_text,
    ]
    if len(pos) and (~never).any():
        first_pos = pos["cutoff"].min().tz_localize(None).to_period("Q")
        first_se = base.loc[~never, "cutoff"].min().tz_localize(None).to_period("Q")
        if first_se < first_pos:
            bullets.append(
                f"The first positives fall in {first_pos}, although SE accounts have eligible "
                f"rows from {first_se}: those early rows are more than "
                f"{CATCH_WINDOW_DAYS} days before activation."
            )
    md.heading("2. Rows and positives per calendar week")
    md.image("Weekly eligible rows and monthly positives", d.link(d.figures["weekly"]))
    md.bullets(bullets)
    md.table(cal.quarter_table, "l" + "r" * (cal.quarter_table.shape[1] - 1))
    render_bursts(md, d)


def render_bursts(md: Markdown, d: ReportData) -> None:
    spikes = d.bursts.table
    head = (
        f"**Burst weeks.** {len(spikes)} cutoffs with at least {BURST_MIN_ROWS} rows have at "
        f"least {BURST_MIN_RATIO:g} times the rows of the centered {BURST_WINDOW_WEEKS}-week "
        'rolling median ("first eligible" counts accounts whose first eligible cutoff is that '
        "week)."
    )
    if spikes.empty:
        md.paragraph(head)
        return
    if (spikes["new"] < spikes["rows"] / 2).all():
        head += " In every one of them, most accounts are returning accounts, not new ones."
    head += " Under the pooled weekly queue, these weeks set a larger 5% capacity than their neighbors."
    md.paragraph(head)
    md.table(
        pd.DataFrame(
            {
                "Cutoff": [f"{c:%Y-%m-%d}" for c in spikes.index],
                "Rows": [f"{v:,}" for v in spikes["rows"]],
                "x rolling median": [f"{v:.1f}" for v in spikes["ratio"]],
                "First eligible": d.bursts.new_shown.to_numpy(),
                f"Mean sessions in {d.inputs.config['recency_days']} days": [
                    f"{v:.2f}" for v in spikes["sessions"]
                ],
            }
        ),
        "lrrrr",
    )


def render_sessions(md: Markdown, d: ReportData) -> None:
    config, bins = d.inputs.config, d.bins
    ns = pd.Series(d.columns.sessions)
    hsl = pd.Series(d.columns.hours_since)
    recency = config["recency_days"]
    delay = pd.Timedelta(config["closure_delay"])
    delay_h = delay / pd.Timedelta(hours=1)
    one = fmt_share(bins.share(0))
    md.heading("3. Sessions per account-week")
    md.bullets(
        [
            (
                f"`{d.inputs.recency_column}` (sessions in `(c - {recency} days, c - "
                f"{delay_h:g} hour)`; at least 1 by eligibility): median {ns.median():.0f}, mean "
                f"{ns.mean():.1f}, Q1/Q3 {ns.quantile(0.25):.0f}/{ns.quantile(0.75):.0f}, 95th "
                f"percentile {ns.quantile(0.95):.0f}. {one} of rows have exactly one session."
            ),
            (
                f"`feat__act__hours_since_last_session`: median {hsl.median():.1f} h, Q1/Q3 "
                f"{hsl.quantile(0.25):.1f}/{hsl.quantile(0.75):.1f} h (range by construction just "
                f"over {delay_h:g} h to {24 * recency} h)."
            ),
        ]
    )
    md.table(
        pd.DataFrame(
            {
                f"Sessions in {recency} days": bins.labels,
                "Rows": [
                    count_cell(c, h, a) for c, h, a in zip(bins.counts, bins.hidden, bins.accounts)
                ],
                "Share of rows": [fmt_share(bins.share(i)) for i in range(len(bins.labels))],
            }
        ),
        "lrr",
    )
    md.image("Lead time and sessions per account-week", d.link(d.figures["lead"]))


def render_lead(md: Markdown, d: ReportData) -> None:
    c = d.cases
    lead, lead_nf = c.lead, c.lead_nf
    ref = REFERENCE_CATCHABLE
    shown = all(n in c.published for n in ref)
    if shown and all(c.values[n] == v for n, v in ref.items()):
        ref_text = "These match protocol §11 and `docs/power-analysis.md`."
    else:
        ref_text = (
            f"Protocol §11 and `docs/power-analysis.md` state {ref['A']} / {ref['B']} and "
            f"{ref['A_nf']} / {ref['B_nf']}."
        )
    oracle = ", ".join(c.cumulative(i) for i in range(len(LEAD_EDGES)))

    def q(series) -> str:
        # Quartiles of fewer than K_MIN cases would describe individual accounts.
        if len(series) < K_MIN:
            return "n/a" if series.empty else "withheld"
        return " / ".join(f"{series.quantile(p):.1f}" for p in (0.25, 0.5, 0.75)) + " days"

    md.heading("4. Lead time of catchable cases (protocol §3.5)")
    md.bullets(
        [
            f"Catchable (A), with complete {CATCH_WINDOW_DAYS}-day follow-up: **{c.text('A')}** "
            f"cases; catchable {CATCH_MIN_LEAD_DAYS} days ahead (B): **{c.text('B')}**. "
            f"Without the follow-up requirement: {c.text('A_nf')} and {c.text('B_nf')}. "
            + ref_text,
            (
                f"Best lead time (A, with follow-up), Q1 / median / Q3: {q(lead)}. Without "
                f"follow-up: {q(lead_nf)}."
            ),
            (
                "Upper bound on the recall-by-lead-time curve (share of A cases with some counted "
                f"cutoff at least `l` days ahead): {oracle}."
            ),
        ]
    )
    last_width = CATCH_WINDOW_DAYS - LEAD_EDGES[-1]
    step = LEAD_EDGES[1] - LEAD_EDGES[0]
    notes = []
    if last_width != step:
        notes.append(
            f"The last lead bin is {last_width} days wide, so its count is not comparable "
            f"with the {step}-day bins."
        )
    if 1 in c.counted_values:
        notes.append(
            f"{c.text('counted 1')} of the {c.text('A')} catchable cases have only one "
            "counted cutoff, so a method gets one chance to flag them."
        )
    if notes:
        md.paragraph(" ".join(notes))
    md.table(
        pd.DataFrame(
            {
                "Best lead (days)": c.lead_labels,
                "Cases": [c.text(f"bin {label}") for label in c.lead_labels],
            }
        ),
        "lr",
    )
    md.table(
        pd.DataFrame(
            {
                "Counted cutoffs per case": [str(v) for v in c.counted_values],
                "Cases": [c.text(f"counted {v}") for v in c.counted_values],
            }
        ),
        "lr",
    )


def render_coverage(md: Markdown, d: ReportData) -> None:
    cols, groups = d.columns.cols, d.columns.groups
    windows = list(d.inputs.config["lookback_days"])
    cov = coverage_table(cols)
    n_withheld = int(cov["withheld"].sum())
    md.heading("5. Column coverage (label-free)")
    md.image("Null share by statistic", d.link(d.figures["nulls"]))
    note = (
        "Null share is the share of all Training rows on which the column is null, averaged "
        'over the columns in each cell. Nulls mean "not evaluable" (see '
        "`ante.snapshots.feature_layout`)."
    )
    if n_withheld:
        note += (
            f" The null share of {n_withheld} columns is withheld (its null or non-null rows "
            f"cover fewer than {K_MIN} accounts); the summaries leave those columns out."
        )
    md.paragraph(note)
    md.table(
        pd.DataFrame(
            {
                "Group": cov["group"],
                "Statistic": cov["stat"],
                "Columns": cov["columns"],
                "Mean null": cov["mean_null"].map(fmt_share),
                "Median null": cov["median_null"].map(fmt_share),
                "Min null": cov["min_null"].map(fmt_share),
                "Max null": cov["max_null"].map(fmt_share),
                "All-null": cov["all_null"],
                "Constant": cov["constant"],
            }
        ),
        "llrrrrrrr",
    )
    cw = window_coverage(cols, windows)
    table = pd.DataFrame({"Group": cw["group"], "Statistic": cw["stat"]})
    for w in windows:
        table[f"{w}-day"] = cw[w].map(fmt_share)
    md.paragraph("Mean null share by lookback window:")
    md.table(table, "ll" + "r" * len(windows))
    act = cols[cols["group"] == "act"]
    md.paragraph(
        "Activity columns: "
        + ", ".join(
            f"`{c.removeprefix('feat__act__')}` {fmt_share(v)}"
            for c, v in zip(act["column"], act["null_share"])
        )
        + "."
    )
    render_redundancy(md, cols, groups)


def duplicate_summary(cols: pd.DataFrame, groups: list[list[str]]) -> dict:
    """Duplicate counts, with and without all-null columns, and per statistic mix."""
    all_null = set(cols.loc[cols["all_null"], "column"])
    non_null = [g for g in groups if g[0] not in all_null]
    by_stat = Counter()
    for g in non_null:
        by_stat[" + ".join(sorted({parse_column(c)["stat"] for c in g}))] += len(g) - 1
    return {
        "dup_cols": sum(len(g) - 1 for g in groups),
        "in_groups": sum(len(g) for g in groups),
        "dup_non_null": sum(len(g) - 1 for g in non_null),
        "by_stat": by_stat,
        "largest": sorted(non_null, key=len, reverse=True)[:LARGEST_GROUPS],
    }


def render_redundancy(md: Markdown, cols: pd.DataFrame, groups: list[list[str]]) -> None:
    dup = duplicate_summary(cols, groups)
    n_all_null, n_const = int(cols["all_null"].sum()), int(cols["constant"].sum())
    all_null_by = cols[cols["all_null"]].groupby(["group", "stat"]).size()
    const_by = cols[cols["constant"]].groupby(["group", "stat"]).size()
    bullets = [
        f"**All-null on Training: {n_all_null}** columns"
        + (f" ({by_group_stat(all_null_by)})" if n_all_null else "")
        + ".",
        f"**Constant (exactly one distinct non-null value): {n_const}** columns, of which "
        f"{int(cols['constant_no_null'].sum())} have no nulls at all"
        + (f" ({by_group_stat(const_by)})" if n_const else "")
        + ". All-null columns are not counted as constant.",
        (
            f"**Exact duplicates** (equal on every Training row, nulls included): "
            f"{dup['in_groups']:,} columns fall in {len(groups):,} groups of identical columns, "
            "so "
            f"**{dup['dup_cols']:,} columns duplicate an earlier column** and "
            f"{len(cols) - dup['dup_cols']:,} distinct columns remain. Leaving out the all-null "
            f"columns (which are trivially identical): {dup['dup_non_null']:,} duplicates."
        ),
    ]
    if dup["by_stat"]:
        bullets.append(
            "Duplicates by statistic(s) in the group: "
            + ", ".join(f"{k} {v:,}" for k, v in dup["by_stat"].most_common())
            + "."
        )
        bullets.append(
            "Largest groups (first column, group size): "
            + "; ".join(f"`{g[0]}` ({len(g)})" for g in dup["largest"])
            + "."
        )
    md.heading("All-null, constant, and duplicate columns", 3)
    md.bullets(bullets)
    md.paragraph(
        "Duplicates and constants are not removed here. LightGBM is unaffected apart from "
        "cost; for logistic regression with L2, identical columns share their weight, which "
        "is harmless but wasteful. Any pruning is a separate decision."
    )


def exceedance_table(p: ProxySummary) -> pd.DataFrame:
    no_flags = p.scored[p.scored["stat"] != FEW_REF]
    reps_no_flags = p.reps[p.reps["stat"] != FEW_REF]
    sets = {
        "rho_cutoff": [
            ("all scored columns", p.scored),
            ("distinct columns (duplicates collapsed)", p.reps),
            (f"distinct, without `{FEW_REF}`", reps_no_flags),
        ],
        "rho_tenure": [
            ("all scored columns", p.scored),
            ("distinct columns (duplicates collapsed)", p.reps),
            (f"all scored, without `{FEW_REF}`", no_flags),
            (f"distinct, without `{FEW_REF}`", reps_no_flags),
        ],
    }
    rows = []
    for key, items in sets.items():
        for label, frame in items:
            counts = exceed(frame, key)
            row = {"Proxy": PROXY_NAMES[key].capitalize(), "Set": label}
            rows.append(row | {f"|rho| >= {t}": counts[t] for t in THRESHOLDS})
    return pd.DataFrame(rows)


def render_proxy(md: Markdown, d: ReportData) -> None:
    p, res, inp = d.proxy, d.columns, d.inputs
    n_feats = len(res.cols)
    never = inp.never
    n_never_rows = int(never.sum())
    n_never_acc = inp.base.loc[never, "player_id"].nunique()
    relation = (
        ", so the two screens measure nearly unrelated things"
        if abs(res.proxy_corr) < WEAK_RHO
        else ""
    )
    reasons = "; ".join(f"{r}: {n}" for r, n in p.not_scored.items()) or "none"
    md.heading("6. Calendar and tenure proxy screen (never-SE rows)")
    md.paragraph(
        "Spearman correlation of each input with (a) the cutoff date and (b) tenure (days "
        "from the account's first recorded session start to the cutoff), on the "
        f"{count_text(n_never_rows, n_never_acc)} rows of the {count_text(n_never_acc)} "
        "never-SE accounts. Pairwise-complete rows, average ranks for ties, at least "
        f"{MIN_ROWS} non-null rows. Rows of one account are not independent, so these are "
        "descriptive only. Tenure is used only for this screen and is not an input. It is "
        "measured from the first session in the release, so accounts whose history starts "
        "before the release window are left-truncated."
    )
    md.bullets(
        [
            (
                f"On these rows, tenure and cutoff date themselves correlate at rho = "
                f"{fmt_rho(res.proxy_corr)}{relation}."
            ),
            (
                f"Scored columns: {len(p.scored):,} of {n_feats:,} ({n_feats - len(p.scored):,} "
                f"not scored; {reasons}); {len(p.reps):,} after collapsing exact duplicates."
            ),
            (
                "rho with cutoff date, 5th / 25th / 50th / 75th / 95th percentile: "
                f"{quantiles(p.scored['rho_cutoff'])}."
            ),
            f"rho with tenure, same percentiles: {quantiles(p.scored['rho_tenure'])}.",
        ]
    )
    md.table(exceedance_table(p), "ll" + "r" * len(THRESHOLDS))
    md.image("Proxy screen by statistic", d.link(d.figures["proxy"]))
    align = "lrr" + "r" * len(THRESHOLDS) + "r"
    for key in PROXY_KEYS:
        md.paragraph(f"By statistic, {PROXY_NAMES[key]}:")
        by_stat = exceed_by_stat(p.scored, key)
        if by_stat.empty:
            md.paragraph("No scored columns.")
        else:
            md.table(by_stat, align)
    act = res.cols[res.cols["group"] == "act"]
    md.heading("Activity columns", 3)
    md.table(
        pd.DataFrame(
            {
                "Column": [f"`{c}`" for c in act["column"]],
                "rho (cutoff)": act["rho_cutoff"].map(fmt_rho),
                "rho (tenure)": act["rho_tenure"].map(fmt_rho),
            }
        ),
        "lrr",
    )
    render_few_ref(md, d)
    render_top_lists(md, d)
    render_missingness(md, d)
    md.paragraph(
        "The full per-column profile (group, statistic, window, null share, all-null, "
        "constant, duplicate group, float32 exactness, and both correlations) is in "
        f"`{d.link(d.columns_csv)}`."
    )


def render_few_ref(md: Markdown, d: ReportData) -> None:
    res, p = d.columns, d.proxy
    min_ref = d.inputs.config["min_reference_sessions"]
    fc = res.few_check
    few_rho = p.scored[p.scored["stat"] == FEW_REF]
    md.heading(f"Structural tenure proxies: `{FEW_REF}`", 3)
    md.paragraph(
        f"`{FEW_REF}_<L>d` is 1 when fewer than {min_ref} non-null reference values of the "
        "feature come from sessions that ended at or before `c - L days`. For a feature "
        'that is defined in every session, that is "the account had fewer than '
        f'{min_ref} sessions before `c - L days`", a thresholded history length. The check '
        "against Common sessions:"
    )
    md.table(
        pd.DataFrame(
            {
                "Window": [f"{w}-day" for w in fc["window"]],
                f"Always-defined `{FEW_REF}` columns": fc["always_defined_columns"],
                f"Equal to `sessions ended by c - L < {min_ref}`": fc["equal_to_indicator"],
                "Rows flagged": fc["share_rows_flagged"].map(fmt_share),
            }
        ),
        "lrrr",
    )
    bullets = []
    if len(few_rho):
        t = few_rho["rho_tenure"]
        bullets.append(
            f"Across all {len(few_rho)} scored `{FEW_REF}` columns, rho with tenure has median "
            f"{fmt_rho(t.median())} (range {fmt_rho(t.min())} to {fmt_rho(t.max())}); with "
            f"cutoff date, median {fmt_rho(few_rho['rho_cutoff'].median())}."
        )
    bullets.append(
        "For reference, the capped history count itself (sessions ended by `c - L`, capped "
        "at the most reference sessions a `chg` value uses) correlates with the proxies as "
        "follows: "
        + "; ".join(
            f"{r.column}: cutoff {fmt_rho(r.rho_cutoff)}, tenure {fmt_rho(r.rho_tenure)}"
            for r in res.hist_ref.itertuples()
        )
        + "."
    )
    chg = res.chg_null
    if chg["pairs"]:
        always = chg["null_when_flagged"] == chg["pairs"]
        lead = (
            f"In all {chg['pairs']:,}"
            if always
            else f"In {chg['null_when_flagged']:,} of {chg['pairs']:,}"
        )
        bullets.append(
            f"{lead} (`chg`, `{FEW_REF}`) column pairs, `chg` is null wherever the flag is 1, "
            "so the `chg` null pattern carries the flag. LightGBM routes nulls natively and "
            "logistic regression gets missing-value indicators."
        )
    md.bullets(bullets)


def render_top_lists(md: Markdown, d: ReportData) -> None:
    p = d.proxy
    align = "llrrrr"
    md.heading("Top columns by |rho| with tenure", 3)
    md.paragraph(
        'Exact duplicates are collapsed to the first column of their group; "Identical '
        'columns" counts the others.'
    )
    md.table(top_table(p.top("rho_tenure"), "rho_tenure"), align)
    md.paragraph(f"Same, without `{FEW_REF}` columns:")
    md.table(top_table(p.top("rho_tenure", exclude_flags=True), "rho_tenure"), align)
    md.heading("Top columns by |rho| with cutoff date", 3)
    top_cutoff = p.top("rho_cutoff")
    md.table(top_table(top_cutoff, "rho_cutoff"), align)
    if (top_cutoff["stat"] == FEW_REF).any():
        md.paragraph(f"Same, without `{FEW_REF}` columns:")
        md.table(top_table(p.top("rho_cutoff", exclude_flags=True), "rho_cutoff"), align)
    else:
        md.paragraph(
            f"No `{FEW_REF}` column is in this list, so the version without them is the same."
        )


def missingness_rows(p: ProxySummary) -> pd.DataFrame:
    rows = []
    for label, frame in (
        ("columns", p.mcols),
        ("distinct null patterns", p.mreps),
        ("columns, `chg` only", p.mcols[p.mcols["stat"] == "chg"]),
        ("columns, not `chg`", p.mcols[p.mcols["stat"] != "chg"]),
    ):
        row = {"Set": label, "Count": len(frame)}
        for key in ("rho_tenure", "rho_cutoff"):
            counts = exceed(frame, f"null_{key}")
            name = PROXY_NAMES[key].split()[0].capitalize()
            row |= {f"{name} |rho| >= {t}": counts[t] for t in THRESHOLDS}
        rows.append(row)
    return pd.DataFrame(rows)


def render_missingness(md: Markdown, d: ReportData) -> None:
    p = d.proxy
    n_never = int(d.inputs.never.sum())
    lo, hi = PARTIAL_NULL_RANGE
    stats = p.mcols.groupby("null_pattern_representative")["stat"].agg(
        lambda s: " + ".join(sorted(set(s)))
    )
    top = p.mreps.assign(a=p.mreps["null_rho_tenure"].abs()).sort_values("a", ascending=False)
    top = top.head(TOP_NULL_PATTERNS)
    md.heading("Missingness as a proxy", 3)
    md.paragraph(
        "Logistic regression gets missing-value indicators and LightGBM routes nulls, so a "
        "column's null pattern is also an input in effect. Same screen on the null indicator "
        f"of every column that is null on {pct(lo)} to {pct(hi)} of never-SE rows "
        f"({len(p.mcols):,} columns, {len(p.mreps):,} distinct null patterns)."
    )
    md.table(missingness_rows(p), "lr" + "r" * 2 * len(THRESHOLDS))
    md.paragraph(f"Top {TOP_NULL_PATTERNS} distinct null patterns by |rho| with tenure:")
    md.table(
        pd.DataFrame(
            {
                "Representative column": [f"`{c}`" for c in top["column"]],
                "Columns with this null pattern": top["null_pattern_group_size"].astype(int),
                "Statistics": top["column"].map(stats),
                "Null share (never-SE)": [
                    fmt_share(1 - n / n_never if n_never else np.nan)
                    for n in top["n_rows_never_se"]
                ],
                "rho (tenure)": top["null_rho_tenure"].map(fmt_rho),
                "rho (cutoff)": top["null_rho_cutoff"].map(fmt_rho),
            }
        ),
        "lrlrrr",
    )


def finding_tenure_flags(d: ReportData) -> str:
    p, res = d.proxy, d.columns
    hi = max(THRESHOLDS)
    min_ref = d.inputs.config["min_reference_sessions"]
    top_reps = p.reps[p.reps["rho_tenure"].abs() >= hi]
    stats = Counter(top_reps["stat"])
    text = (
        f"**Structural tenure proxy: `{FEW_REF}`.** {len(top_reps)} distinct columns reach "
        f"|rho| >= {hi} with tenure ({exceed(p.scored, 'rho_tenure')[hi]} columns before "
        "collapsing duplicates)"
    )
    if stats and set(stats) == {FEW_REF}:
        text += f", and all of them are `{FEW_REF}` flags."
    elif stats:
        text += f"; by statistic: {', '.join(f'{s} {n}' for s, n in stats.most_common())}."
    else:
        text += "."
    fc = res.few_check
    checked = int(fc["always_defined_columns"].sum())
    equal = int(fc["equal_to_indicator"].sum())
    if checked:
        rule = f'"fewer than {min_ref} sessions ended at or before `c - L days`"'
        if equal == checked:
            text += (
                f" For always-defined features the flag is exactly {rule} (checked against "
                f"Common sessions for all {checked} such columns), i.e., a thresholded "
                "history length."
            )
        else:
            text += (
                f" For always-defined features the flag equals {rule} in only {equal} of "
                f"{checked} such columns (checked against Common sessions)."
            )
    n_flags = int((res.cols["stat"] == FEW_REF).sum())
    non_null = duplicate_summary(res.cols, res.groups)["largest"]
    text += f" The inputs hold {n_flags} `{FEW_REF}` columns"
    if non_null:
        text += f" (the largest identical non-null group has {len(non_null[0])} columns)"
    chg_m = p.mcols[p.mcols["stat"] == "chg"]
    n_chg = exceed(chg_m, "null_rho_tenure")[hi]
    text += (
        f". The `chg` null pattern: {n_chg} of {len(chg_m)} partly null `chg` columns have a "
        f"null indicator with |rho| >= {hi} with tenure. Protocol §4 allows an input that "
        "carries history length only if the method's document discloses it; the tenure "
        "bands and the negative control (§8) test its effect. Options: keep the flags and rely "
        "on those checks, or drop them as a recorded change to the locked protocol."
    )
    if n_chg:
        text += " Dropping the flags alone would not remove the signal while `chg` nulls remain."
    return text


def finding_calendar(d: ReportData) -> str:
    p = d.proxy
    lo = THRESHOLDS[0]
    n = exceed(p.reps, "rho_cutoff")[lo]
    if p.reps["rho_cutoff"].notna().sum() == 0:
        return "**Calendar proxies.** No column could be scored against the cutoff date."
    top = p.top("rho_cutoff").head(TOP_LISTED)
    listed = "; ".join(f"`{r.column}` {fmt_rho(r.rho_cutoff)}" for r in top.itertuples())
    if n == 0:
        return (
            f"**No calendar proxy above the thresholds.** No input reaches |rho| >= {lo} with "
            f"the cutoff date. The strongest distinct columns: {listed}. These are what a "
            "model could use to tell later cutoffs apart."
        )
    return (
        f"**Calendar proxies.** {n} distinct columns reach |rho| >= {lo} with the cutoff "
        f"date. The strongest: {listed}."
    )


def finding_behavior(d: ReportData) -> str:
    p = d.proxy
    lo, hi = THRESHOLDS
    reps = p.reps[p.reps["stat"] != FEW_REF]
    counts = exceed(reps, "rho_tenure")
    act = p.scored[p.scored["stat"] == "act"]
    n_act = int((d.columns.cols["group"] == "act").sum())
    above = reps[reps["rho_tenure"].abs() >= lo]
    text = (
        f"**Other inputs with tenure correlation.** Without `{FEW_REF}`, {counts[lo]} distinct "
        f"columns reach |rho| >= {lo} with tenure and {counts[hi]} reach {hi}"
    )
    if len(reps) and reps["rho_tenure"].notna().any():
        top = reps.loc[reps["rho_tenure"].abs().idxmax()]
        text += f" (largest: `{top['column']}`, {fmt_rho(top['rho_tenure'])})"
    text += f". {exceed(act, 'rho_tenure')[lo]} of the {n_act} activity columns are among them."
    if len(above):
        neg = int((above["rho_tenure"] < 0).sum())
        text += (
            f" {neg} of the {len(above)} have negative rho, i.e., larger values at shorter "
            "tenure. Such columns let a model partly infer tenure."
        )
    return text


def finding_redundancy(d: ReportData) -> str:
    cols = d.columns.cols
    dup = duplicate_summary(cols, d.columns.groups)
    common = ", ".join(f"{k} {v:,}" for k, v in dup["by_stat"].most_common(TOP_LISTED))
    text = (
        f"**Column redundancy.** {int(cols['all_null'].sum())} all-null and "
        f"{int(cols['constant'].sum())} constant columns on Training, and "
        f"{dup['dup_cols']:,} columns that exactly duplicate another, so only "
        f"{len(cols) - dup['dup_cols']:,} of {len(cols):,} inputs are distinct."
    )
    if common:
        text += f" The most duplicates by statistic(s): {common}."
    return text


def finding_sparse(d: ReportData) -> str:
    fc, config = d.columns.few_check, d.inputs.config
    recency = config["recency_days"]
    row = fc[fc["window"] == recency]
    row = (row if len(row) else fc.sort_values("window")).iloc[0]
    w = int(row["window"])
    chg = d.columns.cols
    chg_null = chg.loc[(chg["stat"] == "chg") & (chg["window"] == w), "null_share"].mean()
    text = (
        f"**Sparse histories.** {fmt_share(row['share_rows_flagged'])} of rows have fewer than "
        f"{config['min_reference_sessions']} sessions before `c - {w} days`"
    )
    if not pd.isna(chg_null):
        most = ", so the `chg` columns are null on most rows" if chg_null > 0.5 else ""
        text += f"{most} (mean `chg` null share in that window: {pct(chg_null)})"
    return text + (
        f". {fmt_share(d.bins.share(0))} of eligible rows have a single session in the "
        f"{recency}-day window."
    )


def finding_bursts(d: ReportData) -> str:
    spikes = d.bursts.table
    if spikes.empty:
        return "**Burst weeks.** None (section 2)."
    lo, hi = spikes["ratio"].min(), spikes["ratio"].max()
    return (
        f"**Burst weeks.** {len(spikes)} cutoffs carry {lo:.1f} to {hi:.1f} times the "
        f"rolling median of eligible accounts (section 2). They change the pooled 5% capacity "
        "from week to week."
    )


def finding_reproduction(d: ReportData) -> str:
    c, ref = d.cases, REFERENCE_CATCHABLE
    if all(n in c.published for n in ref):
        same = all(c.values[n] == v for n, v in ref.items())
        got = f"{c.text('A')} / {c.text('B')}, and {c.text('A_nf')} / {c.text('B_nf')}"
        counts = (
            f"Catchable counts ({got} without follow-up) "
            + ("match" if same else "differ from")
            + f" the references ({ref['A']} / {ref['B']}, and {ref['A_nf']} / {ref['B_nf']})."
        )
    else:
        counts = "Some catchable counts are suppressed, so they are not compared here."
    sha = d.inputs.train_sha == LOCKED_TRAIN_SHA256
    table = "matches" if sha else "DIFFERS FROM"
    return f"**Reproduction.** {counts} The snapshot table hash {table} the locked hash."


def render_findings(md: Markdown, d: ReportData) -> None:
    md.heading("7. Findings")
    md.paragraph("Descriptive only. No input was changed; any action is a separate decision.")
    items = [
        finding_tenure_flags(d),
        finding_calendar(d),
        finding_behavior(d),
        finding_redundancy(d),
        finding_sparse(d),
        finding_bursts(d),
        finding_reproduction(d),
    ]
    md.raw("\n".join(f"{i}. {text}" for i, text in enumerate(items, 1)))


def render_report(d: ReportData) -> str:
    md = Markdown()
    for section in (
        render_intro,
        render_provenance,
        render_shape,
        render_calendar,
        render_sessions,
        render_lead,
        render_coverage,
        render_proxy,
        render_findings,
    ):
        section(md, d)
    return md.text()


# --------------------------------------------------------------------------------------------
# Command
# --------------------------------------------------------------------------------------------


@app.command()
def main(
    snapshots: Annotated[
        Path, typer.Option(help="Training snapshot table; its sidecar is the .json beside it.")
    ] = PROCESSED_DATA_DIR / "snapshots_train_r7d.parquet",
    report: Annotated[Path, typer.Option(help="Markdown report to write.")] = REPORTS_DIR
    / "training-cohort.md",
    columns_csv: Annotated[
        Path, typer.Option(help="Per-column profile and proxy correlations (CSV).")
    ] = REPORTS_DIR / "training-cohort-columns.csv",
    figures_dir: Annotated[Path, typer.Option(help="Folder for the four figures.")] = FIGURES_DIR,
):
    """Write the Training cohort report, the per-column CSV, and four figures.

    Reads the Training snapshot table and its sidecar, and the Training Common sessions for
    tenure and history counts. Every output holds aggregates only, under disclosure control.
    """
    # Read before writing anything, so the run's own outputs don't count as uncommitted changes.
    git = git_state(PROJ_ROOT)
    style()
    inputs = load_inputs(snapshots)
    x = load_features(snapshots, inputs.feats)
    columns = analyze_columns(x, inputs)
    del x

    csv = columns.cols.drop(columns="not_scored_reason")
    columns_csv.parent.mkdir(parents=True, exist_ok=True)
    csv.to_csv(columns_csv, index=False, float_format="%.6g")

    base = inputs.base
    bursts = burst_weeks(base, columns.sessions)
    calendar = calendar_counts(base, pd.DatetimeIndex(bursts.table.index))
    cases = case_counts(base)
    bins = session_bins(columns.sessions, base["player_id"].to_numpy())
    proxy = proxy_summary(columns.cols)
    windows = list(inputs.config["lookback_days"])

    figures = {
        "weekly": figure_weekly(calendar, figures_dir / "cohort-rows-per-week.png"),
        "nulls": figure_nulls(
            *heatmap_values(columns.cols, windows), figures_dir / "cohort-null-share.png"
        ),
        "lead": figure_lead_sessions(
            cases,
            bins,
            inputs.config["recency_days"],
            figures_dir / "cohort-lead-and-sessions.png",
        ),
        "proxy": figure_proxy(proxy.scored, figures_dir / "cohort-proxy-screen.png"),
    }
    data = ReportData(
        inputs=inputs,
        columns=columns,
        calendar=calendar,
        bursts=bursts,
        cases=cases,
        bins=bins,
        proxy=proxy,
        figures=figures,
        report=report,
        columns_csv=columns_csv,
        git=git,
    )
    write_public_text(report, render_report(data))
    logger.success(f"Wrote {report}, {columns_csv}, and {len(figures)} figures")


if __name__ == "__main__":
    app()
