"""Account snapshots for early warning of a first recorded self-exclusion.

One row per (player_id, cutoff `c`). The parameters are the fields of `SnapshotConfig`. All times
are specified in UTC.

Columns
-------
- Identifiers: `player_id`, `cutoff`, and `net_id`.
- Follow-up flags: `followup_complete_<h>d` per horizon `h`.
- Labels (labeled partitions only): `days_to_first_se` and `y_<h>` per horizon.
- Features: every name starts with `feat__`; `feature_columns()` lists them and
  `feature_layout()` describes them.

Rows
----
- Cutoffs fall at 00:00 every Monday (`cadence="weekly"`, default) or every day
  (`cadence="daily"`), up to the last one with `c + min(horizon_days) <= data_end`.
- A session is *available* at `c` when it ended (`end_utc`, the release's `last_activity_utc`)
  strictly before `c - closure_delay`. The session builder closes a session only after a gap of
  more than 60 minutes, so one ending exactly at `c - 1h` is not yet known to be closed.
- Recency eligibility: at least one available session ended in `(c - recency_days, c - delay)`.
- Risk set (Training and Validation): no recorded activation at or before `c`.

Features
--------
- A lookback window of `w` days holds the available sessions that ended in
  `(c - w days, c - delay)`.
- The change feature `chg` is the window mean minus a reference median: the median of the most
  recent `reference_sessions` non-null values among sessions that ended at or before `c - w days`.
- With fewer than `min_reference_sessions` such values, `chg` is null and `chg_few_ref` is 1.

Note that `chg_few_ref` encodes history length. For an always-defined (non-nullable) feature it
is 1 exactly when fewer than `min_reference_sessions` sessions ended at or before `c - w days`.
In the 7-day recency tables, every window holds a session, so the nulls in `chg` say the same.
A method that uses these columns must disclose this (`docs/prediction-protocol.md`, section 4,
"History length").

Labels
------
- `followup_complete_<h>d` is true when `c + h days <= data_end`.
- `y_<h>` is 1 when the first activation falls in `(c, c + h days]`, else 0, and null when
  follow-up is incomplete.
- `days_to_first_se` is measured from `c`.
- Later activations are never targets, because every row after the first one leaves the risk set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Annotated
import warnings

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import typer

from ante.config import PROCESSED_DATA_DIR

FEATURE_PREFIX = "feat__"
ID_COLUMNS = ("player_id", "cutoff", "net_id")

# Substrings that must never appear in a feature column name.
FORBIDDEN_FEATURE_TOKENS = (
    "net_id",
    "project",
    "currency",
    "source_package",
    "cutoff",
    "calendar",
    "date",
    "tenure",
    "account_age",
    "first_seen",
    "since_first",
    "has_baseline",
    "ordinal",
    "player_id",
)

# Exclusive end of the supplied histories: data runs through 31 October 2026 23:59:59 UTC.
DATA_END = pd.Timestamp("2026-11-01T00:00:00Z")
CLOSURE_DELAY = pd.Timedelta(hours=1)

# Exact per-window sums of session-level activity. The session frame must carry these integer
# columns: total eligible rounds (REAL, BONUS, and MIXED) and deposits in EUR cents.
ROUND_COUNT_COLUMN = "round_count"
DEPOSIT_CENTS_COLUMN = "deposit_cents"

# Cutoff cadences: pandas frequency of the cutoff instants (all at 00:00 UTC).
CADENCES = {"weekly": "W-MON", "daily": "D"}

# The weekly Training snapshot table that we lock against.
LOCKED_TRAIN_SHA256 = "ab086f69df8d5cb57dade1e69a61c3fdd38c03c3077f5bc1edf7cf68a636e220"

NS_PER_DAY = 86_400 * 10**9
NS_PER_HOUR = 3_600 * 10**9
# Sentinel first-activation time for players without a recorded activation.
_NEVER_NS = np.iinfo("int64").max


@dataclass(frozen=True)
class SnapshotConfig:
    """Snapshot parameters. The defaults build the primary weekly tables."""

    # A key of `CADENCES`.
    cadence: str = "weekly"
    closure_delay: pd.Timedelta = CLOSURE_DELAY
    recency_days: int = 7
    lookback_days: tuple[int, ...] = (7, 14, 30)
    horizon_days: tuple[int, ...] = (7, 14, 30)
    data_end: pd.Timestamp = DATA_END
    f0_representation: str | None = "F0/session-aggregates-v1"
    f1_representation: str | None = "F1/session-behavior-game-aware-v1"
    # Conditional (nullable) F1 features, e.g., loss-to-deposit times, with their support counts.
    include_f1_conditional: bool = True
    # The change reference is the median of at most `reference_sessions` recent non-null values;
    # with fewer than `min_reference_sessions` of them, the change is null and flagged.
    reference_sessions: int = 20
    min_reference_sessions: int = 5

    def __post_init__(self):
        if self.cadence not in CADENCES:
            raise ValueError(f"cadence must be one of {sorted(CADENCES)}")
        if self.closure_delay < pd.Timedelta(0):
            raise ValueError("closure_delay must be non-negative")
        if not self.lookback_days or not self.horizon_days:
            raise ValueError("lookback_days and horizon_days must not be empty")
        if self.recency_days < 1 or min(self.lookback_days) < 1 or min(self.horizon_days) < 1:
            raise ValueError("Day counts must be positive")
        if not 1 <= self.min_reference_sessions <= self.reference_sessions:
            raise ValueError("Need 1 <= min_reference_sessions <= reference_sessions")
        if self.data_end.tzinfo is None:
            raise ValueError("data_end must be timezone-aware UTC")

    def to_dict(self) -> dict:
        """JSON-serializable form of the config."""
        out = asdict(self)
        out["closure_delay"] = str(self.closure_delay)
        out["data_end"] = self.data_end.isoformat()
        return out

    def label_columns(self) -> list[str]:
        return ["days_to_first_se", *[f"y_{h}" for h in self.horizon_days]]

    def followup_columns(self) -> list[str]:
        return [f"followup_complete_{h}d" for h in self.horizon_days]


# --------------------------------------------------------------------------------------------
# Cutoffs, eligibility, and labels
# --------------------------------------------------------------------------------------------


def cutoff_grid(
    first_session_end: pd.Timestamp, config: SnapshotConfig, *, full: bool = False
) -> pd.DatetimeIndex:
    """00:00 UTC cutoffs at the configured cadence, from the first one that can see a session.

    With `full=False` the grid stops at the last cutoff that has complete follow-up for the
    shortest horizon; with `full=True` it runs to the last cutoff at or before `data_end`.
    """
    start = (first_session_end + config.closure_delay).ceil("D")
    end = config.data_end
    if not full:
        end = end - pd.Timedelta(days=min(config.horizon_days))
    return pd.date_range(start, end, freq=CADENCES[config.cadence], tz="UTC")


def _ns(values) -> np.ndarray:
    """Timestamps as int64 nanoseconds since the epoch."""
    return pd.DatetimeIndex(values).as_unit("ns").asi8


def first_activations(activations: pd.DataFrame | None) -> pd.Series:
    """Earliest recorded activation time per player (int64 ns), whatever its ordinal."""
    if activations is None or activations.empty:
        return pd.Series(dtype="int64")
    times = pd.Series(_ns(activations["recorded_utc"]), index=activations["player_id"].values)
    return times.groupby(level=0).min()


def recency_candidates(
    sessions: pd.DataFrame, cutoffs: pd.DatetimeIndex, config: SnapshotConfig
) -> pd.DataFrame:
    """(player_id, cutoff) pairs with at least one available session in the recency window."""
    cut = _ns(cutoffs)
    delay = config.closure_delay.value
    recency = config.recency_days * NS_PER_DAY

    players, cut_idx = [], []
    for pid, ends in sessions.groupby("player_id", sort=True)["end_utc"]:
        e = np.sort(_ns(ends))
        # Per cutoff, sessions [j, k) ended in (c - recency, c - delay).
        k = np.searchsorted(e, cut - delay, side="left")
        j = np.searchsorted(e, cut - recency, side="right")
        hit = np.flatnonzero(k > j)
        players.extend([pid] * hit.size)
        cut_idx.append(hit)

    idx = np.concatenate(cut_idx) if cut_idx else np.array([], dtype=int)
    return pd.DataFrame({"player_id": players, "cutoff": cutoffs[idx]})


def _first_se_ns(rows: pd.DataFrame, first_se: pd.Series) -> np.ndarray:
    """First activation per row as int64 ns, with `_NEVER_NS` when none is recorded."""
    mapped = rows["player_id"].map(first_se.astype("Int64")).astype("Int64")
    return mapped.fillna(_NEVER_NS).to_numpy(dtype="int64")


def at_risk(rows: pd.DataFrame, first_se: pd.Series) -> np.ndarray:
    """True when the account has no recorded activation at or before the cutoff."""
    return _first_se_ns(rows, first_se) > _ns(rows["cutoff"])


def followup_flags(rows: pd.DataFrame, config: SnapshotConfig) -> pd.DataFrame:
    """Per horizon, whether the data covers the full follow-up `(c, c + h days]`."""
    cut = _ns(rows["cutoff"])
    end = config.data_end.value
    return pd.DataFrame(
        {f"followup_complete_{h}d": cut + h * NS_PER_DAY <= end for h in config.horizon_days},
        index=rows.index,
    )


def labels(rows: pd.DataFrame, first_se: pd.Series, config: SnapshotConfig) -> pd.DataFrame:
    """Time to first activation and binary targets per horizon (null without full follow-up)."""
    a1 = _first_se_ns(rows, first_se)
    cut = _ns(rows["cutoff"])
    if np.any(a1 <= cut):
        raise ValueError("Rows at or after the first activation must be removed before labels")

    never = a1 == _NEVER_NS
    out = {"days_to_first_se": np.where(never, np.nan, (a1 - cut) / NS_PER_DAY)}
    flags = followup_flags(rows, config)
    for h in config.horizon_days:
        # `a1 > cut` holds for every row (checked above).
        y = pd.array((a1 <= cut + h * NS_PER_DAY).astype("int8"), dtype="Int8")
        y[~flags[f"followup_complete_{h}d"].to_numpy()] = pd.NA
        out[f"y_{h}"] = y
    return pd.DataFrame(out, index=rows.index)


# --------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------

# Per base feature and window: mean, max, chg, chg_few_ref, and ndef (kept for nullable only).
_STATS_PER_WINDOW = 5


def feature_layout(base_features: dict[str, bool], config: SnapshotConfig) -> list[str]:
    """Output feature names for base session features `{name: nullable}`.

    Per base feature: `last` (latest available session), and per lookback window `mean`, `max`,
    `chg` (window mean minus the median of the reference values, see the module docstring),
    `chg_few_ref` (1 when fewer than `min_reference_sessions` reference values exist, which
    also makes `chg` null), and, for nullable (conditional) features, `ndef` (sessions in the
    window with a defined value). Activity columns per window: session count, and exact sums
    of rounds and of EUR deposits (cents, then divided by 100) over the window's sessions.

    A null means that a statistic cannot be evaluated at the cutoff, not that it is zero: `last`
    is null when the feature is undefined in the latest available session; `mean`, `max`, and
    `chg` when no session in the window has a value; and `chg` also when `chg_few_ref` is 1.
    The activity columns, `chg_few_ref`, and `ndef` are never null.
    """
    names = [f"{FEATURE_PREFIX}act__hours_since_last_session"]
    for w in config.lookback_days:
        names += [
            f"{FEATURE_PREFIX}act__n_sessions_{w}d",
            f"{FEATURE_PREFIX}act__n_rounds_{w}d",
            f"{FEATURE_PREFIX}act__deposit_eur_{w}d",
        ]
    for base, nullable in base_features.items():
        names.append(f"{FEATURE_PREFIX}{base}__last")
        for w in config.lookback_days:
            names += [
                f"{FEATURE_PREFIX}{base}__{s}_{w}d" for s in ("mean", "max", "chg", "chg_few_ref")
            ]
            if nullable:
                names.append(f"{FEATURE_PREFIX}{base}__ndef_{w}d")
    check_feature_names(names)
    return names


def check_feature_names(names) -> None:
    """Raise when a name lacks the feature prefix or contains a forbidden token."""
    for name in names:
        lowered = name.lower()
        bad = [t for t in FORBIDDEN_FEATURE_TOKENS if t in lowered]
        if bad or not name.startswith(FEATURE_PREFIX):
            raise ValueError(f"Forbidden or unprefixed feature column {name!r}: {bad}")


def _quiet_columnwise(reduce, block: np.ndarray) -> np.ndarray:
    """Apply a NaN-aware reducer per column, silencing all-NaN column warnings (result NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return reduce(block, axis=0)


def _prefix_sum(values: np.ndarray) -> np.ndarray:
    """Cumulative sums along axis 0 with a leading zero: `out[k] - out[j]` sums rows [j, k)."""
    cum = np.cumsum(values, axis=0)
    return np.concatenate([np.zeros_like(cum[:1]), cum])


def reference_median(
    x: np.ndarray, defined_cum: np.ndarray, j: int, config: SnapshotConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Median over the last `reference_sessions` non-null values in rows `[0, j)` per column.

    `defined_cum[i]` is the number of non-null values in rows `[0, i)`. Returns the median
    (null when fewer than `min_reference_sessions` values exist) and the few-values flag.
    """
    few = defined_cum[j] < config.min_reference_sessions
    if few.all():  # Also covers j == 0, since min_reference_sessions >= 1.
        return np.full(x.shape[1], np.nan), few

    head = x[:j]
    # Non-null values at row i with at most `reference_sessions` non-null values in [i, j).
    in_ref = ~np.isnan(head) & (defined_cum[j] - defined_cum[:j] <= config.reference_sessions)
    median = _quiet_columnwise(np.nanmedian, np.where(in_ref, head, np.nan))
    median[few] = np.nan
    return median, few


@dataclass(frozen=True)
class _History:
    """One player's sessions sorted by end time, with prefix sums for exact window totals."""

    ends: np.ndarray  # int64 ns, ascending
    x: np.ndarray  # (sessions, base features), float64 with NaN for undefined values
    defined_cum: np.ndarray
    rounds_cum: np.ndarray
    cents_cum: np.ndarray

    @classmethod
    def from_sessions(cls, group: pd.DataFrame, bases: list[str]) -> _History:
        x = group[bases].to_numpy(dtype="float64")
        return cls(
            ends=_ns(group["end_utc"]),
            x=x,
            defined_cum=_prefix_sum(~np.isnan(x)),
            rounds_cum=_prefix_sum(group[ROUND_COUNT_COLUMN].to_numpy(dtype="int64")),
            cents_cum=_prefix_sum(group[DEPOSIT_CENTS_COLUMN].to_numpy(dtype="int64")),
        )


def _row_features(
    history: _History, c: int, config: SnapshotConfig
) -> tuple[list[float], np.ndarray] | None:
    """Activity values and the (base feature, statistic) block for cutoff `c` (int64 ns).

    The block holds `last`, then `_STATS_PER_WINDOW` statistics per window, for every base
    feature, including `ndef` for always-defined ones. Returns None without an available session.
    """
    ends, x = history.ends, history.x
    # Sessions [0, k) are available at c.
    k = int(np.searchsorted(ends, c - config.closure_delay.value, side="left"))
    if k == 0:
        return None

    n_base = x.shape[1]
    empty = np.full(n_base, np.nan)
    act = [(c - ends[k - 1]) / NS_PER_HOUR]
    block = np.empty((n_base, 1 + _STATS_PER_WINDOW * len(config.lookback_days)))
    block[:, 0] = x[k - 1]
    for i, w in enumerate(config.lookback_days):
        # Sessions [j, k) are in the window; [0, j) ended at or before c - w days.
        j = min(int(np.searchsorted(ends, c - w * NS_PER_DAY, side="right")), k)
        act += [
            float(k - j),
            float(history.rounds_cum[k] - history.rounds_cum[j]),
            int(history.cents_cum[k] - history.cents_cum[j]) / 100,
        ]

        window = x[j:k]
        mean = _quiet_columnwise(np.nanmean, window) if k > j else empty
        ref, few = reference_median(x, history.defined_cum, j, config)
        col = 1 + _STATS_PER_WINDOW * i
        block[:, col] = mean
        block[:, col + 1] = _quiet_columnwise(np.nanmax, window) if k > j else empty
        block[:, col + 2] = mean - ref
        block[:, col + 3] = few
        block[:, col + 4] = history.defined_cum[k] - history.defined_cum[j]
    return act, block


def window_features(
    sessions: pd.DataFrame,
    rows: pd.DataFrame,
    base_features: dict[str, bool],
    config: SnapshotConfig,
) -> pd.DataFrame:
    """Aggregate per-session features over the lookback windows for each row.

    Columns follow `feature_layout`. Rows without an available session keep null features.
    """
    missing = {ROUND_COUNT_COLUMN, DEPOSIT_CENTS_COLUMN} - set(sessions.columns)
    if missing:
        raise ValueError(f"Session frame lacks activity columns {sorted(missing)}")

    names = feature_layout(base_features, config)
    bases = list(base_features)
    # Activity columns: hours since last session, then (sessions, rounds, deposit) per window.
    n_act = 1 + 3 * len(config.lookback_days)
    # `_row_features` computes `ndef` for every base feature; keep it for nullable ones only.
    nullable = np.array([base_features[b] for b in bases], dtype=bool)
    keep = np.ones((len(bases), 1 + _STATS_PER_WINDOW * len(config.lookback_days)), dtype=bool)
    keep[:, _STATS_PER_WINDOW::_STATS_PER_WINDOW] = nullable[:, None]
    keep = keep.ravel()

    out = np.full((len(rows), len(names)), np.nan)
    cut_all = _ns(rows["cutoff"])
    row_groups = rows.groupby("player_id", sort=False).indices
    sess = sessions.sort_values(["player_id", "end_utc"], kind="mergesort")
    for pid, sess_idx in sess.groupby("player_id", sort=False).indices.items():
        if pid not in row_groups:
            continue
        history = _History.from_sessions(sess.iloc[sess_idx], bases)
        for r in row_groups[pid]:
            features = _row_features(history, cut_all[r], config)
            if features is None:
                continue
            act, block = features
            out[r, :n_act] = act
            out[r, n_act:] = block.ravel()[keep]
    return pd.DataFrame(out, columns=names, index=rows.index)


# --------------------------------------------------------------------------------------------
# Snapshot table
# --------------------------------------------------------------------------------------------


def attach_net_id(table: pd.DataFrame, net_id_map: pd.DataFrame | None = None) -> pd.DataFrame:
    """NET_ID HOOK: fill the `net_id` identifier column from a player_id -> net_id mapping.

    Without a mapping, `net_id` is null. It is an identifier for grouping and stratified
    reporting only and must never become a feature.
    """
    table = table.copy()
    if net_id_map is None:
        table["net_id"] = pd.Series(pd.NA, index=table.index, dtype="string")
        return table
    mapping = net_id_map.drop_duplicates("player_id").set_index("player_id")["net_id"]
    table["net_id"] = table["player_id"].map(mapping).astype("string")
    return table


def build_snapshots(
    sessions: pd.DataFrame,
    base_features: dict[str, bool],
    config: SnapshotConfig,
    activations: pd.DataFrame | None = None,
    *,
    with_labels: bool,
    cutoffs: pd.DatetimeIndex | None = None,
    net_id_map: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build snapshot rows from sessions (`player_id`, `session_id`, `end_utc`, features...).

    With `with_labels=True`, `activations` (`player_id`, `recorded_utc`) define the risk set and
    labels. With `with_labels=False` (Internal Test) no label columns are produced and the risk
    set filter is deferred to the evaluation step that holds the withheld outcomes.
    """
    if with_labels and activations is None:
        raise ValueError("Labels need the activation table")

    columns = [*ID_COLUMNS, *config.followup_columns()]
    if with_labels:
        columns += config.label_columns()
    columns += feature_layout(base_features, config)
    if sessions.empty:
        return pd.DataFrame(columns=columns)

    if cutoffs is None:
        cutoffs = cutoff_grid(sessions["end_utc"].min(), config)
    rows = recency_candidates(sessions, cutoffs, config)
    if with_labels:
        first_se = first_activations(activations)
        rows = rows[at_risk(rows, first_se)].reset_index(drop=True)

    parts = [rows, followup_flags(rows, config)]
    if with_labels:
        parts.append(labels(rows, first_se, config))
    parts.append(window_features(sessions, rows, base_features, config))
    table = attach_net_id(pd.concat(parts, axis=1), net_id_map)
    return table[columns]


def feature_columns(table: pd.DataFrame) -> list[str]:
    """The feature columns of a snapshot table, in table order."""
    return [c for c in table.columns if c.startswith(FEATURE_PREFIX)]


# --------------------------------------------------------------------------------------------
# Cohort flow (counts only)
# --------------------------------------------------------------------------------------------


def cohort_flow(
    sessions: pd.DataFrame,
    accounts: pd.Series,
    config: SnapshotConfig,
    activations: pd.DataFrame | None,
    *,
    label_stats: bool,
) -> dict:
    """Accounts and account-cutoffs at each filter step, and eligible rows per horizon.

    With `label_stats=True` (Training) it adds positives per horizon, reviewer workload, and
    catchability of first activations. With `label_stats=False` (Validation) it returns only
    the final step and the per-horizon row counts.
    """
    grid = cutoff_grid(sessions["end_utc"].min(), config, full=True)
    n_accounts = int(accounts.nunique())
    steps = [
        {
            "step": f"all accounts x {config.cadence} cutoffs up to data end",
            "accounts": n_accounts,
            "rows": n_accounts * len(grid),
        }
    ]

    def step(name: str, frame: pd.DataFrame) -> None:
        steps.append(
            {"step": name, "accounts": int(frame["player_id"].nunique()), "rows": len(frame)}
        )

    rows = recency_candidates(sessions, grid, config)
    step(f"closed session in previous {config.recency_days} days", rows)
    first_se = first_activations(activations)
    if activations is not None:
        rows = rows[at_risk(rows, first_se)].reset_index(drop=True)
        step("no recorded activation at or before cutoff", rows)
    rows = rows[followup_flags(rows, config).any(axis=1).to_numpy()].reset_index(drop=True)
    step(f"follow-up complete for at least {min(config.horizon_days)} days", rows)

    horizons = _horizon_counts(rows, config)
    if not label_stats:
        return {"config": config.to_dict(), "final": steps[-1], "horizons": horizons}

    _add_positive_counts(horizons, rows, labels(rows, first_se, config))
    per_account = catchability(sessions, rows, first_se, config)
    return {
        "config": config.to_dict(),
        "steps": steps,
        "horizons": horizons,
        "workload": workload(rows, config),
        "first_activations": _catchability_summary(per_account),
    }


def _horizon_counts(rows: pd.DataFrame, config: SnapshotConfig) -> list[dict]:
    """Rows and accounts with complete follow-up, per horizon."""
    flags = followup_flags(rows, config)
    counts = []
    for h in config.horizon_days:
        ok = flags[f"followup_complete_{h}d"].to_numpy()
        counts.append(
            {
                "horizon_days": h,
                "rows": int(ok.sum()),
                "accounts": int(rows.loc[ok, "player_id"].nunique()),
            }
        )
    return counts


def _add_positive_counts(horizons: list[dict], rows: pd.DataFrame, lab: pd.DataFrame) -> None:
    """Add positive rows and accounts to each `_horizon_counts` entry, in place."""
    for entry in horizons:
        positive = (lab[f"y_{entry['horizon_days']}"] == 1).fillna(False).to_numpy()
        entry["positive_rows"] = int(positive.sum())
        entry["positive_accounts"] = int(rows.loc[positive, "player_id"].nunique())


def _catchability_summary(per_account: pd.DataFrame) -> dict:
    """Aggregate counts and lead-time quartiles from a `catchability` table."""
    catchable = per_account["catchable"]
    lead = per_account.loc[catchable, "best_lead_days"]
    reasons = per_account.loc[~catchable, "reason"].value_counts()
    return {
        "accounts_with_first_activation": len(per_account),
        "catchable": int(catchable.sum()),
        "catchable_at_least_7d_before": int(per_account["catchable_7d_before"].sum()),
        "catchable_with_complete_30d_followup_row": int(
            per_account["catchable_with_30d_followup"].sum()
        ),
        "not_catchable": int((~catchable).sum()),
        "not_catchable_reasons": {str(k): int(v) for k, v in reasons.items()},
        "not_catchable_with_one_session_before_activation": int(
            (~catchable & (per_account["sessions_before"] == 1)).sum()
        ),
        "best_lead_days_quartiles": {
            "q1": float(lead.quantile(0.25)),
            "median": float(lead.median()),
            "q3": float(lead.quantile(0.75)),
        },
    }


def workload(rows: pd.DataFrame, config: SnapshotConfig, last_days: int = 364) -> dict:
    """Average eligible accounts per cutoff and per calendar week (Monday-start, UTC).

    Averages run over all cutoffs and over the cutoffs in the last `last_days` before the
    final cutoff. A calendar week with daily cutoffs counts each account once.
    """
    out = {}
    last = rows["cutoff"].max()
    for label, frame in (
        ("all", rows),
        (f"last_{last_days}d", rows[rows["cutoff"] > last - pd.Timedelta(days=last_days)]),
    ):
        per_cutoff = frame.groupby("cutoff")["player_id"].nunique()
        week = frame["cutoff"].dt.tz_localize(None).dt.to_period("W-SUN")
        per_week = frame.assign(week=week).groupby("week")["player_id"].nunique()
        out[label] = {
            "mean_eligible_accounts_per_cutoff": float(per_cutoff.mean()),
            "mean_distinct_eligible_accounts_per_week": float(per_week.mean()),
            "cutoffs": len(per_cutoff),
        }
    return out


def catchability(
    sessions: pd.DataFrame,
    rows: pd.DataFrame,
    first_se: pd.Series,
    config: SnapshotConfig,
    window_days: int = 30,
    min_lead_days: int = 7,
    followup_days: int = 30,
) -> pd.DataFrame:
    """Per first activation: whether an eligible row precedes it, best lead time, and reason.

    A case is catchable when a retained row has its cutoff in `[a1 - window_days, a1)`, where
    `a1` is the first activation. The best lead time is `a1` minus the earliest such cutoff.
    An uncatchable case gets the first matching reason:

    - `no_session_closed_before_activation`: no session ended `closure_delay` before `a1`.
    - `no_session_in_window`: the latest such session ended more than
      `window_days + recency_days` before `a1`.
    - `no_cutoff_between_closure_and_activation`: the cadence placed no cutoff between the
      session's closure and `a1`.

    `catchable` is broader than protocol section 3.5, whose cutoffs also need `followup_days`
    of follow-up; `catchable_with_30d_followup` is the protocol's count.
    """
    a1 = first_se
    cut = _ns(rows["cutoff"])
    a1_row = _first_se_ns(rows, a1)
    in_window = (cut < a1_row) & (cut >= a1_row - window_days * NS_PER_DAY)
    early = in_window & (cut <= a1_row - min_lead_days * NS_PER_DAY)
    full_followup = in_window & (cut + followup_days * NS_PER_DAY <= config.data_end.value)
    lead_days = pd.Series((a1_row - cut) / NS_PER_DAY, index=rows.index)[in_window]
    best = lead_days.groupby(rows.loc[in_window, "player_id"]).max()

    out = pd.DataFrame(index=pd.Index(a1.index, name="player_id"))
    out["catchable"] = out.index.isin(best.index)
    out["catchable_7d_before"] = out.index.isin(rows.loc[early, "player_id"])
    out["catchable_with_30d_followup"] = out.index.isin(rows.loc[full_followup, "player_id"])
    out["best_lead_days"] = best.reindex(out.index)

    sessions_before, last_closed = _sessions_before_activation(sessions, a1, config)
    out["sessions_before"] = sessions_before
    gap_days = (a1 - last_closed) / NS_PER_DAY
    reason = np.select(
        [gap_days.isna(), gap_days > window_days + config.recency_days],
        ["no_session_closed_before_activation", "no_session_in_window"],
        default="no_cutoff_between_closure_and_activation",
    )
    out["reason"] = np.where(out["catchable"], "", reason)
    return out


def _sessions_before_activation(
    sessions: pd.DataFrame, a1: pd.Series, config: SnapshotConfig
) -> tuple[pd.Series, pd.Series]:
    """Per player in `a1`: session count before the activation, and the latest closed session.

    A session counts as closed when it ended more than `closure_delay` before the activation.
    Its end is in int64 ns, NaN when there is none.
    """
    ends = sessions.loc[sessions["player_id"].isin(a1.index), ["player_id", "end_utc"]]
    ends = ends.assign(end_ns=_ns(ends["end_utc"]), a1=ends["player_id"].map(a1).astype("int64"))
    before = ends[ends["end_ns"] < ends["a1"]]
    closed = ends[ends["end_ns"] + config.closure_delay.value < ends["a1"]]
    n_before = before.groupby("player_id").size().reindex(a1.index, fill_value=0)
    last_closed = closed.groupby("player_id")["end_ns"].max().reindex(a1.index)
    return n_before, last_closed


def _fmt_count(value) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def flow_markdown(flow: dict) -> str:
    """Render a `cohort_flow` result as Markdown tables and a bullet list."""
    lines = ["| Step | Accounts | Account-cutoffs |", "| --- | ---: | ---: |"]
    for s in flow.get("steps", [flow.get("final")]):
        lines.append(f"| {s['step']} | {s['accounts']:,} | {s['rows']:,} |")

    lines += ["", "| Horizon | Eligible rows | Accounts | Positive rows | Positive accounts |"]
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for h in flow["horizons"]:
        lines.append(
            f"| {h['horizon_days']}d | {h['rows']:,} | {h['accounts']:,} | "
            f"{_fmt_count(h.get('positive_rows', '-'))} | "
            f"{_fmt_count(h.get('positive_accounts', '-'))} |"
        )

    if "first_activations" in flow:
        lines.append("")
        for k, v in flow["first_activations"].items():
            lines.append(f"- {k}: {_fmt_count(v)}")
    if "workload" in flow:
        lines.append(f"- workload: {flow['workload']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# I/O and CLI
# --------------------------------------------------------------------------------------------


def _families(config: SnapshotConfig) -> list:
    """Feature families of the release to read, per the configured representations."""
    from ante.ml_release import FeatureFamily

    families = []
    if config.f0_representation:
        families.append(FeatureFamily("F0", config.f0_representation, "f0"))
    if config.f1_representation:
        families.append(FeatureFamily("F1", config.f1_representation, "f1"))
    return families


def _select_bases(nullable: dict[str, bool], config: SnapshotConfig) -> dict[str, bool]:
    """Base features to aggregate, dropping conditional F1 features when so configured."""
    if config.include_f1_conditional:
        return dict(nullable)
    return {k: v for k, v in nullable.items() if not (k.startswith("f1__") and v)}


def _arrow_schema(columns: list[str]) -> pa.Schema:
    """Parquet schema of a snapshot table: identifier, flag, and label types; floats otherwise."""
    fields = []
    for c in columns:
        if c in ("player_id", "net_id"):
            fields.append(pa.field(c, pa.string()))
        elif c == "cutoff":
            fields.append(pa.field(c, pa.timestamp("ns", tz="UTC")))
        elif c.startswith("followup_complete_"):
            fields.append(pa.field(c, pa.bool_()))
        elif c.startswith("y_"):
            fields.append(pa.field(c, pa.int8()))
        else:
            fields.append(pa.field(c, pa.float64()))
    return pa.schema(fields)


def write_private_text(path: Path, text: str) -> None:
    """Write a file atomically with mode 600 from the moment it exists."""
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def code_provenance() -> dict:
    """Git state of this repository plus digests of the snapshot code.

    The digests identify the code even when it is uncommitted.
    """
    from ante.config import PROJ_ROOT
    from ante.ml_release import file_sha256, git_state

    package = Path(__file__).resolve().parent
    return {
        "git": git_state(PROJ_ROOT),
        "sha256": {
            name: file_sha256(package / name) for name in ("snapshots.py", "ml_release.py")
        },
    }


@dataclass(frozen=True)
class _WriteResult:
    columns: list[str]
    bases: dict[str, bool]
    rows: int
    accounts: int


def _write_shards(
    partition: str, families: list, config: SnapshotConfig, with_labels: bool, output: Path
) -> _WriteResult:
    """Build every shard's snapshots and write them to `output` atomically, with mode 600."""
    from ante.ml_release import iter_shard_inputs

    writer, schema, bases = None, None, None
    n_rows, accounts = 0, set()
    tmp = output.with_name(output.name + ".tmp")

    # ParquetWriter creates the file itself, so a restrictive umask keeps it private from the
    # start.
    old_umask = os.umask(0o077)
    try:
        inputs = iter_shard_inputs(partition, families, with_outcomes=with_labels)
        for shard in tqdm(inputs, desc=partition, unit="shard"):
            shard_bases = _select_bases(shard.nullable, config)
            if bases is None:
                bases = shard_bases
            elif shard_bases != bases:
                raise ValueError("Feature dictionary differs between shards")

            table = build_snapshots(
                shard.sessions, bases, config, shard.activations, with_labels=with_labels
            )
            # Open the writer on the first shard, even an empty one, so a partition without
            # rows still yields a file with the full schema.
            if schema is None:
                schema = _arrow_schema(list(table.columns)).with_metadata(
                    {"ante_snapshot_config": json.dumps(config.to_dict())}
                )
                writer = pq.ParquetWriter(tmp, schema, compression="zstd")
            if table.empty:
                continue
            writer.write_table(pa.Table.from_pandas(table, schema=schema, preserve_index=False))
            n_rows += len(table)
            accounts.update(table["player_id"])

        if writer is None:
            raise ValueError(f"No shards found for partition {partition!r}")
        writer.close()
        writer = None
        os.chmod(tmp, 0o600)
        os.replace(tmp, output)
    except BaseException:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
        raise
    finally:
        os.umask(old_umask)

    return _WriteResult(schema.names, bases, n_rows, len(accounts))


def write_partition(partition: str, config: SnapshotConfig, output: Path) -> dict:
    """Build and write one partition's table atomically; returns the sidecar metadata."""
    from ante.ml_release import LABELED_PARTITIONS, release_provenance

    with_labels = partition in LABELED_PARTITIONS
    families = _families(config)
    started = pd.Timestamp.now(tz="UTC").isoformat()
    written = _write_shards(partition, families, config, with_labels, output)

    meta = {
        "partition": partition,
        "file": output.name,
        "rows": written.rows,
        "accounts": written.accounts,
        "config": config.to_dict(),
        "representations": {f.family: f.representation for f in families},
        "provenance": {
            "build_started_utc": started,
            "build_finished_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "code": code_provenance(),
            "inputs": release_provenance(partition, with_outcomes=with_labels),
        },
        "risk_set_filter_applied": with_labels,
        "id_columns": list(ID_COLUMNS),
        "followup_columns": config.followup_columns(),
        "label_columns": config.label_columns() if with_labels else [],
        "feature_columns": [c for c in written.columns if c.startswith(FEATURE_PREFIX)],
        "conditional_base_features": sorted(k for k, v in written.bases.items() if v),
        "notes": [
            "net_id is an identifier hook, null until the player_id to net_id map arrives.",
            (
                "Internal Test rows still include post-activation weeks; drop them with the "
                "withheld outcomes at final evaluation."
            ),
        ],
    }
    write_private_text(output.with_suffix(".json"), json.dumps(meta, indent=2) + "\n")
    return meta


def _stem(config: SnapshotConfig) -> str:
    """File-name token: weekly tables have none, other cadences add their name."""
    cadence = "" if config.cadence == "weekly" else f"{config.cadence}_"
    return f"{cadence}r{config.recency_days}d"


app = typer.Typer(help=__doc__.splitlines()[0])


def _config(
    recency_days: int, include_f1_conditional: bool, f1_representation: str, cadence: str
) -> SnapshotConfig:
    return SnapshotConfig(
        cadence=cadence,
        recency_days=recency_days,
        include_f1_conditional=include_f1_conditional,
        f1_representation=f1_representation or None,
    )


@app.command()
def build(
    partition: Annotated[list[str] | None, typer.Option()] = None,
    output_dir: Path = PROCESSED_DATA_DIR,
    recency_days: int = 7,
    include_f1_conditional: bool = True,
    f1_representation: str = SnapshotConfig.f1_representation,
    cadence: str = "weekly",
):
    """Build tables to `<output_dir>/snapshots_<partition>_[<cadence>_]r<recency>d.parquet`."""
    config = _config(recency_days, include_f1_conditional, f1_representation, cadence)
    partition = partition or ["train", "validation", "internal_test"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in partition:
        out = output_dir / f"snapshots_{name}_{_stem(config)}.parquet"
        meta = write_partition(name, config, out)
        logger.success(
            f"{name}: {meta['rows']:,} rows, {meta['accounts']:,} accounts, "
            f"{len(meta['feature_columns']):,} features -> {out}"
        )


@app.command()
def flow(
    partition: str = "train",
    output_dir: Path = PROCESSED_DATA_DIR,
    recency_days: int = 7,
    cadence: str = "weekly",
):
    """Cohort flow counts. Label statistics are reported for Training only."""
    from ante.ml_release import LABELED_PARTITIONS, read_common, read_outcomes

    config = SnapshotConfig(recency_days=recency_days, cadence=cadence)
    sessions = read_common(partition, "sessions", ["player_id", "last_activity_utc"])
    sessions = sessions.rename(columns={"last_activity_utc": "end_utc"})
    accounts = read_common(partition, "players", ["player_id"])["player_id"]
    activations = read_outcomes(partition) if partition in LABELED_PARTITIONS else None

    result = cohort_flow(sessions, accounts, config, activations, label_stats=partition == "train")
    out = output_dir / f"cohort_flow_{partition}_{_stem(config)}.json"
    write_private_text(out, json.dumps(result, indent=2) + "\n")
    logger.info(
        f"{partition} cohort flow ({config.cadence}, {config.recency_days}-day recency):\n"
        + flow_markdown(result)
    )


if __name__ == "__main__":
    app()
