"""Method-agnostic evaluation harness for the prediction protocol, sections 3.5 and 5 to 8.

Every method produces one score per eligible account-week. The harness ranks the scores in
weekly queues (one per project and week when a project mapping is given, else one pooled queue
per week), computes each endpoint and diagnostic of the protocol, and attaches account-level
bootstrap BCa intervals. Flag and caught probabilities are exact expectations over tie-breaks,
so the only seed is the bootstrap seed. All methods evaluated on one `EvalData` share the same
resamples, so differences between them are paired.

Labels come only from the activation table, and only Training and Validation can be loaded.

    data = load_eval_data("train", project=read_project_map(PROJECT_MAP_FILE))
    payload = compare(data, {"random": np.zeros(data.n_rows), "rule": rule_scores}).to_dict()

Published tables built from the results must still suppress cells for fewer than 5 accounts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtr, ndtri

from ante.cohort import days_since
from ante.config import PROCESSED_DATA_DIR, PROJ_ROOT
from ante.ml_release import (
    LABELED_PARTITIONS,
    common_dir,
    ensure_verified,
    git_state,
    outcomes_dir,
    read_common,
    read_outcomes,
)
from ante.snapshots import NS_PER_DAY, first_activations
from ante.utils import jsonable, sha256_file, utc_ns

NEVER = np.iinfo("int64").max  # first-activation time of an account without one
FOLLOWUP_COLUMN = "followup_complete_30d"
LABEL_COLUMN = "y_30"
WINDOW_2026_START = pd.Timestamp("2026-01-05T00:00:00Z")
# (label, lower bound inclusive, upper bound exclusive) in days since the first recorded session.
TENURE_BANDS = (("lt30", 0.0, 30.0), ("30to179", 30.0, 180.0), ("ge180", 180.0, math.inf))
# Expected flags per queue are rounded to this many decimals, so that, e.g., 0.05 * 20 is 1.
CAPACITY_DECIMALS = 9
# Score comparisons per chunk of the pairwise AUC kernel; bounds memory, never the results.
PAIR_CHUNK_CELLS = 4_000_000
SCHEMA = "ante.evaluation/v1"


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation parameters. The defaults are the protocol's values (sections 5 to 8)."""

    capacities: tuple[float, ...] = (0.05, 0.20)
    window_days: int = 30
    min_lead_days: int = 7
    # Leads at which reports show the recall-by-lead-time curve.
    report_leads_days: tuple[float, ...] = (0, 7, 14, 21)
    # The curve is computed at every whole day 0..curve_max_days.
    curve_max_days: int = 30
    n_boot: int = 2000
    seed: int = 2026
    confidence: float = 0.95
    nc_min_lead_days: int = 90
    window_2026_start: pd.Timestamp = WINDOW_2026_START
    tenure_bands: tuple[tuple[str, float, float], ...] = TENURE_BANDS
    # Resamples per matrix product; only memory depends on it, never the results.
    chunk_size: int = 250

    def __post_init__(self):
        if not self.capacities or any(not 0 <= p <= 1 for p in self.capacities):
            raise ValueError("Capacities must lie in [0, 1]")
        if len({capacity_label(p) for p in self.capacities}) != len(self.capacities):
            raise ValueError("Capacities must be distinct")
        if self.n_boot < 2:
            raise ValueError("Need at least 2 bootstrap resamples")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must lie in (0, 1)")
        if self.window_2026_start.tzinfo is None:
            raise ValueError("window_2026_start must be timezone-aware UTC")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")

    @property
    def curve_days(self) -> tuple[float, ...]:
        grid = set(range(self.curve_max_days + 1)) | set(self.report_leads_days)
        return tuple(sorted(grid))

    def to_dict(self) -> dict:
        return {
            "capacities": list(self.capacities),
            "window_days": self.window_days,
            "min_lead_days": self.min_lead_days,
            "report_leads_days": list(self.report_leads_days),
            "curve_max_days": self.curve_max_days,
            "n_boot": self.n_boot,
            "seed": self.seed,
            "confidence": self.confidence,
            "interval": "BCa, account-level bootstrap, stratified by SE status (and project)",
            "nc_min_lead_days": self.nc_min_lead_days,
            "window_2026_start": self.window_2026_start.isoformat(),
            "tenure_bands": [
                {"label": k, "from_days": lo, "to_days": None if math.isinf(hi) else hi}
                for k, lo, hi in self.tenure_bands
            ],
        }


def capacity_label(capacity: float) -> str:
    """Metric-key prefix for a capacity, e.g., 0.05 -> `p05`, 0.2 -> `p20`."""
    pct = capacity * 100
    if abs(pct - round(pct)) < 1e-9:
        return f"p{round(pct):02d}"
    return f"p{pct:g}"


def day_label(days: float) -> str:
    """Metric-key suffix for a lead, e.g., 7 -> `7d`."""
    return f"{int(days)}d" if float(days).is_integer() else f"{days:g}d"


# --------------------------------------------------------------------------------------------
# Queues and flag probabilities
# --------------------------------------------------------------------------------------------


def flag_probabilities(scores, groups=None, capacity: float = 0.05) -> np.ndarray:
    """Analytic flag probability per row under fractional capacity (protocol section 5).

    Within each group (queue) of `n` rows, `m = capacity * n` rows are flagged in expectation.
    A row with `k` rows scored strictly higher and `g` rows (itself included) tied with it is
    flagged with probability `min(1, max(0, (m - k) / g))`, so each group's flag probabilities
    sum to `m`. Higher scores rank first.
    """
    s = np.asarray(scores, dtype="float64")
    if s.ndim != 1:
        raise ValueError("Scores must be one-dimensional")
    if np.isnan(s).any():
        raise ValueError("Scores must not be NaN; every eligible row needs a score")
    if not 0 <= capacity <= 1:
        raise ValueError("capacity must lie in [0, 1]")
    n = s.size
    if n == 0:
        return np.zeros(0)
    if groups is None:
        g = np.zeros(n, dtype="int64")
    else:
        g = pd.factorize(np.asarray(groups), use_na_sentinel=True)[0]
        if g.size != n:
            raise ValueError("groups must align with scores")
        if (g < 0).any():
            raise ValueError("groups must not contain nulls")

    # Sort by group, then by score descending. A "run" is a group's rows with one score, so
    # `k` is the number of rows before the row's run in its group, and the run length is `g`.
    order = np.lexsort((-s, g))
    gs, ss = g[order], s[order]
    new_group = np.r_[True, gs[1:] != gs[:-1]]
    new_run = new_group | np.r_[True, ss[1:] != ss[:-1]]
    group_start = np.flatnonzero(new_group)
    run_start = np.flatnonzero(new_run)
    group_id = np.cumsum(new_group) - 1
    run_id = np.cumsum(new_run) - 1
    group_size = np.diff(np.r_[group_start, n])
    run_len = np.diff(np.r_[run_start, n])

    k = run_start[run_id] - group_start[group_id]
    m = np.round(capacity * group_size[group_id], CAPACITY_DECIMALS)
    out = np.empty(n)
    out[order] = np.clip((m - k) / run_len[run_id], 0.0, 1.0)
    return out


# --------------------------------------------------------------------------------------------
# Cases: caught probabilities and the lead-time curve
# --------------------------------------------------------------------------------------------


def _group_prod(values: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """Product of `values` per group (1 for groups with no values)."""
    out = np.ones(n_groups)
    if values.size:
        order = np.argsort(groups, kind="stable")
        gs = groups[order]
        starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
        out[gs[starts]] = np.multiply.reduceat(values[order], starts)
    return out


def caught_probabilities(
    flags: np.ndarray, counted: np.ndarray, row_account: np.ndarray, n_accounts: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per account: `1 - prod(1 - flag)` over its counted rows, and whether it has any.

    Accounts without a counted row get caught probability 0 and `has = False`.
    """
    idx = np.flatnonzero(counted)
    survive = _group_prod(1.0 - flags[idx], row_account[idx], n_accounts)
    has = np.bincount(row_account[idx], minlength=n_accounts) > 0
    return np.where(has, 1.0 - survive, 0.0), has


def _curve_increments(
    flags: np.ndarray, counted: np.ndarray, row_account: np.ndarray, lead_ns: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of the exact lead-time curve: (account, lead_ns, increment) per counted row.

    Within a case, a counted row with lead `L` raises the caught probability at leads `<= L` by
    `flag * prod(1 - flag)` over the case's counted rows with larger lead. The curve at lead `l`
    is the sum of the increments of rows with lead `>= l`, divided by the number of cases.
    """
    idx = np.flatnonzero(counted)
    acc, lead, f = row_account[idx], lead_ns[idx], flags[idx]
    order = np.lexsort((-lead, acc))
    acc, lead, f = acc[order], lead[order], f[order]
    survive = 1.0 - f
    starts = np.r_[True, acc[1:] != acc[:-1]]

    # Exclusive cumulative product of (1 - flag) within each account, in decreasing lead.
    before = np.ones(acc.size)
    run = 1.0
    for i in range(acc.size):
        if starts[i]:
            run = 1.0
        before[i] = run
        run *= survive[i]
    return acc, lead, f * before


def _median_from_curves(curves: np.ndarray, breaks_ns: np.ndarray) -> np.ndarray:
    """Median lead in days per curve (rows: curves; columns: values at ascending breaks).

    The curve is non-increasing and left-continuous, so the lead at which it falls to half its
    value at 0 is the largest break `L` with `R(L) >= R(0) / 2`. Undefined (NaN) if `R(0) = 0`.
    """
    curves = np.atleast_2d(curves)
    out = np.full(curves.shape[0], np.nan)
    if not breaks_ns.size:
        return out
    top = curves[:, :1]
    ok = curves >= top / 2 - 1e-12 * np.maximum(np.abs(top), 1.0)
    last = curves.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
    defined = top[:, 0] > 1e-15
    out[defined] = breaks_ns[last[defined]] / NS_PER_DAY
    return out


def exact_lead_curve(data: EvalData, flags: np.ndarray) -> pd.DataFrame:
    """The exact recall-by-lead-time step function for A cases.

    One row per distinct counted lead `L` (days, ascending) with the recall at leads in
    `(previous L, L]`. Beyond the largest lead the recall is 0. The steps sit at individual
    cases' leads, so keep this table private (reports use the whole-day curve).
    """
    acc, lead, inc = _curve_increments(flags, data.counted_a, data.row_account, data.lead_ns)
    breaks = np.unique(lead)
    sums = np.bincount(np.searchsorted(breaks, lead), weights=inc, minlength=breaks.size)
    n_cases = int(np.unique(acc).size)
    recall = np.cumsum(sums[::-1])[::-1] / n_cases if n_cases else sums
    return pd.DataFrame({"lead_days": breaks / NS_PER_DAY, "recall": recall})


# --------------------------------------------------------------------------------------------
# Evaluation data
# --------------------------------------------------------------------------------------------


@dataclass(eq=False)
class EvalData:
    """Score-independent evaluation inputs for one partition. Build with `build_eval_data`.

    Row arrays align with the rows frame given to `build_eval_data`; `row_account` indexes
    each row's account in `account_ids`. Account arrays cover the bootstrap universe: every
    account with an eligible row or a first activation.
    """

    config: EvalConfig
    player_id: np.ndarray
    cutoff_ns: np.ndarray
    row_account: np.ndarray
    account_ids: np.ndarray
    queue: np.ndarray
    complete: np.ndarray
    label: np.ndarray
    lead_ns: np.ndarray
    account_se: np.ndarray
    strata: np.ndarray
    counted_a: np.ndarray
    counted_b: np.ndarray
    nc_case_rows: np.ndarray
    nc_control_rows: np.ndarray
    subsets: dict[str, np.ndarray]
    project: np.ndarray | None
    provenance: dict
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_rows(self) -> int:
        return int(self.row_account.size)

    @property
    def n_accounts(self) -> int:
        return int(self.account_ids.size)

    def cached(self, key: str, compute: Callable[[], object]):
        """`compute()`, computed once per key and kept for every later method."""
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def keys(self) -> pd.DataFrame:
        """`player_id` and `cutoff` per row, in row order (to align scores)."""
        cutoff = pd.to_datetime(self.cutoff_ns, utc=True)
        return pd.DataFrame({"player_id": self.player_id, "cutoff": cutoff})

    def bootstrap_weights(self) -> np.ndarray:
        """Resample multiplicities, shape `(n_boot, n_accounts)`; shared by every method."""
        cfg = self.config
        return self.cached("weights", lambda: bootstrap_weights(self.strata, cfg.n_boot, cfg.seed))

    def weight_chunks(self) -> Iterator[tuple[slice, np.ndarray]]:
        weights = self.bootstrap_weights()
        step = self.config.chunk_size
        for start in range(0, weights.shape[0], step):
            sl = slice(start, min(start + step, weights.shape[0]))
            yield sl, weights[sl].astype("float64")

    def accounts_with(self, rows: np.ndarray) -> int:
        """Number of distinct accounts among the rows of a mask."""
        return int(np.unique(self.row_account[rows]).size)

    def counts(self) -> dict:
        """Score-independent counts (raw; suppress cells under 5 accounts before publishing)."""
        n, acc = self.n_accounts, self.row_account
        has_a = np.bincount(acc[self.counted_a], minlength=n) > 0
        has_b = np.bincount(acc[self.counted_b], minlength=n) > 0
        positive = self.label == 1
        n_queues = self.queue.max() + 1
        nc_case = np.bincount(self.queue[self.nc_case_rows], minlength=n_queues)
        nc_control = np.bincount(self.queue[self.nc_control_rows], minlength=n_queues)

        out = {
            "rows": self.n_rows,
            "accounts_with_rows": int(np.unique(acc).size),
            "accounts_bootstrap_universe": n,
            "weeks": int(np.unique(self.cutoff_ns).size),
            "queues": int(n_queues),
            "strata": int(np.unique(self.strata).size),
            "first_activations": int(self.account_se.sum()),
            "first_activations_with_rows": int(self.account_se[np.unique(acc)].sum()),
            "catchable_a": int(has_a.sum()),
            "catchable_b": int(has_b.sum()),
            "not_catchable": int(self.account_se.sum() - has_a.sum()),
            "counted_rows_a": int(self.counted_a.sum()),
            "counted_rows_b": int(self.counted_b.sum()),
            "rows_complete_30d": int(self.complete.sum()),
            "accounts_complete_30d": self.accounts_with(self.complete),
            "accounts_incomplete_30d": self.accounts_with(~self.complete),
            "positive_rows_30d": int(positive.sum()),
            "positive_accounts_30d": self.accounts_with(positive),
            "nc_future_se_rows": int(self.nc_case_rows.sum()),
            "nc_future_se_accounts": self.accounts_with(self.nc_case_rows),
            "nc_never_se_rows": int(self.nc_control_rows.sum()),
            "nc_never_se_accounts": self.accounts_with(self.nc_control_rows),
            "nc_pairs": int((nc_case * nc_control).sum()),
        }
        out["subsets"] = {
            name: {
                "rows": int(mask.sum()),
                "cases_a": self.accounts_with(self.counted_a & mask),
                "cases_b": self.accounts_with(self.counted_b & mask),
            }
            for name, mask in self.subsets.items()
        }
        return out


def _index_accounts(
    player_id: np.ndarray, first_activation: pd.Series
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The bootstrap universe, each row's index into it, and each account's first activation.

    The first activation is in nanoseconds, `NEVER` for accounts without one.
    """
    fa = first_activation.dropna()
    if fa.index.has_duplicates:
        raise ValueError("first_activation must have one time per account")
    fa_ids = fa.index.astype(str).to_numpy()

    account_ids = np.unique(np.concatenate([player_id, fa_ids]))
    row_account = np.searchsorted(account_ids, player_id)
    first = np.full(account_ids.size, NEVER, dtype="int64")
    first[np.searchsorted(account_ids, fa_ids)] = utc_ns(fa.to_numpy())
    return account_ids, row_account, first


def _check_labels(
    rows: pd.DataFrame, se_row: np.ndarray, lead_ns: np.ndarray, window_days: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow-up flags, labels, and the rows with an activation in the label window.

    Raises unless the labels and `days_to_first_se` agree with the activation table.
    """
    complete = rows[FOLLOWUP_COLUMN].to_numpy(dtype=bool)
    label = rows[LABEL_COLUMN].astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    if np.any(np.isnan(label) == complete):
        raise ValueError("y_30 must be null exactly when follow-up is incomplete")

    in_window = se_row & (lead_ns > 0) & (lead_ns <= window_days * NS_PER_DAY)
    if np.any((label == 1) != (in_window & complete)):
        raise ValueError("y_30 disagrees with the activation table")

    if "days_to_first_se" in rows.columns:
        given = rows["days_to_first_se"].to_numpy(dtype="float64")
        derived = np.where(se_row, lead_ns / NS_PER_DAY, np.nan)
        same = np.isclose(given, derived, rtol=0, atol=1e-6) | (np.isnan(given) & ~se_row)
        if not same.all():
            raise ValueError("days_to_first_se disagrees with the activation table")
    return complete, label, in_window


def _queues_and_strata(
    project: pd.Series | None,
    account_ids: np.ndarray,
    row_account: np.ndarray,
    cutoff_ns: np.ndarray,
    account_se: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Queue per row and bootstrap stratum per account, by project when a mapping is given.

    Returns the queues, the strata, and each account's project (None without a mapping).
    """
    if project is None:
        queue = pd.factorize(cutoff_ns)[0]
        strata = pd.factorize(pd.Index(account_se), sort=True)[0]
        return queue.astype("int64"), strata.astype("int64"), None

    mapping = project.copy()
    mapping.index = mapping.index.astype(str)
    if mapping.index.has_duplicates:
        raise ValueError("project must have one value per account")
    account_project = mapping.reindex(account_ids)
    if account_project.isna().any():
        raise ValueError("project mapping misses accounts in the evaluation universe")
    account_project = account_project.astype(str).to_numpy()

    queue = pd.factorize(pd.MultiIndex.from_arrays([account_project[row_account], cutoff_ns]))[0]
    keys = pd.MultiIndex.from_arrays([account_project, account_se])
    strata = pd.factorize(keys, sort=True)[0]
    return queue.astype("int64"), strata.astype("int64"), account_project


def _subsets(cutoff_ns: np.ndarray, tenure_days, config: EvalConfig) -> dict[str, np.ndarray]:
    """Row masks of the sensitivities: the 2026-only window and, with tenure, the bands."""
    subsets = {"s2026": cutoff_ns >= config.window_2026_start.value}
    if tenure_days is None:
        return subsets
    tenure = np.asarray(tenure_days, dtype="float64")
    if tenure.shape != cutoff_ns.shape or np.isnan(tenure).any() or (tenure < 0).any():
        raise ValueError("tenure_days must be one non-negative value per row")
    for name, lo, hi in config.tenure_bands:
        subsets[f"tenure_{name}"] = (tenure >= lo) & (tenure < hi)
    return subsets


def build_eval_data(
    rows: pd.DataFrame,
    first_activation: pd.Series,
    *,
    project: pd.Series | None = None,
    tenure_days=None,
    config: EvalConfig | None = None,
    provenance: dict | None = None,
) -> EvalData:
    """Validate the inputs and precompute everything that does not depend on scores.

    - `rows`: one row per eligible account-week with `player_id`, `cutoff` (UTC),
      `followup_complete_30d`, and `y_30` (null when follow-up is incomplete). If present,
      `days_to_first_se` is cross-checked against the activation table. Scores passed later
      must follow this row order.
    - `first_activation`: first recorded activation time (UTC) per `player_id`, for every
      account in the partition with one, including accounts with no eligible row.
    - `project`: optional account-level project (`player_id` -> project), covering every
      account of the bootstrap universe.
    - `tenure_days`: optional per-row days since the account's first recorded session, used
      only to stratify (protocol section 8.2). A `tenure_days` column in `rows` is used if
      present.
    """
    config = config or EvalConfig()
    missing = {"player_id", "cutoff", FOLLOWUP_COLUMN, LABEL_COLUMN} - set(rows.columns)
    if missing:
        raise ValueError(f"rows lack columns {sorted(missing)}")
    player_id = rows["player_id"].astype(str).to_numpy()
    cutoff_ns = utc_ns(rows["cutoff"])
    if pd.DataFrame({"p": player_id, "c": cutoff_ns}).duplicated().any():
        raise ValueError("Duplicate (player_id, cutoff) rows")

    account_ids, row_account, first = _index_accounts(player_id, first_activation)
    account_se = first != NEVER
    se_row = account_se[row_account]
    activation_row = first[row_account]
    if np.any(se_row & (activation_row <= cutoff_ns)):
        raise ValueError("Rows at or after the first activation are not eligible (section 3.3)")
    lead_ns = np.where(se_row, activation_row - cutoff_ns, -1)

    complete, label, in_window = _check_labels(rows, se_row, lead_ns, config.window_days)
    counted_a = in_window & complete
    counted_b = counted_a & (lead_ns >= config.min_lead_days * NS_PER_DAY)
    queue, strata, account_project = _queues_and_strata(
        project, account_ids, row_account, cutoff_ns, account_se
    )
    if tenure_days is None and "tenure_days" in rows.columns:
        tenure_days = rows["tenure_days"]

    return EvalData(
        config=config,
        player_id=player_id,
        cutoff_ns=cutoff_ns,
        row_account=row_account,
        account_ids=account_ids,
        queue=queue,
        complete=complete,
        label=label,
        lead_ns=lead_ns,
        account_se=account_se,
        strata=strata,
        counted_a=counted_a,
        counted_b=counted_b,
        nc_case_rows=se_row & (lead_ns > config.nc_min_lead_days * NS_PER_DAY),
        nc_control_rows=~se_row,
        subsets=_subsets(cutoff_ns, tenure_days, config),
        project=account_project,
        provenance=dict(provenance or {}),
    )


# --------------------------------------------------------------------------------------------
# Bootstrap and BCa intervals
# --------------------------------------------------------------------------------------------


def bootstrap_weights(strata: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Stratified account resamples as multiplicities, shape `(n_boot, n_accounts)`.

    Each stratum of size `k` draws `k` accounts with replacement, independently per resample.
    The draws depend only on the strata (in account order), `n_boot`, and `seed`.
    """
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    out = np.zeros((n_boot, strata.size), dtype="int32")
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        k = idx.size
        draws = rng.integers(0, k, size=(n_boot, k)) + (np.arange(n_boot) * k)[:, None]
        counts = np.bincount(draws.ravel(), minlength=n_boot * k).reshape(n_boot, k)
        out[:, idx] = counts
    return out


@dataclass
class Replicates:
    """A statistic: full-sample estimate, bootstrap replicates, and leave-one-out values."""

    estimate: float
    boot: np.ndarray
    jack: np.ndarray

    def __sub__(self, other: Replicates) -> Replicates:
        return Replicates(
            self.estimate - other.estimate, self.boot - other.boot, self.jack - other.jack
        )

    def interval(self, confidence: float) -> tuple[float, float]:
        return bca_interval(self.estimate, self.boot, self.jack, confidence)

    def summary(self, confidence: float) -> dict:
        lo, hi = self.interval(confidence)
        return {
            "estimate": _finite_or_none(self.estimate),
            "ci_low": _finite_or_none(lo),
            "ci_high": _finite_or_none(hi),
            "n_boot_valid": int(np.isfinite(self.boot).sum()),
        }


def bca_interval(
    estimate: float, boot: np.ndarray, jack: np.ndarray, confidence: float = 0.95
) -> tuple[float, float]:
    """Bias-corrected and accelerated bootstrap interval (Efron 1987), as in SciPy.

    The bias correction uses the mid-rank share of replicates below the estimate (SciPy's
    convention), with replicates within a relative 1e-12 of the estimate counted as ties. The
    acceleration is `sum(d^3) / (6 * sum(d^2)^1.5)` with `d` the jackknife mean minus each
    jackknife value (0 when all jackknife values are equal). Quantiles use linear
    interpolation. Non-finite replicates are dropped. Returns NaNs when the estimate is
    not finite or the bias correction is infinite (every replicate on one side).
    """
    boot = np.asarray(boot, dtype="float64")
    boot = boot[np.isfinite(boot)]
    if not np.isfinite(estimate) or boot.size == 0:
        return math.nan, math.nan

    # Replicates within float rounding of the estimate count as ties (e.g., random ranking).
    tie = np.abs(boot - estimate) <= 1e-12 * max(1.0, abs(estimate))
    share = (2 * ((boot < estimate) & ~tie).sum() + tie.sum()) / (2 * boot.size)
    if share <= 0 or share >= 1:
        return math.nan, math.nan
    z0 = ndtri(share)

    jack = np.asarray(jack, dtype="float64")
    jack = jack[np.isfinite(jack)]
    d = jack.mean() - jack if jack.size else np.zeros(0)
    ss = float((d * d).sum())
    accel = float((d**3).sum()) / (6 * ss**1.5) if ss > 0 else 0.0

    alpha = (1 - confidence) / 2
    z = ndtri(np.array([alpha, 1 - alpha]))
    adjusted = ndtr(z0 + (z0 + z) / (1 - accel * (z0 + z)))
    lo, hi = np.quantile(boot, adjusted)
    return float(lo), float(hi)


def _finite_or_none(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def ratio_replicates(
    data: EvalData, components: Mapping[str, tuple[np.ndarray, np.ndarray]]
) -> dict[str, Replicates]:
    """Ratios of account sums, `sum_i w_i num_i / sum_i w_i den_i`, for several at once.

    `components` maps each statistic to its per-account numerator and denominator.
    """
    names = list(components)
    num = np.column_stack([np.asarray(components[k][0], dtype="float64") for k in names])
    den = np.column_stack([np.asarray(components[k][1], dtype="float64") for k in names])
    k = len(names)
    total_num, total_den = num.sum(0), den.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        est = total_num / total_den
        jack = (total_num - num) / (total_den - den)
        boot = np.empty((data.config.n_boot, k))
        stacked = np.hstack([num, den])
        for sl, w in data.weight_chunks():
            prod = w @ stacked
            boot[sl] = prod[:, :k] / prod[:, k:]
    return {n: Replicates(float(est[j]), boot[:, j], jack[:, j]) for j, n in enumerate(names)}


# --------------------------------------------------------------------------------------------
# Row-level metrics: pairwise AUC, average precision, and the median lead
# --------------------------------------------------------------------------------------------


def _same_block_rows(
    pos: np.ndarray,
    neg: np.ndarray,
    block: np.ndarray,
    row_account: np.ndarray,
    pos_acc: np.ndarray,
    neg_acc: np.ndarray,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per block with both kinds of rows: the rows that can form pairs, sorted by account.

    Yields the positive rows, their indices into `pos_acc`, the negative rows, their indices
    into `neg_acc`, and the start of each negative account's run.
    """
    p_rows, n_rows = np.flatnonzero(pos), np.flatnonzero(neg)
    if not p_rows.size or not n_rows.size:
        return
    pi = np.searchsorted(pos_acc, row_account[p_rows])
    ni = np.searchsorted(neg_acc, row_account[n_rows])
    pb, nb = block[p_rows], block[n_rows]
    p_order, n_order = np.lexsort((pi, pb)), np.lexsort((ni, nb))
    pb_sorted, nb_sorted = pb[p_order], nb[n_order]

    for b in np.unique(pb_sorted):
        ps = p_order[np.searchsorted(pb_sorted, b) : np.searchsorted(pb_sorted, b, "right")]
        ns = n_order[np.searchsorted(nb_sorted, b) : np.searchsorted(nb_sorted, b, "right")]
        if not ns.size:
            continue
        n_ids = ni[ns]
        n_starts = np.flatnonzero(np.r_[True, n_ids[1:] != n_ids[:-1]])
        yield p_rows[ps], pi[ps], n_rows[ns], n_ids, n_starts


def _pair_counts(pos, neg, block, row_account, pos_acc, neg_acc) -> np.ndarray:
    """Number of positive-negative row pairs in the same block, per pair of accounts."""
    out = np.zeros((pos_acc.size, neg_acc.size))
    for _, p_ids, _, n_ids, n_starts in _same_block_rows(
        pos, neg, block, row_account, pos_acc, neg_acc
    ):
        up, cp = np.unique(p_ids, return_counts=True)
        cn = np.diff(np.r_[n_starts, n_ids.size])
        out[np.ix_(up, n_ids[n_starts])] += np.outer(cp, cn)
    return out


def _pair_wins(score, pos, neg, block, row_account, pos_acc, neg_acc) -> np.ndarray:
    """Per pair of accounts: `1[s_p > s_n] + 0.5 * 1[s_p = s_n]` summed over same-block pairs."""
    out = np.zeros((pos_acc.size, neg_acc.size))
    for p_rows, p_ids, n_rows, n_ids, n_starts in _same_block_rows(
        pos, neg, block, row_account, pos_acc, neg_acc
    ):
        sn = score[n_rows]
        n_accounts = n_ids[n_starts]
        step = max(1, PAIR_CHUNK_CELLS // n_rows.size)
        for start in range(0, p_rows.size, step):
            sp = score[p_rows[start : start + step]][:, None]
            kernel = (sp > sn).astype("float64") + 0.5 * (sp == sn)
            # Sum the kernel over each negative account's columns, then each positive's rows.
            kernel = np.add.reduceat(kernel, n_starts, axis=1)
            ids = p_ids[start : start + step]
            p_starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
            kernel = np.add.reduceat(kernel, p_starts, axis=0)
            out[np.ix_(ids[p_starts], n_accounts)] += kernel
    return out


def _quadratic_replicates(
    data: EvalData, matrix: np.ndarray, pos_acc: np.ndarray, neg_acc: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """`U(w) = sum_ij w_pos_i * matrix_ij * w_neg_j`: full value, bootstrap, and jackknife."""
    total = float(matrix.sum())
    boot = np.empty(data.config.n_boot)
    for sl, w in data.weight_chunks():
        boot[sl] = ((w[:, pos_acc] @ matrix) * w[:, neg_acc]).sum(1)

    drop = np.zeros(data.n_accounts)
    np.add.at(drop, pos_acc, matrix.sum(1))
    np.add.at(drop, neg_acc, matrix.sum(0))
    both, ip, jn = np.intersect1d(pos_acc, neg_acc, assume_unique=True, return_indices=True)
    drop[both] -= matrix[ip, jn]  # an account on both sides had its self-pair removed twice
    return total, boot, total - drop


def _auc_replicates(
    data: EvalData,
    score: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
    block: np.ndarray,
    key: str,
) -> Replicates:
    """AUC with pairs only inside blocks (ties 1/2), under account weights.

    Numerator and denominator are quadratic forms in the account weights, so a resample's AUC
    is exact without duplicating rows. The pair-count denominator depends only on the data and
    is cached under `key`.
    """
    acc = data.row_account
    pos_acc, neg_acc = np.unique(acc[pos]), np.unique(acc[neg])
    d_full, d_boot, d_jack = data.cached(
        key,
        lambda: _quadratic_replicates(
            data, _pair_counts(pos, neg, block, acc, pos_acc, neg_acc), pos_acc, neg_acc
        ),
    )
    wins = _pair_wins(score, pos, neg, block, acc, pos_acc, neg_acc)
    u_full, u_boot, u_jack = _quadratic_replicates(data, wins, pos_acc, neg_acc)
    with np.errstate(divide="ignore", invalid="ignore"):
        est = u_full / d_full if d_full > 0 else math.nan
        return Replicates(est, u_boot / d_boot, u_jack / d_jack)


def _ap_replicates(
    data: EvalData, score: np.ndarray, pos: np.ndarray, rows: np.ndarray
) -> Replicates:
    """Average precision (as scikit-learn computes it) over `rows`, under account weights.

    `AP = sum_g W_g * TP_g / (TP_g + FP_g) / W`, over the distinct scores `g` of positive rows,
    where `W_g` is the weight of positive rows scored exactly `g`, `TP_g` and `FP_g` the weights
    of positive and negative rows scored at or above `g`, and `W` the total positive weight.
    Every term is linear in the account weights, so per-account count matrices suffice.
    """
    idx = np.flatnonzero(rows)
    s, y = score[idx], pos[idx]
    thresholds = np.unique(s[y])  # ascending
    n_thr = thresholds.size
    if not n_thr:
        nan_boot = np.full(data.config.n_boot, np.nan)
        return Replicates(math.nan, nan_boot, np.full(data.n_accounts, np.nan))
    sub, local = np.unique(data.row_account[idx], return_inverse=True)
    # Thresholds in descending order; a row scored s counts for thresholds g <= s.
    first = n_thr - np.searchsorted(thresholds, s, side="right")

    def cumulative(mask):
        diff = np.zeros((sub.size, n_thr + 1))
        np.add.at(diff, (local[mask], first[mask]), 1.0)
        return np.cumsum(diff, axis=1)[:, :n_thr]

    at_or_above = cumulative(np.ones(idx.size, dtype=bool))
    pos_at_or_above = cumulative(y)
    exact = np.zeros((sub.size, n_thr))
    np.add.at(exact, (local[y], first[y]), 1.0)

    def ap(w_exact, w_tp, w_all):
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(w_exact > 0, w_exact * w_tp / w_all, 0.0)
            return terms.sum(-1) / w_exact.sum(-1)

    tot_exact, tot_tp, tot_all = exact.sum(0), pos_at_or_above.sum(0), at_or_above.sum(0)
    est = float(ap(tot_exact, tot_tp, tot_all))
    boot = np.empty(data.config.n_boot)
    stacked = np.hstack([exact, pos_at_or_above, at_or_above])
    for sl, w in data.weight_chunks():
        prod = w[:, sub] @ stacked
        boot[sl] = ap(prod[:, :n_thr], prod[:, n_thr : 2 * n_thr], prod[:, 2 * n_thr :])
    jack = np.full(data.n_accounts, est)
    jack[sub] = ap(tot_exact - exact, tot_tp - pos_at_or_above, tot_all - at_or_above)
    return Replicates(est, boot, jack)


def _median_lead_replicates(data: EvalData, flags: np.ndarray) -> Replicates:
    """Median lead time in whole days, with replicates.

    The median is the largest whole day `L` in `[0, curve_max_days]` with `R(L) >= R(0) / 2`,
    for the estimate, every resample, and every jackknife value. That is the exact median of
    protocol section 6 rounded down, so no case's exact lead is published.
    """
    acc, lead, inc = _curve_increments(flags, data.counted_a, data.row_account, data.lead_ns)
    if not lead.size:
        nan_boot = np.full(data.config.n_boot, np.nan)
        return Replicates(math.nan, nan_boot, np.full(data.n_accounts, np.nan))
    max_day = data.config.curve_max_days
    grid_ns = np.arange(max_day + 1, dtype="int64") * NS_PER_DAY

    # An increment at lead `L` counts toward the curve at every whole day `<= L`, so it goes to
    # bin `floor(L)`, capped at the last day. Integer division keeps this exact.
    bins = np.minimum(lead // NS_PER_DAY, max_day)
    cases, local = np.unique(acc, return_inverse=True)
    steps = np.zeros((cases.size, max_day + 1))
    np.add.at(steps, (local, bins), inc)

    def curves(step_rows):  # step weights per day -> curve values at each day
        return np.cumsum(step_rows[..., ::-1], axis=-1)[..., ::-1]

    total = steps.sum(0)
    est = float(_median_from_curves(curves(total)[None, :], grid_ns)[0])
    boot = np.empty(data.config.n_boot)
    for sl, w in data.weight_chunks():
        boot[sl] = _median_from_curves(curves(w[:, cases] @ steps), grid_ns)
    jack = np.full(data.n_accounts, est)
    jack[cases] = _median_from_curves(curves(total[None, :] - steps), grid_ns)
    return Replicates(est, boot, jack)


# --------------------------------------------------------------------------------------------
# Per-method evaluation and paired comparison
# --------------------------------------------------------------------------------------------


@dataclass
class MethodResult:
    """All replicated statistics of one method, keyed `<capacity>/<metric>` or `<metric>`."""

    name: str
    source: dict
    replicates: dict[str, Replicates]
    extras: dict

    def metrics(self, confidence: float) -> dict[str, dict]:
        return {k: r.summary(confidence) for k, r in self.replicates.items()}


def flag_metrics(
    data: EvalData, flags: np.ndarray, *, curve: bool = True, subsets: bool = True
) -> dict[str, Replicates]:
    """The capacity metrics of one set of flag probabilities (one per row).

    A, B, recall over all first activations, precision, and the mean flag probability at
    positive rows; with `curve`, the recall at every lead of the curve; with `subsets`, A and
    B within each sensitivity subset.
    """
    n, acc = data.n_accounts, data.row_account

    def caught(mask):
        return caught_probabilities(flags, mask, acc, n)

    def per_account(weights):
        return np.bincount(acc, weights=weights, minlength=n)

    caught_a, has_a = caught(data.counted_a)
    caught_b, has_b = caught(data.counted_b)
    positive = data.label == 1
    flagged_positive = per_account(np.where(positive, flags, 0.0))
    components = {
        "A": (caught_a, has_a),
        "B": (caught_b, has_b),
        "recall_all": (caught_a, data.account_se),
    }
    if curve:
        for lead in data.config.curve_days:
            counted = data.counted_a & (data.lead_ns >= round(lead * NS_PER_DAY))
            components[f"curve/{day_label(lead)}"] = (caught(counted)[0], has_a)
    components["precision"] = (flagged_positive, per_account(np.where(data.complete, flags, 0.0)))
    components["mean_flag_prob_pos"] = (flagged_positive, per_account(positive.astype("float64")))
    if subsets:
        for subset, mask in data.subsets.items():
            components[f"{subset}/A"] = caught(data.counted_a & mask)
            components[f"{subset}/B"] = caught(data.counted_b & mask)
    return ratio_replicates(data, components)


def evaluate(
    data: EvalData, scores, name: str = "method", source: dict | None = None
) -> MethodResult:
    """Every metric of protocol sections 6 and 8 for one method, with bootstrap replicates.

    `scores` holds one finite score per row of `data`, in row order; higher means more urgent.
    `source` is free-form provenance of the scores (e.g., model file hash, configuration).
    """
    s = np.asarray(scores, dtype="float64")
    if s.shape != (data.n_rows,):
        raise ValueError(f"Expected {data.n_rows} scores in row order, got shape {s.shape}")

    reps: dict[str, Replicates] = {}
    extras: dict = {}
    for capacity in data.config.capacities:
        label = capacity_label(capacity)
        flags = flag_probabilities(s, data.queue, capacity)
        for key, rep in flag_metrics(data, flags).items():
            reps[f"{label}/{key}"] = rep
        reps[f"{label}/median_lead_days"] = _median_lead_replicates(data, flags)
        extras[label] = {
            "capacity": capacity,
            "expected_flags": float(flags.sum()),
            "expected_flags_complete_rows": float(flags[data.complete].sum()),
            "flag_share": float(flags.mean()) if flags.size else math.nan,
        }

    positive, negative = data.label == 1, data.label == 0
    pooled = np.zeros(data.n_rows, dtype="int64")
    reps["roc_auc"] = _auc_replicates(data, s, positive, negative, pooled, "pairs_roc")
    reps["pr_auc"] = _ap_replicates(data, s, positive, data.complete)
    reps["nc_auc"] = _auc_replicates(
        data, s, data.nc_case_rows, data.nc_control_rows, data.queue, "pairs_nc"
    )
    extras["distinct_scores"] = int(np.unique(s).size)
    return MethodResult(name, dict(source or {}), reps, extras)


@dataclass
class Comparison:
    """Methods evaluated on the same resamples, with paired differences (`a - b`)."""

    data: EvalData
    methods: dict[str, MethodResult]
    pairs: list[tuple[str, str]]

    def difference(self, a: str, b: str) -> dict[str, Replicates]:
        ra, rb = self.methods[a].replicates, self.methods[b].replicates
        return {k: ra[k] - rb[k] for k in ra if k in rb}

    def to_dict(self) -> dict:
        conf = self.data.config.confidence
        by_project = self.data.project is not None
        return jsonable(
            {
                "schema": SCHEMA,
                "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "harness": harness_provenance(),
                "config": self.data.config.to_dict(),
                "data": {
                    "queues": "project-week" if by_project else "pooled week",
                    "bootstrap_strata": "project x SE status" if by_project else "SE status",
                    "counts": self.data.counts(),
                    "provenance": self.data.provenance,
                },
                "methods": {
                    name: {"source": m.source, "extras": m.extras, "metrics": m.metrics(conf)}
                    for name, m in self.methods.items()
                },
                "differences": {
                    f"{a} - {b}": {k: r.summary(conf) for k, r in self.difference(a, b).items()}
                    for a, b in self.pairs
                },
            }
        )


def compare(
    data: EvalData,
    scores: Mapping[str, object],
    *,
    sources: Mapping[str, dict] | None = None,
    pairs: Sequence[tuple[str, str]] | None = None,
) -> Comparison:
    """Evaluate several methods on the same resamples, with paired differences.

    `pairs` lists `(a, b)` for the difference `a - b`; by default every pair in input order.
    """
    sources = sources or {}
    names = list(scores)
    if pairs is None:
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    for a, b in pairs:
        if a not in scores or b not in scores:
            raise ValueError(f"Unknown method in pair {(a, b)}")
    methods = {}
    for name in names:
        logger.info(f"Evaluating {name}")
        methods[name] = evaluate(data, scores[name], name, sources.get(name))
    return Comparison(data, methods, list(pairs))


# --------------------------------------------------------------------------------------------
# Loading (Training and Validation only) and provenance
# --------------------------------------------------------------------------------------------


def harness_provenance() -> dict:
    """Digest of this module and the Git state (HEAD; `dirty` means uncommitted changes)."""
    return {
        "module": "ante.evaluation",
        "sha256": sha256_file(Path(__file__)),
        "git": git_state(PROJ_ROOT),
    }


def first_activation_times(activations: pd.DataFrame) -> pd.Series:
    """First recorded activation (UTC Timestamp) per `player_id` from the activation table."""
    first = first_activations(activations)
    return pd.Series(pd.to_datetime(first.to_numpy(), utc=True), index=first.index.astype(str))


def first_session_starts(partition: str) -> pd.Series:
    """First recorded session start (UTC) per account, from Common sessions (label-free)."""
    sessions = read_common(partition, "sessions", ["player_id", "start_utc"])
    return sessions.groupby("player_id")["start_utc"].min()


def read_project_map(path: Path) -> pd.Series:
    """The account-level project mapping as a `player_id` -> `net_id` Series.

    Reads a CSV or Parquet file with the columns `player_id` and `net_id`. Every account must
    have exactly one non-null project. Coverage of the evaluated accounts is checked by
    `build_eval_data`.
    """
    path = Path(path)
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=["player_id", "net_id"])
    else:
        frame = pd.read_csv(path, usecols=["player_id", "net_id"], dtype=str)
    frame = frame.astype({"player_id": str, "net_id": str})
    if frame.isna().any().any() or (frame == "").any().any():
        raise ValueError("The project mapping has empty values")
    if frame["player_id"].duplicated().any():
        raise ValueError("The project mapping has more than one row for some accounts")
    return frame.set_index("player_id")["net_id"]


def read_snapshot(
    path: Path, partition: str, columns: Sequence[str], snapshot_sha256: str | None = None
) -> tuple[pd.DataFrame, dict]:
    """Some columns of a snapshot table, checked against its sidecar, with their provenance.

    `snapshot_sha256` is the table's digest when the caller already has it (hashing a large
    table takes seconds); otherwise it is computed here.
    """
    sidecar_path = path.with_suffix(".json")
    sidecar = json.loads(sidecar_path.read_text())
    if sidecar.get("partition") != partition:
        raise ValueError("Snapshot sidecar partition mismatch")
    frame = pq.read_table(path, columns=list(columns)).to_pandas()
    if len(frame) != sidecar["rows"]:
        raise ValueError("Snapshot row count differs from its sidecar")
    frame["player_id"] = frame["player_id"].astype(str)
    return frame, {
        "snapshot_file": path.name,
        "snapshot_sha256": snapshot_sha256 or sha256_file(path),
        "sidecar_sha256": sha256_file(sidecar_path),
        "sidecar_rows": sidecar["rows"],
        "risk_set_filter_applied": sidecar.get("risk_set_filter_applied"),
        "snapshot_config": sidecar.get("config"),
        "snapshot_provenance": sidecar.get("provenance"),
    }


def load_eval_data(
    partition: str,
    *,
    snapshot_path: Path | None = None,
    snapshot_sha256: str | None = None,
    with_tenure: bool = True,
    project: pd.Series | None = None,
    config: EvalConfig | None = None,
) -> EvalData:
    """Build `EvalData` for Training or Validation from the snapshot table and outcomes.

    Reads only the identifier, follow-up, and label columns of the snapshot table, the
    partition's activation table, and (for tenure) Common session start times. Internal Test
    is refused before any file is opened: its outcomes are read only by the one-time
    evaluation (protocol section 9.2).
    """
    if partition not in LABELED_PARTITIONS:
        raise PermissionError(f"Evaluation labels are not available for {partition!r} by design")
    path = snapshot_path or PROCESSED_DATA_DIR / f"snapshots_{partition}_r7d.parquet"
    columns = ["player_id", "cutoff", FOLLOWUP_COLUMN, "days_to_first_se", LABEL_COLUMN]
    rows, snapshot = read_snapshot(path, partition, columns, snapshot_sha256)

    first = first_activation_times(read_outcomes(partition))
    provenance = {
        "partition": partition,
        **snapshot,
        "outcomes_sha256sums_sha256": ensure_verified(outcomes_dir(partition)),
        "project_mapping": project is not None,
    }
    tenure = None
    if with_tenure:
        tenure = days_since(first_session_starts(partition), rows)
        provenance["tenure_source"] = "Common sessions, min start_utc per account"
        provenance["common_sha256sums_sha256"] = ensure_verified(common_dir(partition))
    return build_eval_data(
        rows, first, project=project, tenure_days=tenure, config=config, provenance=provenance
    )


def align_scores(data: EvalData, frame: pd.DataFrame, column: str = "score") -> np.ndarray:
    """Scores from a frame with `player_id`, `cutoff`, and `column`, in `data` row order."""
    keys = data.keys()
    scored = frame[["player_id", "cutoff", column]].copy()
    scored["player_id"] = scored["player_id"].astype(str)
    scored["cutoff"] = pd.to_datetime(scored["cutoff"], utc=True).dt.as_unit("ns")
    keys["cutoff"] = keys["cutoff"].dt.as_unit("ns")
    merged = keys.merge(scored, on=["player_id", "cutoff"], how="left", validate="1:1")
    values = merged[column].to_numpy(dtype="float64")
    if np.isnan(values).any():
        raise ValueError("Some eligible rows have no score")
    return values
