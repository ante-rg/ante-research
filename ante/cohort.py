"""Label-free column profiling and descriptive helpers for snapshot tables."""

from __future__ import annotations

from hashlib import blake2b
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ante.disclosure import K_MIN
from ante.snapshots import FEATURE_PREFIX, NS_PER_DAY

STATISTICS = ("last", "mean", "max", "chg", "chg_few_ref", "ndef")
# Longest names first, so that `chg_few_ref` is not read as `chg`.
_STAT_ALTERNATIVES = "|".join(sorted(STATISTICS, key=len, reverse=True))
_STAT_PATTERN = re.compile(rf"^(?P<stat>{_STAT_ALTERNATIVES})(?:_(?P<w>\d+)d)?$")


def parse_column(name: str) -> dict:
    """Split a snapshot feature name into group (act, f0, f1), base, statistic, and window.

    Activity columns get the statistic `act` and their window (None for the hours since the
    last session). Session features are `feat__<group>__<base>__<stat>[_<w>d]`.
    """
    if not name.startswith(FEATURE_PREFIX):
        raise ValueError(f"Not a feature column: {name!r}")
    group, rest = name[len(FEATURE_PREFIX) :].split("__", 1)
    if group == "act":
        match = re.search(r"_(\d+)d$", rest)
        return {
            "column": name,
            "group": "act",
            "base": rest,
            "stat": "act",
            "window": int(match[1]) if match else None,
        }
    base, suffix = rest.rsplit("__", 1)
    match = _STAT_PATTERN.match(suffix)
    if match is None:
        raise ValueError(f"Unknown statistic in {name!r}")
    window = match["w"]
    return {
        "column": name,
        "group": group,
        "base": base,
        "stat": match["stat"],
        "window": int(window) if window else None,
    }


def column_profile(x: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Per-column null share, all-null and constant flags, and value-type checks.

    `constant` means exactly one distinct non-null value (nulls may also be present);
    `constant_no_null` additionally has no nulls. `integer_valued` and `float32_exact` describe
    the non-null values (whole numbers; unchanged by a float32 round trip) and are false for an
    all-null column, which has no values to describe.
    """
    n = x.shape[0]
    out = []
    for j, name in enumerate(names):
        col = x[:, j]
        present = ~np.isnan(col)
        n_present = int(present.sum())
        values = col[present]
        if n_present:
            lo, hi = float(values.min()), float(values.max())
            integer = bool(np.all(values == np.round(values)))
            f32 = bool(np.all(values.astype(np.float32).astype(np.float64) == values))
        else:
            lo = hi = np.nan
            integer = f32 = False
        out.append(
            {
                "column": name,
                "null_share": 1 - n_present / n if n else np.nan,
                "all_null": n_present == 0,
                "constant": n_present > 0 and lo == hi,
                "constant_no_null": n_present == n and lo == hi,
                "integer_valued": integer,
                "float32_exact": f32,
            }
        )
    return pd.DataFrame(out)


def _column_digest(col: np.ndarray) -> bytes:
    # Canonical bytes: one NaN pattern, and -0.0 folded into 0.0.
    canon = np.where(np.isnan(col), np.nan, col + 0.0)
    return blake2b(np.ascontiguousarray(canon).tobytes(), digest_size=16).digest()


def duplicate_groups(x: np.ndarray, names: list[str]) -> list[list[str]]:
    """Groups (size >= 2) of columns that are exactly equal, nulls included, in column order.

    Candidate groups come from a digest of the canonical bytes and are confirmed elementwise.
    """
    buckets: dict[bytes, list[int]] = {}
    for j in range(x.shape[1]):
        buckets.setdefault(_column_digest(x[:, j]), []).append(j)
    groups: list[list[int]] = []
    for members in buckets.values():
        while len(members) > 1:
            head, same, rest = members[0], [members[0]], []
            for j in members[1:]:
                equal = np.array_equal(x[:, head], x[:, j], equal_nan=True)
                (same if equal else rest).append(j)
            if len(same) > 1:
                groups.append(same)
            members = rest
    return [[names[j] for j in g] for g in sorted(groups)]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else np.nan


def spearman_screen(
    x: np.ndarray, names: list[str], proxies: dict[str, np.ndarray], min_rows: int = 50
) -> pd.DataFrame:
    """Spearman correlation of each column with each proxy over pairwise-complete rows.

    Ties get average ranks. A correlation is null when fewer than `min_rows` rows have a
    value, or when the column or proxy is constant on those rows. Proxies must have no nulls.
    """
    for key, p in proxies.items():
        if np.isnan(p).any():
            raise ValueError(f"Proxy {key!r} has nulls")
    full_ranks = {k: rankdata(p) for k, p in proxies.items()}
    out = []
    for j, name in enumerate(names):
        col = x[:, j]
        present = ~np.isnan(col)
        n = int(present.sum())
        entry = {"column": name, "n_rows": n}
        if n < min_rows:
            entry.update({f"rho_{k}": np.nan for k in proxies})
        else:
            all_present = n == len(col)
            col_rank = rankdata(col[present])
            for k, p in proxies.items():
                p_rank = full_ranks[k] if all_present else rankdata(p[present])
                entry[f"rho_{k}"] = _pearson(col_rank, p_rank)
        out.append(entry)
    return pd.DataFrame(out)


def days_since(first: pd.Series, rows: pd.DataFrame) -> np.ndarray:
    """Days from each row's account's `first` timestamp to the row's cutoff."""
    start = rows["player_id"].map(first)
    if start.isna().any():
        raise ValueError("Missing first timestamp for some accounts")
    delta = pd.DatetimeIndex(rows["cutoff"]).as_unit("ns").asi8
    delta = delta - pd.DatetimeIndex(start).as_unit("ns").asi8
    return delta / NS_PER_DAY


def sessions_ended_by(rows: pd.DataFrame, ends: pd.DataFrame, offset: pd.Timedelta) -> np.ndarray:
    """Per row, the number of the account's sessions that ended at or before `cutoff - offset`.

    `ends` holds `player_id` and `end_utc`, which must have no nulls (a null end time would
    sort first and count as ended).
    """
    if ends["end_utc"].isna().any():
        raise ValueError("Some sessions have no end time")
    cut = pd.DatetimeIndex(rows["cutoff"]).as_unit("ns").asi8 - offset.value
    out = np.zeros(len(rows), dtype="int64")
    row_groups = rows.groupby("player_id", sort=False).indices
    for pid, idx in ends.groupby("player_id", sort=False).indices.items():
        if pid not in row_groups:
            continue
        e = np.sort(pd.DatetimeIndex(ends["end_utc"].iloc[idx]).as_unit("ns").asi8)
        r = row_groups[pid]
        out[r] = np.searchsorted(e, cut[r], side="right")
    return out


def catchable_cases(
    rows: pd.DataFrame,
    window_days: float = 30,
    min_lead_days: float = 7,
    followup_column: str | None = "followup_complete_30d",
) -> pd.DataFrame:
    """Catchable first activations from snapshot rows (protocol section 4).

    `rows` holds `player_id`, `days_to_first_se` (null for accounts with no activation) and,
    when `followup_column` is given, that boolean column (a null counts as incomplete). A
    counted cutoff lies in `[a - window_days, a)`, i.e., `0 < days_to_first_se <= window_days`,
    and has complete follow-up. Returns one row per catchable case with the best lead (days),
    the number of counted cutoffs, and whether a counted cutoff has at least `min_lead_days` of
    lead (B).
    """
    lead = rows["days_to_first_se"].to_numpy(dtype="float64")
    counted = (lead > 0) & (lead <= window_days)
    if followup_column is not None:
        counted &= rows[followup_column].fillna(False).to_numpy(dtype=bool)
    frame = pd.DataFrame(
        {"player_id": rows["player_id"].to_numpy()[counted], "lead": lead[counted]}
    )
    grouped = frame.groupby("player_id")["lead"]
    out = pd.DataFrame(
        {
            "best_lead_days": grouped.max(),
            "counted_cutoffs": grouped.size(),
        }
    )
    out["catchable_b"] = out["best_lead_days"] >= min_lead_days
    return out


def small_cell_mask(x: np.ndarray, player_id: np.ndarray, k: int = K_MIN) -> np.ndarray:
    """Per column of `x`, whether its non-null or its null rows cover 1 to `k - 1` accounts.

    Both parts are checked: a null share is the complement of the non-null share, so publishing
    it reveals the size of either part. A part with more rows than `k - 1` accounts could hold
    can't be small, which skips the account count for most columns.
    """
    _, rows_per_account = np.unique(player_id, return_counts=True)
    max_small_rows = (k - 1) * int(rows_per_account.max(initial=0))
    out = np.zeros(x.shape[1], dtype=bool)
    for j in range(x.shape[1]):
        present = ~np.isnan(x[:, j])
        for part in (present, ~present):
            n_part = int(part.sum())
            if 0 < n_part <= max_small_rows and len(np.unique(player_id[part])) < k:
                out[j] = True
    return out


def present_part_small(x: np.ndarray, player_id: np.ndarray, k: int = K_MIN) -> np.ndarray:
    """Per column of `x`, whether its non-null rows cover 1 to `k - 1` accounts.

    As in `ante.cohort.small_cell_mask`, a part with more rows than `k - 1` accounts could
    hold can't be small, which skips the account count for most columns.
    """
    _, rows_per_account = np.unique(player_id, return_counts=True)
    max_small_rows = (k - 1) * int(rows_per_account.max(initial=0))
    present = ~np.isnan(x)
    n_present = present.sum(axis=0)
    out = np.zeros(x.shape[1], dtype=bool)
    for j in np.flatnonzero((n_present > 0) & (n_present <= max_small_rows)):
        out[j] = len(np.unique(player_id[present[:, j]])) < k
    return out
