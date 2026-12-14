"""The three baselines of `docs/baselines.md`.

Every baseline gives one score per eligible account-week; higher means more urgent. The scores
are pure functions of label-free inputs. Windows hold the units that ended in
`(c - 7 days, c - 1 hour)`, with both bounds strict.

Random ranking
--------------
A constant score. Every row ties, so every row is flagged with probability `p`.

Activity volume
---------------
`feat__act__n_rounds_7d`: the total REAL, BONUS, and MIXED rounds in sessions in the window.

Marker rule
-----------
The number of the three fixed markers (`MARKERS`) equal to 1 in at least one unit in the
window, from 0 to 3. Null counts as not fired.

- State markers belong to one session and are dated by its end (`last_activity_utc`).
- The stake-increase marker compares a session with the next one, so it is dated by the end of
  that destination session (`session_links.to_session_id`), and counts only if that session
  ended strictly before `c - 1 hour`.

Functions
---------
`marker_window_counts` turns dated marker units into per-row counts of units, evaluable units,
and fired units in the window. `read_marker_units` reads and dates the markers from the
verified data-preparation release. No function here reads labels or outcomes.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pyarrow as pa

from ante.ml_release import (
    common_dir,
    ensure_verified,
    open_feature_release,
    read_common_shard,
    shards,
)
from ante.snapshots import NS_PER_DAY, NS_PER_HOUR
from ante.utils import utc_ns

ACTIVITY_COLUMN = "feat__act__n_rounds_7d"
MARKER_WINDOW_DAYS = 7
CLOSURE_DELAY_HOURS = 1
METHODS = ("random", "activity_volume", "marker_rule")


@dataclass(frozen=True)
class Marker:
    """One fixed marker column of the release and how its units are dated."""

    hypothesis: str
    column: str
    family: str
    representation: str
    scope: str  # "state" (dated by its session's end) or "transition" (destination end)
    short: str


MARKERS = (
    Marker(
        "H1",
        "F1.state.DEPOSIT_AFTER_LOSS.REAL",
        "F1",
        "F1/session-behavior-v1",
        "state",
        "deposit_after_loss",
    ),
    Marker(
        "H3",
        "F0.transition.MEAN_STAKE_INCREASE_FROM_PREVIOUS.REAL.relative",
        "F0",
        "F0/session-aggregates-v1",
        "transition",
        "stake_increase",
    ),
    Marker(
        "H5",
        "F0.state.LONG_SESSION.all",
        "F0",
        "F0/session-aggregates-v1",
        "state",
        "long_session",
    ),
)


def baseline_config() -> dict:
    """The baseline definitions as data (hashed into every result with `config_sha256`)."""
    return {
        "methods": list(METHODS),
        "random": {"score": "constant 0 (all rows tied)"},
        "activity_volume": {"column": ACTIVITY_COLUMN},
        "marker_rule": {
            "markers": [asdict(m) for m in MARKERS],
            "window": (
                f"unit end in (c - {MARKER_WINDOW_DAYS} days, c - {CLOSURE_DELAY_HOURS} hour)"
            ),
            "window_days": MARKER_WINDOW_DAYS,
            "closure_delay_hours": CLOSURE_DELAY_HOURS,
            "state_unit_end": "sessions.last_activity_utc",
            "transition_unit_end": "last_activity_utc of session_links.to_session_id",
            "fired": "value == 1 in at least one unit in the window; null is not fired",
            "score": "number of the three markers fired (0 to 3)",
            "operating_point": "alert when 2 or more markers fire",
        },
    }


def config_sha256(config: dict | None = None) -> str:
    """SHA-256 of the canonical JSON of the baseline configuration."""
    payload = json.dumps(config or baseline_config(), sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------------------------------------
# Pure scoring functions
# --------------------------------------------------------------------------------------------


def _finite(values, name: str) -> np.ndarray:
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} has null or non-finite values; the baseline is undefined")
    return x


def random_scores(n_rows: int) -> np.ndarray:
    """Random ranking: every row gets the same score, so ties are shared uniformly."""
    return np.zeros(int(n_rows), dtype="float64")


def activity_volume_scores(rounds_7d) -> np.ndarray:
    """Activity volume: rounds in sessions that ended in `(c - 7 days, c - 1 hour)`."""
    return _finite(rounds_7d, ACTIVITY_COLUMN)


def marker_rule_scores(fired: Mapping[str, np.ndarray]) -> np.ndarray:
    """Marker rule: the number of markers fired at each row (one boolean array per marker)."""
    if not fired:
        raise ValueError("No markers given")
    arrays = [np.asarray(v, dtype=bool) for v in fired.values()]
    if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 1:
        raise ValueError("Marker arrays must be one-dimensional and aligned")
    return np.sum(arrays, axis=0).astype("float64")


# --------------------------------------------------------------------------------------------
# Marker windows
# --------------------------------------------------------------------------------------------


def marker_values(values) -> np.ndarray:
    """Marker values as float64 with NaN for null; raises unless every value is 0, 1, or null."""
    if isinstance(values, pd.Series):
        x = values.astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    else:
        x = np.asarray(values, dtype="float64")
    ok = np.isnan(x) | (x == 0) | (x == 1)
    if not ok.all():
        raise ValueError("Marker values must be 0, 1, or null")
    return x


def _sorted_units(players: np.ndarray, units: pd.DataFrame):
    """Units sorted by player and end time, with prefix sums of evaluable and fired units.

    Returns the end times, each player's slice bounds into them, and the two prefix sums
    (length `units + 1`), so that a window's counts are differences of prefix sums.
    """
    code = np.searchsorted(players, units["player_id"].astype(str).to_numpy())
    end = utc_ns(units["end_utc"])
    val = marker_values(units["value"])
    order = np.lexsort((end, code))
    code, end, val = code[order], end[order], val[order]

    starts = np.searchsorted(code, np.arange(players.size), side="left")
    stops = np.searchsorted(code, np.arange(players.size), side="right")
    cum_evaluable = np.concatenate([[0], np.cumsum(~np.isnan(val))])
    cum_fired = np.concatenate([[0], np.cumsum(val == 1)])
    return end, starts, stops, cum_evaluable, cum_fired


def marker_window_counts(
    rows: pd.DataFrame,
    units: pd.DataFrame,
    *,
    window_days: int = MARKER_WINDOW_DAYS,
    closure_delay_hours: int = CLOSURE_DELAY_HOURS,
) -> pd.DataFrame:
    """Per row: units, evaluable units, and fired units that ended in `(c - w, c - delay)`.

    - `rows`: `player_id` and `cutoff` (UTC) per row.
    - `units`: one marker's dated units, with `player_id`, `end_utc` (UTC), and `value`
      (0, 1, or null). A unit is evaluable when its value is not null, and fired when it is 1.

    Both bounds are strict: a unit that ended exactly at `c - w` or at `c - delay` is outside.
    Returns a frame aligned with `rows` (same index) with integer columns `n_units`,
    `n_evaluable`, and `n_fired`.
    """
    cut = utc_ns(rows["cutoff"])
    pid = rows["player_id"].astype(str).to_numpy()
    players = np.unique(np.concatenate([pid, units["player_id"].astype(str).to_numpy()]))
    end, starts, stops, cum_evaluable, cum_fired = _sorted_units(players, units)

    # Per player, binary-search the window bounds in its sorted unit ends: `side="right"` at
    # `c - w` and `side="left"` at `c - delay` exclude units that end exactly on a bound.
    lo_t = cut - window_days * NS_PER_DAY
    hi_t = cut - closure_delay_hours * NS_PER_HOUR
    lo = np.zeros(cut.size, dtype="int64")
    hi = np.zeros(cut.size, dtype="int64")
    row_player = np.searchsorted(players, pid)
    order = np.argsort(row_player, kind="stable")
    row_players, group_start = np.unique(row_player[order], return_index=True)
    for p, r in zip(row_players, np.split(order, group_start[1:]), strict=True):
        first, ends = starts[p], end[starts[p] : stops[p]]
        hi[r] = first + np.searchsorted(ends, hi_t[r], side="left")
        lo[r] = np.minimum(first + np.searchsorted(ends, lo_t[r], side="right"), hi[r])

    return pd.DataFrame(
        {
            "n_units": hi - lo,
            "n_evaluable": cum_evaluable[hi] - cum_evaluable[lo],
            "n_fired": cum_fired[hi] - cum_fired[lo],
        },
        index=rows.index,
    )


def date_units(
    marker: Marker,
    frame: pd.DataFrame,
    sessions: pd.DataFrame,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach each marker unit's end time: its session's end, or its destination session's end.

    - `frame`: the marker's keys (`player_id` with `session_id`, or with `transition_id`) and
      its value column (named `marker.column`).
    - `sessions`: `player_id`, `session_id`, `last_activity_utc`.
    - `links` (transition markers): `player_id`, `transition_id`, `to_session_id`.

    Returns `player_id`, `end_utc`, and `value`. Every unit must find its end time.
    """
    if marker.scope == "state":
        keyed = frame[["player_id", "session_id", marker.column]]
    elif marker.scope == "transition":
        if links is None:
            raise ValueError("Transition markers need session links")
        keyed = frame[["player_id", "transition_id", marker.column]].merge(
            links[["player_id", "transition_id", "to_session_id"]],
            on=["player_id", "transition_id"],
            how="left",
            validate="1:1",
        )
        if keyed["to_session_id"].isna().any():
            raise ValueError("Some transition units have no session link")
        keyed = keyed.rename(columns={"to_session_id": "session_id"})
    else:
        raise ValueError(f"Unsupported marker scope {marker.scope!r}")
    dated = keyed.merge(
        sessions[["player_id", "session_id", "last_activity_utc"]],
        on=["player_id", "session_id"],
        how="left",
        validate="m:1",
    )
    if dated["last_activity_utc"].isna().any():
        raise ValueError(f"Some {marker.column} units have no session end")
    return pd.DataFrame(
        {
            "player_id": dated["player_id"].astype(str).to_numpy(),
            "end_utc": dated["last_activity_utc"].to_numpy(),
            "value": marker_values(dated[marker.column]),
        }
    ).assign(end_utc=lambda d: pd.to_datetime(d["end_utc"], utc=True))


def marker_rule_table(
    rows: pd.DataFrame, units: Mapping[str, pd.DataFrame], markers=MARKERS
) -> pd.DataFrame:
    """Per row and marker: `<short>_units`, `<short>_evaluable`, and `<short>_fired`; then
    `n_markers_evaluable` and the marker-rule `score`.

    `units` maps each marker column to its dated units (see `date_units`).
    """
    out = pd.DataFrame(index=rows.index)
    fired = {}
    for m in markers:
        counts = marker_window_counts(rows, units[m.column])
        out[f"{m.short}_units"] = counts["n_units"].astype("int32")
        out[f"{m.short}_evaluable"] = counts["n_evaluable"].to_numpy() > 0
        out[f"{m.short}_fired"] = counts["n_fired"].to_numpy() > 0
        fired[m.column] = out[f"{m.short}_fired"].to_numpy()
    out["n_markers_evaluable"] = sum(out[f"{m.short}_evaluable"].astype(int) for m in markers)
    out["score"] = marker_rule_scores(fired)
    return out


def baseline_scores(features: pd.DataFrame, marker_table: pd.DataFrame) -> pd.DataFrame:
    """The three baseline scores per row, from snapshot columns and the marker-rule table."""
    if not features.index.equals(marker_table.index):
        raise ValueError("Snapshot rows and marker table must share the same index")
    return pd.DataFrame(
        {
            "player_id": features["player_id"].astype(str).to_numpy(),
            "cutoff": features["cutoff"].to_numpy(),
            "random": random_scores(len(features)),
            "activity_volume": activity_volume_scores(features[ACTIVITY_COLUMN]),
            "marker_rule": marker_table["score"].to_numpy(),
        },
        index=features.index,
    ).assign(cutoff=lambda d: pd.to_datetime(d["cutoff"], utc=True))


# --------------------------------------------------------------------------------------------
# Reading markers from the verified release
# --------------------------------------------------------------------------------------------


def arrow_sha256(table: pa.Table) -> str:
    """SHA-256 of a table's Arrow IPC stream (canonical for identical schema and values)."""
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table.combine_chunks())
    return sha256(sink.getvalue()).hexdigest()


def _iter_marker_shards(partition: str, markers=MARKERS) -> Iterator[tuple[str, dict, dict]]:
    """Per shard: its Common sessions and links, and one release batch per marker.

    Raises unless the marker release and Common have the same shards, in the same order.
    """
    release = open_feature_release(partition)
    readers = {
        m.column: release.read_markers(m.family, m.representation, m.scope, partition)
        for m in markers
    }
    for shard in shards(partition):
        sessions = read_common_shard(
            partition, shard, "sessions", ["player_id", "session_id", "last_activity_utc"]
        )
        links = read_common_shard(
            partition, shard, "session_links", ["player_id", "transition_id", "to_session_id"]
        )
        batches = {}
        for m in markers:
            batch = next(readers[m.column], None)
            if batch is None or batch.shard != shard:
                found = "no shard" if batch is None else f"shard {batch.shard}"
                raise ValueError(f"Marker release has {found} where Common has {shard}")
            batches[m.column] = batch
        yield shard, {"sessions": sessions, "links": links}, batches

    for reader in readers.values():
        if next(reader, None) is not None:
            raise ValueError("Marker release has more shards than Common")


def _used_table(batch, marker: Marker) -> pa.Table:
    """The keys of a release batch plus the one marker column that the rule uses."""
    return pa.Table.from_arrays(
        [*batch.keys.columns, batch.values[marker.column]],
        names=[*batch.keys.column_names, marker.column],
    )


def _marker_provenance(
    marker: Marker, units: pd.DataFrame, chain: str, releases: set[tuple[str, str]]
) -> dict:
    """What was read for one marker: its release, a digest of the values used, and counts."""
    if len(releases) != 1:
        raise ValueError("Marker batches come from more than one release generation")
    ((manifest, generation),) = releases
    return {
        "view": [marker.family, marker.representation, marker.scope],
        "release_manifest_sha256": manifest,
        "generation_id": generation,
        "keys_and_values_sha256_chain": chain,
        "units": len(units),
        "units_evaluable": int(np.isfinite(units["value"]).sum()),
        "units_fired": int((units["value"] == 1).sum()),
    }


def read_marker_units(partition: str, markers=MARKERS) -> tuple[dict[str, pd.DataFrame], dict]:
    """Dated units per marker column for one partition, with checksums of what was read.

    The release reader verifies every shard file against the pinned release manifest. The
    returned provenance also holds, per marker, a SHA-256 chained over the per-shard Arrow
    digests of the keys plus the one marker column used, and the units and value counts.
    """
    frames: dict[str, list[pd.DataFrame]] = {m.column: [] for m in markers}
    chains = {m.column: sha256() for m in markers}
    releases: dict[str, set] = {m.column: set() for m in markers}
    n_shards = 0
    for _, common, batches in _iter_marker_shards(partition, markers):
        n_shards += 1
        for m in markers:
            batch = batches[m.column]
            used = _used_table(batch, m)
            chains[m.column].update(arrow_sha256(used).encode())
            prov = batch.provenance
            releases[m.column].add((prov["release_manifest_sha256"], prov["generation_id"]))
            frames[m.column].append(
                date_units(m, used.to_pandas(), common["sessions"], common["links"])
            )

    units = {m.column: pd.concat(frames[m.column], ignore_index=True) for m in markers}
    provenance = {
        "partition": partition,
        "shards": n_shards,
        "common_sha256sums_sha256": ensure_verified(common_dir(partition)),
        "markers": {
            m.column: _marker_provenance(
                m, units[m.column], chains[m.column].hexdigest(), releases[m.column]
            )
            for m in markers
        },
    }
    return units, provenance
