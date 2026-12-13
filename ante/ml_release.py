"""Read the verified data-preparation release: Common tables, outcomes, and F0/F1 state features.

The feature tables are read through the authenticated release reader that ships with
`data-preparation` (`gambling_research.population.release`), exactly as its
`examples/read_population.py` does, but with absolute paths. Common tables and outcomes are
plain Parquet shards under `data/ml-common/<partition>/`. Before the first read of a component
directory in a run, every file in its `SHA256SUMS` is verified, and the digest of `SHA256SUMS`
itself is checked against the pin in `data-preparation/docs/common_delivery.md` when one exists.

Internal Test outcomes are withheld by design. This module never looks for them.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ante.config import DATA_PREPARATION_DIR, ML_COMMON_DIR, POPULATION_DIR

PARTITIONS = ("train", "validation", "internal_test")
LABELED_PARTITIONS = ("train", "validation")

# Pin of the final dataset index, copied from data-preparation/examples/read_population.py.
FINAL_INDEX_SHA256 = "e0bfc003f7ffd98d8cbfc01b185106ceb2ff0fc3b3dee6bb0f1bb356b09f4827"


def _check_partition(partition: str) -> None:
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown partition {partition!r}; expected one of {PARTITIONS}")


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def verify_checksums(component_dir: Path) -> int:
    """Verify every file listed in a component's `SHA256SUMS`; return the number checked."""
    lines = (component_dir / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        expected, name = line.split(maxsplit=1)
        path = component_dir / name.lstrip("*")
        if file_sha256(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}")
    return len(lines)


def pinned_component_digests() -> dict[str, str]:
    """`SHA256SUMS` digests pinned in data-preparation's `docs/common_delivery.md`.

    Keys are component names such as `train/common` or `validation/outcomes`.
    """
    doc = DATA_PREPARATION_DIR / "docs" / "common_delivery.md"
    if not doc.is_file():
        return {}
    pattern = re.compile(r"^\|\s*`([a-z_]+/(?:common|outcomes)|reference)`\s*\|.*`([0-9a-f]{64})`")
    return {m[1]: m[2] for m in map(pattern.match, doc.read_text().splitlines()) if m}


_VERIFIED: dict[Path, str] = {}


def ensure_verified(component_dir: Path) -> str:
    """Verify a component directory once per run; return the digest of its `SHA256SUMS`."""
    component_dir = component_dir.resolve()
    if component_dir in _VERIFIED:
        return _VERIFIED[component_dir]
    digest = file_sha256(component_dir / "SHA256SUMS")
    name = f"{component_dir.parent.name}/{component_dir.name}"
    pin = pinned_component_digests().get(name)
    if pin is None:
        logger.warning(f"No pinned SHA256SUMS digest for {name}; checking file digests only")
    elif pin != digest:
        raise ValueError(f"SHA256SUMS digest for {name} differs from the delivery pin")
    count = verify_checksums(component_dir)
    logger.info(f"Verified {count} files in {name}")
    _VERIFIED[component_dir] = digest
    return digest


def common_dir(partition: str) -> Path:
    _check_partition(partition)
    return ML_COMMON_DIR / partition / "common"


def outcomes_dir(partition: str) -> Path:
    if partition not in LABELED_PARTITIONS:
        raise PermissionError(f"Outcomes are not available for {partition!r} by design")
    return ML_COMMON_DIR / partition / "outcomes"


def shards(partition: str) -> list[str]:
    """Ordered shard names from the Common manifest."""
    ensure_verified(common_dir(partition))
    manifest = json.loads((common_dir(partition) / "manifest.json").read_text())
    if manifest.get("partition") != partition:
        raise ValueError("Common manifest partition mismatch")
    return list(manifest["shards"])


def read_common_shard(partition: str, shard: str, table: str, columns=None) -> pd.DataFrame:
    ensure_verified(common_dir(partition))
    path = common_dir(partition) / "tables" / shard / f"{table}.parquet"
    return pq.read_table(path, columns=columns).to_pandas()


def read_common(partition: str, table: str, columns=None) -> pd.DataFrame:
    """Concatenate one Common table across all shards of a partition."""
    frames = [read_common_shard(partition, s, table, columns) for s in shards(partition)]
    return pd.concat(frames, ignore_index=True)


def read_outcomes_shard(partition: str, shard: str) -> pd.DataFrame:
    """Recorded self-exclusion activations for one shard (Training and Validation only)."""
    component = outcomes_dir(partition)
    ensure_verified(component)
    path = component / "tables" / shard / "outcomes.parquet"
    columns = ["player_id", "activation_ordinal", "recorded_utc"]
    return pq.read_table(path, columns=columns).to_pandas()


def read_outcomes(partition: str) -> pd.DataFrame:
    frames = [read_outcomes_shard(partition, s) for s in shards(partition)]
    return pd.concat(frames, ignore_index=True)


SESSION_COLUMNS = {
    "player_id": "player_id",
    "session_id": "session_id",
    "last_activity_utc": "end_utc",  # session end, used for closure; never `start_utc`
    "eligible_round_count": "round_count",
}


def read_sessions_shard(partition: str, shard: str) -> pd.DataFrame:
    """Sessions with `end_utc` (from `last_activity_utc`) and total eligible `round_count`."""
    frame = read_common_shard(partition, shard, "sessions", list(SESSION_COLUMNS))
    return frame.rename(columns=SESSION_COLUMNS)


def join_session_features(sessions: pd.DataFrame, frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Left-join one family's feature rows onto sessions; every session must match exactly once."""
    keys = ["player_id", "session_id"]
    if len(frame) != len(sessions) or frame.duplicated(keys).any():
        raise ValueError(f"{label} rows do not match Common sessions one to one")
    merged = sessions.merge(frame, on=keys, how="left", indicator=True, validate="1:1")
    unmatched = int((merged.pop("_merge") != "both").sum())
    if unmatched:
        raise ValueError(f"{unmatched} sessions have no {label} feature row")
    return merged


def git_state(path: Path) -> dict:
    """Commit hash and dirty flag of the Git work tree at `path` (nulls when unavailable)."""

    def run(*args):
        result = subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def release_provenance(partition: str, with_outcomes: bool) -> dict:
    """Digests that identify the inputs of one partition build."""
    out = {
        "final_index_sha256": FINAL_INDEX_SHA256,
        "common_manifest_sha256": file_sha256(common_dir(partition) / "manifest.json"),
        "common_sha256sums_sha256": ensure_verified(common_dir(partition)),
        "data_preparation_git": git_state(DATA_PREPARATION_DIR),
    }
    _, _, freeze, pinned_json = _import_reader()
    index = pinned_json(
        POPULATION_DIR / "final-release" / freeze / "manifest.json", FINAL_INDEX_SHA256
    )
    out["feature_release_manifest_sha256"] = index["partitions"][partition]["manifest_sha256"]
    if with_outcomes:
        out["outcomes_sha256sums_sha256"] = ensure_verified(outcomes_dir(partition))
    return out


def _import_reader():
    """Make the data-preparation release reader importable without installing it."""
    src = DATA_PREPARATION_DIR / "src"
    if not src.is_dir():
        raise FileNotFoundError(f"data-preparation sources not found at {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from gambling_research.population.release import ReleaseAccess, open_release
    from gambling_research.population.scope import APPROVED_TRAINING_FREEZE, pinned_json

    return ReleaseAccess, open_release, APPROVED_TRAINING_FREEZE, pinned_json


def open_feature_release(partition: str):
    """Open one partition of the frozen feature release with its pinned manifest."""
    _check_partition(partition)
    ReleaseAccess, open_release, freeze, pinned_json = _import_reader()
    index_path = POPULATION_DIR / "final-release" / freeze / "manifest.json"
    index = pinned_json(index_path, FINAL_INDEX_SHA256)
    entry = index["partitions"][partition]
    path = POPULATION_DIR / entry["release"]
    manifest = pinned_json(path / ".current" / "manifest.json", entry["manifest_sha256"])
    return open_release(
        path,
        expected_sha256=entry["manifest_sha256"],
        access_scope=ReleaseAccess(**manifest["scope"]),
    )


@dataclass(frozen=True)
class FeatureFamily:
    """A selected session-state representation, e.g., F0 or F1."""

    family: str
    representation: str
    prefix: str


@dataclass(frozen=True)
class ShardInputs:
    shard: str
    # player_id, session_id, end_utc, round_count, `<prefix>__<feature>` columns, deposit_cents
    sessions: pd.DataFrame
    nullable: dict[str, bool]  # prefixed base feature name -> declared nullable (conditional)
    activations: pd.DataFrame | None


def _state_dictionary(batch) -> dict[str, bool]:
    fields = batch.dictionary["tables"]["states"]["fields"]
    return {f["name"]: bool(f["nullable"]) for f in fields if f.get("role") == "predictor"}


def _values_frame(batch, prefix: str) -> pd.DataFrame:
    values: pa.Table = batch.values
    arrays = [pc_cast_float(values[name]) for name in values.column_names]
    names = [f"{prefix}__{name}" for name in values.column_names]
    frame = pa.Table.from_arrays(arrays, names=names).to_pandas()
    keys = batch.keys.select(["player_id", "session_id"]).to_pandas()
    return pd.concat([keys, frame], axis=1)


def _deposit_cents(batch) -> np.ndarray:
    """Exact EUR deposit cents per session from F0 `deposit_amount_eur` (decimal, 2 places)."""
    column = batch.values["deposit_amount_eur"]
    if column.null_count:
        raise ValueError("Null F0 deposit amounts; exact deposit sums are undefined")
    if column.type.scale != 2:
        raise ValueError("Unexpected scale for deposit_amount_eur")
    cents = [value.scaleb(2) for value in column.to_pylist()]
    if any(c != c.to_integral_value() for c in cents):
        raise ValueError("Deposit amounts are not whole cents")
    return np.array([int(c) for c in cents], dtype="int64")


def pc_cast_float(column: pa.ChunkedArray) -> pa.ChunkedArray:
    """Cast integer and decimal feature columns to float64; nulls stay null."""
    return column.cast(pa.float64())


def iter_shard_inputs(
    partition: str,
    families: list[FeatureFamily],
    with_outcomes: bool,
) -> Iterator[ShardInputs]:
    """Yield, per shard, sessions with joined state features and (optionally) activations."""
    if with_outcomes and partition not in LABELED_PARTITIONS:
        raise PermissionError(f"Outcomes are not available for {partition!r} by design")
    release = open_feature_release(partition)
    readers = [
        release.read_features(f.family, f.representation, "state", partition) for f in families
    ]
    for shard in shards(partition):
        sessions = read_sessions_shard(partition, shard)
        nullable: dict[str, bool] = {}
        for family, reader in zip(families, readers, strict=True):
            batch = next(reader)
            if batch.shard != shard:
                raise ValueError(f"Release shard {batch.shard} does not match Common {shard}")
            frame = _values_frame(batch, family.prefix)
            if family.family == "F0":
                frame["deposit_cents"] = _deposit_cents(batch)
            sessions = join_session_features(sessions, frame, f"{family.family} ({shard})")
            for name, flag in _state_dictionary(batch).items():
                nullable[f"{family.prefix}__{name}"] = flag
        if "deposit_cents" not in sessions.columns:
            raise ValueError("Exact deposit sums need the F0 representation")
        activations = read_outcomes_shard(partition, shard) if with_outcomes else None
        yield ShardInputs(shard, sessions, nullable, activations)
    for reader in readers:
        if next(reader, None) is not None:
            raise ValueError("Feature release has more shards than Common")
