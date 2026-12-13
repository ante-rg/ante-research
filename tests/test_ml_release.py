"""Tests of the release reader helpers on small synthetic files (no real data)."""

from decimal import Decimal
from hashlib import sha256
import json
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ante import ml_release


@pytest.fixture
def common_root(tmp_path, monkeypatch):
    """A one-shard synthetic `ml-common/train` tree with checksums and no delivery pins."""
    root = tmp_path / "ml-common"
    component = root / "train" / "common"
    shard = component / "tables" / "shard-0000"
    shard.mkdir(parents=True)
    sessions = pa.table(
        {
            "player_id": ["p1", "p1"],
            "session_id": ["s1", "s2"],
            "start_utc": pd.to_datetime(["2026-01-01T00:00Z", "2026-01-02T00:00Z"]),
            "last_activity_utc": pd.to_datetime(["2026-01-01T03:00Z", "2026-01-02T05:00Z"]),
            "eligible_round_count": [10, 0],
        }
    )
    pq.write_table(sessions, shard / "sessions.parquet")
    (component / "manifest.json").write_text(
        json.dumps({"partition": "train", "shards": ["shard-0000"]})
    )
    lines = []
    for path in sorted(p for p in component.rglob("*") if p.is_file()):
        digest = sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(component)}")
    (component / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(ml_release, "ML_COMMON_DIR", root)
    monkeypatch.setattr(ml_release, "DATA_PREPARATION_DIR", tmp_path / "no-data-preparation")
    monkeypatch.setattr(ml_release, "_VERIFIED", {})
    return component


def test_session_end_comes_from_last_activity_not_start(common_root):
    frame = ml_release.read_sessions_shard("train", "shard-0000")
    assert list(frame.columns) == ["player_id", "session_id", "end_utc", "round_count"]
    expected = pd.to_datetime(["2026-01-01T03:00Z", "2026-01-02T05:00Z"])
    assert (frame["end_utc"].to_numpy() == expected.to_numpy()).all()
    assert frame["round_count"].tolist() == [10, 0]


def test_checksum_mismatch_fails(common_root):
    path = common_root / "tables" / "shard-0000" / "sessions.parquet"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ml_release.read_sessions_shard("train", "shard-0000")


def test_unmatched_feature_keys_fail():
    sessions = pd.DataFrame({"player_id": ["p1", "p1"], "session_id": ["s1", "s2"]})
    good = pd.DataFrame({"player_id": ["p1", "p1"], "session_id": ["s2", "s1"], "f0__x": [2, 1]})
    joined = ml_release.join_session_features(sessions, good, "F0")
    assert joined["f0__x"].tolist() == [1, 2]
    bad = good.assign(session_id=["s1", "s3"])
    with pytest.raises(ValueError, match="no F0 feature row"):
        ml_release.join_session_features(sessions, bad, "F0")
    with pytest.raises(ValueError):
        ml_release.join_session_features(sessions, good.iloc[:1], "F0")


def test_deposit_cents_are_exact():
    amounts = [Decimal("0.10"), Decimal("0.20"), Decimal("1999.99"), Decimal("0.00")]
    values = pa.table({"deposit_amount_eur": pa.array(amounts, type=pa.decimal128(38, 2))})
    cents = ml_release._deposit_cents(SimpleNamespace(values=values))
    assert cents.tolist() == [10, 20, 199_999, 0]
    assert cents[:2].sum() == 30  # 0.1 + 0.2 in floating point would not be exact
    with_null = pa.table({"deposit_amount_eur": pa.array([None], type=pa.decimal128(38, 2))})
    with pytest.raises(ValueError):
        ml_release._deposit_cents(SimpleNamespace(values=with_null))


def test_internal_test_outcomes_are_refused():
    with pytest.raises(PermissionError):
        ml_release.read_outcomes_shard("internal_test", "shard-0000")
    with pytest.raises(PermissionError):
        ml_release.outcomes_dir("internal_test")
