"""Tests for the ante-app artifacts folder, on synthetic data only."""

import json
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from ante.modeling import artifacts as A


def raw_sessions() -> pd.DataFrame:
    hour = 3_600 * 1_000_000_000
    rows = [
        # player, ordinal, end, duration, deposits, deposit cents, net cents
        ("b", 0, "2021-11-01T22:59:59Z", hour, 0, 0, 0),
        ("a", 1, "2021-11-02T12:00:00Z", 2 * hour, 3, 3000, -1),
        ("a", 0, "2021-11-01T23:00:00Z", 1_999_999_999, 1, 1050, 250),
        ("a", 2, "2021-11-02T13:00:00Z", 2 * hour, 3, 10, 0),
        ("a", 3, "2021-11-04T13:00:00Z", 2 * hour - 1, 3, 10, -5),
    ]
    out = pd.DataFrame(
        rows,
        columns=[
            "player_id",
            "session_ordinal",
            "last_activity_utc",
            "duration_ns",
            "deposit_count",
            "deposit_cents",
            "net_cents",
        ],
    )
    out["last_activity_utc"] = pd.to_datetime(out["last_activity_utc"], utc=True)
    return out


def test_pseudonyms_are_stable_and_keyed():
    ids = A.pseudonyms(["x", "y", "x"], b"k" * 32)
    assert ids["x"] == A.pseudonyms(["x"], b"k" * 32)["x"]
    assert ids["x"] != A.pseudonyms(["x"], b"q" * 32)["x"]
    assert ids["x"] != ids["y"]
    assert all(len(v) == 17 and v[0] == "R" and int(v[1:], 16) >= 0 for v in ids.values())


def test_brand_codes_follow_the_numeric_order():
    assert A.brand_codes([3218, 154, 1385, 2716, 2440, 154]) == {
        154: "P1",
        1385: "P2",
        2440: "P3",
        2716: "P4",
        3218: "P5",
    }
    with pytest.raises(ValueError, match="5 brands"):
        A.brand_codes([1, 2])


def test_session_day_adds_one_hour():
    ends = pd.Series(
        pd.to_datetime(["2021-11-01T22:59:59Z", "2021-11-01T23:00:00Z", "2021-11-02T00:00:00Z"])
    )
    assert A.session_day(ends).tolist() == [0, 1, 1]


def test_cutoff_day():
    cutoffs = pd.Series(pd.to_datetime(["2021-11-08T00:00Z", "2026-10-19T00:00Z"]))
    assert A.cutoff_day(cutoffs).tolist() == [7, 1813]
    with pytest.raises(ValueError, match="Monday"):
        A.cutoff_day(pd.Series(pd.to_datetime(["2021-11-09T00:00Z"])))


def test_sessions_activity_and_players():
    sessions = A.sessions_table(raw_sessions())
    a = sessions[sessions["player_id"] == "a"]
    assert a["session_no"].tolist() == [1, 2, 3, 4]
    assert a["day"].tolist() == [1, 1, 1, 3]
    assert a["duration_s"].tolist() == [1, 7200, 7200, 7199]
    assert a["net_result_eur"].tolist() == [2.5, -0.01, 0.0, -0.05]
    # The second has 2 hours, 3 deposits, and a loss; the others miss one condition each.
    assert a["is_chase"].tolist() == [False, True, False, False]

    activity = A.activity_table(sessions).set_index(["player_id", "day"])
    day = activity.loc[("a", 1)]
    assert day["sessions_n"] == 3 and day["deposits_n"] == 7 and day["chase_sessions_n"] == 1
    assert day["deposits_eur"] == 40.6 and day["net_result_eur"] == 2.49
    assert day["play_minutes"] == pytest.approx(14401 / 60)

    players = A.players_table(sessions, {"a": "P1", "b": "P2"}).set_index("player_id")
    assert players.loc["a", ["first_day", "last_day", "session_count"]].tolist() == [1, 3, 4]
    assert players.loc["a", "deposit_count"] == 10
    with pytest.raises(ValueError, match="no brand"):
        A.players_table(sessions, {"a": "P1"})


def test_sessions_out_of_time_order_are_rejected():
    raw = raw_sessions()
    raw.loc[raw["session_ordinal"] == 3, "last_activity_utc"] = pd.Timestamp(
        "2021-11-01", tz="UTC"
    )
    with pytest.raises(ValueError, match="does not follow time"):
        A.sessions_table(raw)


def test_rule_flags_need_two_markers():
    rows = pd.DataFrame({"player_id": ["a", "b", "c"], "day": [7, 7, 14]})
    table = pd.DataFrame(
        {
            "score": [2, 1, 3],
            "deposit_after_loss_fired": [True, True, True],
            "stake_increase_fired": [False, False, True],
            "long_session_fired": [True, False, True],
        }
    )
    flags = A.rule_flags_table(rows, table)
    assert flags["player_id"].tolist() == ["a", "a", "c", "c", "c"]
    assert flags["rule_id"].tolist()[:2] == ["marker_deposit_after_loss", "marker_long_session"]
    assert flags["rule_text"].str.len().gt(0).all()


def test_metric_rows():
    def m(value, low, high):
        return {"estimate": value, "ci_low": low, "ci_high": high}

    results = {
        f"{p}/{k}": v
        for p in ("p05", "p20")
        for k, v in {
            "A": m(0.4, -0.1, 1.2),
            "B": m(0.3, None, None),
            "median_lead_days": m(5.04, 4, 6),
        }.items()
    }
    rows = A.metric_rows({"model": results, "rules": results}, "training_cv")
    assert len(rows) == 8
    assert (rows[0]["early_recall_low"], rows[0]["early_recall_high"]) == (0.0, 1.0)
    assert rows[0]["median_lead_days"] == 5.0
    assert rows[1]["min_lead_days"] == 7
    assert rows[1]["median_lead_days"] is None and rows[1]["early_recall_low"] is None


def test_model_card_has_no_empty_text():
    card = A.model_card("v1", "2026-01-01T00:00:00+00:00", 1813, [])
    json.dumps(card, allow_nan=False)
    assert card["day_zero"] == "2021-11-01" and card["synthetic"] is False
    for key in ("summary", "label_definition", "intended_use", "data_protection", "ethical_risks"):
        assert card[key].strip()
    assert any("round up" in x for x in card["limits"])


def test_write_table_rejects_nulls(tmp_path):
    activity = A.activity_table(A.sessions_table(raw_sessions()))
    A.write_table(activity, "daily_activity", tmp_path)
    table = pq.read_table(tmp_path / "daily_activity.parquet")
    assert table.schema.names == A.SCHEMAS["daily_activity"].names
    activity["net_result_eur"] = np.nan
    with pytest.raises(ValueError, match="nulls"):
        A.write_table(activity, "daily_activity", tmp_path)


def test_empty_table_has_no_row_groups(tmp_path):
    empty = pd.DataFrame(columns=A.SCHEMAS["review_sample"].names)
    A.write_table(empty, "review_sample", tmp_path)
    file = pq.ParquetFile(tmp_path / "review_sample.parquet")
    assert file.metadata.num_row_groups == 0
    assert file.schema_arrow.names == A.SCHEMAS["review_sample"].names


def test_archive_is_reproducible_and_unpacks_to_the_version_folder(tmp_path):
    folder = tmp_path / "v1"
    folder.mkdir()
    (folder / "a.txt").write_text("x")
    first = A.write_archive(folder, tmp_path / "one.zip")
    assert first == A.write_archive(folder, tmp_path / "two.zip")
    assert zipfile.ZipFile(tmp_path / "one.zip").namelist() == ["v1/a.txt"]
    assert (tmp_path / "one.zip.sha256").read_text() == f"{first}  one.zip\n"


def test_key_is_created_once(tmp_path):
    path = tmp_path / "k" / ".secret"
    key = A.load_or_create_key(path)
    assert len(key) == 32 and A.load_or_create_key(path) == key
    assert path.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("partition", ["internal_test", "train"])
def test_other_partitions_are_refused(partition, tmp_path):
    result = CliRunner().invoke(
        A.app, ["--partition", partition, "--output-dir", str(tmp_path / "out")]
    )
    assert result.exit_code == 2
    assert not (tmp_path / "out").exists()
