"""Tests of the baselines (`docs/baselines.md`) on hand-built synthetic data.

No real records are used. Times are around one weekly cutoff `C` (Monday 00:00 UTC). The marker
window is `(C - 7 days, C - 1 hour)`, with both bounds strict.
"""

import numpy as np
import pandas as pd
import pytest

from ante.baselines import (
    MARKERS,
    activity_volume_scores,
    baseline_config,
    baseline_scores,
    config_sha256,
    date_units,
    marker_rule_scores,
    marker_rule_table,
    marker_values,
    marker_window_counts,
    random_scores,
)

C = pd.Timestamp("2026-03-09T00:00:00Z")
C2 = C + pd.Timedelta(days=7)
NS = pd.Timedelta(1, "ns")
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def rows(*items):
    return pd.DataFrame(
        {"player_id": [p for p, _ in items], "cutoff": pd.to_datetime([c for _, c in items])}
    )


def units(*items):
    return pd.DataFrame(
        {
            "player_id": [p for p, _, _ in items],
            "end_utc": pd.to_datetime([e for _, e, _ in items], utc=True),
            "value": pd.array([v for _, _, v in items], dtype="Int8"),
        }
    )


# --------------------------------------------------------------------------------------------
# Window boundaries
# --------------------------------------------------------------------------------------------


def test_unit_ending_exactly_at_c_minus_1h_is_excluded():
    r = rows(("a", C))
    out = marker_window_counts(r, units(("a", C - HOUR, 1)))
    assert out.loc[0, "n_units"] == 0 and out.loc[0, "n_fired"] == 0
    out = marker_window_counts(r, units(("a", C - HOUR - NS, 1)))
    assert out.loc[0, "n_units"] == 1 and out.loc[0, "n_fired"] == 1


def test_unit_ending_exactly_at_c_minus_7d_is_excluded():
    r = rows(("a", C))
    out = marker_window_counts(r, units(("a", C - 7 * DAY, 1)))
    assert out.loc[0, "n_units"] == 0 and out.loc[0, "n_fired"] == 0
    out = marker_window_counts(r, units(("a", C - 7 * DAY + NS, 1)))
    assert out.loc[0, "n_units"] == 1 and out.loc[0, "n_fired"] == 1


def test_units_after_the_cutoff_are_excluded():
    out = marker_window_counts(rows(("a", C)), units(("a", C, 1), ("a", C + HOUR, 1)))
    assert out.loc[0].tolist() == [0, 0, 0]


def test_null_counts_as_not_fired_and_not_evaluable():
    u = units(("a", C - 2 * DAY, None), ("a", C - 3 * DAY, 0), ("b", C - 2 * DAY, None))
    out = marker_window_counts(rows(("a", C), ("b", C)), u)
    # a: two units, one evaluable (the 0), none fired. b: one unit, null only.
    assert out.loc[0].tolist() == [2, 1, 0]
    assert out.loc[1].tolist() == [1, 0, 0]


def test_counts_per_row_and_account_with_several_cutoffs():
    u = units(
        ("a", C - 6 * DAY, 1),  # in C's window only
        ("a", C + 2 * DAY, 0),  # in C2's window, evaluable, not fired
        ("a", C + 3 * DAY, 1),  # in C2's window, fired
        ("b", C - DAY, 1),  # another account: never leaks into a's rows
    )
    r = rows(("a", C2), ("a", C), ("c", C))  # unsorted rows; c has no units
    out = marker_window_counts(r, u)
    assert out.loc[0].tolist() == [2, 2, 1]
    assert out.loc[1].tolist() == [1, 1, 1]
    assert out.loc[2].tolist() == [0, 0, 0]
    assert out.index.equals(r.index)


def test_marker_values_are_checked():
    assert np.isnan(marker_values(pd.Series([1, None, 0], dtype="Int8"))[1])
    with pytest.raises(ValueError, match="0, 1, or null"):
        marker_values(pd.Series([2], dtype="Int8"))


def test_naive_timestamps_are_rejected():
    r = pd.DataFrame({"player_id": ["a"], "cutoff": [pd.Timestamp("2026-03-09")]})
    with pytest.raises(ValueError, match="timezone-aware"):
        marker_window_counts(r, units(("a", C - DAY, 1)))


# --------------------------------------------------------------------------------------------
# Dating units: state by its session, transition by the destination session's end
# --------------------------------------------------------------------------------------------

STATE = next(m for m in MARKERS if m.scope == "state")
TRANSITION = next(m for m in MARKERS if m.scope == "transition")


def sessions(*items):
    return pd.DataFrame(
        {
            "player_id": [p for p, _, _ in items],
            "session_id": [s for _, s, _ in items],
            "last_activity_utc": pd.to_datetime([e for _, _, e in items], utc=True),
        }
    )


def test_transition_is_dated_by_the_end_of_its_destination_session():
    sess = sessions(
        ("a", "s1", C - 8 * DAY),  # before the window
        ("a", "s2", C - 2 * DAY),  # in the window
        ("a", "s3", C - 30 * pd.Timedelta(minutes=1)),  # ends after c - 1h
    )
    links = pd.DataFrame(
        {
            "player_id": ["a", "a"],
            "transition_id": ["t12", "t23"],
            "to_session_id": ["s2", "s3"],
        }
    )
    frame = pd.DataFrame(
        {
            "player_id": ["a", "a"],
            "transition_id": ["t12", "t23"],
            TRANSITION.column: pd.array([1, 1], dtype="Int8"),
        }
    )
    dated = date_units(TRANSITION, frame, sess, links)
    assert dated["end_utc"].tolist() == [C - 2 * DAY, C - 30 * pd.Timedelta(minutes=1)]
    out = marker_window_counts(rows(("a", C)), dated)
    # t12 counts (its origin s1 ended before the window, but its destination s2 is inside).
    # t23 does not: its origin s2 is inside, but its destination s3 ended after c - 1 hour.
    assert out.loc[0].tolist() == [1, 1, 1]


def test_state_unit_is_dated_by_its_own_session():
    sess = sessions(("a", "s1", C - 2 * DAY), ("a", "s2", C - HOUR))
    frame = pd.DataFrame(
        {
            "player_id": ["a", "a"],
            "session_id": ["s2", "s1"],
            STATE.column: pd.array([1, None], dtype="Int8"),
        }
    )
    dated = date_units(STATE, frame, sess)
    assert dated["end_utc"].tolist() == [C - HOUR, C - 2 * DAY]
    # s2 ended exactly at c - 1h (excluded); s1 is in the window but null.
    assert marker_window_counts(rows(("a", C)), dated).loc[0].tolist() == [1, 0, 0]


def test_units_without_an_end_time_are_rejected():
    sess = sessions(("a", "s1", C - 2 * DAY))
    frame = pd.DataFrame(
        {"player_id": ["a"], "session_id": ["s9"], STATE.column: pd.array([1], dtype="Int8")}
    )
    with pytest.raises(ValueError, match="no session end"):
        date_units(STATE, frame, sess)
    links = pd.DataFrame({"player_id": ["a"], "transition_id": ["t1"], "to_session_id": ["s1"]})
    frame = pd.DataFrame(
        {
            "player_id": ["a"],
            "transition_id": ["t9"],
            TRANSITION.column: pd.array([1], dtype="Int8"),
        }
    )
    with pytest.raises(ValueError, match="no session link"):
        date_units(TRANSITION, frame, sess, links)


# --------------------------------------------------------------------------------------------
# Marker rule table and scores
# --------------------------------------------------------------------------------------------


def test_marker_rule_table_counts_fired_markers():
    h1, h3, h5 = (m.column for m in MARKERS)
    u = {
        h1: units(("a", C - DAY, 1), ("b", C - DAY, None)),
        h3: units(("a", C - 2 * DAY, 1), ("b", C - 2 * DAY, 0)),
        h5: units(("a", C - DAY, 0), ("b", C - DAY, 1)),
    }
    table = marker_rule_table(rows(("a", C), ("b", C), ("c", C)), u)
    assert table["score"].tolist() == [2.0, 1.0, 0.0]
    assert table["n_markers_evaluable"].tolist() == [3, 2, 0]
    assert table["deposit_after_loss_evaluable"].tolist() == [True, False, False]
    assert table["deposit_after_loss_fired"].tolist() == [True, False, False]
    assert table["stake_increase_fired"].tolist() == [True, False, False]
    assert table["long_session_fired"].tolist() == [False, True, False]


def test_marker_rule_scores_sum_markers():
    fired = {"x": [True, False, True], "y": [True, False, False], "z": [True, True, False]}
    assert marker_rule_scores(fired).tolist() == [3.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        marker_rule_scores({"x": [True], "y": [True, False]})


# --------------------------------------------------------------------------------------------
# Random ranking and activity volume
# --------------------------------------------------------------------------------------------


def test_random_scores_are_constant():
    s = random_scores(5)
    assert s.shape == (5,) and np.unique(s).size == 1


def test_activity_volume_passes_rounds_through_and_rejects_nulls():
    assert activity_volume_scores([0, 3, 250]).tolist() == [0.0, 3.0, 250.0]
    with pytest.raises(ValueError, match="undefined"):
        activity_volume_scores([1.0, np.nan])


def test_baseline_scores_frame():
    features = pd.DataFrame(
        {
            "player_id": ["a", "b"],
            "cutoff": pd.to_datetime([C, C]),
            "feat__act__n_rounds_7d": [10.0, 0.0],
        }
    )
    table = pd.DataFrame({"score": [1.0, 3.0]})
    out = baseline_scores(features, table)
    assert out.columns.tolist() == [
        "player_id",
        "cutoff",
        "random",
        "activity_volume",
        "marker_rule",
    ]
    assert out["activity_volume"].tolist() == [10.0, 0.0]
    assert out["marker_rule"].tolist() == [1.0, 3.0]
    with pytest.raises(ValueError, match="same index"):
        baseline_scores(features, table.set_axis([5, 6]))


def test_config_hash_is_stable_and_sensitive():
    config = baseline_config()
    assert config_sha256(config) == config_sha256(baseline_config())
    config["marker_rule"]["window_days"] = 14
    assert config_sha256(config) != config_sha256()
    assert [m["hypothesis"] for m in baseline_config()["marker_rule"]["markers"]] == [
        "H1",
        "H3",
        "H5",
    ]
