"""Leakage and protocol tests for weekly snapshots on small synthetic data."""

import numpy as np
import pandas as pd
import pytest

from ante.snapshots import (
    FEATURE_PREFIX,
    SnapshotConfig,
    build_snapshots,
    check_feature_names,
    cohort_flow,
    cutoff_grid,
    feature_columns,
)

C = pd.Timestamp("2026-06-15T00:00:00Z")  # a Monday
DAY = pd.Timedelta(days=1)
BASES = {"f0__stake": False, "f1__loss_to_deposit": True}
CONFIG = SnapshotConfig()


def sessions(*specs):
    """specs: (player_id, end_utc, stake, loss_to_deposit[, round_count, deposit_cents])."""
    rows = [
        {
            "player_id": spec[0],
            "session_id": f"{spec[0]}-{i}",
            "end_utc": spec[1],
            "f0__stake": spec[2],
            "f1__loss_to_deposit": spec[3],
            "round_count": spec[4] if len(spec) > 4 else 0,
            "deposit_cents": spec[5] if len(spec) > 5 else 0,
        }
        for i, spec in enumerate(specs)
    ]
    return pd.DataFrame(rows)


def activations(*specs):
    return pd.DataFrame(
        [
            {"player_id": p, "activation_ordinal": i + 1, "recorded_utc": t}
            for i, (p, t) in enumerate(specs)
        ]
    )


def build(sess, acts=None, *, with_labels=True, cutoffs=None, config=CONFIG):
    if with_labels and acts is None:
        acts = activations()
    cutoffs = pd.DatetimeIndex([C]) if cutoffs is None else cutoffs
    return build_snapshots(sess, BASES, config, acts, with_labels=with_labels, cutoffs=cutoffs)


def row(table, player="a", cutoff=C):
    match = table[(table.player_id == player) & (table.cutoff == cutoff)]
    assert len(match) == 1
    return match.iloc[0]


def test_cutoffs_are_mondays_at_midnight_and_respect_follow_up():
    grid = cutoff_grid(pd.Timestamp("2026-01-01T12:00Z"), CONFIG)
    assert (grid.day_of_week == 0).all()
    assert (grid == grid.normalize()).all()
    assert str(grid.tz) == "UTC"
    assert grid[-1] + pd.Timedelta(days=7) <= CONFIG.data_end
    assert grid[-1] + pd.Timedelta(days=14) > CONFIG.data_end


def test_session_ending_30_minutes_before_cutoff_is_excluded():
    late = sessions(("a", C - pd.Timedelta(minutes=30), 5.0, np.nan))
    assert build(late).empty
    both = sessions(
        ("a", C - 2 * DAY, 1.0, np.nan), ("a", C - pd.Timedelta(minutes=30), 100.0, np.nan)
    )
    r = row(build(both))
    assert r[f"{FEATURE_PREFIX}f0__stake__last"] == 1.0
    assert r[f"{FEATURE_PREFIX}f0__stake__max_7d"] == 1.0
    assert r[f"{FEATURE_PREFIX}act__n_sessions_7d"] == 1
    # Exactly the closure delay before the cutoff is not yet known to be closed.
    assert build(sessions(("a", C - pd.Timedelta(hours=1), 2.0, np.nan))).empty
    edge = sessions(("a", C - pd.Timedelta(hours=1, nanoseconds=1), 2.0, np.nan))
    assert row(build(edge))[f"{FEATURE_PREFIX}f0__stake__last"] == 2.0


def test_recency_window_is_half_open():
    assert build(sessions(("a", C - 7 * DAY, 1.0, np.nan))).empty
    assert len(build(sessions(("a", C - 7 * DAY + pd.Timedelta(seconds=1), 1.0, np.nan)))) == 1


def test_activation_at_cutoff_makes_row_ineligible():
    sess = sessions(("a", C - DAY, 1.0, np.nan))
    assert build(sess, activations(("a", C))).empty
    assert build(sess, activations(("a", C - DAY))).empty
    just_after = build(sess, activations(("a", C + pd.Timedelta(nanoseconds=1))))
    assert row(just_after)["y_7"] == 1


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (pd.Timedelta(days=7), (1, 1, 1)),
        (pd.Timedelta(days=7, nanoseconds=1), (0, 1, 1)),
        (pd.Timedelta(days=14), (0, 1, 1)),
        (pd.Timedelta(days=14, nanoseconds=1), (0, 0, 1)),
        (pd.Timedelta(days=30), (0, 0, 1)),
        (pd.Timedelta(days=30, nanoseconds=1), (0, 0, 0)),
    ],
)
def test_label_window_boundaries(offset, expected):
    r = row(build(sessions(("a", C - DAY, 1.0, np.nan)), activations(("a", C + offset))))
    assert (r["y_7"], r["y_14"], r["y_30"]) == expected
    assert r["days_to_first_se"] == pytest.approx(offset / DAY)


def test_only_first_activation_is_a_target():
    sess = sessions(("a", C - DAY, 1.0, np.nan), ("a", C - 20 * DAY, 1.0, np.nan))
    # First activation before the cutoff, a later one inside the horizon: no row at all.
    assert build(sess, activations(("a", C - 10 * DAY), ("a", C + DAY))).empty
    # Unordered input: the earliest timestamp is the first activation.
    acts = activations(("a", C + 20 * DAY), ("a", C + 3 * DAY))
    r = row(build(sess, acts))
    assert (r["y_7"], r["days_to_first_se"]) == (1, 3.0)


def test_no_activation_gives_negatives_and_null_time():
    r = row(build(sessions(("a", C - DAY, 1.0, np.nan))))
    assert (r["y_7"], r["y_14"], r["y_30"]) == (0, 0, 0)
    assert pd.isna(r["days_to_first_se"])


def test_follow_up_flags_and_null_labels_near_data_end():
    cutoff = pd.Timestamp("2026-10-12T00:00Z")  # +7d and +14d fit, +30d does not
    sess = sessions(("a", cutoff - DAY, 1.0, np.nan))
    r = row(build(sess, cutoffs=pd.DatetimeIndex([cutoff])), cutoff=cutoff)
    assert (r["followup_complete_7d"], r["followup_complete_14d"]) == (True, True)
    assert not r["followup_complete_30d"]
    assert pd.isna(r["y_30"]) and r["y_7"] == 0


def test_aggregates_last_mean_max_change_and_support():
    sess = sessions(
        ("a", C - 40 * DAY, 10.0, 100.0),  # baseline for every window
        ("a", C - 20 * DAY, 4.0, np.nan),  # in 30d only
        ("a", C - 10 * DAY, 6.0, 50.0),  # in 14d and 30d
        ("a", C - 2 * DAY, 2.0, np.nan),  # in all windows, latest
    )
    r = row(build(sess))
    f = FEATURE_PREFIX
    assert r[f + "f0__stake__last"] == 2.0
    assert r[f + "f0__stake__mean_7d"] == 2.0
    assert r[f + "f0__stake__mean_14d"] == 4.0
    assert r[f + "f0__stake__max_30d"] == 6.0
    # Fewer than 5 earlier values: change is null and flagged.
    assert pd.isna(r[f + "f0__stake__chg_30d"]) and r[f + "f0__stake__chg_few_ref_30d"] == 1
    assert pd.isna(r[f + "f0__stake__chg_7d"]) and r[f + "f0__stake__chg_few_ref_7d"] == 1
    assert r[f + "act__n_sessions_30d"] == 3
    assert not any("has_baseline" in c for c in r.index)
    assert r[f + "act__hours_since_last_session"] == 48
    assert pd.isna(r[f + "f1__loss_to_deposit__last"])
    assert pd.isna(r[f + "f1__loss_to_deposit__mean_7d"])
    assert r[f + "f1__loss_to_deposit__ndef_7d"] == 0
    assert r[f + "f1__loss_to_deposit__ndef_14d"] == 1
    assert pd.isna(r[f + "f1__loss_to_deposit__chg_14d"])
    assert f + "f0__stake__ndef_7d" not in r.index  # support only for conditional features


def test_window_upper_edge_is_strict():
    sess = sessions(
        ("a", C - 2 * DAY, 1.0, np.nan), ("a", C - pd.Timedelta(hours=1), 50.0, np.nan)
    )
    r = row(build(sess))
    assert r[f"{FEATURE_PREFIX}act__n_sessions_7d"] == 1
    assert r[f"{FEATURE_PREFIX}f0__stake__max_30d"] == 1.0


def test_window_lower_edge_goes_to_reference():
    # Four older sessions plus one ending exactly at c - 7d: five reference values.
    older = [("a", C - (8 + i) * DAY, 9.0, np.nan) for i in range(4)]
    sess = sessions(*older, ("a", C - 7 * DAY, 9.0, np.nan), ("a", C - DAY, 1.0, np.nan))
    r = row(build(sess))
    assert r[f"{FEATURE_PREFIX}act__n_sessions_7d"] == 1
    assert r[f"{FEATURE_PREFIX}f0__stake__chg_few_ref_7d"] == 0
    assert r[f"{FEATURE_PREFIX}f0__stake__chg_7d"] == pytest.approx(1.0 - 9.0)


def test_change_uses_median_of_most_recent_20_reference_values():
    # 25 earlier sessions: the oldest 5 are 1000, the most recent 20 are 1. Window value 1.
    earlier = [("a", C - (40 + i) * DAY, 1000.0 if i >= 20 else 1.0, np.nan) for i in range(25)]
    r = row(build(sessions(*earlier, ("a", C - DAY, 1.0, np.nan))))
    f = FEATURE_PREFIX + "f0__stake__"
    for w in (7, 14, 30):
        assert r[f + f"chg_{w}d"] == 0.0  # mean of all earlier sessions would give -199.8
        assert r[f + f"chg_few_ref_{w}d"] == 0


def test_change_reference_skips_null_values():
    # Nulls in the newest earlier sessions do not count toward the 20 or toward the flag.
    earlier = [("a", C - (40 + i) * DAY, np.nan, 3.0 if i >= 10 else np.nan) for i in range(14)]
    r = row(build(sessions(*earlier, ("a", C - DAY, np.nan, 5.0))))
    f = FEATURE_PREFIX + "f1__loss_to_deposit__"
    assert r[f + "chg_few_ref_7d"] == 1  # only 4 non-null earlier values
    assert pd.isna(r[f + "chg_7d"])
    earlier.append(("a", C - 60 * DAY, np.nan, 3.0))
    r = row(build(sessions(*earlier, ("a", C - DAY, np.nan, 5.0))))
    assert r[f + "chg_few_ref_7d"] == 0  # 5 non-null earlier values
    assert r[f + "chg_7d"] == pytest.approx(2.0)


def test_real_feature_layout_passes_forbidden_check():
    from ante.config import POPULATION_DIR

    if not POPULATION_DIR.is_dir():
        pytest.skip("Frozen feature release is not present")
    from ante import ml_release
    from ante.snapshots import _families, feature_layout

    release = ml_release.open_feature_release("train")
    bases = {}
    for family in _families(CONFIG):
        batch = next(release.read_features(family.family, family.representation, "state", "train"))
        for name, nullable in ml_release._state_dictionary(batch).items():
            bases[f"{family.prefix}__{name}"] = nullable
    names = feature_layout(bases, CONFIG)
    check_feature_names(names)
    assert len(names) == len(set(names))


def test_no_feature_changes_when_post_cutoff_data_is_added():
    cutoffs = pd.date_range("2026-05-04", "2026-07-27", freq="W-MON", tz="UTC")
    rng = np.random.default_rng(0)
    base_specs = [
        (p, pd.Timestamp("2026-04-20T00:00Z") + pd.Timedelta(hours=float(h)), float(v), d)
        for p in ("a", "b")
        for h, v, d in zip(
            np.sort(rng.uniform(0, 24 * 60, 25)),
            rng.uniform(0, 10, 25),
            np.where(rng.uniform(size=25) < 0.5, np.nan, 1.0),
        )
    ]
    pivot = pd.Timestamp("2026-06-08T00:00Z")
    before = [s for s in base_specs if s[1] <= pivot - pd.Timedelta(hours=1)]
    acts = activations(("a", pd.Timestamp("2026-07-01T00:00Z")))
    t_before = build(sessions(*before), acts, cutoffs=cutoffs)
    # Add later sessions, including one in progress across the pivot cutoff.
    extra = before + [
        ("a", pivot - pd.Timedelta(minutes=10), 1e6, 1e6),
        ("b", pivot + pd.Timedelta(hours=5), 1e6, 1e6),
    ]
    extra += [s for s in base_specs if s[1] > pivot]
    t_after = build(sessions(*extra), acts, cutoffs=cutoffs)
    cols = feature_columns(t_before)
    left = t_before[t_before.cutoff <= pivot].reset_index(drop=True)
    right = t_after[t_after.cutoff <= pivot].reset_index(drop=True)
    assert len(left) > 0
    pd.testing.assert_frame_equal(
        left[["player_id", "cutoff", *cols]], right[["player_id", "cutoff", *cols]]
    )


def test_internal_test_mode_has_no_labels():
    t = build(sessions(("a", C - DAY, 1.0, np.nan)), with_labels=False)
    assert not {"days_to_first_se", "y_7", "y_14", "y_30"} & set(t.columns)
    assert "followup_complete_7d" in t.columns


def test_identifiers_are_not_features():
    t = build(sessions(("a", C - DAY, 1.0, np.nan)))
    cols = feature_columns(t)
    assert {"player_id", "cutoff", "net_id"}.isdisjoint(cols)
    assert t["net_id"].isna().all()
    assert all(c.startswith(FEATURE_PREFIX) for c in cols)
    for bad in ("feat__net_id", "feat__f0__currency", "feat__act__account_age_days"):
        with pytest.raises(ValueError):
            check_feature_names([bad])


def test_recency_sensitivity_allows_empty_short_window():
    config = SnapshotConfig(recency_days=30)
    t = build(sessions(("a", C - 20 * DAY, 3.0, np.nan)), config=config)
    r = row(t)
    assert r[f"{FEATURE_PREFIX}act__n_sessions_7d"] == 0
    assert pd.isna(r[f"{FEATURE_PREFIX}f0__stake__mean_7d"])
    assert r[f"{FEATURE_PREFIX}f0__stake__last"] == 3.0


def test_cohort_flow_counts():
    sess = sessions(
        ("a", C - DAY, 1.0, np.nan),
        ("a", C + 6 * DAY, 1.0, np.nan),
        ("b", C - DAY, 1.0, np.nan),
    )
    acts = activations(("a", C + 10 * DAY))
    flow = cohort_flow(sess, pd.Series(["a", "b", "c"]), CONFIG, acts, label_stats=True)
    steps = {s["step"].split()[0]: s for s in flow["steps"]}
    assert steps["closed"]["rows"] == 3  # a@C, a@C+7, b@C
    assert steps["no"]["rows"] == 3  # a's first activation (C+10) is after both of its cutoffs
    assert steps["all"]["accounts"] == 3
    horizon7 = next(h for h in flow["horizons"] if h["horizon_days"] == 7)
    assert horizon7["positive_rows"] == 1  # a@C+7 -> activation in (C+7, C+14]
    fa = flow["first_activations"]
    assert fa["catchable"] == 1 and fa["not_catchable"] == 0


# --------------------------------------------------------------------------------------------
# Daily cadence
# --------------------------------------------------------------------------------------------

DAILY = SnapshotConfig(cadence="daily")
D = pd.Timestamp("2026-06-17T00:00Z")  # a Wednesday, valid only as a daily cutoff


def test_daily_grid_is_every_midnight_and_respects_follow_up():
    grid = cutoff_grid(pd.Timestamp("2026-01-01T12:00Z"), DAILY)
    assert (grid == grid.normalize()).all()
    assert (np.diff(grid.as_unit("ns").asi8) == 86_400 * 10**9).all()
    assert grid[0] == pd.Timestamp("2026-01-02T00:00Z")
    assert grid[-1] == DAILY.data_end - pd.Timedelta(days=7)
    with pytest.raises(ValueError):
        SnapshotConfig(cadence="hourly")


def test_daily_closure_delay_and_activation_boundaries():
    late = sessions(("a", D - pd.Timedelta(minutes=30), 5.0, np.nan))
    cut = pd.DatetimeIndex([D])
    assert build(late, cutoffs=cut, config=DAILY).empty
    assert build(
        sessions(("a", D - pd.Timedelta(hours=1), 2.0, np.nan)), cutoffs=cut, config=DAILY
    ).empty
    sess = sessions(("a", D - pd.Timedelta(hours=1, seconds=1), 2.0, np.nan))
    r = row(build(sess, cutoffs=cut, config=DAILY), cutoff=D)
    assert r[f"{FEATURE_PREFIX}f0__stake__last"] == 2.0
    assert build(sess, activations(("a", D)), cutoffs=cut, config=DAILY).empty
    r = row(
        build(sess, activations(("a", D + pd.Timedelta(days=7))), cutoffs=cut, config=DAILY),
        cutoff=D,
    )
    assert (r["y_7"], r["y_14"]) == (1, 1)
    r = row(
        build(
            sess,
            activations(("a", D + pd.Timedelta(days=7, nanoseconds=1))),
            cutoffs=cut,
            config=DAILY,
        ),
        cutoff=D,
    )
    assert (r["y_7"], r["y_14"]) == (0, 1)


def test_daily_no_feature_changes_when_post_cutoff_data_is_added():
    pivot = D
    before = sessions(
        ("a", pivot - 3 * DAY, 1.0, np.nan),
        ("a", pivot - pd.Timedelta(hours=2), 2.0, 5.0),
        ("b", pivot - 5 * DAY, 3.0, np.nan),
    )
    after = pd.concat(
        [
            before,
            sessions(
                ("a", pivot - pd.Timedelta(minutes=5), 1e6, 1e6),
                ("b", pivot + pd.Timedelta(hours=3), 1e6, 1e6),
                ("b", pivot + 2 * DAY, 1e6, 1e6),
            ).assign(session_id=lambda x: x.session_id + "-late"),
        ],
        ignore_index=True,
    )
    cut = pd.date_range(pivot - 6 * DAY, pivot, freq="D", tz="UTC")
    t1 = build(before, cutoffs=cut, config=DAILY)
    t2 = build(after, cutoffs=cut, config=DAILY)
    cols = ["player_id", "cutoff", *feature_columns(t1)]
    pd.testing.assert_frame_equal(t1[cols].reset_index(drop=True), t2[cols].reset_index(drop=True))


def test_daily_catches_a_case_that_weekly_misses():
    # Sessions on Tuesday, activation on Thursday of the same week: no Monday in between.
    tue = pd.Timestamp("2026-06-16T10:00Z")
    sess = sessions(("a", tue, 1.0, np.nan), ("b", C - DAY, 1.0, np.nan))
    acts = activations(("a", tue + pd.Timedelta(days=2)))
    accounts = pd.Series(["a", "b"])
    weekly = cohort_flow(sess, accounts, CONFIG, acts, label_stats=True)
    daily = cohort_flow(sess, accounts, DAILY, acts, label_stats=True)
    assert weekly["first_activations"]["catchable"] == 0
    assert weekly["first_activations"]["not_catchable_reasons"] == {
        "no_cutoff_between_closure_and_activation": 1
    }
    fa = daily["first_activations"]
    assert fa["catchable"] == 1
    assert fa["catchable_at_least_7d_before"] == 0
    assert fa["best_lead_days_quartiles"]["median"] == pytest.approx(34 / 24)  # Wed 00:00


def test_catchability_reason_when_no_session_closed_before_activation():
    sess = sessions(("a", C - pd.Timedelta(minutes=20), 1.0, np.nan))
    acts = activations(("a", C))
    flow = cohort_flow(sess, pd.Series(["a"]), DAILY, acts, label_stats=True)
    fa = flow["first_activations"]
    assert fa["not_catchable_reasons"] == {"no_session_closed_before_activation": 1}
    assert fa["not_catchable_with_one_session_before_activation"] == 1


def test_catchable_with_30d_followup_ignores_configured_horizons():
    # The only in-window cutoff has 14 but not 30 days of follow-up before data end.
    config = SnapshotConfig(horizon_days=(7, 14), data_end=C + 20 * DAY)
    sess = sessions(("a", C - DAY, 1.0, np.nan))
    acts = activations(("a", C + 3 * DAY))
    flow = cohort_flow(sess, pd.Series(["a"]), config, acts, label_stats=True)
    fa = flow["first_activations"]
    assert fa["catchable"] == 1
    assert fa["catchable_with_complete_30d_followup_row"] == 0


# --------------------------------------------------------------------------------------------
# Exact activity sums
# --------------------------------------------------------------------------------------------


def test_exact_round_and_deposit_sums():
    sess = sessions(
        ("a", C - 40 * DAY, 1.0, np.nan, 1000, 999_999),  # outside every window
        ("a", C - 20 * DAY, 1.0, np.nan, 7, 10),  # 30d only
        ("a", C - 10 * DAY, np.nan, np.nan, 0, 200_001),  # 14d and 30d; stake undefined
        ("a", C - 2 * DAY, 1.0, np.nan, 5, 33),  # all windows
    )
    r = row(build(sess))
    f = FEATURE_PREFIX + "act__"
    assert (r[f + "n_rounds_7d"], r[f + "n_rounds_14d"], r[f + "n_rounds_30d"]) == (5, 5, 12)
    assert r[f + "deposit_eur_7d"] == 0.33
    assert r[f + "deposit_eur_14d"] == 2000.34
    assert r[f + "deposit_eur_30d"] == 2000.44
    # The sum is exact, not n_sessions times a mean over defined sessions.
    assert r[f + "n_rounds_14d"] != r[f + "n_sessions_14d"] * 5


def test_activity_sums_are_zero_without_rounds_or_deposits():
    r = row(build(sessions(("a", C - DAY, 1.0, np.nan))))
    for w in (7, 14, 30):
        assert r[f"{FEATURE_PREFIX}act__n_rounds_{w}d"] == 0
        assert r[f"{FEATURE_PREFIX}act__deposit_eur_{w}d"] == 0


def test_activity_sums_exclude_session_ending_exactly_one_hour_before():
    sess = sessions(
        ("a", C - DAY, 1.0, np.nan, 3, 100),
        ("a", C - pd.Timedelta(hours=1), 1.0, np.nan, 50, 500_000),
    )
    r = row(build(sess))
    assert r[f"{FEATURE_PREFIX}act__n_rounds_7d"] == 3
    assert r[f"{FEATURE_PREFIX}act__deposit_eur_30d"] == 1.0


def test_activity_sums_ignore_post_cutoff_sessions():
    base = [("a", C - 3 * DAY, 1.0, np.nan, 4, 250), ("a", C - 9 * DAY, 1.0, np.nan, 6, 50)]
    later = [
        ("a", C - pd.Timedelta(minutes=10), 1.0, np.nan, 100, 10**8),
        ("a", C + DAY, 1.0, np.nan, 100, 10**8),
    ]
    cols = [
        f"{FEATURE_PREFIX}act__{m}_{w}d" for m in ("n_rounds", "deposit_eur") for w in (7, 14, 30)
    ]
    before = row(build(sessions(*base)))[cols]
    after = row(build(sessions(*base, *later)))[cols]
    pd.testing.assert_series_equal(before, after)


def test_sessions_without_activity_columns_are_rejected():
    sess = sessions(("a", C - DAY, 1.0, np.nan)).drop(columns=["deposit_cents"])
    with pytest.raises(ValueError):
        build(sess)
