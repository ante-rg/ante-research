"""Tests for the label-free cohort description helpers on small synthetic data."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from ante.cohort import (
    catchable_cases,
    column_profile,
    days_since,
    duplicate_groups,
    parse_column,
    sessions_ended_by,
    small_cell_mask,
    spearman_screen,
)

C = pd.Timestamp("2026-06-15T00:00:00Z")
DAY = pd.Timedelta(days=1)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("feat__act__hours_since_last_session", ("act", "act", None)),
        ("feat__act__n_rounds_14d", ("act", "act", 14)),
        ("feat__f0__x__last", ("f0", "last", None)),
        ("feat__f1__REAL_y__chg_few_ref_30d", ("f1", "chg_few_ref", 30)),
        ("feat__f1__REAL_y__chg_7d", ("f1", "chg", 7)),
        ("feat__f0__a_b__ndef_14d", ("f0", "ndef", 14)),
    ],
)
def test_parse_column(name, expected):
    p = parse_column(name)
    assert (p["group"], p["stat"], p["window"]) == expected


def test_parse_column_rejects_non_features():
    with pytest.raises(ValueError):
        parse_column("cutoff")


def test_column_profile_flags():
    nan = np.nan
    x = np.array(
        [
            [nan, 1.0, 1.0, 0.1, 2.0],
            [nan, 1.0, nan, 0.2, 3.0],
            [nan, 1.0, 1.0, 0.3, 4.0],
        ]
    )
    prof = column_profile(x, list("abcde")).set_index("column")
    assert prof.loc["a", "all_null"] and not prof.loc["a", "constant"]
    assert prof.loc["b", "constant"] and prof.loc["b", "constant_no_null"]
    assert prof.loc["c", "constant"] and not prof.loc["c", "constant_no_null"]
    assert prof.loc["c", "null_share"] == pytest.approx(1 / 3)
    assert not prof.loc["d", "float32_exact"] and not prof.loc["d", "integer_valued"]
    assert prof.loc["e", "float32_exact"] and prof.loc["e", "integer_valued"]


def test_duplicate_groups_match_nulls_and_signed_zero():
    nan = np.nan
    x = np.array(
        [
            [1.0, 1.0, 1.0, nan, nan, -0.0],
            [nan, nan, 2.0, nan, nan, 0.0],
            [3.0, 3.0, 3.0, nan, nan, 0.0],
        ]
    )
    groups = duplicate_groups(x, list("abcdef"))
    assert groups == [["a", "b"], ["d", "e"]]
    # A column with -0.0 equals the same column with 0.0.
    y = np.array([[-0.0, 0.0], [1.0, 1.0]])
    assert duplicate_groups(y, ["p", "q"]) == [["p", "q"]]


def test_spearman_screen_matches_scipy_on_complete_rows():
    rng = np.random.default_rng(0)
    proxy = rng.normal(size=200)
    col = proxy + rng.normal(size=200)
    col[::7] = np.nan
    x = np.column_stack([col, np.full(200, 1.0), np.r_[np.full(10, 1.0), np.full(190, np.nan)]])
    res = spearman_screen(x, ["c", "const", "sparse"], {"p": proxy}).set_index("column")
    ok = ~np.isnan(col)
    assert res.loc["c", "rho_p"] == pytest.approx(spearmanr(col[ok], proxy[ok]).statistic)
    assert res.loc["c", "n_rows"] == ok.sum()
    assert np.isnan(res.loc["const", "rho_p"])
    assert np.isnan(res.loc["sparse", "rho_p"])


def test_days_since_and_sessions_ended_by():
    rows = pd.DataFrame({"player_id": ["a", "a", "b"], "cutoff": [C, C + 7 * DAY, C]})
    first = pd.Series({"a": C - 10 * DAY, "b": C - DAY / 2})
    np.testing.assert_allclose(days_since(first, rows), [10, 17, 0.5])
    ends = pd.DataFrame(
        {
            "player_id": ["a", "a", "a", "b"],
            "end_utc": [C - 9 * DAY, C - 7 * DAY, C - DAY, C - 8 * DAY],
        }
    )
    # Sessions ending at or before cutoff - 7 days: the boundary is inclusive.
    np.testing.assert_array_equal(sessions_ended_by(rows, ends, 7 * DAY), [2, 3, 1])


def test_catchable_cases_window_followup_and_lead():
    rows = pd.DataFrame(
        {
            "player_id": ["a", "a", "a", "b", "c", "d"],
            "days_to_first_se": [31.0, 20.0, 3.0, 30.0, np.nan, 5.0],
            "followup_complete_30d": [True, True, True, True, True, False],
        }
    )
    out = catchable_cases(rows)
    assert sorted(out.index) == ["a", "b"]
    assert out.loc["a", "best_lead_days"] == 20.0
    assert out.loc["a", "counted_cutoffs"] == 2
    assert out.loc["a", "catchable_b"] and out.loc["b", "catchable_b"]
    assert "d" in catchable_cases(rows, followup_column=None).index


def test_small_cell_mask_checks_present_and_null_parts():
    pid = np.repeat(np.arange(10), 3)  # 10 accounts, 3 rows each
    full = np.ones(30)
    few_present = np.where(pid < 2, 1.0, np.nan)  # 2 accounts have values
    few_null = np.where(pid < 9, 1.0, np.nan)  # 1 account is null
    x = np.column_stack([full, few_present, few_null])
    assert small_cell_mask(x, pid).tolist() == [False, True, True]


def test_sessions_ended_by_rejects_missing_end_times():
    rows = pd.DataFrame({"player_id": ["a"], "cutoff": [C]})
    ends = pd.DataFrame({"player_id": ["a", "a"], "end_utc": [pd.NaT, C - DAY]})
    with pytest.raises(ValueError, match="no end time"):
        sessions_ended_by(rows, ends, pd.Timedelta(0))


def test_catchable_cases_treats_null_followup_as_incomplete():
    rows = pd.DataFrame(
        {
            "player_id": ["a", "a"],
            "days_to_first_se": [10.0, 20.0],
            "followup_complete_30d": pd.array([True, pd.NA], dtype="boolean"),
        }
    )
    out = catchable_cases(rows)
    assert out.loc["a", "counted_cutoffs"] == 1 and out.loc["a", "best_lead_days"] == 10.0
