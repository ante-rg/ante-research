"""Tests of the cross-validation on Training, on synthetic rows only."""

import math

import numpy as np
import pandas as pd
import pytest

from ante import cross_validation as cv
from ante.evaluation import EvalConfig, Replicates, build_eval_data

N_ACCOUNTS = 200
CUTOFFS = pd.date_range("2026-02-02", periods=4, freq="7D", tz="UTC")


@pytest.fixture
def data():
    """200 accounts with 4 weekly rows each; every fifth self-excludes.

    Half of those do so 2 days after the last cutoff (catchable), and half 60 days after it.
    """
    accounts = [f"a{i:03d}" for i in range(N_ACCOUNTS)]
    first = pd.Series(CUTOFFS[-1] + pd.Timedelta(days=2), index=accounts[::5])
    first.iloc[::2] += pd.Timedelta(days=58)
    rows = pd.DataFrame(
        [(a, c) for c in CUTOFFS for a in accounts], columns=["player_id", "cutoff"]
    )
    rows["y_30"] = rows["player_id"].isin(first.index[1::2]).astype("Int8")
    # The last week of every seventh account has incomplete follow-up.
    incomplete = (rows["cutoff"] == CUTOFFS[-1]) & rows["player_id"].isin(accounts[::7])
    rows["followup_complete_30d"] = ~incomplete
    rows.loc[incomplete, "y_30"] = pd.NA

    project = pd.Series([f"p{i % 3}" for i in range(N_ACCOUNTS)], index=accounts)
    return build_eval_data(rows, first, project=project, config=EvalConfig(n_boot=50))


def test_folds_are_balanced_and_depend_only_on_the_seed(data):
    folds = cv.account_folds(data, 1)
    assert np.array_equal(folds, cv.account_folds(data, 1))
    assert not np.array_equal(folds, cv.account_folds(data, 2))
    assert np.bincount(folds).tolist() == [40] * cv.N_FOLDS

    # Within a project and outcome, the folds' account counts differ by at most one.
    catchable = np.isin(np.arange(data.n_accounts), data.row_account[data.counted_a])
    strata = pd.crosstab([data.project, data.account_se, catchable], folds)
    assert len(strata) == 9  # 3 projects and 3 outcomes
    assert (strata.max(axis=1) - strata.min(axis=1)).max() <= 1


def test_folds_need_projects(data):
    data.project = None
    with pytest.raises(ValueError, match="project"):
        cv.account_folds(data, 1)


def test_out_of_fold_scores_never_use_the_held_out_accounts(data):
    # One input: the row's account, so that a method can see which accounts it was given.
    x = data.row_account[:, None].astype("float32")
    seen = []

    def method(fold):
        fitting, held_out = set(fold.x_fit[:, 0]), set(fold.x_held_out[:, 0])
        assert not fitting & held_out
        assert set(np.unique(fold.y_fit)) == {0, 1}
        seen.append((len(fold.y_fit), fold.seed))
        return fold.x_held_out[:, 0] * 2

    scores = cv.out_of_fold_scores(data, x, 1, method)
    np.testing.assert_array_equal(scores, data.row_account * 2)  # back in row order
    assert [seed for _, seed in seen] == [(1, k) for k in range(cv.N_FOLDS)]
    # Each complete row is used for fitting in every fold but its own.
    assert sum(n for n, _ in seen) == data.complete.sum() * (cv.N_FOLDS - 1)


def test_out_of_fold_scores_refuse_missing_scores(data):
    x = np.zeros((data.n_rows, 1))
    for bad in (lambda f: np.full(len(f.x_held_out), np.nan), lambda f: np.zeros(3)):
        with pytest.raises(ValueError, match="one finite score"):
            cv.out_of_fold_scores(data, x, 1, bad)


def test_stopping_rows_hold_out_whole_accounts():
    account = np.repeat(np.arange(100), 3)
    y = np.zeros(300, dtype="int8")
    y[account < 10] = 1
    fold = cv.Fold(np.zeros((300, 1)), y, account, np.zeros((1, 1)), seed=(1, 0))

    stopping = fold.stopping_rows()
    held_out = np.unique(account[stopping])
    assert not set(held_out) & set(account[~stopping])
    assert len(held_out) == 20 and (held_out < 10).sum() == 2  # 20% of each group
    assert np.array_equal(stopping, fold.stopping_rows())


def test_pool_seeds_widens_the_interval_by_the_seed_noise():
    rng = np.random.default_rng(0)
    boot, jack = rng.normal(size=2000), rng.normal(size=50)
    # The same resamples around three different estimates.
    shifted = [Replicates(d, boot + d, jack + d) for d in (1.0, 2.0, 3.0)]
    pooled = cv.pool_seeds(shifted, 0.95)

    lo, hi = Replicates(2.0, boot + 2.0, jack + 2.0).interval(0.95)
    # The estimates have a standard deviation of 1; 4.302653 is the t quantile for 3 seeds.
    margin = 4.302653 / math.sqrt(3)
    assert pooled["estimate"] == 2.0 and pooled["seed_sd"] == 1.0
    assert pooled["ci_low"] == pytest.approx(2 - math.hypot(2 - lo, margin), abs=1e-6)
    assert pooled["ci_high"] == pytest.approx(2 + math.hypot(hi - 2, margin), abs=1e-6)

    # A fixed method has no seed noise, so its interval stays the BCa interval.
    fixed = cv.pool_seeds([shifted[1]] * 3, 0.95)
    assert (fixed["ci_low"], fixed["ci_high"]) == pytest.approx((lo, hi))


def test_pool_seeds_keeps_undefined_intervals_undefined():
    constant = Replicates(1.0, np.ones(10) * 2, np.ones(5))
    assert cv.pool_seeds([constant] * 3, 0.95)["ci_low"] is None
    with pytest.raises(ValueError, match="two fold seeds"):
        cv.pool_seeds([constant], 0.95)
