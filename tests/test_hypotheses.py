"""Tests for the exploratory hypothesis-test statistics on small hand-computed cases."""

import numpy as np
import pytest

from ante.hypotheses import (
    INCONCLUSIVE,
    REJECTED,
    SUPPORTED,
    acceleration,
    bca,
    bca_level,
    bias_correction,
    bootstrap_counts,
    estimate,
    evaluable,
    holm,
    layout,
    outcome,
    p_greater,
    p_less,
    pair_sums,
    row_contributions,
    stratum_codes,
    within_week_auc,
)


def brute_force(values, positive, stratum, weights=None):
    """Pair score and count by enumerating every within-stratum (positive, control) pair."""
    w = np.ones(len(values)) if weights is None else np.asarray(weights, float)
    score = pairs = 0.0
    for i in np.flatnonzero(positive):
        for j in np.flatnonzero(~np.asarray(positive)):
            if stratum[i] != stratum[j]:
                continue
            s = 1.0 if values[i] > values[j] else 0.5 if values[i] == values[j] else 0.0
            score += w[i] * w[j] * s
            pairs += w[i] * w[j]
    return score, pairs


# Week 0: cases [2, 3], controls [1, 2, 4] -> 1.5 + 2.0 = 3.5 of 6 pairs.
# Week 1: case [5], controls [5, 5] -> 0.5 + 0.5 = 1.0 of 2 pairs. AUC = 4.5 / 8.
TOY_VALUES = np.array([2.0, 3.0, 1.0, 2.0, 4.0, 5.0, 5.0, 5.0])
TOY_POS = np.array([1, 1, 0, 0, 0, 1, 0, 0], dtype=bool)
TOY_WEEK = np.array([0, 0, 0, 0, 0, 1, 1, 1])


def test_auc_with_ties_within_weeks():
    score, pairs = pair_sums(layout(TOY_VALUES, TOY_POS, TOY_WEEK))
    assert (score, pairs) == (4.5, 8.0)
    assert within_week_auc(TOY_VALUES, TOY_POS, TOY_WEEK) == pytest.approx(0.5625)
    # Pooling across weeks would give a different answer (the week-1 case beats week-0 rows).
    assert within_week_auc(TOY_VALUES, TOY_POS, np.zeros(8)) != pytest.approx(0.5625)


def test_empty_weeks_drop_out():
    values = np.r_[TOY_VALUES, 10.0, 0.0, 0.0]
    pos = np.r_[TOY_POS, True, False, False]
    week = np.r_[TOY_WEEK, 2, 3, 3]  # week 2: a case only; week 3: controls only
    account = np.arange(len(values))
    est = estimate(values, pos, week, account, counts=None)
    assert (est.score, est.pairs) == (4.5, 8.0)
    assert est.theta == pytest.approx(0.5625)
    assert est.weeks == 2
    assert est.pos_accounts == 3 and est.neg_accounts == 5  # the extra rows are not counted


def test_no_pairs_gives_nan():
    assert np.isnan(within_week_auc([1.0, 2.0], [True, False], [0, 1]))


def test_empty_input_has_no_pairs():
    assert np.isnan(within_week_auc([], [], []))
    score, pairs = pair_sums(layout([], [], []), np.zeros((0, 3)))
    assert list(score) == [0.0] * 3 and list(pairs) == [0.0] * 3
    est = estimate([], [], [], [], counts=np.ones((4, 3), dtype=np.int16))
    assert est.pairs == 0 and not evaluable(est) and np.isnan(est.boot).all()


def test_nulls_are_rejected():
    with pytest.raises(ValueError):
        layout([1.0, np.nan], [True, False], [0, 0])


def test_weighted_midranks_equal_repeated_rows():
    rng = np.random.default_rng(0)
    n = 60
    values = rng.integers(0, 6, n).astype(float)  # many ties
    pos = rng.random(n) < 0.3
    week = rng.integers(0, 4, n)
    weights = rng.integers(0, 4, (n, 5)).astype(float)
    score, pairs = pair_sums(layout(values, pos, week), weights)
    for b in range(weights.shape[1]):
        k = weights[:, b].astype(int)
        rep = (np.repeat(values, k), np.repeat(pos, k), np.repeat(week, k))
        s_rep, p_rep = pair_sums(layout(*rep))
        assert score[b] == pytest.approx(s_rep) and pairs[b] == pytest.approx(p_rep)
        s_bf, p_bf = brute_force(values, pos, week, weights[:, b])
        assert score[b] == pytest.approx(s_bf) and pairs[b] == pytest.approx(p_bf)


def test_row_contributions_and_exact_jackknife():
    rng = np.random.default_rng(1)
    n = 50
    values = rng.integers(0, 5, n).astype(float)
    pos = rng.random(n) < 0.4
    week = rng.integers(0, 3, n)
    account = rng.integers(0, 15, n)
    account[pos] = rng.integers(15, 25, pos.sum())  # case and control accounts are disjoint
    lay = layout(values, pos, week)
    s_row, p_row = row_contributions(lay)
    score, pairs = pair_sums(lay)
    assert s_row[pos].sum() == pytest.approx(score) == pytest.approx(s_row[~pos].sum())
    assert p_row[pos].sum() == pytest.approx(pairs) == pytest.approx(p_row[~pos].sum())
    est = estimate(values, pos, week, account, counts=np.ones((25, 3), dtype=np.int16))
    for i in range(25):
        keep = account != i
        expected = within_week_auc(values[keep], pos[keep], week[keep])
        assert est.jack[i] == pytest.approx(expected)
    # All-ones weights reproduce the point estimate in every resample.
    assert np.allclose(est.boot, est.theta)


def test_stratum_codes():
    cut = np.array(["2026-01-05", "2026-01-12", "2026-01-05"])
    assert list(stratum_codes(cut)) == [0, 1, 0]
    codes = stratum_codes(cut, project=np.array(["a", "a", "b"]))
    assert len(set(codes)) == 3
    with pytest.raises(ValueError):
        stratum_codes(cut, project=np.array(["a", None, "b"], dtype=object))


def test_bootstrap_counts_draw_order():
    counts = bootstrap_counts(3, 5, n_boot=4, seed=7)
    assert counts.shape == (8, 4)
    assert (counts[:3].sum(axis=0) == 3).all() and (counts[3:].sum(axis=0) == 5).all()
    rng = np.random.default_rng(7)
    for b in range(4):
        se = np.bincount(rng.integers(0, 3, size=3), minlength=3)
        never = np.bincount(rng.integers(0, 5, size=5), minlength=5)
        assert (counts[:, b] == np.r_[se, never]).all()


def test_holm_adjustment():
    adjusted = holm([0.01, 0.04, 0.03, 0.005])
    # Sorted 0.005, 0.01, 0.03, 0.04 -> 0.02, 0.03, 0.06, 0.04 -> running max.
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([1.0, 1.0, 1.0, 0.001]) == pytest.approx([1.0, 1.0, 1.0, 0.004])


def test_bca_reduces_to_percentile_when_a_and_z0_are_zero():
    for level in (0.025, 0.05, 0.5, 0.975):
        assert bca_level(level, 0.0, 0.0) == pytest.approx(level)
    # Symmetric resamples around the estimate (none equal to it) and symmetric jackknife.
    theta = 0.6
    half = np.linspace(0.001, 0.2, 500)
    boot = np.r_[theta - half, theta + half]
    jack = np.r_[theta - half[:50], theta + half[:50]]
    assert bias_correction(boot, theta) == 0.0
    assert acceleration(jack) == pytest.approx(0.0, abs=1e-12)
    res = bca(theta, boot, jack, null=0.5)
    assert (res.lo, res.hi) == pytest.approx(tuple(np.quantile(boot, [0.025, 0.975])))
    q = ((boot <= 0.5).sum() + 1) / (len(boot) + 1)
    assert res.p == pytest.approx(q)
    assert not res.percentile_fallback


def test_p_value_opposite_direction_is_the_mirror_image():
    rng = np.random.default_rng(3)
    boot = rng.gamma(4.0, 0.02, 2000) + 0.45
    for z0, a in ((0.1, 0.03), (-0.2, -0.05)):
        assert p_less(boot, 0.5, z0, a) == pytest.approx(p_greater(-boot, -0.5, -z0, -a))


def test_p_value_and_interval_agree():
    """The test rejects at alpha iff the one-sided BCa lower bound at alpha is above 0.5.

    Up to the resampling grid: the p-value uses `(k + 1) / (B + 1)` and the bound uses linear
    quantile interpolation, so they may differ only when the adjusted level is within about
    2 / B of `q`.
    """
    rng = np.random.default_rng(11)
    b_count = 2000
    boot = rng.gamma(3.0, 0.01, b_count) + 0.48  # skewed, partly below 0.5
    theta = 0.505
    jack = theta + rng.gamma(2.0, 0.001, 300) - 0.002  # skewed jackknife
    z0, a = bias_correction(boot, theta), acceleration(jack)
    assert abs(z0) > 0.01 and abs(a) > 1e-3
    p = p_greater(boot, 0.5, z0, a)
    assert 0.01 < p < 0.5
    q = ((boot <= 0.5).sum() + 1) / (b_count + 1)
    agree = disagree_far = 0
    for alpha in np.linspace(0.001, 0.6, 600):
        level = bca_level(alpha, z0, a)
        reject = p <= alpha
        bound_above = np.quantile(boot, level, method="linear") > 0.5
        if reject == bound_above:
            agree += 1
        elif abs(level - q) > 2.0 / (b_count - 1):
            disagree_far += 1
    assert disagree_far == 0
    assert agree >= 590
    # The same through `bca`: the 95% one-sided bound and p <= 0.05 agree.
    res = bca(theta, boot, jack, null=0.5)
    assert (res.p <= 0.05) == (res.lower_one_sided > 0.5)


def test_bca_falls_back_to_percentile_when_z0_is_infinite():
    boot = np.linspace(0.6, 0.7, 100)
    res = bca(0.5, boot, np.linspace(0.4, 0.6, 20), null=0.5)
    assert res.percentile_fallback
    assert res.lo == pytest.approx(np.quantile(boot, 0.025))
    assert res.p == pytest.approx(1 / 101)
    assert res.p_opp == 1.0


def test_evaluability_minimum():
    values = np.r_[np.ones(30), np.zeros(30)]
    pos = np.r_[np.ones(30, bool), np.zeros(30, bool)]
    account = np.arange(60)
    est = estimate(values, pos, np.zeros(60), account, counts=None)
    assert evaluable(est) and est.theta == 1.0
    est = estimate(values[1:], pos[1:], np.zeros(59), account[1:], counts=None)
    assert not evaluable(est)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((True, 0.01, 1.0, True, 0.02), (SUPPORTED, "all four conditions hold")),
        ((False, 0.01, 1.0, True, 0.02), (INCONCLUSIVE, "primary not evaluable")),
        ((True, 0.2, 1.0, True, 0.02), (INCONCLUSIVE, "not significant after Holm")),
        ((True, 0.01, 1.0, False, None), (INCONCLUSIVE, "cohort check not evaluable")),
        ((True, 0.05, 1.0, True, 0.051), (INCONCLUSIVE, None)),
        ((True, 1.0, 0.01, True, 0.9), (REJECTED, None)),
    ],
)
def test_outcome_rule(args, expected):
    label, reason = outcome(*args)
    assert label == expected[0]
    if expected[1] is not None:
        assert reason == expected[1]
