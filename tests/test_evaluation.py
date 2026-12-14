"""Tests of the evaluation harness (protocol sections 3.5 and 5 to 8) on synthetic data.

The `rows` and `data` fixtures (`conftest.py`) hold four weekly queues of 10 accounts, with
expected values worked out by hand in `evaluation_fixture.py`. No real records are used.
"""

import json
import math

from evaluation_fixture import CONFIG, FIRST, NEVERS, W1, W2, W3, W4
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from ante.evaluation import (
    align_scores,
    bca_interval,
    bootstrap_weights,
    build_eval_data,
    capacity_label,
    caught_probabilities,
    compare,
    evaluate,
    exact_lead_curve,
    flag_probabilities,
    load_eval_data,
    read_project_map,
)

# ---------------------------------------------------------------------------- queues


def test_flags_ties_at_boundary():
    s = [9, 8, 7, 7, 7, 5, 4, 3, 2, 1]
    f = flag_probabilities(s, capacity=0.3)  # m = 3: 9 and 8 flagged, 1 of 3 tied 7s
    assert f == pytest.approx([1, 1, 1 / 3, 1 / 3, 1 / 3, 0, 0, 0, 0, 0])
    assert f.sum() == pytest.approx(3)


def test_flags_all_tied_is_random_ranking():
    f = flag_probabilities(np.zeros(20), capacity=0.05)
    assert f == pytest.approx(np.full(20, 0.05))


def test_flags_m_below_one():
    assert flag_probabilities(np.arange(10), capacity=0.05) == pytest.approx([0] * 9 + [0.5])
    tied_top = [5, 5, 1, 1, 1, 1, 1, 1, 1, 1]
    assert flag_probabilities(tied_top, capacity=0.05) == pytest.approx([0.25, 0.25] + [0] * 8)


def test_flags_edges_and_groups():
    assert flag_probabilities([3, 2, 1], capacity=1.0) == pytest.approx([1, 1, 1])
    assert flag_probabilities([3, 2, 1], capacity=0.0) == pytest.approx([0, 0, 0])
    f = flag_probabilities([1, 2, 3, 4, 1, 1], groups=["a"] * 4 + ["b"] * 2, capacity=0.5)
    assert f == pytest.approx([0, 0, 1, 1, 0.5, 0.5])
    with pytest.raises(ValueError):
        flag_probabilities([1.0, np.nan])
    with pytest.raises(ValueError):
        flag_probabilities([1.0], capacity=1.5)


def test_fixture_flags(data, rows):
    f = flag_probabilities(rows["score"], data.queue, 0.2)
    got = dict(zip(zip(rows.player_id, rows.cutoff), f))
    assert [got[("case1", w)] for w in (W1, W2, W3, W4)] == pytest.approx([0.5, 0, 1 / 3, 0.25])
    assert got[("case2", W2)] == 1
    for w in (W1, W2, W3, W4):
        assert f[(rows.cutoff == w).to_numpy()].sum() == pytest.approx(2)


# ---------------------------------------------------------------------------- cases


def test_caught_probabilities_several_cutoffs():
    flags = np.array([0.5, 0.0, 1 / 3, 0.25, 0.9])
    account = np.array([0, 0, 0, 0, 1])
    counted = np.array([True, True, True, True, False])
    caught, has = caught_probabilities(flags, counted, account, 3)
    assert caught == pytest.approx([1 - 0.5 * 1 * (2 / 3) * 0.75, 0, 0])
    assert has.tolist() == [True, False, False]


def test_counts(data):
    c = data.counts()
    assert c["rows"] == 40 and c["accounts_with_rows"] == 13
    assert c["accounts_bootstrap_universe"] == 14  # case4 has an activation but no row
    assert (c["weeks"], c["queues"], c["strata"]) == (4, 4, 2)
    assert c["first_activations"] == 6
    assert (c["catchable_a"], c["catchable_b"], c["not_catchable"]) == (2, 1, 4)
    assert (c["rows_complete_30d"], c["positive_rows_30d"]) == (39, 5)
    assert c["accounts_complete_30d"] == 12  # case6 has only incomplete rows
    assert c["nc_future_se_rows"] == 4 and c["nc_pairs"] == 29
    assert c["subsets"]["s2026"]["cases_a"] == 1
    assert c["subsets"]["tenure_30to179"]["cases_b"] == 1


def test_endpoints_hand_computed(data, rows):
    m = evaluate(data, rows["score"]).replicates
    est = {k: r.estimate for k, r in m.items()}
    # 20%: case1 caught 1 - 0.5 * 1 * (2/3) * 0.75 = 0.75; case2 caught 1.
    assert est["p20/A"] == pytest.approx((0.75 + 1) / 2)
    # B: case1 only, cutoffs with lead >= 7: 1 - 0.5 * 1 * (2/3) = 2/3; case2 has lead 1.25.
    assert est["p20/B"] == pytest.approx(2 / 3)
    assert est["p20/recall_all"] == pytest.approx(1.75 / 6)
    curve = {d: est[f"p20/curve/{d}d"] for d in (0, 1, 2, 7, 14, 21, 24)}
    assert curve == pytest.approx(
        {0: 0.875, 1: 0.875, 2: 0.375, 7: 1 / 3, 14: 0.25, 21: 0.25, 24: 0.0}
    )
    # Integer-day grid (D17): R(1) = 0.875 >= 0.4375 > R(2) = 0.375, so the median is 1 day
    # (the exact step function would give case2's exact lead, 1.25 days).
    assert est["p20/median_lead_days"] == 1.0
    expected_hits = 0.5 + 0 + 1 / 3 + 0.25 + 1
    assert est["p20/precision"] == pytest.approx(expected_hits / 8)
    assert est["p20/mean_flag_prob_pos"] == pytest.approx(expected_hits / 5)
    # 5% (m = 0.5): W1 tie 0.5 / 4 = 0.125; case2 0.5; case1 gets 0 in W2-W4.
    assert est["p05/A"] == pytest.approx((0.125 + 0.5) / 2)
    assert est["p05/B"] == pytest.approx(0.125)


def test_exact_lead_curve(data, rows):
    f = flag_probabilities(rows["score"], data.queue, 0.2)
    curve = exact_lead_curve(data, f)
    assert curve["lead_days"].tolist() == pytest.approx([1.25, 2.5, 9.5, 16.5, 23.5])
    assert curve["recall"].tolist() == pytest.approx([0.875, 0.375, 1 / 3, 0.25, 0.25])


def test_sensitivities_restrict_counted_cutoffs(data, rows):
    est = {k: r.estimate for k, r in evaluate(data, rows["score"]).replicates.items()}
    # From 2026-03-16: case1 keeps W3, W4; case2 (W2 only) leaves the denominator.
    assert est["p20/s2026/A"] == pytest.approx(1 - (2 / 3) * 0.75)
    assert est["p20/s2026/B"] == pytest.approx(1 / 3)
    # case1 straddles two tenure bands and appears in both, with that band's cutoffs only.
    assert est["p20/tenure_lt30/A"] == pytest.approx(0.5)
    assert est["p20/tenure_lt30/B"] == pytest.approx(0.5)
    assert est["p20/tenure_30to179/A"] == pytest.approx(1 - 1 * (2 / 3) * 0.75)
    assert est["p20/tenure_30to179/B"] == pytest.approx(1 - 1 * (2 / 3))
    assert est["p20/tenure_ge180/A"] == pytest.approx(1.0)
    assert math.isnan(est["p20/tenure_ge180/B"])


def test_random_ranking_analytic(data):
    est = {k: r.estimate for k, r in evaluate(data, np.zeros(data.n_rows)).replicates.items()}
    for p, label in ((0.05, "p05"), (0.2, "p20")):
        assert est[f"{label}/A"] == pytest.approx((1 - (1 - p) ** 4 + p) / 2)
        assert est[f"{label}/B"] == pytest.approx(1 - (1 - p) ** 3)
        assert est[f"{label}/mean_flag_prob_pos"] == pytest.approx(p)
    assert est["roc_auc"] == pytest.approx(0.5)
    assert est["nc_auc"] == pytest.approx(0.5)
    assert est["pr_auc"] == pytest.approx(5 / 39)


def test_auc_metrics(data, rows):
    est = {k: r.estimate for k, r in evaluate(data, rows["score"]).replicates.items()}
    complete = rows["followup_complete_30d"]
    y, s = rows.loc[complete, "y_30"].astype(int), rows.loc[complete, "score"]
    assert est["roc_auc"] == pytest.approx(roc_auc_score(y, s))
    assert est["pr_auc"] == pytest.approx(average_precision_score(y, s))
    # Within-week pairs of case5 vs never-SE rows: 4 + 6 + 5 + 1.5 wins over 7 + 7 + 8 + 7.
    assert est["nc_auc"] == pytest.approx(16.5 / 29)


# ---------------------------------------------------------------------------- bootstrap


def reference(rows: pd.DataFrame, data, weights: np.ndarray) -> dict:
    """Slow, direct recomputation of some metrics for account weights (row duplication)."""
    w_acc = dict(zip(data.account_ids, weights))
    f = flag_probabilities(rows["score"], data.queue, 0.2)
    rw = rows["player_id"].map(w_acc).to_numpy(dtype=float)
    lead = rows["days_to_first_se"].to_numpy()
    counted = (lead > 0) & (lead <= 30) & rows["followup_complete_30d"].to_numpy()
    num = den = 0.0
    for pid in data.account_ids:
        mask = counted & (rows["player_id"] == pid).to_numpy()
        if mask.any():
            num += w_acc[pid] * (1 - np.prod(1 - f[mask]))
            den += w_acc[pid]
    comp = rows["followup_complete_30d"].to_numpy()
    y = rows["y_30"].to_numpy(dtype=float, na_value=np.nan)[comp]
    s, sw = rows["score"].to_numpy(dtype=float)[comp], rw[comp]
    out = {"p20/A": num / den if den else np.nan, "roc_auc": np.nan, "pr_auc": np.nan}
    if sw[y == 1].sum() > 0 and sw[y == 0].sum() > 0:  # otherwise undefined (NaN)
        out["roc_auc"] = roc_auc_score(y, s, sample_weight=sw)
        out["pr_auc"] = average_precision_score(y, s, sample_weight=sw)
    nc_pos = (rows["player_id"] == "case5").to_numpy()
    nc_neg = rows["player_id"].isin(NEVERS).to_numpy()
    u = d = 0.0
    sc = rows["score"].to_numpy(dtype=float)
    for i in np.flatnonzero(nc_pos):
        for j in np.flatnonzero(nc_neg & (rows["cutoff"] == rows["cutoff"].iloc[i]).to_numpy()):
            pair = rw[i] * rw[j]
            u += pair * ((sc[i] > sc[j]) + 0.5 * (sc[i] == sc[j]))
            d += pair
    out["nc_auc"] = u / d if d else np.nan
    return out


def test_jackknife_and_bootstrap_match_direct_recomputation(data, rows):
    reps = evaluate(data, rows["score"]).replicates
    keys = ["p20/A", "roc_auc", "pr_auc", "nc_auc"]
    for k, _ in enumerate(data.account_ids):
        w = np.ones(data.n_accounts)
        w[k] = 0
        ref = reference(rows, data, w)
        for key in keys:
            assert reps[key].jack[k] == pytest.approx(ref[key], nan_ok=True), (key, k)
    weights = data.bootstrap_weights()
    for b in range(5):
        ref = reference(rows, data, weights[b].astype(float))
        for key in keys:
            assert reps[key].boot[b] == pytest.approx(ref[key], nan_ok=True), (key, b)


def test_median_lead_jackknife(data, rows):
    rep = evaluate(data, rows["score"]).replicates["p20/median_lead_days"]
    k1, k2 = np.searchsorted(data.account_ids, ["case1", "case2"])
    # Without case2 the curve is case1's: 0.75 to day 2, 2/3 to day 9, 0.5 to day 23, then 0.
    assert rep.jack[k2] == 23.0
    # Without case1 only case2 remains, with lead 1.25: R = 1 at days 0 and 1, then 0.
    assert rep.jack[k1] == 1.0
    # Accounts that are not A cases leave the estimate unchanged.
    others = np.setdiff1d(np.arange(data.n_accounts), [k1, k2])
    assert np.all(rep.jack[others] == rep.estimate)


def _grid_median(curve: np.ndarray) -> float:
    """Largest integer day `L` with `R(L) >= R(0) / 2`, from curve values at days 0..30."""
    if not np.isfinite(curve[0]) or curve[0] <= 0:
        return math.nan
    return float(np.flatnonzero(curve >= curve[0] / 2 - 1e-12)[-1])


@pytest.mark.parametrize("label", ["p05", "p20"])
def test_median_lead_on_integer_day_grid(data, rows, label):
    """Regression (D17): estimate, resamples, and jackknife are whole days from the grid curve."""
    reps = evaluate(data, rows["score"]).replicates
    med = reps[f"{label}/median_lead_days"]
    days = range(CONFIG.curve_max_days + 1)
    grid = [reps[f"{label}/curve/{d}d"] for d in days]
    assert med.estimate == _grid_median(np.array([r.estimate for r in grid]))
    boot_curves = np.column_stack([r.boot for r in grid])
    jack_curves = np.column_stack([r.jack for r in grid])
    expected_boot = np.array([_grid_median(c) for c in boot_curves])
    expected_jack = np.array([_grid_median(c) for c in jack_curves])
    np.testing.assert_array_equal(med.boot, expected_boot)
    np.testing.assert_array_equal(med.jack, expected_jack)
    values = np.concatenate([[med.estimate], med.boot, med.jack])
    values = values[np.isfinite(values)]
    assert values.size and np.all(values == np.round(values))
    # No value equals an exact non-integer case lead (1.25, 2.5, 9.5, 16.5, 23.5 days).
    assert not np.isin(values, [1.25, 2.5, 9.5, 16.5, 23.5]).any()


def test_bootstrap_weights_stratified_and_reproducible():
    strata = np.array([0, 0, 0, 1, 1, 0, 1])
    w = bootstrap_weights(strata, 100, 2026)
    assert (w[:, strata == 0].sum(1) == 4).all() and (w[:, strata == 1].sum(1) == 3).all()
    assert np.array_equal(w, bootstrap_weights(strata, 100, 2026))


def test_bca_symmetric_toy():
    boot = np.arange(1, 101, dtype=float)
    # z0 = 0 (50 below, 50 above 50.5) and a = 0, so the plain 2.5% / 97.5% quantiles.
    lo, hi = bca_interval(50.5, boot, np.array([1.0, 1.0, 1.0]), 0.95)
    assert (lo, hi) == pytest.approx((3.475, 97.525))
    assert bca_interval(1.0, np.ones(10), np.ones(3)) == (1.0, 1.0)
    # Float noise around a constant statistic still gives a (degenerate) interval.
    lo, hi = bca_interval(0.05 + 1e-16, np.full(10, 0.05), np.ones(3))
    assert (lo, hi) == pytest.approx((0.05, 0.05))
    assert all(math.isnan(x) for x in bca_interval(0.0, np.ones(10), np.ones(3)))


def test_bca_toy_with_bias_and_acceleration():
    boot = np.arange(1, 101, dtype=float)
    jack = np.array([0.0, 0.0, 0.0, 1.0])
    # Hand values: z0 = ndtri(0.3) = -0.5244005; d = [.25, .25, .25, -.75], sum d^3 = -0.375,
    # sum d^2 = 0.75, a = -0.375 / (6 * 0.75^1.5) = -0.0962250.
    z0, a = -0.5244005127080407, -0.0962250448649376
    z = np.array([-1.959963984540054, 1.959963984540054])
    adj = stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    expected = np.quantile(boot, adj)
    assert bca_interval(30.5, boot, jack) == pytest.approx(tuple(expected))


def test_bca_matches_scipy_for_a_mean():
    rng = np.random.default_rng(7)
    x = rng.exponential(size=40)
    idx = rng.integers(0, x.size, size=(20000, x.size))
    boot = x[idx].mean(1)
    jack = (x.sum() - x) / (x.size - 1)
    ours = bca_interval(x.mean(), boot, jack)
    ref = stats.bootstrap(
        (x,), np.mean, n_resamples=20000, method="BCa", rng=1
    ).confidence_interval
    assert ours == pytest.approx((ref.low, ref.high), abs=0.02)


def test_paired_differences_and_json(data, rows):
    noise = np.random.default_rng(3).normal(size=data.n_rows)
    cmp = compare(data, {"fixture": rows["score"], "random": np.zeros(data.n_rows)})
    diff = cmp.difference("fixture", "random")
    reps = cmp.methods
    assert np.allclose(
        diff["p20/A"].boot,
        reps["fixture"].replicates["p20/A"].boot - reps["random"].replicates["p20/A"].boot,
        equal_nan=True,
    )
    same = compare(data, {"a": noise, "b": noise}).difference("a", "b")
    assert same["p05/A"].interval(0.95) == (0.0, 0.0)
    payload = json.loads(json.dumps(cmp.to_dict()))
    assert payload["methods"]["fixture"]["metrics"]["p20/A"]["estimate"] == pytest.approx(0.875)
    assert "fixture - random" in payload["differences"]
    assert payload["config"]["seed"] == 2026 and payload["data"]["queues"] == "pooled week"


# ---------------------------------------------------------------------------- project queues


def test_project_week_queues_and_strata(rows):
    project = pd.Series({p: ("X" if p in {"case1", "n1", "n2", "n3", "n4"} else "Y") for p in
                         [*FIRST.index, *NEVERS]})  # fmt: skip
    data = build_eval_data(rows, FIRST, project=project, config=CONFIG)
    assert data.counts()["queues"] == 8 and data.counts()["strata"] == 4
    f = flag_probabilities(rows["score"], data.queue, 0.2)
    got = dict(zip(zip(rows.player_id, rows.cutoff), f))
    # W1, project X has 5 rows (case1, n1-n4), so m = 1; case1, n1, n2, n3 tie on top: 1/4.
    assert got[("case1", W1)] == pytest.approx(0.25)
    # W1, project Y has 5 rows (case3, case5, n5-n7), so m = 1: case5 (score 2) is flagged.
    assert got[("case5", W1)] == pytest.approx(1.0)
    w = data.bootstrap_weights()
    for s in np.unique(data.strata):
        assert (w[:, data.strata == s].sum(1) == (data.strata == s).sum()).all()


# ---------------------------------------------------------------------------- validation


def test_read_project_map(tmp_path):
    path = tmp_path / "map.csv"
    path.write_text("player_id,net_id\na,1\nb,2\n")
    assert read_project_map(path).to_dict() == {"a": "1", "b": "2"}
    path.write_text("player_id,net_id\na,1\na,2\n")
    with pytest.raises(ValueError, match="more than one row"):
        read_project_map(path)
    path.write_text("player_id,net_id\na,1\nb,\n")
    with pytest.raises(ValueError, match="empty"):
        read_project_map(path)


def test_project_map_must_cover_every_account(rows):
    project = pd.Series({p: "A" for p in rows["player_id"].unique()})
    with pytest.raises(ValueError, match="misses accounts"):
        build_eval_data(rows, FIRST, project=project, config=CONFIG)  # case4 has no row


def test_rejects_rows_at_or_after_activation(rows):
    bad = rows.copy()
    bad.loc[0, "cutoff"] = FIRST["case1"]
    with pytest.raises(ValueError):
        build_eval_data(bad, FIRST, config=CONFIG)


def test_rejects_inconsistent_labels(rows):
    bad = rows.copy()
    bad.loc[bad.player_id == "case3", "y_30"] = 1
    with pytest.raises(ValueError):
        build_eval_data(bad, FIRST, config=CONFIG)


def test_rejects_bad_scores(data):
    with pytest.raises(ValueError):
        evaluate(data, np.zeros(data.n_rows - 1))
    with pytest.raises(ValueError):
        evaluate(data, np.full(data.n_rows, np.nan))


def test_align_scores(data, rows):
    shuffled = rows.sample(frac=1, random_state=1)
    assert np.array_equal(align_scores(data, shuffled), rows["score"].to_numpy(dtype=float))


def test_internal_test_is_refused():
    with pytest.raises(PermissionError):
        load_eval_data("internal_test")


def test_capacity_label():
    assert capacity_label(0.05) == "p05" and capacity_label(0.2) == "p20"
