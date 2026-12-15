"""Tests of the learned-model building blocks.

The models are registered in `docs/model-logistic-regression.md` and `docs/model-lightgbm.md`.

All data is synthetic and generated here. No real records are used.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ante.modeling import models as lm

GOOD = [
    "feat__act__n_rounds_7d",
    "feat__act__deposit_eur_30d",
    "feat__f0__REAL_net_gambling_result_eur__mean_7d",
    "feat__f0__deposit_amount_eur__max_14d",
    "feat__f1__REAL_loss_zero_followup__chg_7d",
    "feat__f1__REAL_mean_first_stake_change_after_deposit__last",
    "feat__f1__BONUS_loss_complete__chg_few_ref_30d",
    "feat__f0__session_duration_seconds__ndef_14d",
]


# --------------------------------------------------------------------------------------------
# Column guard
# --------------------------------------------------------------------------------------------


def test_guard_accepts_valid_inputs():
    assert lm.check_feature_columns(GOOD, GOOD) == GOOD
    assert all(lm.forbidden_reasons(c) == [] for c in GOOD)


@pytest.mark.parametrize(
    "name",
    [
        "feat__net_id",
        "feat__project",
        "feat__f0__currency",
        "feat__f0__deposit_native",
        "feat__cutoff_week",
        "feat__f0__month",
        "feat__calendar_year",
        "feat__tenure_days",
        "feat__account_age",
        "feat__age",
        "feat__session_ordinal",
        "feat__hours_since_first_session",
        "feat__player_id",
        "feat__split",
        "feat__shard",
        "feat__file_name",
        "feat__se",
        "feat__days_to_first_se",
        "feat__y_30",
        "feat__followup_complete_30d",
        "feat__self_exclusion_flag",
        "feat__activation_time",
        "feat__continuity_gap",
        "feat__f0__deposit_amount_usd__mean_7d",
        "feat__f0__total_winnings__max_7d",
    ],
)
def test_guard_rejects_forbidden_names(name):
    assert lm.forbidden_reasons(name)
    with pytest.raises(lm.ForbiddenColumnError):
        lm.check_feature_columns([*GOOD, name], [*GOOD, name])


@pytest.mark.parametrize("name", ["player_id", "net_id", "y_30", "followup_complete_30d"])
def test_guard_rejects_non_feature_columns(name):
    with pytest.raises(lm.ForbiddenColumnError, match="prefix"):
        lm.check_feature_columns([*GOOD, name], [*GOOD, name])


def test_guard_rejects_columns_outside_the_sidecar_list():
    with pytest.raises(lm.ForbiddenColumnError, match="not in the sidecar"):
        lm.check_feature_columns([*GOOD, "feat__act__n_rounds_90d"], GOOD)


def test_guard_rejects_duplicates_and_empty():
    with pytest.raises(lm.ForbiddenColumnError, match="Duplicate"):
        lm.check_feature_columns([GOOD[0], GOOD[0]], GOOD)
    with pytest.raises(lm.ForbiddenColumnError, match="No input"):
        lm.check_feature_columns([], GOOD)


@pytest.mark.parametrize(
    "name", ["feat__f1__alternative_stake__mean_7d", "feat__f0__agent_count__last"]
)
def test_guard_matches_whole_name_parts(name):
    assert lm.forbidden_reasons(name) == []


def test_registered_columns():
    registration = lm.ColumnRegistration({"act": 2, "f0": 3, "f1": 3}, lm.columns_sha256(GOOD))
    lm.check_registered(GOOD, registration)
    with pytest.raises(lm.ForbiddenColumnError, match="families"):
        lm.check_registered(GOOD[:-1], registration)
    with pytest.raises(lm.ForbiddenColumnError, match="registered list"):
        lm.check_registered([GOOD[1], GOOD[0], *GOOD[2:]], registration)  # same set, new order


def test_registered_settings():
    assert lm.REGISTERED_INPUTS.families == {"act": 10, "f0": 1002, "f1": 2580}
    assert lm.LR_CS == (0.01, 0.1, 1.0, 10.0)
    assert len(lm.LGBM_POINTS) == 12
    assert set(lm.LGBM_POINTS) == {
        (nl, lr, mcs) for nl in (15, 31, 63) for lr in (0.03, 0.1) for mcs in (20, 100)
    }
    config = lm.registered_config()
    assert config["lgbm"]["seeds"] == [11, 22, 33]
    assert config["lgbm"]["max_trees"] == 2000 and config["lgbm"]["patience"] == 100


def test_sidecar_feature_columns():
    sidecar = {
        "feature_columns": GOOD,
        "id_columns": ["player_id", "cutoff", "net_id"],
        "label_columns": ["y_30"],
        "followup_columns": ["followup_complete_30d"],
    }
    assert lm.sidecar_feature_columns(sidecar) == GOOD
    bad = {**sidecar, "label_columns": [GOOD[0]]}
    with pytest.raises(lm.ForbiddenColumnError, match="overlaps"):
        lm.sidecar_feature_columns(bad)


def test_chg_groups():
    assert lm.chg_group("feat__f1__x__chg_few_ref_7d") == "chg_few_ref"
    assert lm.chg_group("feat__f1__x__chg_7d") == "chg"
    assert lm.chg_group("feat__f1__stake_change__mean_7d") == "other"
    assert lm.chg_group("feat__f1__x__ndef_7d") == "other"


# --------------------------------------------------------------------------------------------
# Pruning
# --------------------------------------------------------------------------------------------


def pruning_frame() -> pd.DataFrame:
    nan = np.nan
    return pd.DataFrame(
        {
            "feat__a": [1.0, 2.0, 3.0, 4.0],
            "feat__all_null": [nan] * 4,
            "feat__all_null_2": [nan] * 4,
            "feat__const": [5.0] * 4,
            "feat__const_with_null": [5.0, 5.0, nan, 5.0],  # two values: 5 and null
            "feat__a_dup": [1.0, 2.0, 3.0, 4.0],
            "feat__b": [0.0, nan, 1.0, 1.0],
            "feat__b_negzero": [-0.0, nan, 1.0, 1.0],  # equal values: duplicate of b
            "feat__b_other_nulls": [0.0, 1.0, nan, 1.0],  # different null pattern
            "feat__const_dup": [5.0] * 4,
            "feat__dup_of_dup": [1.0, 2.0, 3.0, 4.0],
        }
    )


def prune(frame: pd.DataFrame, block: int | None = None) -> lm.Pruning:
    """Prune `frame`'s columns, fed to the accumulator `block` columns at a time."""
    acc = lm.PruningAccumulator()
    cols = list(frame.columns)
    step = block or len(cols)
    for start in range(0, len(cols), step):
        names = cols[start : start + step]
        acc.update(names, frame[names].to_numpy(dtype="float64"))
    return acc.result()


def test_pruning_rules():
    p = prune(pruning_frame())
    assert p.kept == ["feat__a", "feat__const_with_null", "feat__b", "feat__b_other_nulls"]
    assert p.dropped["feat__all_null"] == {"reason": "all_null"}
    assert p.dropped["feat__all_null_2"] == {"reason": "all_null"}
    assert p.dropped["feat__const"] == {"reason": "constant"}
    assert p.dropped["feat__const_dup"] == {"reason": "constant"}
    assert p.dropped["feat__a_dup"] == {"reason": "duplicate", "of": "feat__a"}
    assert p.dropped["feat__dup_of_dup"] == {"reason": "duplicate", "of": "feat__a"}
    assert p.dropped["feat__b_negzero"] == {"reason": "duplicate", "of": "feat__b"}
    counts = p.counts()
    assert counts["candidates"] == 11 and counts["kept"] == 4
    assert (counts["dropped_all_null"], counts["dropped_constant"]) == (2, 2)
    assert counts["dropped_duplicate"] == 3
    assert len(p.kept_sha256()) == 64


def test_pruning_streamed_in_blocks_matches_whole():
    frame = pruning_frame()
    assert prune(frame, block=3).kept == prune(frame).kept

    acc = lm.PruningAccumulator()
    acc.update(["feat__a"], frame[["feat__a"]].to_numpy())
    with pytest.raises(ValueError, match="twice"):
        acc.update(["feat__a"], frame[["feat__a"]].to_numpy())
    with pytest.raises(ValueError, match="same rows"):
        acc.update(["feat__z"], np.zeros((3, 1)))


# --------------------------------------------------------------------------------------------
# Matrices
# --------------------------------------------------------------------------------------------


def test_read_matrix_blocks_and_row_order(tmp_path):
    frame = pd.DataFrame(
        {
            "player_id": ["p1", "p2", "p3"],
            "feat__a": [1.0, None, 3.0],
            "feat__b": [4.0, 5.0, None],
            "feat__c": [7.0, 8.0, 9.0],
        }
    )
    path = tmp_path / "snap.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    cols = ["feat__a", "feat__b", "feat__c"]
    blocks = list(lm.iter_column_blocks(path, cols, block_size=2))
    assert [(names, b.shape) for names, b in blocks] == [
        (["feat__a", "feat__b"], (3, 2)),
        (["feat__c"], (3, 1)),
    ]
    x = lm.read_matrix(path, cols, block_size=2)
    assert x.dtype == np.float32 and x.shape == (3, 3) and x.flags.c_contiguous
    np.testing.assert_array_equal(x, frame[cols].to_numpy(dtype="float32"))
    order = np.array([2, 0, 1])
    x2 = lm.read_matrix(path, cols, row_order=order, block_size=2)
    np.testing.assert_array_equal(x2, x[order])


# --------------------------------------------------------------------------------------------
# Logistic regression
# --------------------------------------------------------------------------------------------


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    cols = [
        "feat__f0__x__mean_7d",
        "feat__f0__x__chg_7d",
        "feat__f0__x__chg_few_ref_7d",
        "feat__f0__y__max_7d",
        "feat__f0__z__last",
    ]
    x = rng.normal(size=(n, len(cols))).astype("float32")
    x[:, 2] = (rng.random(n) < 0.3).astype("float32")
    x[x[:, 2] == 1, 1] = np.nan  # chg is null when chg_few_ref = 1
    x[rng.random(n) < 0.2, 3] = np.nan
    logit = -2.0 + 1.5 * x[:, 0] + 1.0 * x[:, 2]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8")
    return x, y, cols


def test_logistic_pipeline_shape_and_shares():
    x, y, cols = synthetic()
    pipe = lm.make_logistic_pipeline(1.0, max_iter=1000)
    model = pipe.named_steps["model"]
    assert model.alpha == 1.0 and model.l1_ratio == 0.0 and model.solver == "lbfgs"
    info = lm.fit_logistic(pipe, x, y)
    # Two columns have nulls, so two missing indicators follow the five values.
    assert info["n_inputs"] == 5 and info["n_missing_indicators"] == 2
    assert info["n_model_columns"] == 7 and info["converged"]
    assert pipe.predict_proba(x).shape == (len(y), 2)
    names, kinds = lm.logistic_column_names(pipe, cols)
    assert names[5:] == [cols[1], cols[3]] and kinds == ["value"] * 5 + ["indicator"] * 2
    shares = lm.logistic_coef_shares(pipe, cols, top=3)
    assert shares["value"]["all"] + shares["indicator"]["all"] == pytest.approx(1.0)
    v = shares["value"]
    assert v["combined"] == pytest.approx(v["chg"] + v["chg_few_ref"])
    assert len(shares["top"]) == 3
    assert shares["top"][0] == "feat__f0__x__mean_7d"


def test_logistic_records_convergence_warning():
    x, y, _ = synthetic()
    info = lm.fit_logistic(lm.make_logistic_pipeline(10.0, max_iter=2), x, y)
    assert not info["converged"] and info["convergence_warnings"]


def test_logistic_rejects_bad_c():
    with pytest.raises(ValueError):
        lm.make_logistic_pipeline(0.0, max_iter=10)


# --------------------------------------------------------------------------------------------
# LightGBM
# --------------------------------------------------------------------------------------------


def test_lgbm_params_fixed_settings():
    p = lm.lgbm_params(31, 0.1, 100, 22, 2)
    assert p["feature_fraction"] == 0.5 and p["deterministic"] is True
    assert p["num_leaves"] == 31 and p["min_data_in_leaf"] == 100 and p["seed"] == 22
    assert p["num_threads"] == 2 and p["metric"] == "binary_logloss"
    assert lm.LGBM_SEEDS == (11, 22, 33) and lm.LGBM_MAX_TREES == 2000
    assert lm.LGBM_PATIENCE == 100


def test_lgbm_fit_is_deterministic_and_reports_gain(tmp_path):
    x, y, cols = synthetic(n=800)
    xv, yv, _ = synthetic(n=300, seed=1)

    def fit():
        train, valid = lm.lgbm_datasets(x, y, xv, yv, cols)
        return lm.fit_lgbm(lm.lgbm_params(7, 0.1, 20, 11, 2), train, valid, 200, 10)

    b1, info1 = fit()
    b2, info2 = fit()
    assert info1["best_iteration"] == info2["best_iteration"] >= 1
    np.testing.assert_array_equal(lm.lgbm_predict(b1, xv), lm.lgbm_predict(b2, xv))
    path = tmp_path / "m.txt"
    b1.save_model(path, num_iteration=info1["best_iteration"])
    reloaded = lm.load_booster(path)
    assert reloaded.feature_name() == cols
    np.testing.assert_array_equal(lm.lgbm_predict(reloaded, xv), lm.lgbm_predict(b1, xv))
    gain = lm.lgbm_gain_shares([b1, reloaded], top=2)
    assert gain["per_seed"][0] == pytest.approx(gain["per_seed"][1])
    pooled = gain["pooled"]
    assert pooled["combined"] == pytest.approx(pooled["chg"] + pooled["chg_few_ref"])
    assert gain["top"][0] == "feat__f0__x__mean_7d"


# --------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------


def cand(a20, a05, pr):
    return {"p20/A": a20, "p05/A": a05, "pr_auc": pr}


def test_selection_primary_metric():
    chosen, trace = lm.select_setting(
        {"x": cand(0.5, 0.1, 0.1), "y": cand(0.6, 0.0, 0.0)}, {"x": (1,), "y": (2,)}
    )
    assert chosen == "y" and len(trace) == 1


def test_selection_tie_breaks_in_order():
    c = {"x": cand(0.6, 0.2, 0.1), "y": cand(0.6, 0.3, 0.0), "z": cand(0.5, 0.9, 0.9)}
    chosen, trace = lm.select_setting(c, {"x": (1,), "y": (2,), "z": (0,)})
    assert chosen == "y" and trace[0]["tied"] == ["x", "y"] and len(trace) == 2
    c = {"x": cand(0.6, 0.3, 0.1), "y": cand(0.6, 0.3, 0.2)}
    assert lm.select_setting(c, {"x": (1,), "y": (2,)})[0] == "y"
    c = {"x": cand(0.6, 0.3, 0.2), "y": cand(0.6, 0.3, 0.2)}
    chosen, trace = lm.select_setting(c, {"x": (2,), "y": (1,)})
    assert chosen == "y" and trace[-1]["metric"] == "simplicity"


def test_selection_has_no_tolerance():
    c = {"x": cand(0.6, 0.0, 0.0), "y": cand(0.6 + 1e-15, 0.0, 0.0)}
    assert lm.select_setting(c, {"x": (0,), "y": (1,)})[0] == "y"


def test_selection_errors():
    with pytest.raises(ValueError, match="still tied"):
        lm.select_setting({"x": cand(1, 1, 1), "y": cand(1, 1, 1)}, {"x": (0,), "y": (0,)})
    with pytest.raises(ValueError, match="simplicity"):
        lm.select_setting({"x": cand(1, 1, 1)}, {})
    with pytest.raises(ValueError, match="NaN"):
        lm.select_setting({"x": cand(np.nan, 1, 1)}, {"x": (0,)})


def test_simplicity_orders():
    assert lm.lr_simplicity(0.01) < lm.lr_simplicity(10)
    keys = {
        (nl, lr, mcs): lm.lgbm_simplicity(nl, lr, mcs)
        for nl in (15, 31, 63)
        for lr in (0.03, 0.1)
        for mcs in (20, 100)
    }
    ranked = sorted(keys, key=keys.get)
    assert ranked[0] == (15, 0.03, 100)  # fewest leaves, then most min_child, then slowest lr
    assert ranked[1] == (15, 0.1, 100)
    assert ranked[2] == (15, 0.03, 20)
    assert ranked[-1] == (63, 0.1, 20)
