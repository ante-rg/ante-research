"""Tests of the H6 decision rule and an end-to-end run, on synthetic rows only."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ante.cross_validation import Fold
from ante.evaluation import EvalConfig, build_eval_data, compare, read_project_map
from ante.modeling import compare_h6, train
from ante.modeling import models as lm
from ante.reports.common import Markdown
from ante.reports.h6_comparison import render_decision

# --------------------------------------------------------------------------------------------
# Decision rule
# --------------------------------------------------------------------------------------------


def difference(a=(0.1, 0.02, 0.2), a_2026=0.1, nc=0.05, b=(0.1, -0.02, 0.2)) -> dict:
    def summary(values):
        return dict(zip(("estimate", "ci_low", "ci_high"), values))

    return {
        "p05/A": summary(a),
        "p05/B": summary(b),
        "p05/s2026/A": {"estimate": a_2026},
        "nc_auc": {"estimate": nc},
    }


@pytest.mark.parametrize(
    ("values", "outcome"),
    [
        ({}, "Supported"),  # a gap of exactly 0.05 is allowed
        ({"nc": 0.051}, "Inconclusive"),
        ({"nc": 0.05 + 1e-15}, "Supported"),  # rounding decides nothing
        ({"a_2026": 0.0}, "Inconclusive"),
        ({"a_2026": 1e-16}, "Inconclusive"),
        ({"a": (0.1, 0.0, 0.2)}, "Inconclusive"),
        ({"a": (-0.1, -0.2, 0.0)}, "Inconclusive"),
        ({"a": (-0.1, -0.2, -0.01)}, "Not supported"),
        ({"a": (-0.1, -0.2, -0.01), "nc": None}, "Not supported"),
        ({"a": (None, None, None)}, "Inconclusive"),
        ({"a_2026": None}, "Inconclusive"),
        ({"nc": None}, "Inconclusive"),
    ],
)
def test_decision_rule(values, outcome):
    assert compare_h6.decide(difference(**values))["outcome"] == outcome


def test_lead_time_limit_never_changes_the_outcome():
    late, early = difference(), difference(b=(0.1, 0.01, 0.2))
    assert not compare_h6.decide(late)["covers_7_days_ahead"]
    assert compare_h6.decide(early)["covers_7_days_ahead"]
    assert compare_h6.decide(early)["outcome"] == compare_h6.decide(late)["outcome"]


# --------------------------------------------------------------------------------------------
# LightGBM within a fold
# --------------------------------------------------------------------------------------------


def make_fold() -> Fold:
    """300 fitting rows of 100 accounts. The second column varies only on the held-out rows."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(100) < 30, 3).astype("int8")
    x_fit, x_held_out = rng.normal(size=(300, 2)), rng.normal(size=(40, 2))
    x_fit[:, 0] += 2 * y
    x_fit[:, 1] = 1.0
    return Fold(x_fit, y, np.repeat(np.arange(100), 3), x_held_out, seed=(2027, 0))


def test_lightgbm_prunes_on_the_fitting_rows_and_refits_on_all_of_them(monkeypatch):
    fold, method = make_fold(), compare_h6.FoldLightGBM(["a", "b"], num_threads=1)
    refits = []
    refit = compare_h6.FoldLightGBM.refit

    def spy(self, x, y, trees, names):
        boosters = refit(self, x, y, trees, names)
        refits.append((x, trees, names, boosters))
        return boosters

    monkeypatch.setattr(compare_h6.FoldLightGBM, "refit", spy)
    scores = method(fold)

    [(x, trees, names, boosters)] = refits
    assert names == ["a"]  # "b" is constant on the fitting rows, though not on the others
    assert len(x) == 300  # the stopping rows are back in
    assert [b.num_trees() for b in boosters] == trees and len(trees) == 3

    # The score is the mean of the three seed models, each with its own seed.
    each = np.array([b.predict(fold.x_held_out[:, :1]) for b in boosters])
    np.testing.assert_array_equal(scores, each.mean(axis=0))
    assert [b.params["seed"] for b in boosters] == list(lm.LGBM_SEEDS)


# --------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------

N_ACCOUNTS = 300
CUTOFFS = pd.date_range("2026-02-02", periods=4, freq="7D", tz="UTC")
FEATURES = ["feat__f0__signal__mean_7d", "feat__f0__noise__mean_7d", "feat__f1__constant__last"]


def make_rows() -> tuple[pd.DataFrame, pd.Series]:
    """Training rows, and the first activations of every sixth account, 2 days after the last."""
    accounts = [f"a{i:03d}" for i in range(N_ACCOUNTS)]
    first = pd.Series(CUTOFFS[-1] + pd.Timedelta(days=2), index=accounts[::6])
    rows = pd.DataFrame(
        [(a, c) for c in CUTOFFS for a in accounts], columns=["player_id", "cutoff"]
    )
    rows["y_30"] = rows["player_id"].isin(first.index).astype("Int8")
    rows["followup_complete_30d"] = True
    rows["tenure_days"] = 60
    return rows, first


def write_snapshots(directory, rows: pd.DataFrame) -> None:
    """Snapshot tables with one informative input. Only Training is read, but all must exist."""
    rng = np.random.default_rng(3)
    features = pd.DataFrame(rng.normal(size=(len(rows), 3)), columns=FEATURES)
    features[FEATURES[0]] += 2 * rows["y_30"].astype(float)
    features[FEATURES[2]] = 1.0
    table = pd.concat([rows.drop(columns="tenure_days"), features], axis=1)
    sidecar = {
        "rows": len(rows),
        "id_columns": ["player_id", "cutoff"],
        "followup_columns": ["followup_complete_30d"],
        "label_columns": ["y_30"],
        "feature_columns": FEATURES,
    }
    for part in train.PARTITIONS:
        path = directory / f"snapshots_{part}_r7d.parquet"
        table.to_parquet(path)
        path.with_suffix(".json").write_text(json.dumps({**sidecar, "partition": part}))


def write_marker_rule(directory, data) -> None:
    """The marker rule's frozen Training scores, and the results published for them."""
    scores = np.arange(data.n_rows) % 4
    data.keys().assign(marker_rule=scores).to_parquet(directory / "baseline_scores_train.parquet")
    evaluation = {"comparison": compare(data, {"marker_rule": scores}).to_dict()}
    published = {"partitions": {"train": {"evaluation": evaluation}}}
    (directory / "baselines.json").write_text(json.dumps(published))


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Synthetic inputs, and a function that runs the CLI on them."""
    rows, first = make_rows()
    write_snapshots(tmp_path, rows)
    registration = lm.ColumnRegistration({"f0": 2, "f1": 1}, lm.columns_sha256(FEATURES))
    monkeypatch.setattr(lm, "REGISTERED_INPUTS", registration)

    project_map = tmp_path / "map.csv"
    accounts = sorted(rows["player_id"].unique())
    projects = [f"p{i % 2}" for i in range(N_ACCOUNTS)]
    pd.DataFrame({"player_id": accounts, "net_id": projects}).to_csv(project_map, index=False)

    # The synthetic labels, with few resamples, instead of the real ones.
    config = EvalConfig(n_boot=50)
    data = build_eval_data(rows, first, project=read_project_map(project_map), config=config)
    write_marker_rule(tmp_path, data)
    monkeypatch.setattr(compare_h6, "load_eval_data", lambda partition, **_: data)

    def invoke():
        args = [
            "--run-id", "test",
            "--models-dir", str(tmp_path / "models"),
            "--processed-dir", str(tmp_path),
            "--project-map", str(project_map),
            "--report-path", str(tmp_path / "h6.md"),
            "--json-path", str(tmp_path / "h6.json"),
            "--num-threads", "1",
        ]  # fmt: skip
        return CliRunner().invoke(compare_h6.app, args)

    return tmp_path, invoke


def test_run_end_to_end(run):
    tmp_path, invoke = run
    result = invoke()
    assert result.exit_code == 0, result.output

    payload = json.loads((tmp_path / "h6.json").read_text())
    assert len(payload["fits"]) == 15  # 5 folds under 3 fold seeds
    assert {fit["kept_columns"] for fit in payload["fits"]} == {2}  # the constant is dropped
    assert payload["lgbm"]["roc_auc"]["estimate"] > 0.85  # the signal is learned
    difference = payload["difference"]["p05/A"]["estimate"]
    lightgbm, marker = (payload[m]["p05/A"]["estimate"] for m in ("lgbm", "marker_rule"))
    assert difference == pytest.approx(lightgbm - marker) and difference > 0

    # No future-SE row is more than 90 days ahead, so the negative control is undefined.
    assert payload["decision"]["outcome"] == "Inconclusive"

    scores = pd.read_parquet(tmp_path / "models" / "test" / "out_of_fold_scores.parquet")
    assert scores.groupby("player_id")["fold_seed2027"].nunique().eq(1).all()
    assert scores.notna().all().all()

    text = (tmp_path / "h6.md").read_text()
    assert "**H6 is Inconclusive (exploratory).**" in text
    assert "—" not in text and "\n\n\n" not in text


def test_run_refuses_an_edited_document(run, monkeypatch):
    tmp_path, invoke = run
    doc = tmp_path / "h6-comparison.md"
    doc.write_text("# Edited\n")
    edited = (doc, compare_h6.METHOD_DOCS["comparison"][1])
    monkeypatch.setitem(compare_h6.METHOD_DOCS, "comparison", edited)
    result = invoke()
    assert result.exit_code != 0 and "registered version" in result.output


def test_run_refuses_a_marker_rule_that_is_not_reproduced(run):
    tmp_path, invoke = run
    path = tmp_path / "baseline_scores_train.parquet"
    frame = pd.read_parquet(path)
    frame.assign(marker_rule=-frame["marker_rule"]).to_parquet(path)
    result = invoke()
    assert "not reproduced" in str(result.exception)
    assert not (tmp_path / "models" / "test").exists()


def test_run_refuses_rows_in_another_order(run):
    tmp_path, invoke = run
    path = tmp_path / "snapshots_train_r7d.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path)
    assert "different orders" in str(invoke().exception)


@pytest.mark.parametrize(
    ("covers", "claim"), [(True, "at least 7 days ahead"), (False, "win on late flags only")]
)
def test_report_of_a_supported_result(covers, claim):
    values = {**difference(), "p05/s2026/A": {"estimate": 0.0004}, "nc_auc": {"estimate": 0.0497}}
    decision = {**compare_h6.decide(values), "covers_7_days_ahead": covers}
    md = Markdown()
    render_decision(
        md, {"difference": values, "decision": decision, "config": {"max_cohort_gap": 0.05}}
    )
    text = md.text()
    assert "**H6 is Supported (exploratory).**" in text and claim in text
    # Enough digits to see on which side of its limit each value lies.
    assert "0.00040" in text and "0.04970" in text
