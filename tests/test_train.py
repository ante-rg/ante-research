"""End-to-end tests of the training CLI and its report, on synthetic snapshot tables only.

Validation is the hand-built evaluation fixture; Training and Internal Test are random rows.
The CLI runs in smoke mode (one setting per family, few trees, few resamples).
"""

from dataclasses import asdict, replace
import json

from evaluation_fixture import FIRST, make_rows
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from ante.disclosure import K_MIN
from ante.evaluation import EvalConfig, build_eval_data, compare, read_project_map
from ante.modeling import models as lm
from ante.modeling import train, train_variants, variants
from ante.utils import jsonable, sha256_file

FEATURES = [
    "feat__f0__x__mean_7d",
    "feat__f0__x__chg_7d",
    "feat__f0__x__chg_few_ref_7d",
    "feat__f0__y__max_7d",
    "feat__f1__z__last",
    "feat__f1__z__max_7d",  # an exact copy of the column before it
    "feat__act__n_sessions_7d",
    "feat__f1__w__mean_7d",  # constant
]
DUPLICATE, CONSTANT = FEATURES[5], FEATURES[7]


def features(n: int, rng: np.random.Generator, signal=None) -> pd.DataFrame:
    x = rng.normal(size=(n, len(FEATURES)))
    if signal is not None:
        x[:, 0] += 1.5 * signal
    few = rng.random(n) < 0.3
    x[:, 2] = few
    x[few, 1] = np.nan  # chg is null when chg_few_ref is 1
    x[rng.random(n) < 0.2, 3] = np.nan
    x[:, 5] = x[:, 4]
    x[:, 7] = 1.0
    return pd.DataFrame(x, columns=FEATURES)


def write_partition(directory, partition: str, ids: pd.DataFrame, feats: pd.DataFrame) -> None:
    frame = pd.concat([ids.reset_index(drop=True), feats], axis=1)
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False),
        directory / f"snapshots_{partition}_r7d.parquet",
    )
    sidecar = {
        "partition": partition,
        "rows": len(frame),
        "accounts": int(frame["player_id"].nunique()),
        "id_columns": ["player_id", "cutoff"],
        "followup_columns": ["followup_complete_30d"],
        "label_columns": ["y_30", "days_to_first_se"],
        "feature_columns": FEATURES,
    }
    (directory / f"snapshots_{partition}_r7d.json").write_text(json.dumps(sidecar))


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Synthetic inputs, a patched label reader, and a function that runs the CLI."""
    rng = np.random.default_rng(7)
    processed = tmp_path / "processed"
    processed.mkdir()

    n = 600
    cutoffs = pd.date_range("2026-02-02", periods=6, freq="7D", tz="UTC")
    y = (rng.random(n) < 0.15).astype("float64")
    complete = rng.random(n) > 0.05
    y[~complete] = np.nan
    train_ids = pd.DataFrame(
        {
            "player_id": [f"t{i % 120}" for i in range(n)],
            "cutoff": cutoffs[np.arange(n) // 120],
            "followup_complete_30d": complete,
            "y_30": pd.array(y, dtype="Float64"),
        }
    )
    write_partition(processed, "train", train_ids, features(n, rng, np.nan_to_num(y)))

    rows = make_rows()
    val_ids = rows[["player_id", "cutoff", "followup_complete_30d", "y_30"]]
    signal = rows["y_30"].astype("float64").fillna(0).to_numpy()
    write_partition(processed, "validation", val_ids, features(len(rows), rng, signal))

    test_ids = pd.DataFrame(
        {"player_id": [f"s{i % 20}" for i in range(50)], "cutoff": cutoffs[np.arange(50) % 6]}
    )
    write_partition(processed, "internal_test", test_ids, features(50, rng))

    accounts = sorted(set(rows["player_id"]) | set(FIRST.index))
    project_map = tmp_path / "player_project_map.csv"
    pd.DataFrame(
        {"player_id": accounts, "net_id": [f"p{i % 2}" for i in range(len(accounts))]}
    ).to_csv(project_map, index=False)

    def load_eval_data(partition, *, snapshot_path, snapshot_sha256, project=None, config=None):
        assert partition == "validation"
        assert snapshot_path == processed / "snapshots_validation_r7d.parquet"
        assert len(snapshot_sha256) == 64
        return build_eval_data(rows, FIRST, project=project, config=config)

    monkeypatch.setattr(train, "load_eval_data", load_eval_data)
    families = {"f0": 4, "f1": 3, "act": 1}
    registration = lm.ColumnRegistration(families, lm.columns_sha256(FEATURES))
    monkeypatch.setattr(lm, "REGISTERED_INPUTS", registration)
    monkeypatch.setattr(train, "EXPECTED_FIT_ROWS", int(complete.sum()))

    def invoke(*extra, outputs=True):
        paths = [
            "--report-path", str(tmp_path / "validation-grid.md"),
            "--json-path", str(tmp_path / "validation_grid.json"),
        ]  # fmt: skip
        args = [
            "--smoke",
            "--run-id", "test",
            "--n-boot", "50",
            "--num-threads", "1",
            "--processed-dir", str(processed),
            "--models-dir", str(tmp_path / "models"),
            "--project-map", str(project_map),
            *(paths if outputs else []),
            *extra,
        ]  # fmt: skip
        return CliRunner().invoke(train.app, args)

    return tmp_path, invoke


def test_training_run_end_to_end(run):
    tmp_path, invoke = run
    result = invoke()
    assert result.exit_code == 0, result.output

    payload = json.loads((tmp_path / "validation_grid.json").read_text())
    config = payload["config"]
    assert config["queues"]["mode"] == "project-week"
    assert config["method_docs"] == {
        family: {"file": f"docs/{path.name}", "sha256": sha256}
        for family, (path, sha256) in train.METHOD_DOCS.items()
    }
    assert config["fit_rows"]["n"] == int(
        pd.read_parquet(tmp_path / "processed" / "snapshots_train_r7d.parquet")["y_30"]
        .notna()
        .sum()
    )
    assert set(payload["grid"]) == {"lr_C0.1", "lgbm_nl15_lr0.1_mcs100"}
    assert set(config["chosen"]) == {"logreg", "lgbm"}
    assert payload["checks"]["lgbm_refit"]["equal"]
    assert payload["artifacts"]["json_file"].endswith("validation_grid.json")

    run_dir = tmp_path / "models" / "test"
    kept = json.loads((run_dir / "kept_columns.json").read_text())["kept"]
    assert kept == [c for c in FEATURES if c not in (DUPLICATE, CONSTANT)]
    manifest = json.loads((run_dir / "manifest.json").read_text())["sha256"]
    for part in ("train", "validation", "internal_test"):
        for method in ("logreg", "lgbm"):
            assert f"scores/{part}_{method}.parquet" in manifest

    text = (tmp_path / "validation-grid.md").read_text()
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert [h.split(".")[0] for h in headings] == [f"## {i}" for i in range(1, 9)]
    assert "SMOKE RUN" in text
    assert "one queue per project and week" in text
    assert "docs/model-logistic-regression.md" in text and "docs/model-lightgbm.md" in text
    assert "app model" not in text.lower()
    assert "\u2014" not in text and "\n\n\n" not in text
    # The fixture has only a few cases, so case counts and subset metrics are suppressed.
    assert "<5 catchable A cases and <5 B cases" in text
    assert f"suppressed (<{K_MIN} cases)" in text


@pytest.mark.parametrize("family", ["logreg", "lgbm"])
def test_training_refuses_an_unregistered_method_doc(run, tmp_path, monkeypatch, family):
    _, invoke = run
    path, sha256 = train.METHOD_DOCS[family]
    doc = tmp_path / path.name
    doc.write_text("# Model\n\nAn edited version.\n")
    monkeypatch.setitem(train.METHOD_DOCS, family, (doc, sha256))
    result = invoke()
    assert result.exit_code != 0
    assert "registered version" in result.output
    assert not (tmp_path / "models" / "test").exists()


def test_training_refuses_a_forbidden_input(run, tmp_path):
    _, invoke = run
    path = tmp_path / "processed" / "snapshots_validation_r7d.json"
    sidecar = json.loads(path.read_text())
    sidecar["feature_columns"] = [*FEATURES[:-1], "feat__act__tenure_days"]
    path.write_text(json.dumps(sidecar))
    result = invoke()
    assert result.exit_code != 0
    assert "tenure" in str(result.exception)


def test_smoke_run_keeps_the_default_outputs(run, tmp_path, monkeypatch):
    _, invoke = run
    monkeypatch.setattr(train, "REPORT_FILE", tmp_path / "reports" / "validation-grid.md")
    monkeypatch.setattr(train, "JSON_FILE", tmp_path / "data" / "validation_grid.json")
    result = invoke(outputs=False)
    assert result.exit_code == 0, result.output
    assert not train.REPORT_FILE.exists() and not train.JSON_FILE.exists()
    run_dir = tmp_path / "models" / "test"
    assert (run_dir / "validation-grid.md").exists()
    assert (run_dir / "validation_grid.json").exists()


def test_multi_seed_grid_selects_and_averages_seeds(run, tmp_path, monkeypatch):
    _, invoke = run
    monkeypatch.setattr(train, "SMOKE_LR_CS", (0.1, 1.0))
    monkeypatch.setattr(train, "SMOKE_LGBM_POINTS", ((15, 0.1, 20), (15, 0.1, 100)))
    monkeypatch.setattr(train, "SMOKE_SEEDS", (11, 22))
    result = invoke()
    assert result.exit_code == 0, result.output

    payload = json.loads((tmp_path / "validation_grid.json").read_text())
    assert len(payload["grid"]) == 4
    for family in ("logreg", "lgbm"):
        chosen = payload["selection"][family]["chosen"]
        assert payload["grid"][chosen]["family"] == family
    refit = payload["checks"]["lgbm_refit"]
    assert refit["seed"] == 22 and refit["equal"]

    # The saved LightGBM score is the mean of its seeds, and the grid file holds every seed.
    scores_dir = tmp_path / "models" / "test" / "scores"
    scores = pd.read_parquet(scores_dir / "validation_lgbm.parquet")
    seeds = scores[["score_seed11", "score_seed22"]]
    np.testing.assert_allclose(scores["score"], seeds.mean(axis=1))
    grid = pd.read_parquet(scores_dir / "validation_grid.parquet")
    lgbm_chosen = payload["selection"]["lgbm"]["chosen"]
    np.testing.assert_array_equal(scores["score_seed22"], grid[f"{lgbm_chosen}_seed22"])


def test_training_refuses_an_unregistered_input(run, tmp_path, monkeypatch):
    _, invoke = run
    registration = lm.ColumnRegistration(lm.REGISTERED_INPUTS.families, "0" * 64)
    monkeypatch.setattr(lm, "REGISTERED_INPUTS", registration)
    result = invoke()
    assert result.exit_code != 0
    assert "registered list" in str(result.exception)


def test_full_run_uses_the_registered_grid():
    spec = train.grid_spec(smoke=False, lr_max_iter=lm.LR_MAX_ITER, num_threads=1)
    assert spec.lr_cs == lm.LR_CS and spec.lgbm_points == lm.LGBM_POINTS
    assert spec.seeds == (11, 22, 33)
    assert (spec.max_trees, spec.patience) == (2000, 100)


# --------------------------------------------------------------------------------------------
# Descriptive variants, on top of a registered smoke run
# --------------------------------------------------------------------------------------------


def write_marker_rule(processed, project_map) -> None:
    """Write marker-rule scores for the fixture's Validation rows, and their published metrics."""
    rows = make_rows()
    scores = np.arange(len(rows)) % 4
    rows[["player_id", "cutoff"]].assign(marker_rule=scores).to_parquet(
        processed / "baseline_scores_validation.parquet"
    )

    config = EvalConfig(n_boot=50)  # as the registered smoke run
    data = build_eval_data(rows, FIRST, project=read_project_map(project_map), config=config)
    evaluation = {"comparison": compare(data, {"marker_rule": scores}).to_dict()}
    published = {"partitions": {"validation": {"evaluation": evaluation}}}
    (processed / "baselines.json").write_text(json.dumps(published))


def write_feature_sets(path) -> None:
    """Write small hypothesis column sets over the fixture's features."""
    sets = {"H1": [FEATURES[4]], "H2": [FEATURES[6]], "H3": [FEATURES[0]], "H5": []}
    hypotheses = {h: {"columns": c, "count": len(c)} for h, c in sets.items()}
    path.write_text(json.dumps({"hypotheses": hypotheses, "total_distinct": 3}))


@pytest.fixture
def run_variants(run, monkeypatch):
    """A registered smoke run and its baselines, and a function that runs the variants' CLI."""
    tmp_path, invoke = run
    processed, models = tmp_path / "processed", tmp_path / "models"
    project_map = tmp_path / "player_project_map.csv"

    # The registered methods that the variants are compared with.
    result = invoke("--json-path", str(processed / "validation_grid.json"))
    assert result.exit_code == 0, result.output
    write_marker_rule(processed, project_map)
    manifest = sha256_file(models / "test" / "manifest.json")
    monkeypatch.setattr(train_variants, "CORE_RUN_ID", "test")
    monkeypatch.setattr(train_variants, "CORE_MANIFEST_SHA256", manifest)

    # The variants' definitions over the fixture's few columns.
    feature_sets = tmp_path / "feature-sets.json"
    write_feature_sets(feature_sets)
    monkeypatch.setattr(train_variants, "FEATURE_SETS", (feature_sets, sha256_file(feature_sets)))
    counts = {"no_history": 6, "f0": 5, "f1": 3, "hypothesis": 3}
    small = tuple(replace(v, n_columns=counts[v.key]) for v in variants.VARIANTS)
    monkeypatch.setattr(variants, "VARIANTS", small)

    # No test may write to the real default outputs.
    monkeypatch.setattr(train_variants, "REPORT_FILE", tmp_path / "default" / "variants.md")
    monkeypatch.setattr(train_variants, "JSON_FILE", tmp_path / "default" / "variants.json")

    def invoke_variants(smoke=True):
        args = [
            *(["--smoke"] if smoke else []),
            "--run-id", "variants",
            "--processed-dir", str(processed),
            "--models-dir", str(models),
            "--project-map", str(project_map),
        ]  # fmt: skip
        return CliRunner().invoke(train_variants.app, args)

    return tmp_path, invoke_variants


def test_variants_end_to_end(run_variants):
    tmp_path, invoke = run_variants
    result = invoke()
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "default").exists()  # a smoke run keeps the default outputs

    # Each variant is pruned on its own columns and keeps no others.
    run_dir = tmp_path / "models" / "variants"
    payload = json.loads((run_dir / "variants.json").read_text())
    kept = json.loads((run_dir / "no_history" / "kept_columns.json").read_text())["kept"]
    assert kept == [FEATURES[i] for i in (0, 3, 4, 6)]
    share = payload["variants"]["no_history"]["history_length"]
    assert share["lgbm"]["pooled"]["combined"] == 0

    # 8 variants, 2 registered models, and the marker rule, with differences a - b.
    methods = payload["comparison"]["methods"]
    differences = payload["comparison"]["differences"]
    assert len(methods) == 11 and len(differences) == 16
    for pair, difference in differences.items():
        a, b = (methods[m]["metrics"]["roc_auc"]["estimate"] for m in pair.split(" - "))
        assert difference["roc_auc"]["estimate"] == pytest.approx(a - b)

    manifest = json.loads((run_dir / "manifest.json").read_text())["sha256"]
    assert "f1/scores/internal_test_lgbm.parquet" in manifest

    text = (run_dir / "variants.md").read_text()
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert [h.split(".")[0] for h in headings] == [f"## {i}" for i in range(1, 8)]
    assert "SMOKE RUN" in text and "\u2014" not in text


def assert_refused(run_variants, message, **kwargs):
    """The variants' CLI must fail with `message` before it creates a run folder."""
    tmp_path, invoke = run_variants
    result = invoke(**kwargs)
    assert result.exit_code != 0
    assert message in result.output + str(result.exception)
    assert not (tmp_path / "models" / "variants").exists()


def test_variants_refuse_a_changed_registered_run(run_variants):
    path = run_variants[0] / "models" / "test" / "kept_columns.json"
    path.write_text(path.read_text() + "\n")
    assert_refused(run_variants, "differs from its manifest")


def test_variants_refuse_an_edited_definition(run_variants, monkeypatch):
    doc = run_variants[0] / "model-variants.md"
    doc.write_text("# Edited\n")
    monkeypatch.setattr(train_variants, "METHOD_DOC", (doc, train_variants.METHOD_DOC[1]))
    assert_refused(run_variants, "registered version")


def test_variants_refuse_another_grid(run_variants):
    # The fixture's registered run used the smoke grid, so the full grid differs from it.
    assert_refused(run_variants, "grid differs", smoke=False)


def test_smoke_variants_run_against_a_full_registered_grid(run_variants):
    tmp_path, _ = run_variants
    config = json.loads((tmp_path / "models" / "test" / "config.json").read_text())
    full = train.grid_spec(smoke=False, lr_max_iter=lm.LR_MAX_ITER, num_threads=1)
    config["run_grid"] = jsonable(asdict(full))

    inputs = train.read_inputs(tmp_path / "processed")
    smoke_spec = train.grid_spec(smoke=True, lr_max_iter=lm.LR_MAX_ITER, num_threads=1)
    args = (config, smoke_spec, inputs, EvalConfig(n_boot=50), config["queues"])
    train_variants.check_same_setup(*args, smoke=True)
    with pytest.raises(ValueError, match="grid differs"):
        train_variants.check_same_setup(*args, smoke=False)


def test_variants_refuse_metrics_that_are_not_reproduced(run_variants):
    scores = run_variants[0] / "processed" / "baseline_scores_validation.parquet"
    frame = pd.read_parquet(scores)
    frame.assign(marker_rule=-frame["marker_rule"]).to_parquet(scores)
    assert_refused(run_variants, "marker_rule are not reproduced")
