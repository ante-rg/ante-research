"""Test H6 on Training: LightGBM against the marker rule, by cross-validation.

`docs/h6-comparison.md` defines the comparison and its decision rule, and
`docs/cross-validation.md` how LightGBM gets out-of-fold scores. The run refuses any other version
of either document. Before any fit, it checks that the marker rule's frozen scores reproduce their
published Training metrics.

Writes `models/<run_id>/` (out-of-fold scores, `config.json`, and a SHA-256 manifest),
`data/processed/h6_comparison.json`, and `reports/h6-comparison.md`.

Run: `uv run python -m ante.modeling.compare_h6`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Annotated

import lightgbm as lgb
from loguru import logger
import numpy as np
import pandas as pd
import typer

from ante.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    PROJECT_MAP_FILE,
    REPORTS_DIR,
)
from ante.cross_validation import (
    FOLD_SEEDS,
    N_FOLDS,
    STOPPING_SHARE,
    Fold,
    cross_validate,
    pool_results,
)
from ante.evaluation import (
    EvalConfig,
    EvalData,
    MethodResult,
    align_scores,
    evaluate,
    load_eval_data,
)
from ante.modeling import models as lm
from ante.modeling import train as core
from ante.reports.common import (
    check_pinned_file,
    display_path,
    jsonable,
    private_dir,
    provenance,
    write_private_json,
    write_private_parquet,
    write_public_text,
)
from ante.reports.evaluation_common import project_queues
from ante.reports.h6_comparison import render

app = typer.Typer(help=__doc__.splitlines()[0])

# The registration documents and their fingerprints.
METHOD_DOCS = {
    "comparison": (
        PROJ_ROOT / "docs" / "h6-comparison.md",
        "7a1aaf68b4e7e227688c6100b857c93568b5611ad9f4982e30a97d0d640c7a8a",
    ),
    "cross_validation": (
        PROJ_ROOT / "docs" / "cross-validation.md",
        "ab01001b1aca71dd7a57fab0260f87fa0db448a96ed973306be84340f57dc54b",
    ),
    "lgbm": core.METHOD_DOCS["lgbm"],
}
# LightGBM's registered setting, selected on Validation (`reports/validation-grid.md`).
NUM_LEAVES, LEARNING_RATE, MIN_CHILD_SAMPLES = 15, 0.03, 100

MARKER_RULE = "marker_rule"
MAX_COHORT_GAP = 0.05  # condition 3: LightGBM's negative-control AUC minus the marker rule's
TOLERANCE = 1e-12  # so that rounding cannot decide conditions 2 and 3

REPORT_FILE = REPORTS_DIR / "h6-comparison.md"
JSON_FILE = PROCESSED_DATA_DIR / "h6_comparison.json"
CODE_FILES = (
    "ante/cross_validation.py",
    "ante/modeling/compare_h6.py",
    "ante/modeling/models.py",
    "ante/modeling/train.py",
    "ante/evaluation.py",
    "ante/reports/evaluation_common.py",
    "ante/reports/h6_comparison.py",
    "ante/reports/validation_grid.py",
)


# --------------------------------------------------------------------------------------------
# LightGBM within a fold
# --------------------------------------------------------------------------------------------


@dataclass
class FoldLightGBM:
    """The registered LightGBM, fit within one fold; `fits` logs each fold's facts."""

    columns: list[str]
    num_threads: int
    fits: list[dict] = field(default_factory=list)

    def params(self, seed: int) -> dict:
        return lm.lgbm_params(NUM_LEAVES, LEARNING_RATE, MIN_CHILD_SAMPLES, seed, self.num_threads)

    def __call__(self, fold: Fold) -> np.ndarray:
        """The mean held-out probability of the seed models."""
        # Drop all-null, constant, and duplicate columns, judged on the fitting rows only.
        pruner = lm.PruningAccumulator()
        pruner.update(self.columns, fold.x_fit)
        names = pruner.result().kept
        kept = np.isin(self.columns, names)
        x_fit, x_held_out = fold.x_fit[:, kept], fold.x_held_out[:, kept]

        # Find each seed's number of trees, then refit on every fitting row with that number.
        trees = self.count_trees(x_fit, fold.y_fit, fold.stopping_rows(), names)
        boosters = self.refit(x_fit, fold.y_fit, trees, names)

        self.fits.append(
            {
                "fold_seed": fold.seed[0],
                "fold": fold.seed[1],
                "fitting_rows": len(fold.y_fit),
                "kept_columns": len(names),
                "trees": trees,
            }
        )
        return np.mean([b.predict(x_held_out) for b in boosters], axis=0)

    def count_trees(
        self, x: np.ndarray, y: np.ndarray, stopping: np.ndarray, names: list[str]
    ) -> list[int]:
        """Each seed's number of trees, by early stopping on the `stopping` rows."""
        train, valid = lm.lgbm_datasets(
            x[~stopping], y[~stopping], x[stopping], y[stopping], names
        )
        return [
            lm.fit_lgbm(self.params(seed), train, valid)[1]["best_iteration"]
            for seed in lm.LGBM_SEEDS
        ]

    def refit(
        self, x: np.ndarray, y: np.ndarray, trees: list[int], names: list[str]
    ) -> list[lgb.Booster]:
        """One model per seed, fit on every row with the seed's number of trees."""
        data = lgb.Dataset(
            x, label=y.astype("float64"), feature_name=names, params=dict(lm.LGBM_DATASET)
        )
        return [
            lgb.train({**self.params(seed), **lm.LGBM_DATASET}, data, num_boost_round=n_trees)
            for seed, n_trees in zip(lm.LGBM_SEEDS, trees)
        ]


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


@dataclass
class TrainingInputs:
    """Everything the comparison reads: rows, labels, queues, inputs, and the reference."""

    data: EvalData
    x: np.ndarray
    columns: list[str]
    marker_rule: MethodResult
    queues: dict
    snapshot: dict


def read_training(processed_dir: Path, project_map: Path) -> TrainingInputs:
    """Read Training, and check that the marker rule's published results are reproduced."""
    project, queues = project_queues(project_map, pooled=False)
    inputs = core.read_inputs(processed_dir)
    snapshot = inputs.snapshots["train"]
    data = load_eval_data(
        "train",
        snapshot_path=inputs.paths["train"],
        snapshot_sha256=snapshot["sha256"],
        project=project,
        config=EvalConfig(),
    )
    marker_rule = read_marker_rule(data, processed_dir)
    x = read_matrix(inputs, data)
    return TrainingInputs(data, x, inputs.candidates, marker_rule, queues, snapshot)


def read_marker_rule(data: EvalData, processed_dir: Path) -> MethodResult:
    """The marker rule's Training results, which must equal the published ones."""
    path = processed_dir / "baseline_scores_train.parquet"
    scores = align_scores(data, pd.read_parquet(path), MARKER_RULE)
    result = evaluate(data, scores, MARKER_RULE)

    baselines = json.loads((processed_dir / "baselines.json").read_text())
    comparison = baselines["partitions"]["train"]["evaluation"]["comparison"]
    published = comparison["methods"][MARKER_RULE]["metrics"]
    if jsonable(result.metrics(data.config.confidence)) != published:
        raise RuntimeError("The marker rule's published Training metrics are not reproduced")
    logger.info("The marker rule's published Training metrics are reproduced")
    return result


def read_matrix(inputs: core.Inputs, data: EvalData) -> np.ndarray:
    """The registered input columns on Training, in `data` row order."""
    keys = core.read_ids(inputs, "train", [])
    same_accounts = np.array_equal(keys["player_id"].to_numpy(), data.player_id)
    if not same_accounts or not (keys["cutoff"] == data.keys()["cutoff"]).all():
        raise ValueError("The snapshot rows and the evaluation rows are in different orders")
    return lm.read_matrix(inputs.paths["train"], inputs.candidates)


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


def decide(difference: dict[str, dict]) -> dict:
    """The outcome of H6 and its conditions, by the registered decision rule."""
    recall = difference["p05/A"]
    recall_2026 = difference["p05/s2026/A"]["estimate"]
    cohort_gap = difference["nc_auc"]["estimate"]
    lead = difference["p05/B"]["ci_low"]

    # An undefined value fails its condition, which leaves the result Inconclusive.
    conditions = {
        "better_recall": recall["ci_low"] is not None and recall["ci_low"] > 0,
        "same_direction_2026": recall_2026 is not None and recall_2026 > TOLERANCE,
        "no_stronger_cohort_recognition": cohort_gap is not None
        and cohort_gap <= MAX_COHORT_GAP + TOLERANCE,
    }
    if all(conditions.values()):
        outcome = "Supported"
    elif recall["ci_high"] is not None and recall["ci_high"] < 0:
        outcome = "Not supported"
    else:
        outcome = "Inconclusive"
    return {
        "outcome": outcome,
        "conditions": conditions,
        "covers_7_days_ahead": lead is not None and lead > 0,
    }


# --------------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------------


def check_documents() -> dict[str, dict]:
    """Every registration document's file and fingerprint; raises if one was edited."""
    return {
        name: {
            "file": display_path(path),
            "sha256": check_pinned_file(path, sha256, "the H6 definitions"),
        }
        for name, (path, sha256) in METHOD_DOCS.items()
    }


def describe_run(
    run_id: str, started: pd.Timestamp, documents: dict, training: TrainingInputs, threads: int
) -> dict:
    """The run's definitions, settings, inputs, and provenance."""
    return {
        "run_id": run_id,
        "started_utc": started.isoformat(),
        "finished_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "method_docs": documents,
        "setting": core.lgbm_id(NUM_LEAVES, LEARNING_RATE, MIN_CHILD_SAMPLES),
        "lgbm_seeds": list(lm.LGBM_SEEDS),
        "num_threads": threads,
        "folds": {
            "n_folds": N_FOLDS,
            "seeds": list(FOLD_SEEDS),
            "stopping_share": STOPPING_SHARE,
            "interval": "BCa of the mean over the fold seeds, widened by a t margin for the seeds",
        },
        "max_cohort_gap": MAX_COHORT_GAP,
        "evaluation": training.data.config.to_dict(),
        "queues": training.queues,
        "snapshot": training.snapshot,
        "provenance": provenance(CODE_FILES, core.PACKAGES),
    }


def write_results(
    run_dir: Path, run_config: dict, results: dict, report_path: Path, json_path: Path
) -> None:
    """Write the run's configuration and manifest, then the JSON aggregates and the report."""
    # The manifest covers the configuration, so the configuration is written first.
    write_private_json(run_dir / "config.json", run_config)
    artifacts = {
        "run_dir": display_path(run_dir),
        "json_file": display_path(json_path),
        "manifest_sha256": core.write_manifest(run_dir, run_config["run_id"]),
    }

    payload = {
        "schema": "ante.h6_comparison/v1",
        "generated_utc": run_config["finished_utc"],
        "config": run_config,
        **results,
        "artifacts": artifacts,
    }
    write_private_json(json_path, payload)
    write_public_text(report_path, render(jsonable(payload)))


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


@app.command()
def main(
    run_id: Annotated[
        str | None, typer.Option(help="Run folder name under models/ (default: timestamp)")
    ] = None,
    models_dir: Annotated[
        Path, typer.Option(help="Folder that holds the run folders")
    ] = MODELS_DIR,
    processed_dir: Annotated[
        Path, typer.Option(help="Folder with the snapshot tables and the baseline results")
    ] = PROCESSED_DATA_DIR,
    project_map: Annotated[
        Path, typer.Option(help="player_id -> net_id mapping (CSV or Parquet)", exists=True)
    ] = PROJECT_MAP_FILE,
    report_path: Annotated[Path, typer.Option(help="Markdown report")] = REPORT_FILE,
    json_path: Annotated[Path, typer.Option(help="Aggregates as JSON")] = JSON_FILE,
    num_threads: Annotated[int, typer.Option(help="LightGBM threads")] = 8,
) -> None:
    """Cross-validate LightGBM, compare it with the marker rule, and decide H6."""
    os.umask(0o077)  # every file of the run is private, unless it is written as public
    started = pd.Timestamp.now(tz="UTC")
    t_start = time.perf_counter()
    documents = check_documents()
    training = read_training(processed_dir, project_map)

    run_id = run_id or f"h6-{started.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = models_dir / run_id
    if run_dir.exists():
        raise typer.BadParameter(f"{run_dir} already exists")
    private_dir(run_dir)

    # Cross-validate LightGBM, then apply the decision rule to the pooled differences.
    method = FoldLightGBM(training.columns, num_threads)
    scores, results = cross_validate(training.data, training.x, method, "lgbm")
    write_private_parquet(scores, run_dir / "out_of_fold_scores.parquet")

    marker_rule = training.marker_rule
    confidence = training.data.config.confidence
    difference = pool_results(results, confidence, minus=marker_rule)
    decision = decide(difference)

    run_config = describe_run(run_id, started, documents, training, num_threads)
    payload = {
        "counts": training.data.counts(),
        "fits": method.fits,
        "marker_rule": marker_rule.metrics(confidence),
        "lgbm": pool_results(results, confidence),
        "difference": difference,
        "decision": decision,
        "total_seconds": time.perf_counter() - t_start,
    }
    write_results(run_dir, run_config, payload, report_path, json_path)
    logger.success(f"H6: {decision['outcome']}; {payload['total_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    app()
