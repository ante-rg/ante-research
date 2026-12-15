"""Fit the descriptive model variants, as their registration document says.

`docs/model-variants.md` defines four input subsets. Each is fit as logistic regression and as
LightGBM with the pipeline of `ante/modeling/train.py`: the same rows, pruning, grids, seeds, and
selection rule. The eight chosen models are compared on Validation with the two registered models
and the marker rule, and they score Training (in-sample) and Internal Test (label-free; never
evaluated here). The registered run is only read, and its files are checked before and after.

Writes `models/<run_id>/<variant>/` (models, kept columns, and scores), `config.json` and a
SHA-256 manifest in `models/<run_id>/`, `data/processed/model_variants.json`, and
`reports/model-variants.md`. A smoke run writes the last two into its run folder.

Run: `uv run python -m ante.modeling.train_variants`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import time
from typing import Annotated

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
from ante.evaluation import EvalConfig, compare
from ante.modeling import models as lm
from ante.modeling import train as core
from ante.modeling.variants import VARIANTS, resolve_variants
from ante.reports.common import (
    check_pinned_file,
    display_path,
    jsonable,
    private_dir,
    provenance,
    sha256_file,
    write_private_json,
    write_public_text,
)
from ante.reports.evaluation_common import project_queues
from ante.reports.model_variants import MARKER_RULE, method_key, render

app = typer.Typer(help=__doc__.splitlines()[0])

# The registration document and the hypothesis column sets; the run refuses any other version.
METHOD_DOC = (
    PROJ_ROOT / "docs" / "model-variants.md",
    "010b0d7fdac00fd445d629d154a2748916b9d9db0c57f9695ee9ba75788d86b4",
)
FEATURE_SETS = (
    PROJ_ROOT / "docs" / "exploratory-hypothesis-tests-feature-sets.json",
    "109ef5d9a9b2266fc04e19ffd33c955226cf4d1ba3e2af1dc89c79eb6d0b8e5d",
)
# The run that fitted the registered models, and the SHA-256 of its manifest.
CORE_RUN_ID = "core-20261215T013113Z"
CORE_MANIFEST_SHA256 = "faf98e934d4d64f4c93e21f7effd7541c6abf77089ecb010e8bfd34adb60b9f8"

REPORT_FILE = REPORTS_DIR / "model-variants.md"
JSON_FILE = PROCESSED_DATA_DIR / "model_variants.json"
CODE_FILES = (
    "ante/modeling/variants.py",
    "ante/modeling/train_variants.py",
    "ante/modeling/models.py",
    "ante/modeling/train.py",
    "ante/evaluation.py",
    "ante/reports/model_variants.py",
    "ante/reports/validation_grid.py",
)


# --------------------------------------------------------------------------------------------
# The registered methods (read only)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Registered:
    """The registered models' run and the frozen baselines, as files and published metrics."""

    run_dir: Path
    config: dict
    baseline_path: Path
    baseline_sha256: str
    published: dict[str, dict]  # Validation metrics by method

    def check_unchanged(self) -> None:
        """Raise unless the run's files and the baseline scores are as they were when read."""
        check_core_run(self.run_dir)
        if sha256_file(self.baseline_path) != self.baseline_sha256:
            raise RuntimeError("The baseline scores changed during the run")

    def scores(self, evaluator: core.ValidationEvaluator) -> dict[str, np.ndarray]:
        """Validation scores of both models and the marker rule, in harness row order."""
        # (file, score column) of each method.
        files = {
            method_key(None, family): (
                self.run_dir / "scores" / f"validation_{family}.parquet",
                "score",
            )
            for family in core.FAMILIES
        }
        files[MARKER_RULE] = (self.baseline_path, MARKER_RULE)

        return {
            name: core.align_scores(evaluator.data, pd.read_parquet(path), column)
            for name, (path, column) in files.items()
        }


def check_core_run(run_dir: Path) -> None:
    """Raise unless the registered run's manifest and every file it lists are unchanged."""
    manifest = run_dir / "manifest.json"
    check_pinned_file(manifest, CORE_MANIFEST_SHA256, "the registered models")
    for name, digest in json.loads(manifest.read_text())["sha256"].items():
        if sha256_file(run_dir / name) != digest:
            raise ValueError(f"{name} of the registered run differs from its manifest")


def read_registered(models_dir: Path, processed_dir: Path) -> Registered:
    """Check the registered run's files, and read its configuration and published metrics."""
    run_dir = models_dir / CORE_RUN_ID
    check_core_run(run_dir)
    config = json.loads((run_dir / "config.json").read_text())

    grid = json.loads((processed_dir / core.JSON_FILE.name).read_text())
    if grid["config"]["run_id"] != config["run_id"]:
        raise ValueError(f"{core.JSON_FILE.name} does not describe the registered run")
    published = {
        method_key(None, family): grid["grid"][config["chosen"][family]]["metrics"]
        for family in core.FAMILIES
    }

    baselines = json.loads((processed_dir / "baselines.json").read_text())
    comparison = baselines["partitions"]["validation"]["evaluation"]["comparison"]
    published[MARKER_RULE] = comparison["methods"][MARKER_RULE]["metrics"]

    baseline_path = processed_dir / "baseline_scores_validation.parquet"
    return Registered(run_dir, config, baseline_path, sha256_file(baseline_path), published)


def check_same_setup(
    registered: dict,
    spec: core.GridSpec,
    inputs: core.Inputs,
    config: EvalConfig,
    queues: dict,
    smoke: bool,
) -> None:
    """Raise unless this run fits and evaluates as the registered run's configuration says."""
    # A smoke run fits a tiny grid on purpose; everything else must still match.
    if not smoke and jsonable(asdict(spec)) != registered["run_grid"]:
        raise ValueError("The grid differs from the registered run's")
    if jsonable(config.to_dict()) != registered["evaluation"]:
        raise ValueError("The evaluation settings differ from the registered run's")
    if queues != registered["queues"]:
        raise ValueError("The project mapping differs from the registered run's")

    for part, snapshot in inputs.snapshots.items():
        if snapshot["sha256"] != registered["snapshots"][part]["sha256"]:
            raise ValueError(f"The {part} snapshot table differs from the registered run's")


def check_reproduced(
    evaluator: core.ValidationEvaluator, scores: dict[str, np.ndarray], published: dict[str, dict]
) -> None:
    """Raise unless the registered methods get exactly their published Validation metrics."""
    methods = compare(evaluator.data, scores, pairs=[]).to_dict()["methods"]
    for name, metrics in published.items():
        if methods[name]["metrics"] != metrics:
            raise RuntimeError(f"The published metrics of {name} are not reproduced")
    logger.info("The registered methods' published metrics are reproduced")


# --------------------------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------------------------


def validation_harness(
    inputs: core.Inputs, project: pd.Series, config: EvalConfig
) -> core.ValidationEvaluator:
    """The harness that evaluates every method, on the registered Validation snapshot.

    It needs the row keys but no input columns, so it can be built before any variant is read.
    """
    keys = core.read_ids(inputs, "validation", [])
    data = core.load_eval_data(
        "validation",
        snapshot_path=inputs.paths["validation"],
        snapshot_sha256=inputs.snapshots["validation"]["sha256"],
        project=project,
        config=config,
    )
    if data.n_rows != len(keys):
        raise ValueError("Every eligible Validation row must be scored")
    return core.ValidationEvaluator(data, keys, config)


def fit_variant(
    columns: list[str],
    spec: core.GridSpec,
    inputs: core.Inputs,
    evaluator: core.ValidationEvaluator,
    run_dir: Path,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Fit one variant as both models; return its payload and the chosen models' scores."""
    resources: dict = {}
    core.make_run_dir(run_dir)

    # The variant's columns replace the registered candidates, so the pruning is fit on them
    # alone. A duplicate of a column outside the variant is therefore kept.
    variant_inputs = replace(inputs, candidates=columns)
    training = core.read_training(variant_inputs, resources)
    core.save_pruning(run_dir, training)
    validation = core.read_validation(variant_inputs, training.kept)

    # Fit both grids, and select each family's setting by its registered rule.
    grid = core.run_grid(spec, training, validation, evaluator, run_dir, resources)
    core.write_grid_scores(run_dir, validation, grid)
    selection = core.select_models(grid.entries)

    # Reload the chosen models from their files, and check that they can be reproduced.
    chosen = core.load_chosen(run_dir, grid.entries, selection, training.kept, spec.seeds)
    core.check_reload(chosen, validation, grid, selection)
    lgbm_mid = selection["lgbm"]["chosen"]
    refit = core.check_refit(
        spec, training, validation, grid.entries[lgbm_mid], grid.seed_scores[lgbm_mid]
    )

    # Score all three partitions. Internal Test is scored without labels.
    score_files = core.score_partitions(run_dir, chosen, variant_inputs, training, validation)

    payload = {
        "columns_sha256": lm.columns_sha256(columns),
        **core.row_counts(training, validation),
        "pruning": {**training.pruning.counts(), "kept_sha256": training.pruning.kept_sha256()},
        "grid": grid.entries,
        "selection": selection,
        "history_length": core.history_length_reliance(chosen, selection, columns, training.kept),
        "checks": {"lgbm_refit": refit},
        "score_files": score_files,
        "resources": resources,
    }
    scores = {f: evaluator.aligned(grid.scores[s["chosen"]]) for f, s in selection.items()}
    return payload, scores


def comparison_pairs() -> list[tuple[str, str]]:
    """Each variant minus the registered model of its kind, then minus the marker rule."""
    models = [(variant.key, family) for family in core.FAMILIES for variant in VARIANTS]
    minus_registered = [(method_key(v, f), method_key(None, f)) for v, f in models]
    minus_marker_rule = [(method_key(v, f), MARKER_RULE) for v, f in models]
    return minus_registered + minus_marker_rule


# --------------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------------


def describe_run(
    spec: core.GridSpec,
    inputs: core.Inputs,
    config: EvalConfig,
    queues: dict,
    registered: Registered,
    fitted: dict[str, dict],
) -> dict:
    """The run's definitions, settings, chosen models, and provenance."""
    return {
        "method_doc": {"file": display_path(METHOD_DOC[0]), "sha256": METHOD_DOC[1]},
        "feature_sets_sha256": FEATURE_SETS[1],
        "core_run": {
            "run_id": registered.config["run_id"],
            "manifest_sha256": CORE_MANIFEST_SHA256,
            "chosen": registered.config["chosen"],
        },
        "baseline_scores_sha256": registered.baseline_sha256,
        "run_grid": asdict(spec),
        "evaluation": config.to_dict(),
        "queues": queues,
        "seeds": {"lgbm": list(spec.seeds), "bootstrap": config.seed},
        "snapshots": inputs.snapshots,
        "provenance": provenance(CODE_FILES, core.PACKAGES),
        "chosen": {
            key: {family: s["chosen"] for family, s in payload["selection"].items()}
            for key, payload in fitted.items()
        },
    }


def write_results(
    run_dir: Path,
    run_config: dict,
    fitted: dict[str, dict],
    comparison: dict,
    seconds: float,
    report_path: Path,
    json_path: Path,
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
        "schema": "ante.model_variants/v1",
        "generated_utc": run_config["finished_utc"],
        "config": run_config,
        "variants": fitted,
        "comparison": comparison,
        "artifacts": artifacts,
        "resources": {"peak_rss_gb": core.peak_rss_gb(), "total_seconds": seconds},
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
        Path, typer.Option(help="Folder with the snapshot tables and the registered results")
    ] = PROCESSED_DATA_DIR,
    report_path: Annotated[
        Path | None, typer.Option(help="Markdown report (smoke default: run folder)")
    ] = None,
    json_path: Annotated[
        Path | None, typer.Option(help="Aggregates as JSON (smoke default: run folder)")
    ] = None,
    project_map: Annotated[
        Path, typer.Option(help="player_id -> net_id mapping (CSV or Parquet)", exists=True)
    ] = PROJECT_MAP_FILE,
    smoke: Annotated[
        bool, typer.Option(help="Tiny grid and few trees, for a pipeline check only")
    ] = False,
) -> None:
    """Fit every variant, compare the chosen models on Validation, and write the report."""
    # Every file of the run is private (mode 600), including the model files.
    os.umask(0o077)
    started = pd.Timestamp.now(tz="UTC")
    t_start = time.perf_counter()

    # The definitions and the registered methods, which must be the published versions.
    check_pinned_file(*METHOD_DOC, "the variants")
    check_pinned_file(*FEATURE_SETS, "the hypothesis column sets")
    registered = read_registered(models_dir, processed_dir)

    # Use the registered run's settings, so that its models and the variants are comparable.
    spec = core.grid_spec(smoke, lm.LR_MAX_ITER, registered.config["run_grid"]["num_threads"])
    config = EvalConfig(n_boot=registered.config["evaluation"]["n_boot"])
    project, queues = project_queues(project_map, pooled=False)
    inputs = core.read_inputs(processed_dir)
    check_same_setup(registered.config, spec, inputs, config, queues, smoke)

    # Reproduce the registered results first: a mismatch should stop the run before any fit.
    evaluator = validation_harness(inputs, project, config)
    scores = registered.scores(evaluator)
    check_reproduced(evaluator, scores, registered.published)

    run_id = run_id or f"variants-{started.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = models_dir / run_id
    if run_dir.exists():
        raise typer.BadParameter(f"{run_dir} already exists")
    private_dir(run_dir)

    # Fit every variant. Each call frees its matrices before the next variant is read.
    columns = resolve_variants(inputs.candidates, json.loads(FEATURE_SETS[0].read_text()))
    fitted = {}
    for variant in VARIANTS:
        logger.info(f"Variant: {variant.label}")
        fitted[variant.key], chosen_scores = fit_variant(
            columns[variant.key], spec, inputs, evaluator, run_dir / variant.key
        )
        scores |= {method_key(variant.key, f): s for f, s in chosen_scores.items()}

    # Compare every method on the same resamples.
    comparison = compare(evaluator.data, scores, pairs=comparison_pairs()).to_dict()
    registered.check_unchanged()

    # A smoke run writes into its own folder, so it never replaces real results.
    run_config = {
        "run_id": run_id,
        "smoke": smoke,
        "started_utc": started.isoformat(),
        "finished_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        **describe_run(spec, inputs, config, queues, registered, fitted),
    }
    report_path = report_path or (run_dir / REPORT_FILE.name if smoke else REPORT_FILE)
    json_path = json_path or (run_dir / JSON_FILE.name if smoke else JSON_FILE)
    seconds = time.perf_counter() - t_start
    write_results(run_dir, run_config, fitted, comparison, seconds, report_path, json_path)
    logger.success(f"Done in {seconds / 60:.1f} min; run {run_id}")


if __name__ == "__main__":
    app()
