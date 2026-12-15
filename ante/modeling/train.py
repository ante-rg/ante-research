"""Fit and tune logistic regression and LightGBM on F0+F1, as their registration documents say.

`docs/model-logistic-regression.md` and `docs/model-lightgbm.md` register the two models. Every
grid setting is fit on the Training fit rows and scores every eligible Validation row, and each
family's setting is selected by its registered rule. The chosen models then score Training
(in-sample, for reference) and Internal Test (label-free; never evaluated here). Refuses to run
on any other version of either registration document.

Writes `models/<run_id>/` (models, kept columns, scores, `config.json`, and a SHA-256
manifest), `data/processed/validation_grid.json`, and `reports/validation-grid.md`. A smoke run
writes the last two into its run folder, so it never replaces the results of a full run.

Run: `uv run python -m ante.modeling.train` (or `make train`).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import resource
import time
from typing import Annotated

import joblib
from loguru import logger
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm
import typer

from ante.config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    PROJECT_MAP_FILE,
    REPORTS_DIR,
)
from ante.evaluation import (
    FOLLOWUP_COLUMN,
    LABEL_COLUMN,
    EvalConfig,
    EvalData,
    align_scores,
    evaluate,
    load_eval_data,
)
from ante.modeling import models as lm
from ante.reports.common import (
    N_BOOT,
    check_pinned_file,
    display_path,
    jsonable,
    private_dir,
    provenance,
    sha256_file,
    write_private_json,
    write_private_parquet,
    write_public_text,
)
from ante.reports.evaluation_common import project_queues
from ante.reports.validation_grid import render

app = typer.Typer(help=__doc__.splitlines()[0])

# Each family's registration document and its fingerprint; training refuses to run on any
# other version of either.
METHOD_DOCS = {
    "logreg": (
        PROJ_ROOT / "docs" / "model-logistic-regression.md",
        "39adcbf258cf761ec5064ae4e2ea3838f84f0c54c97b21f29201c8785db9e940",
    ),
    "lgbm": (
        PROJ_ROOT / "docs" / "model-lightgbm.md",
        "c2624a84a2ee5482341c52ed82b6f667c3124443eedac10949c6e328c18ce019",
    ),
}
FAMILIES = ("logreg", "lgbm")

REPORT_FILE = REPORTS_DIR / "validation-grid.md"
JSON_FILE = PROCESSED_DATA_DIR / "validation_grid.json"
PARTITIONS = ("train", "validation", "internal_test")
ID_COLUMNS = ["player_id", "cutoff"]
# Training rows with complete 30-day follow-up, as the Training cohort report counts them.
EXPECTED_FIT_ROWS = 33068

# A smoke run checks the pipeline only: one setting per family, one seed, and few trees.
SMOKE_LR_CS = (0.1,)
SMOKE_LGBM_POINTS = ((15, 0.1, 100),)
SMOKE_SEEDS = (11,)
SMOKE_MAX_TREES = 30
SMOKE_PATIENCE = 10

SELECTION_KEYS = ("p20/A", "p05/A", "pr_auc")
CODE_FILES = (
    "ante/modeling/models.py",
    "ante/modeling/train.py",
    "ante/evaluation.py",
    "ante/reports/validation_grid.py",
)
PACKAGES = ("lightgbm", "scikit-learn", "numpy", "pandas", "pyarrow", "scipy", "joblib", "typer")


# --------------------------------------------------------------------------------------------
# Run setup
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GridSpec:
    """The settings one run fits: the registered grid, or the smoke grid."""

    lr_cs: tuple[float, ...]
    lgbm_points: tuple[tuple[int, float, int], ...]
    seeds: tuple[int, ...]
    max_trees: int
    patience: int
    lr_max_iter: int
    num_threads: int


def grid_spec(smoke: bool, lr_max_iter: int, num_threads: int) -> GridSpec:
    if smoke:
        return GridSpec(
            SMOKE_LR_CS,
            SMOKE_LGBM_POINTS,
            SMOKE_SEEDS,
            SMOKE_MAX_TREES,
            SMOKE_PATIENCE,
            lr_max_iter,
            num_threads,
        )
    return GridSpec(
        lm.LR_CS,
        lm.LGBM_POINTS,
        lm.LGBM_SEEDS,
        lm.LGBM_MAX_TREES,
        lm.LGBM_PATIENCE,
        lr_max_iter,
        num_threads,
    )


def make_run_dir(run_dir: Path) -> Path:
    if run_dir.exists():
        raise typer.BadParameter(f"{run_dir} already exists")
    for sub in ("logreg", "lgbm", "scores"):
        private_dir(run_dir / sub)
    return private_dir(run_dir)


def output_paths(
    run_dir: Path, smoke: bool, report_path: Path | None, json_path: Path | None
) -> tuple[Path, Path]:
    """The report and JSON paths: as given, else the defaults (the run folder for a smoke run)."""
    if smoke:
        return report_path or run_dir / REPORT_FILE.name, json_path or run_dir / JSON_FILE.name
    return report_path or REPORT_FILE, json_path or JSON_FILE


@contextmanager
def timed(resources: dict, key: str) -> Iterator[None]:
    start = time.perf_counter()
    yield
    resources[key] = time.perf_counter() - start


def peak_rss_gb() -> float:
    """Peak resident set size of this process so far (Linux reports KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


def threadpools() -> list[dict] | None:
    """The BLAS and OpenMP thread pools in use, for provenance."""
    try:
        from threadpoolctl import threadpool_info
    except ImportError:  # pragma: no cover - provenance only
        return None
    keys = ("internal_api", "num_threads", "version")
    return [{k: pool.get(k) for k in keys} for pool in threadpool_info()]


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


@dataclass
class Inputs:
    """The three snapshot tables, their sidecars, and the candidate inputs that passed the guard."""

    paths: dict[str, Path]
    sidecars: dict[str, dict]
    snapshots: dict[str, dict]
    candidates: list[str]


def read_inputs(processed_dir: Path) -> Inputs:
    """Read the sidecars and check every partition's feature list with the column guard."""
    paths, sidecars, snapshots = {}, {}, {}
    for part in PARTITIONS:
        path = processed_dir / f"snapshots_{part}_r7d.parquet"
        sidecar = json.loads(path.with_suffix(".json").read_text())
        if sidecar.get("partition") != part:
            raise ValueError(f"Sidecar partition mismatch for {part}")

        paths[part], sidecars[part] = path, sidecar
        snapshots[part] = {
            "file": path.name,
            "sha256": sha256_file(path),
            "sidecar_sha256": sha256_file(path.with_suffix(".json")),
            "rows": sidecar["rows"],
            "accounts": sidecar.get("accounts"),
            "snapshot_config": sidecar.get("config"),
            "snapshot_provenance": sidecar.get("provenance"),
        }

    candidates = lm.sidecar_feature_columns(sidecars["train"])
    lm.check_registered(candidates, lm.REGISTERED_INPUTS)
    for part in PARTITIONS[1:]:
        if lm.sidecar_feature_columns(sidecars[part]) != candidates:
            raise lm.ForbiddenColumnError(f"{part} sidecar lists different feature columns")
    logger.info(f"Column guard passed for {len(candidates)} registered inputs")
    return Inputs(paths, sidecars, snapshots, candidates)


def read_ids(inputs: Inputs, partition: str, extra: list[str]) -> pd.DataFrame:
    path = inputs.paths[partition]
    frame = pq.read_table(path, columns=ID_COLUMNS + extra).to_pandas()
    if len(frame) != inputs.sidecars[partition]["rows"]:
        raise ValueError(f"{path.name}: row count differs from its sidecar")
    frame["player_id"] = frame["player_id"].astype(str)
    frame["cutoff"] = pd.to_datetime(frame["cutoff"], utc=True)
    return frame


def complete_rows(ids: pd.DataFrame, partition: str) -> np.ndarray:
    """Rows with complete 30-day follow-up, which must be exactly the rows with a label."""
    complete = ids[FOLLOWUP_COLUMN].to_numpy(dtype=bool)
    if not np.array_equal(complete, ids[LABEL_COLUMN].notna().to_numpy()):
        raise ValueError(f"{partition}: y_30 must be non-null exactly on complete follow-up rows")
    return complete


@dataclass
class TrainingData:
    """The Training matrix of the kept columns, with the fit rows first."""

    ids: pd.DataFrame  # file order
    x: np.ndarray  # rows in `row_order`
    row_order: np.ndarray
    n_fit: int
    y_fit: np.ndarray
    pruning: lm.Pruning
    kept: list[str]

    @property
    def x_fit(self) -> np.ndarray:
        return self.x[: self.n_fit]  # a view, not a copy

    def file_order(self, values: np.ndarray) -> np.ndarray:
        """Values computed on `x` rows, put back in file row order."""
        inverse = np.empty_like(self.row_order)
        inverse[self.row_order] = np.arange(self.row_order.size)
        return values[inverse]


def read_training(inputs: Inputs, resources: dict) -> TrainingData:
    """Pick the fit rows, fit the column pruning on them, and read the kept columns."""
    ids = read_ids(inputs, "train", [FOLLOWUP_COLUMN, LABEL_COLUMN])
    complete = complete_rows(ids, "Training")
    fit_idx = np.flatnonzero(complete)
    if fit_idx.size != EXPECTED_FIT_ROWS:
        raise ValueError(f"Expected {EXPECTED_FIT_ROWS} fit rows, found {fit_idx.size}")
    row_order = np.r_[fit_idx, np.flatnonzero(~complete)]
    y_fit = ids[LABEL_COLUMN].to_numpy(dtype="float64")[fit_idx].astype("int8")
    logger.info(f"Fit rows: {fit_idx.size} of {len(ids)} Training rows, {y_fit.sum()} positive")

    with timed(resources, "pruning_seconds"):
        pruner = lm.PruningAccumulator()
        blocks = lm.iter_column_blocks(inputs.paths["train"], inputs.candidates)
        for names, block in tqdm(blocks, desc="pruning", unit="block"):
            pruner.update(names, block[fit_idx])
        pruning = pruner.result()
    kept = lm.check_feature_columns(pruning.kept, inputs.candidates)
    logger.info(f"Column pruning: {pruning.counts()}")

    # Pruning judges the float64 values; the models are fit on float32 to halve the memory.
    x = lm.read_matrix(inputs.paths["train"], kept, row_order=row_order)
    logger.info(f"Training matrix {x.shape} {x.dtype}")
    return TrainingData(ids, x, row_order, fit_idx.size, y_fit, pruning, kept)


@dataclass
class ValidationData:
    """The Validation matrix of the kept columns, in file row order."""

    ids: pd.DataFrame
    x: np.ndarray
    es_mask: np.ndarray  # rows with a label, used for early stopping

    @property
    def x_es(self) -> np.ndarray:
        return self.x[self.es_mask]

    @property
    def y_es(self) -> np.ndarray:
        return self.ids[LABEL_COLUMN].to_numpy(dtype="float64")[self.es_mask]


def read_validation(inputs: Inputs, kept: list[str]) -> ValidationData:
    ids = read_ids(inputs, "validation", [FOLLOWUP_COLUMN, LABEL_COLUMN])
    es_mask = complete_rows(ids, "Validation")
    x = lm.read_matrix(inputs.paths["validation"], kept)
    logger.info(f"Validation matrix {x.shape}; early-stopping rows {int(es_mask.sum())}")
    return ValidationData(ids, x, es_mask)


def save_pruning(run_dir: Path, training: TrainingData) -> None:
    pruning = training.pruning
    kept = {"kept": training.kept, "sha256": pruning.kept_sha256()}
    write_private_json(run_dir / "kept_columns.json", kept)
    write_private_json(run_dir / "pruning.json", pruning.to_dict())


# --------------------------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------------------------


@dataclass
class ValidationEvaluator:
    """Evaluates Validation scores (in `keys` row order) with the harness."""

    data: EvalData
    keys: pd.DataFrame
    config: EvalConfig

    def aligned(self, scores: np.ndarray) -> np.ndarray:
        return align_scores(self.data, self.keys.assign(score=scores), "score")

    def __call__(self, scores: np.ndarray, name: str, source: dict) -> dict:
        result = evaluate(self.data, self.aligned(scores), name, source)
        return {"metrics": result.metrics(self.config.confidence), "extras": result.extras}


def validation_evaluator(
    inputs: Inputs, validation: ValidationData, project: pd.Series | None, config: EvalConfig
) -> ValidationEvaluator:
    """The harness on the same Validation snapshot the features come from."""
    data = load_eval_data(
        "validation",
        snapshot_path=inputs.paths["validation"],
        snapshot_sha256=inputs.snapshots["validation"]["sha256"],
        project=project,
        config=config,
    )
    if data.n_rows != len(validation.ids):
        raise ValueError("Every eligible Validation row must be scored")
    return ValidationEvaluator(data, validation.ids[ID_COLUMNS], config)


@dataclass
class GridResult:
    """Every grid point's payload entry and Validation scores (LightGBM also per seed)."""

    entries: dict[str, dict]
    scores: dict[str, np.ndarray]
    seed_scores: dict[str, dict[int, np.ndarray]]


def lr_id(c: float) -> str:
    return f"lr_C{c:g}"


def lgbm_id(num_leaves: int, learning_rate: float, min_child: int) -> str:
    return f"lgbm_nl{num_leaves}_lr{learning_rate:g}_mcs{min_child}"


def estimate(metrics: dict, key: str) -> float:
    """A metric's point estimate, NaN when it is undefined."""
    value = metrics[key]["estimate"]
    return math.nan if value is None else float(value)


def run_logreg_grid(
    spec: GridSpec,
    training: TrainingData,
    validation: ValidationData,
    evaluator: ValidationEvaluator,
    run_dir: Path,
) -> GridResult:
    result = GridResult({}, {}, {})
    for c in tqdm(spec.lr_cs, desc="logistic regression", unit="fit"):
        mid = lr_id(c)
        pipe = lm.make_logistic_pipeline(c, spec.lr_max_iter)
        info = lm.fit_logistic(pipe, training.x_fit, training.y_fit)
        if info["n_model_columns"] != len(training.kept) + info["n_missing_indicators"]:
            raise RuntimeError("Unexpected logistic regression layout")

        path = run_dir / "logreg" / f"{mid}.joblib"
        joblib.dump(pipe, path)

        result.scores[mid] = pipe.predict_proba(validation.x)[:, 1]
        result.entries[mid] = {
            "family": "logreg",
            "params": {"C": c, "alpha": 1.0 / c, "penalty": "l2", "solver": lm.LR_SOLVER},
            "fit": info,
            "fit_seconds": info["seconds"],
            "model_files": [str(path.relative_to(run_dir))],
            **evaluator(result.scores[mid], mid, {"family": "logreg", "C": c}),
        }
        logger.info(
            f"{mid}: p20/A {estimate(result.entries[mid]['metrics'], 'p20/A'):.4f}, "
            f"iters {info['n_iter']}, converged {info['converged']}, {info['seconds']:.1f}s"
        )
    return result


def run_lgbm_grid(
    spec: GridSpec,
    training: TrainingData,
    validation: ValidationData,
    evaluator: ValidationEvaluator,
    run_dir: Path,
) -> GridResult:
    # One binned Dataset serves every setting and seed. Its bins do not depend on the seed,
    # because `lm.LGBM_DATASET` fixes the seed of the bin-construction sample.
    train_ds, valid_ds = lm.lgbm_datasets(
        training.x_fit, training.y_fit, validation.x_es, validation.y_es, training.kept
    )
    result = GridResult({}, {}, {})
    for num_leaves, learning_rate, min_child in tqdm(spec.lgbm_points, desc="LightGBM"):
        mid = lgbm_id(num_leaves, learning_rate, min_child)
        fits, files, per_seed = [], [], {}
        for seed in spec.seeds:
            params = lm.lgbm_params(num_leaves, learning_rate, min_child, seed, spec.num_threads)
            booster, info = lm.fit_lgbm(params, train_ds, valid_ds, spec.max_trees, spec.patience)
            per_seed[seed] = lm.lgbm_predict(booster, validation.x)

            path = run_dir / "lgbm" / f"{mid}_seed{seed}.txt"
            booster.save_model(path, num_iteration=info["best_iteration"])
            files.append(str(path.relative_to(run_dir)))
            fits.append(info)

        result.seed_scores[mid] = per_seed
        result.scores[mid] = np.mean([per_seed[s] for s in spec.seeds], axis=0)
        source = {"family": "lgbm", "point": [num_leaves, learning_rate, min_child]}
        result.entries[mid] = {
            "family": "lgbm",
            "params": {
                "num_leaves": num_leaves,
                "learning_rate": learning_rate,
                "min_child_samples": min_child,
                "seeds": list(spec.seeds),
                **lm.LGBM_FIXED,
                "num_threads": spec.num_threads,
            },
            "fit": fits,
            "best_iterations": [f["best_iteration"] for f in fits],
            "fit_seconds": float(sum(f["seconds"] for f in fits)),
            "model_files": files,
            **evaluator(result.scores[mid], mid, source),
        }
        logger.info(
            f"{mid}: p20/A {estimate(result.entries[mid]['metrics'], 'p20/A'):.4f}, "
            f"best iterations {result.entries[mid]['best_iterations']}"
        )
    return result


def run_grid(
    spec: GridSpec,
    training: TrainingData,
    validation: ValidationData,
    evaluator: ValidationEvaluator,
    run_dir: Path,
    resources: dict,
) -> GridResult:
    """Fit, save, and evaluate both families' grids, timing each."""
    resources["peak_rss_gb_before_grid"] = peak_rss_gb()
    with timed(resources, "logreg_grid_seconds"):
        logreg = run_logreg_grid(spec, training, validation, evaluator, run_dir)
    with timed(resources, "lgbm_grid_seconds"):
        lgbm = run_lgbm_grid(spec, training, validation, evaluator, run_dir)
    resources["peak_rss_gb_after_grid"] = peak_rss_gb()
    return GridResult(logreg.entries | lgbm.entries, logreg.scores | lgbm.scores, lgbm.seed_scores)


def write_grid_scores(run_dir: Path, validation: ValidationData, grid: GridResult) -> None:
    """Every grid point's Validation scores, and each LightGBM seed's, in one private file."""
    frame = validation.ids[ID_COLUMNS].assign(**grid.scores)
    for mid, per_seed in grid.seed_scores.items():
        for seed, scores in per_seed.items():
            frame[f"{mid}_seed{seed}"] = scores
    write_private_parquet(frame, run_dir / "scores" / "validation_grid.parquet")


# --------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------


def simplicity(entry: dict) -> tuple:
    params = entry["params"]
    if entry["family"] == "logreg":
        return lm.lr_simplicity(params["C"])
    return lm.lgbm_simplicity(
        params["num_leaves"], params["learning_rate"], params["min_child_samples"]
    )


def select_models(entries: dict[str, dict]) -> dict[str, dict]:
    """Each family's setting, by its registered rule."""

    def metrics(mid: str) -> dict[str, float]:
        return {key: estimate(entries[mid]["metrics"], key) for key in SELECTION_KEYS}

    selection = {}
    for family in FAMILIES:
        members = [mid for mid, entry in entries.items() if entry["family"] == family]
        chosen, trace = lm.select_setting(
            {mid: metrics(mid) for mid in members},
            {mid: simplicity(entries[mid]) for mid in members},
        )
        selection[family] = {"chosen": chosen, "trace": trace}
    logger.info(f"Chosen: {selection['logreg']['chosen']}, {selection['lgbm']['chosen']}")
    return selection


# --------------------------------------------------------------------------------------------
# Chosen models
# --------------------------------------------------------------------------------------------


@dataclass
class ChosenModels:
    """The chosen settings, reloaded from the files the run saved."""

    logreg: object  # scikit-learn Pipeline
    boosters: list
    seeds: tuple[int, ...]

    def logreg_scores(self, x: np.ndarray) -> np.ndarray:
        return self.logreg.predict_proba(x)[:, 1]

    def lgbm_scores(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """The mean of the seed probabilities, and each seed's."""
        per_seed = [lm.lgbm_predict(b, x) for b in self.boosters]
        return np.mean(per_seed, axis=0), per_seed


def load_chosen(
    run_dir: Path, entries: dict, selection: dict, kept: list[str], seeds: tuple[int, ...]
) -> ChosenModels:
    lgbm_files = entries[selection["lgbm"]["chosen"]]["model_files"]
    boosters = [lm.load_booster(run_dir / f) for f in lgbm_files]
    if any(b.feature_name() != kept for b in boosters):
        raise lm.ForbiddenColumnError("Saved LightGBM model has unexpected inputs")

    logreg = joblib.load(run_dir / entries[selection["logreg"]["chosen"]]["model_files"][0])
    return ChosenModels(logreg, boosters, seeds)


def check_reload(
    chosen: ChosenModels, validation: ValidationData, grid: GridResult, selection: dict
) -> None:
    """Raise unless the saved models reproduce their grid scores exactly."""
    lgbm_mid = selection["lgbm"]["chosen"]
    _, per_seed = chosen.lgbm_scores(validation.x)
    grid_per_seed = grid.seed_scores[lgbm_mid]
    if not all(np.array_equal(p, grid_per_seed[s]) for p, s in zip(per_seed, chosen.seeds)):
        raise RuntimeError("Reloaded LightGBM models score Validation differently")

    lr_scores = grid.scores[selection["logreg"]["chosen"]]
    if not np.array_equal(chosen.logreg_scores(validation.x), lr_scores):
        raise RuntimeError("Reloaded logistic regression scores Validation differently")


def check_refit(
    spec: GridSpec,
    training: TrainingData,
    validation: ValidationData,
    entry: dict,
    seed_scores: dict[int, np.ndarray],
) -> dict:
    """Refit the chosen LightGBM's last seed on a fresh Dataset and compare it exactly."""
    params = entry["params"]
    seed = spec.seeds[-1]
    train_ds, valid_ds = lm.lgbm_datasets(
        training.x_fit, training.y_fit, validation.x_es, validation.y_es, training.kept
    )
    booster, info = lm.fit_lgbm(
        lm.lgbm_params(
            params["num_leaves"],
            params["learning_rate"],
            params["min_child_samples"],
            seed,
            spec.num_threads,
        ),
        train_ds,
        valid_ds,
        spec.max_trees,
        spec.patience,
    )
    equal = bool(np.array_equal(lm.lgbm_predict(booster, validation.x), seed_scores[seed]))
    same_iteration = info["best_iteration"] == entry["best_iterations"][-1]
    logger.info(f"Refit of seed {seed}: identical {equal}, same best iteration {same_iteration}")
    return {"seed": seed, "equal": equal, "same_best_iteration": bool(same_iteration)}


def save_scores(
    run_dir: Path,
    partition: str,
    ids: pd.DataFrame,
    chosen: ChosenModels,
    logreg: np.ndarray,
    lgbm: tuple[np.ndarray, list[np.ndarray]],
) -> dict[str, dict]:
    """Write one partition's scores of both chosen models (LightGBM also per seed)."""
    mean, per_seed = lgbm
    frames = {
        "logreg": ids[ID_COLUMNS].assign(score=logreg),
        "lgbm": ids[ID_COLUMNS].assign(
            score=mean, **{f"score_seed{s}": p for s, p in zip(chosen.seeds, per_seed)}
        ),
    }
    files = {}
    for method, frame in frames.items():
        if frame["score"].isna().any():
            raise ValueError(f"NaN scores for {method} on {partition}")
        path = run_dir / "scores" / f"{partition}_{method}.parquet"
        write_private_parquet(frame, path)
        files[f"{partition}/{method}"] = {
            "file": str(path.relative_to(run_dir)),
            "rows": len(frame),
        }
    return files


def score_partitions(
    run_dir: Path,
    chosen: ChosenModels,
    inputs: Inputs,
    training: TrainingData,
    validation: ValidationData,
) -> dict[str, dict]:
    """Score Validation, Training (in-sample), and Internal Test (label-free) with both models."""
    files = save_scores(
        run_dir,
        "validation",
        validation.ids,
        chosen,
        chosen.logreg_scores(validation.x),
        chosen.lgbm_scores(validation.x),
    )

    mean, per_seed = chosen.lgbm_scores(training.x)
    files |= save_scores(
        run_dir,
        "train",
        training.ids,
        chosen,
        training.file_order(chosen.logreg_scores(training.x)),
        (training.file_order(mean), [training.file_order(p) for p in per_seed]),
    )

    test_ids = read_ids(inputs, "internal_test", [])
    x_test = lm.read_matrix(inputs.paths["internal_test"], training.kept)
    files |= save_scores(
        run_dir,
        "internal_test",
        test_ids,
        chosen,
        chosen.logreg_scores(x_test),
        chosen.lgbm_scores(x_test),
    )
    logger.info("Scored Training (in-sample) and Internal Test (label-free, not evaluated)")
    return files


def history_length_reliance(
    chosen: ChosenModels, selection: dict, candidates: list[str], kept: list[str]
) -> dict:
    """How much each chosen model relies on the `chg` and `chg_few_ref` columns."""

    def count(columns: list[str]) -> dict[str, int]:
        return {g: sum(lm.chg_group(c) == g for c in columns) for g in ("chg_few_ref", "chg")}

    return {
        "lgbm": {
            "setting": selection["lgbm"]["chosen"],
            **lm.lgbm_gain_shares(chosen.boosters),
        },
        "logreg": {
            "setting": selection["logreg"]["chosen"],
            **lm.logistic_coef_shares(chosen.logreg, kept),
        },
        "candidate_columns": count(candidates),
        "kept_columns": count(kept),
    }


# --------------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------------


def row_counts(training: TrainingData, validation: ValidationData) -> dict:
    """Rows and accounts behind the fit rows and the early-stopping rows."""
    fit_ids = training.ids.iloc[training.row_order[: training.n_fit]]
    positive = training.y_fit == 1
    es_ids = validation.ids[validation.es_mask]
    return {
        "fit_rows": {
            "rule": "Training rows with complete 30-day follow-up; label y_30; unweighted",
            "n": training.n_fit,
            "accounts": fit_ids["player_id"].nunique(),
            "positives": int(positive.sum()),
            "positive_accounts": fit_ids["player_id"][positive].nunique(),
        },
        "early_stopping_rows": {
            "rule": "Validation rows with complete 30-day follow-up (log loss)",
            "n": int(validation.es_mask.sum()),
            "accounts": es_ids["player_id"].nunique(),
        },
    }


def describe_run(
    spec: GridSpec,
    inputs: Inputs,
    training: TrainingData,
    validation: ValidationData,
    config: EvalConfig,
) -> dict:
    """The run's rows, pruning, model settings, evaluation, seeds, and provenance."""
    code = provenance(CODE_FILES, PACKAGES)
    code["packages"]["threadpools"] = threadpools()
    pruning = training.pruning
    return {
        **row_counts(training, validation),
        "pruning": {
            "fit_on": "fit rows",
            **pruning.counts(),
            "kept_sha256": pruning.kept_sha256(),
        },
        "matrix_dtype": "float32",
        "registered": lm.registered_config(),
        "run_grid": asdict(spec),  # the registered grid, or the smoke grid
        "evaluation": config.to_dict(),
        "seeds": {"lgbm": list(spec.seeds), "bootstrap": config.seed},
        "provenance": code,
        "snapshots": inputs.snapshots,
    }


def write_manifest(run_dir: Path, run_id: str) -> str:
    """Write the SHA-256 of every file in the run folder; return the manifest's own SHA-256."""
    digests = {
        str(p.relative_to(run_dir)): sha256_file(p)
        for p in sorted(run_dir.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    path = run_dir / "manifest.json"
    write_private_json(path, {"run_id": run_id, "sha256": digests})
    return sha256_file(path)


def build_payload(
    run_config: dict,
    grid: GridResult,
    selection: dict,
    evaluator: ValidationEvaluator,
    extras: dict,
    resources: dict,
    artifacts: dict,
) -> dict:
    """The aggregates and provenance of a run, as written to `validation_grid.json`."""
    return {
        "schema": "ante.validation_grid/v1",
        "generated_utc": run_config["finished_utc"],
        "config": run_config,
        "validation_counts": evaluator.data.counts(),
        "grid": grid.entries,
        "selection": selection,
        **extras,
        "resources": resources,
        "artifacts": artifacts,
    }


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
        Path, typer.Option(help="Folder with the snapshots_<partition>_r7d tables")
    ] = PROCESSED_DATA_DIR,
    report_path: Annotated[
        Path | None,
        typer.Option(
            help="Markdown report (default: reports/validation-grid.md; smoke: run folder)"
        ),
    ] = None,
    json_path: Annotated[
        Path | None,
        typer.Option(help="Aggregates as JSON (default: data/processed; smoke: run folder)"),
    ] = None,
    project_map: Annotated[
        Path, typer.Option(help="player_id -> net_id mapping (CSV or Parquet)")
    ] = PROJECT_MAP_FILE,
    pooled: Annotated[
        bool, typer.Option(help="Use one pooled queue per week instead of project-week queues")
    ] = False,
    num_threads: Annotated[int, typer.Option(help="LightGBM threads")] = 8,
    n_boot: Annotated[int, typer.Option(help="Account-level bootstrap resamples")] = N_BOOT,
    lr_max_iter: Annotated[
        int, typer.Option(help="Logistic regression iteration limit")
    ] = lm.LR_MAX_ITER,
    smoke: Annotated[
        bool, typer.Option(help="Tiny grid and few trees, for a pipeline check only")
    ] = False,
) -> None:
    """Fit both grids, select each family's setting, and write the report."""
    # Every file the run creates is private (mode 600), including the model files that
    # joblib and LightGBM write themselves.
    os.umask(0o077)
    method_docs = {
        family: {
            "file": display_path(path),
            "sha256": check_pinned_file(path, sha256, f"the {family} settings"),
        }
        for family, (path, sha256) in METHOD_DOCS.items()
    }
    project, queues = project_queues(project_map, pooled)
    started = pd.Timestamp.now(tz="UTC")
    t_start = time.perf_counter()
    resources: dict = {}

    run_id = run_id or f"core-{started.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = make_run_dir(models_dir / run_id)
    report_path, json_path = output_paths(run_dir, smoke, report_path, json_path)
    spec = grid_spec(smoke, lr_max_iter, num_threads)

    # Inputs and the Validation harness.
    inputs = read_inputs(processed_dir)
    training = read_training(inputs, resources)
    save_pruning(run_dir, training)
    validation = read_validation(inputs, training.kept)
    evaluator = validation_evaluator(inputs, validation, project, EvalConfig(n_boot=n_boot))

    # Grid and selection.
    grid = run_grid(spec, training, validation, evaluator, run_dir, resources)
    write_grid_scores(run_dir, validation, grid)
    selection = select_models(grid.entries)

    # The chosen models: checks, scores, and history-length reliance.
    chosen = load_chosen(run_dir, grid.entries, selection, training.kept, spec.seeds)
    check_reload(chosen, validation, grid, selection)
    lgbm_mid = selection["lgbm"]["chosen"]
    refit = check_refit(
        spec, training, validation, grid.entries[lgbm_mid], grid.seed_scores[lgbm_mid]
    )
    score_files = score_partitions(run_dir, chosen, inputs, training, validation)
    history_length = history_length_reliance(chosen, selection, inputs.candidates, training.kept)

    # Configuration, manifest, JSON, and report.
    run_config = {
        "run_id": run_id,
        "smoke": smoke,
        "started_utc": started.isoformat(),
        "finished_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        **describe_run(spec, inputs, training, validation, evaluator.config),
        "queues": queues,
        "method_docs": method_docs,
        "chosen": {family: s["chosen"] for family, s in selection.items()},
    }
    write_private_json(run_dir / "config.json", run_config)
    artifacts = {
        "run_dir": display_path(run_dir),
        "json_file": display_path(json_path),
        "manifest_sha256": write_manifest(run_dir, run_id),
        "score_files": score_files,
    }

    resources["peak_rss_gb_total"] = peak_rss_gb()
    resources["total_seconds"] = time.perf_counter() - t_start
    resources["cpu_count"] = os.cpu_count()
    extras = {"checks": {"lgbm_refit": refit}, "history_length": history_length}
    payload = build_payload(run_config, grid, selection, evaluator, extras, resources, artifacts)
    write_private_json(json_path, payload)
    write_public_text(report_path, render(jsonable(payload)))
    logger.success(f"Done in {resources['total_seconds'] / 60:.1f} min; run {run_id}")


if __name__ == "__main__":
    app()
