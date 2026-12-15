"""Building blocks of the two learned models.

They are registered in `docs/model-logistic-regression.md` and `docs/model-lightgbm.md`.

The registered settings, the column guard, column pruning, matrix reading, both model families,
the selection rule, and the history-length reliance measures. File layout and reporting live in
`ante/modeling/train.py`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
import time
import warnings

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ante.snapshots import FEATURE_PREFIX

CHG_FEW_REF_MARK = "__chg_few_ref"
CHG_MARK = "__chg_"


# --------------------------------------------------------------------------------------------
# Registered settings
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnRegistration:
    """The registered input columns: how many per family, and the SHA-256 of their list."""

    families: Mapping[str, int]
    sha256: str


# The 3,592 snapshot feature columns, in snapshot order.
REGISTERED_INPUTS = ColumnRegistration(
    {"act": 10, "f0": 1002, "f1": 2580},
    "6daa6a3f31b2c76e9dae1eb74e411d0a8686b29e0eed87eaaf806bc054386df0",
)

LR_CS = (0.01, 0.1, 1.0, 10.0)
LR_SOLVER = "lbfgs"
LR_TOL = 1e-4
LR_MAX_ITER = 10000  # not registered; high enough that every registered C converges

LGBM_POINTS = tuple(
    (num_leaves, learning_rate, min_child)
    for num_leaves in (15, 31, 63)
    for learning_rate in (0.03, 0.1)
    for min_child in (20, 100)
)
LGBM_SEEDS = (11, 22, 33)
LGBM_MAX_TREES = 2000
LGBM_PATIENCE = 100
# Fixed settings; everything else is the LightGBM default.
LGBM_FIXED = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting": "gbdt",
    "feature_fraction": 0.5,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
# Dataset settings. `feature_pre_filter` is off so that one binned Dataset serves every
# `min_data_in_leaf` (the filter would otherwise depend on it). `data_random_seed` fixes the
# sample the bins are built from (above `bin_construct_sample_cnt` rows), so that a Dataset
# built by the first seed's fit gives every later seed the same bins as a fresh one.
LGBM_DATASET = {
    "max_bin": 255,
    "feature_pre_filter": False,
    "data_random_seed": 1,
    "verbosity": -1,
}


def registered_config() -> dict:
    """The settings of both families, for the run configuration and the report."""
    return {
        "inputs": {
            "families": dict(REGISTERED_INPUTS.families),
            "sha256": REGISTERED_INPUTS.sha256,
        },
        "logreg": {
            "grid_C": list(LR_CS),
            "alpha": "1 / C",
            "penalty": "l2 (l1_ratio=0)",
            "solver": LR_SOLVER,
            "tol": LR_TOL,
            "max_iter": LR_MAX_ITER,
            "pipeline": "SimpleImputer(median, add_indicator=True) -> StandardScaler -> "
            "LogisticRegression",
        },
        "lgbm": {
            "grid": [list(p) for p in LGBM_POINTS],
            "seeds": list(LGBM_SEEDS),
            "max_trees": LGBM_MAX_TREES,
            "patience": LGBM_PATIENCE,
            "fixed": LGBM_FIXED,
            "dataset": LGBM_DATASET,
            "min_child_samples": "passed as min_data_in_leaf",
            "score": "mean of the seed probabilities, each at its best iteration",
        },
        "selection": "within each family: max Validation p20/A, then p05/A, then PR-AUC, "
        "then simpler; exact ties only",
    }


# --------------------------------------------------------------------------------------------
# 1. Column guard
# --------------------------------------------------------------------------------------------


def _tok(word: str) -> str:
    """Regex for `word` as a whole `_`-separated token (case-insensitive)."""
    return rf"(?:^|_){word}(?:_|$)"


# (pattern, protocol section 4 reason). Each pattern matches whole `_`-separated parts of a
# name, case-insensitively.
FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (_tok("net_id"), "project"),
    (_tok("project"), "project"),
    (_tok("brand"), "project"),
    (_tok("casino"), "project"),
    (_tok("currency"), "currency"),
    (_tok("ccy"), "currency"),
    (_tok("native"), "native-currency money"),
    (_tok("date"), "calendar"),
    (_tok("week"), "calendar"),
    (_tok("weekday"), "calendar"),
    (_tok("month"), "calendar"),
    (_tok("year"), "calendar"),
    (_tok("calendar"), "calendar"),
    (_tok("cutoff"), "calendar"),
    (_tok("timestamp"), "calendar"),
    (_tok("utc"), "calendar"),
    (_tok("tenure"), "tenure"),
    (_tok("age"), "account age"),
    (_tok("account_age"), "account age"),
    (_tok("ordinal"), "session ordinal"),
    (_tok("since_first"), "time since first event"),
    (_tok("first_event"), "time since first event"),
    (_tok("first_session"), "time since first event"),
    (_tok("session_(?:index|number)"), "session ordinal"),
    (_tok("(?:registration|signup)"), "account age"),
    (_tok("player_id"), "identifier"),
    (_tok("player"), "identifier"),
    (_tok("id"), "identifier"),
    (_tok("split"), "split membership"),
    (_tok("partition"), "split membership"),
    (_tok("shard"), "shard"),
    (_tok("file"), "file name"),
    (_tok("filename"), "file name"),
    (_tok("se"), "file-name SE suffix"),
    (_tok("days_to"), "outcome-derived"),
    (_tok("first_se"), "outcome-derived"),
    (_tok(r"y_\d+"), "outcome-derived"),
    (r"(?:^|_)self_?exclu", "outcome-derived"),  # self_exclusion, selfexcluded, ...
    (_tok("activation"), "outcome-derived"),
    (_tok("outcome"), "outcome-derived"),
    (_tok("label"), "outcome-derived"),
    (_tok("target"), "outcome-derived"),
    (_tok("followup_complete"), "outcome-derived (follow-up flag)"),
    (_tok("continuity"), "continuity diagnostic"),
)
# Monetary names must be fixed-FX EUR fields (protocol section 4).
MONEY_PATTERN = _tok("(?:amount|winnings|wagered|balance|gambling_result|turnover)")
EUR_PATTERN = _tok("eur")


class ForbiddenColumnError(ValueError):
    """A model input violates the protocol section 4 input rules."""


def forbidden_reasons(name: str) -> list[str]:
    """Reasons a column name is a forbidden input (empty when the name passes)."""
    reasons = [
        reason
        for pattern, reason in FORBIDDEN_PATTERNS
        if re.search(pattern, name, flags=re.IGNORECASE)
    ]
    if re.search(MONEY_PATTERN, name, flags=re.IGNORECASE) and not re.search(
        EUR_PATTERN, name, flags=re.IGNORECASE
    ):
        reasons.append("monetary field not in fixed-FX EUR")
    return sorted(set(reasons))


def check_feature_columns(columns: Sequence[str], allowed: Iterable[str]) -> list[str]:
    """Assert that `columns` are valid model inputs; return them as a list.

    Every column must be unique, start with `feat__`, be in `allowed` (the sidecar's
    `feature_columns`), and match no forbidden pattern. Raises `ForbiddenColumnError`.
    """
    columns = [str(c) for c in columns]
    if not columns:
        raise ForbiddenColumnError("No input columns")
    if len(set(columns)) != len(columns):
        raise ForbiddenColumnError("Duplicate input column names")
    allowed = set(allowed)
    bad_prefix = [c for c in columns if not c.startswith(FEATURE_PREFIX)]
    if bad_prefix:
        raise ForbiddenColumnError(f"Columns without the {FEATURE_PREFIX!r} prefix: {bad_prefix}")
    unknown = [c for c in columns if c not in allowed]
    if unknown:
        raise ForbiddenColumnError(f"Columns not in the sidecar feature list: {unknown[:10]}")
    flagged = {c: r for c in columns if (r := forbidden_reasons(c))}
    if flagged:
        raise ForbiddenColumnError(f"Forbidden input columns: {dict(list(flagged.items())[:10])}")
    return columns


def columns_sha256(columns: Sequence[str]) -> str:
    return sha256(json.dumps(list(columns)).encode()).hexdigest()


def check_registered(columns: Sequence[str], registration: ColumnRegistration) -> None:
    """Raise unless `columns` are exactly the registered list, family by family."""
    families: dict[str, int] = {}
    for name in columns:
        family = name.removeprefix(FEATURE_PREFIX).split("__")[0]
        families[family] = families.get(family, 0) + 1
    if families != dict(registration.families):
        raise ForbiddenColumnError(
            f"Input families {families} differ from the registered {dict(registration.families)}"
        )
    if columns_sha256(columns) != registration.sha256:
        raise ForbiddenColumnError("The input columns differ from the registered list")


def sidecar_feature_columns(sidecar: Mapping) -> list[str]:
    """The sidecar's `feature_columns`, checked against the guard and the non-input columns."""
    columns = list(sidecar["feature_columns"])
    others = set()
    for key in ("id_columns", "followup_columns", "label_columns"):
        others |= set(sidecar.get(key, []))
    overlap = sorted(others & set(columns))
    if overlap:
        raise ForbiddenColumnError(f"Feature list overlaps non-input columns: {overlap}")
    return check_feature_columns(columns, columns)


def chg_group(name: str) -> str:
    """History-length group of an input column: `chg_few_ref`, `chg`, or `other`."""
    if CHG_FEW_REF_MARK in name:
        return "chg_few_ref"
    if CHG_MARK in name:
        return "chg"
    return "other"


# --------------------------------------------------------------------------------------------
# 2. Pruning
# --------------------------------------------------------------------------------------------


def _column_digest(values: np.ndarray) -> bytes:
    x = np.asarray(values, dtype="float64") + 0.0  # folds -0.0 into 0.0
    x = np.where(np.isnan(x), np.nan, x)  # one NaN bit pattern
    return sha256(np.ascontiguousarray(x).tobytes()).digest()


@dataclass
class Pruning:
    """Pruning result over the candidate columns, in snapshot order."""

    columns: list[str]
    kept: list[str]
    dropped: dict[str, dict]
    n_rows: int

    def counts(self) -> dict:
        reasons = [d["reason"] for d in self.dropped.values()]
        return {
            "candidates": len(self.columns),
            "kept": len(self.kept),
            "dropped_all_null": reasons.count("all_null"),
            "dropped_constant": reasons.count("constant"),
            "dropped_duplicate": reasons.count("duplicate"),
            "fit_rows": self.n_rows,
        }

    def kept_sha256(self) -> str:
        return columns_sha256(self.kept)

    def to_dict(self) -> dict:
        return {
            "counts": self.counts(),
            "kept_sha256": self.kept_sha256(),
            "kept": list(self.kept),
            "dropped": self.dropped,
        }


@dataclass
class PruningAccumulator:
    """Streaming pruning: feed column blocks in snapshot order, then call `result`.

    Rules, applied in this order per column: all-null; constant (a single value and no null,
    i.e., one distinct value with null counted as a value); exact duplicate of an earlier kept
    column. A duplicate of an all-null or constant column is itself all-null or constant.
    """

    columns: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    dropped: dict[str, dict] = field(default_factory=dict)
    n_rows: int | None = None
    _seen: dict[bytes, str] = field(default_factory=dict, repr=False)

    def update(self, names: Sequence[str], block: np.ndarray) -> None:
        block = np.asarray(block, dtype="float64")
        if block.ndim != 2 or block.shape[1] != len(names):
            raise ValueError("block must be 2-D with one column per name")
        if self.n_rows is None:
            self.n_rows = block.shape[0]
        elif block.shape[0] != self.n_rows:
            raise ValueError("Every block must have the same rows")
        for j, name in enumerate(names):
            if name in self.columns:
                raise ValueError(f"Column {name!r} given twice")
            self.columns.append(name)
            x = block[:, j]
            nan = np.isnan(x)
            if nan.all():
                self.dropped[name] = {"reason": "all_null"}
                continue
            if not nan.any() and (x == x[0]).all():
                self.dropped[name] = {"reason": "constant"}
                continue
            digest = _column_digest(x)
            if digest in self._seen:
                self.dropped[name] = {"reason": "duplicate", "of": self._seen[digest]}
                continue
            self._seen[digest] = name
            self.kept.append(name)

    def result(self) -> Pruning:
        return Pruning(list(self.columns), list(self.kept), dict(self.dropped), self.n_rows or 0)


# --------------------------------------------------------------------------------------------
# 3. Matrices
# --------------------------------------------------------------------------------------------


def iter_column_blocks(
    path: Path, columns: Sequence[str], block_size: int = 256
) -> Iterator[tuple[list[str], np.ndarray]]:
    """Yield `(names, float64 block)` for `columns` of a Parquet file, `block_size` at a time."""
    handle = pq.ParquetFile(path)
    columns = list(columns)
    for start in range(0, len(columns), block_size):
        names = columns[start : start + block_size]
        table = handle.read(columns=names)
        block = np.empty((table.num_rows, len(names)), dtype="float64")
        for j, name in enumerate(names):
            block[:, j] = table.column(name).to_numpy(zero_copy_only=False)
        del table
        yield names, block


def read_matrix(
    path: Path,
    columns: Sequence[str],
    *,
    row_order: np.ndarray | None = None,
    dtype=np.float32,
    block_size: int = 256,
) -> np.ndarray:
    """One C-order matrix of `columns`, rows permuted by `row_order` when given; nulls are NaN."""
    out = None
    col = 0
    for names, block in iter_column_blocks(path, columns, block_size):
        if out is None:
            n = block.shape[0] if row_order is None else len(row_order)
            out = np.empty((n, len(columns)), dtype=dtype)
        values = block if row_order is None else block[row_order]
        out[:, col : col + len(names)] = values
        col += len(names)
    if out is None:
        raise ValueError("No columns to read")
    return out


# --------------------------------------------------------------------------------------------
# 4. Logistic regression
# --------------------------------------------------------------------------------------------


def make_logistic_pipeline(c: float, max_iter: int = LR_MAX_ITER, tol: float = LR_TOL) -> Pipeline:
    """Median imputation + missing indicators, standardization, L2 logistic regression."""
    if c <= 0:
        raise ValueError("C must be positive")
    return Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=False),
            ),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    alpha=1.0 / c, l1_ratio=0.0, solver=LR_SOLVER, max_iter=max_iter, tol=tol
                ),
            ),
        ]
    )


def fit_logistic(pipeline, x: np.ndarray, y: np.ndarray) -> dict:
    """Fit the pipeline; return fit facts, including every convergence warning raised."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(x, y)
    seconds = time.perf_counter() - start
    model = pipeline.named_steps["model"]
    imputer = pipeline.named_steps["impute"]
    if np.isnan(imputer.statistics_).any():
        raise ValueError("A column has no observed value on the fit rows")
    conv = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    other = sorted({f"{w.category.__name__}: {w.message}" for w in caught} - set(conv))
    n_iter = int(np.max(model.n_iter_))
    return {
        "seconds": seconds,
        "n_iter": n_iter,
        "max_iter": int(model.max_iter),
        "converged": not conv and n_iter < model.max_iter,
        "convergence_warnings": conv,
        "other_warnings": other,
        "n_inputs": int(imputer.n_features_in_),
        "n_missing_indicators": len(imputer.indicator_.features_),
        "n_model_columns": int(model.coef_.shape[1]),
        "dtype_in": str(x.dtype),
    }


def logistic_column_names(pipeline, columns: Sequence[str]) -> tuple[list[str], list[str]]:
    """Model-column names and kinds (`value` or `indicator`) in coefficient order."""
    imputer = pipeline.named_steps["impute"]
    names = list(columns)
    kinds = ["value"] * len(names)
    for j in imputer.indicator_.features_:
        names.append(columns[j])
        kinds.append("indicator")
    if len(names) != pipeline.named_steps["model"].coef_.shape[1]:
        raise ValueError("Coefficient count disagrees with the imputer layout")
    return names, kinds


def logistic_coef_shares(pipeline, columns: Sequence[str], top: int = 20) -> dict:
    """Shares of summed |standardized coefficient| on `chg`/`chg_few_ref` columns."""
    names, kinds = logistic_column_names(pipeline, columns)
    coef = np.abs(pipeline.named_steps["model"].coef_[0])
    total = float(coef.sum())
    groups = np.array([chg_group(n) for n in names])
    kinds = np.array(kinds)

    def share(mask):
        return float(coef[mask].sum() / total) if total > 0 else None

    out = {"sum_abs_coef": total}
    for kind in ("value", "indicator"):
        k = kinds == kind
        out[kind] = {
            "chg_few_ref": share(k & (groups == "chg_few_ref")),
            "chg": share(k & (groups == "chg")),
            "combined": share(k & (groups != "other")),
            "all": share(k),
        }
    out["chg_and_chg_few_ref_values_and_indicators"] = share(groups != "other")
    order = np.argsort(-coef, kind="stable")[:top]
    out["top"] = [
        f"{'missing indicator: ' if kinds[i] == 'indicator' else ''}{names[i]}" for i in order
    ]
    return out


# --------------------------------------------------------------------------------------------
# 5. LightGBM
# --------------------------------------------------------------------------------------------


def lgbm_params(
    num_leaves: int, learning_rate: float, min_child_samples: int, seed: int, num_threads: int
) -> dict:
    return {
        **LGBM_FIXED,
        "num_leaves": int(num_leaves),
        "learning_rate": float(learning_rate),
        "min_data_in_leaf": int(min_child_samples),
        "seed": int(seed),
        "num_threads": int(num_threads),
    }


def lgbm_datasets(x_fit, y_fit, x_valid, y_valid, feature_names: Sequence[str]):
    """Training and early-stopping Datasets (the latter binned with the Training bins)."""
    train = lgb.Dataset(
        x_fit,
        label=np.asarray(y_fit, dtype="float64"),
        feature_name=list(feature_names),
        params=dict(LGBM_DATASET),
        free_raw_data=True,
    )
    valid = lgb.Dataset(
        x_valid,
        label=np.asarray(y_valid, dtype="float64"),
        reference=train,
        params=dict(LGBM_DATASET),
        free_raw_data=True,
    )
    return train, valid


def fit_lgbm(
    params: dict,
    train,
    valid,
    max_trees: int = LGBM_MAX_TREES,
    patience: int = LGBM_PATIENCE,
):
    """Train one booster with early stopping on the `valid` log loss; return it and facts."""
    history: dict = {}
    start = time.perf_counter()
    booster = lgb.train(
        {**params, **LGBM_DATASET},
        train,
        num_boost_round=max_trees,
        valid_sets=[valid],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=patience, first_metric_only=True, verbose=False),
            lgb.record_evaluation(history),
        ],
    )
    seconds = time.perf_counter() - start
    losses = history["validation"]["binary_logloss"]
    best = int(booster.best_iteration) or len(losses)
    return booster, {
        "seed": int(params["seed"]),
        "best_iteration": best,
        "trees_grown": len(losses),
        "stopped_early": len(losses) < max_trees,
        "best_validation_logloss": float(losses[best - 1]),
        "seconds": seconds,
    }


def load_booster(path: Path) -> lgb.Booster:
    return lgb.Booster(model_file=str(path))


def lgbm_predict(booster, x: np.ndarray) -> np.ndarray:
    """Probabilities at the booster's best iteration (all trees for a truncated model)."""
    best = booster.best_iteration if booster.best_iteration > 0 else None
    return booster.predict(x, num_iteration=best)


def lgbm_gain_shares(boosters: Sequence, top: int = 20) -> dict:
    """Share of total split gain on `chg`/`chg_few_ref` columns, per seed and pooled."""
    names = list(boosters[0].feature_name())
    groups = np.array([chg_group(n) for n in names])
    per_seed = []
    pooled = np.zeros(len(names))
    for b in boosters:
        if list(b.feature_name()) != names:
            raise ValueError("Seed models disagree on feature names")
        best = b.best_iteration if b.best_iteration > 0 else None
        gain = np.asarray(b.feature_importance("gain", iteration=best), dtype="float64")
        pooled += gain
        per_seed.append(_gain_share(gain, groups))
    order = np.argsort(-pooled, kind="stable")[:top]
    return {
        "per_seed": per_seed,
        "pooled": _gain_share(pooled, groups),
        "top": [names[i] for i in order],
    }


def _gain_share(gain: np.ndarray, groups: np.ndarray) -> dict:
    total = float(gain.sum())

    def share(mask):
        return float(gain[mask].sum() / total) if total > 0 else None

    return {
        "total_gain": total,
        "chg_few_ref": share(groups == "chg_few_ref"),
        "chg": share(groups == "chg"),
        "combined": share(groups != "other"),
        "features_used": int((gain > 0).sum()),
    }


# --------------------------------------------------------------------------------------------
# 6. Selection (registered rule)
# --------------------------------------------------------------------------------------------

SELECTION_METRICS = (("p20/A", "Validation A at 20%"), ("p05/A", "Validation A at 5%"))
SELECTION_PR = ("pr_auc", "Validation PR-AUC")


def select_setting(
    candidates: Mapping[str, Mapping[str, float]],
    simplicity: Mapping[str, tuple],
) -> tuple[str, list[dict]]:
    """Pick one candidate: max p20/A, then max p05/A, then max PR-AUC, then the simplest.

    `candidates` maps an id to its point estimates (keys `p20/A`, `p05/A`, `pr_auc`).
    `simplicity` maps an id to a tuple; the smallest tuple is the simplest. Ties are exact
    equality only. Returns the chosen id and the trace (the tied set after each step).
    """
    if not candidates:
        raise ValueError("No candidates")
    if set(simplicity) != set(candidates):
        raise ValueError("Every candidate needs a simplicity key")
    pool = list(candidates)
    trace = []
    for key, text in (*SELECTION_METRICS, SELECTION_PR):
        values = {c: float(candidates[c][key]) for c in pool}
        if any(np.isnan(v) for v in values.values()):
            raise ValueError(f"{key} is NaN for a candidate")
        best = max(values.values())
        pool = [c for c in pool if values[c] == best]
        trace.append({"criterion": text, "metric": key, "best": best, "tied": list(pool)})
        if len(pool) == 1:
            return pool[0], trace
    keys = {c: tuple(simplicity[c]) for c in pool}
    best = min(keys.values())
    pool = [c for c in pool if keys[c] == best]
    trace.append({"criterion": "simpler setting", "metric": "simplicity", "tied": list(pool)})
    if len(pool) != 1:
        raise ValueError(f"Selection is still tied after every rule: {pool}")
    return pool[0], trace


def lr_simplicity(c: float) -> tuple:
    """Smaller `C` is simpler (stronger regularization)."""
    return (float(c),)


def lgbm_simplicity(num_leaves: int, learning_rate: float, min_child_samples: int) -> tuple:
    """Smaller `num_leaves`, then larger `min_child_samples`, then smaller `learning_rate`."""
    return (int(num_leaves), -int(min_child_samples), float(learning_rate))
