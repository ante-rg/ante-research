"""Cross-validation on Training, as `docs/cross-validation.md` defines it.

A method is a function that fits on a `Fold`'s fitting rows and scores its held-out rows. To compare
a new method with a reference:

    scores, results = cross_validate(data, x, method, "my method")
    metrics = pool_results(results, 0.95)
    differences = pool_results(results, 0.95, minus=reference)

`x` can be any array with one entry per row of `data`. A method that needs more than a table, such
as a sequence model, can take the row numbers as `x` and look up its own inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from ante.evaluation import EvalData, MethodResult, Replicates, evaluate

N_FOLDS = 5
FOLD_SEEDS = (2027, 2028, 2029)
STOPPING_SHARE = 0.2  # of the fitting accounts


# --------------------------------------------------------------------------------------------
# Folds
# --------------------------------------------------------------------------------------------


def account_folds(data: EvalData, seed: int) -> np.ndarray:
    """The fold of each account of `data`, stratified by project and outcome."""
    if data.project is None:
        raise ValueError("The folds are stratified by project, so a project mapping is needed")

    # 0: no first activation, 1: a first activation that is not catchable, 2: a catchable one.
    catchable = np.zeros(data.n_accounts, dtype=bool)
    catchable[data.row_account[data.counted_a]] = True
    outcome = data.account_se.astype(int) + catchable
    strata = pd.factorize(pd.MultiIndex.from_arrays([data.project, outcome]), sort=True)[0]

    # Deal each stratum's shuffled accounts in turn. Every stratum continues where the one
    # before it stopped, so the fold sizes differ by at most one account.
    rng = np.random.default_rng(seed)
    shuffled = np.concatenate(
        [rng.permutation(np.flatnonzero(strata == s)) for s in np.unique(strata)]
    )
    folds = np.empty(data.n_accounts, dtype="int64")
    folds[shuffled] = np.arange(data.n_accounts) % N_FOLDS
    return folds


# --------------------------------------------------------------------------------------------
# Out-of-fold scores
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    """What a method gets for one fold: fitting rows with labels, and held-out rows without.

    The fitting rows are those with complete 30-day follow-up, so every one has a label.
    """

    x_fit: np.ndarray
    y_fit: np.ndarray
    account_fit: np.ndarray  # account of each fitting row, for splits by account
    x_held_out: np.ndarray
    # (fold seed, fold). It seeds `stopping_rows`, so a method that needs other random choices
    # should derive its own seed from it, e.g., `(*fold.seed, 1)`.
    seed: tuple[int, int]

    def stopping_rows(self) -> np.ndarray:
        """Mask of the fitting rows held out for early stopping: 20% of the accounts.

        The accounts are drawn separately from those with and without a positive row.
        """
        accounts, inverse = np.unique(self.account_fit, return_inverse=True)
        positive = np.bincount(inverse, weights=self.y_fit) > 0

        rng = np.random.default_rng(self.seed)
        held_out = np.zeros(accounts.size, dtype=bool)
        for group in (positive, ~positive):
            members = np.flatnonzero(group)
            n_drawn = round(STOPPING_SHARE * members.size)
            held_out[rng.choice(members, size=n_drawn, replace=False)] = True
        return held_out[inverse]


# A method: fits on a fold's fitting rows, and returns one score per held-out row.
Method = Callable[[Fold], np.ndarray]


def out_of_fold_scores(data: EvalData, x: np.ndarray, seed: int, method: Method) -> np.ndarray:
    """A score for every row of `data`, each from a fit that never saw the row's account.

    `x` holds the method's inputs, in `data` row order.
    """
    if len(x) != data.n_rows:
        raise ValueError("x must have one row per row of data")
    row_fold = account_folds(data, seed)[data.row_account]

    scores = np.full(data.n_rows, np.nan)
    for k in tqdm(range(N_FOLDS), desc=f"fold seed {seed}", unit="fold"):
        held_out = row_fold == k
        fitting = ~held_out & data.complete
        fold = Fold(
            x_fit=x[fitting],
            y_fit=data.label[fitting].astype("int8"),
            account_fit=data.row_account[fitting],
            x_held_out=x[held_out],
            seed=(seed, k),
        )
        fold_scores = np.asarray(method(fold), dtype="float64")
        if fold_scores.shape != (held_out.sum(),) or not np.isfinite(fold_scores).all():
            raise ValueError("A method must return one finite score per held-out row")
        scores[held_out] = fold_scores
    return scores


def cross_validate(
    data: EvalData, x: np.ndarray, method: Method, name: str
) -> tuple[pd.DataFrame, list[MethodResult]]:
    """A method's out-of-fold scores (one column per fold seed) and its result for each seed."""
    scores, results = data.keys(), []
    for seed in FOLD_SEEDS:
        values = out_of_fold_scores(data, x, seed, method)
        scores[f"fold_seed{seed}"] = account_folds(data, seed)[data.row_account]
        scores[f"score_seed{seed}"] = values
        results.append(evaluate(data, values, f"{name}, fold seed {seed}"))
    return scores, results


# --------------------------------------------------------------------------------------------
# Pooling over fold seeds
# --------------------------------------------------------------------------------------------


def pool_seeds(replicates: Sequence[Replicates], confidence: float) -> dict:
    """The mean of one statistic over the fold seeds, with an interval that covers both noises.

    The BCa interval of the mean reflects the sampling of accounts. Its half-widths are widened
    by the standard error of the mean over the seeds, which reflects the choice of folds.
    """
    if len(replicates) < 2:
        raise ValueError("Pooling needs at least two fold seeds")
    estimates = [r.estimate for r in replicates]

    # The seeds share their bootstrap resamples, so the replicates can be averaged one by one.
    mean = Replicates(
        float(np.mean(estimates)),
        np.mean([r.boot for r in replicates], axis=0),
        np.mean([r.jack for r in replicates], axis=0),
    )
    pooled = mean.summary(confidence)

    seed_sd = float(np.std(estimates, ddof=1))
    if pooled["ci_low"] is not None and pooled["ci_high"] is not None:
        # A t quantile, because the standard deviation comes from only a few seeds.
        n = len(estimates)
        margin = stats.t.ppf((1 + confidence) / 2, n - 1) * seed_sd / math.sqrt(n)
        below, above = mean.estimate - pooled["ci_low"], pooled["ci_high"] - mean.estimate
        pooled["ci_low"] = mean.estimate - math.hypot(below, margin)
        pooled["ci_high"] = mean.estimate + math.hypot(above, margin)
    return {**pooled, "per_seed": estimates, "seed_sd": seed_sd}


def pool_results(
    results: Sequence[MethodResult], confidence: float, minus: MethodResult | None = None
) -> dict[str, dict]:
    """Every metric pooled over the fold seeds, or its paired difference from `minus`.

    `minus` is the result of a fixed method, which is the same under every fold seed.
    """
    pooled = {}
    for key in results[0].replicates:
        values = [r.replicates[key] for r in results]
        if minus is not None:
            values = [v - minus.replicates[key] for v in values]
        pooled[key] = pool_seeds(values, confidence)
    return pooled
