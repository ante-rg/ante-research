"""Power analysis (minimum detectable difference) for a comparison on Internal Test.

It was made for the first registration of H6. H6 is now tested on Training, and the power limits
in the prediction protocol (section 11) come from here.

Uses only the number and structure of positive cases on Training (ids, cutoffs, labels, and
follow-up flags) and per-cutoff row counts on Internal Test (no labels). No model is fitted and
no method is scored. Validation is not read.

Endpoints (unit: one account's first self-exclusion activation `a`, paired across two methods):

- A: catchable = at least one eligible weekly cutoff in `[a - 30d, a)` with complete 30-day
  follow-up; caught = flagged at any such cutoff.
- B: as A, but the cutoff must be at least 7 days before `a`; caught = flagged at such a cutoff.

Test: paired 95% percentile bootstrap interval (2,000 resamples) of recall(model) -
recall(rule); the difference is detected when the interval lies entirely above 0. Cross-check:
exact (conditional) McNemar test on the discordant pairs. Both tests reject or not depending
only on the discordant counts, so the power of each is computed exactly as the multinomial
probability of its rejecting counts.

Writes `data/processed/power_analysis.json` (mode 600).

Run: `uv run python -m ante.reports.power_h6`
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
import json
from pathlib import Path
from typing import Annotated

from loguru import logger
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, xlogy
from tqdm import tqdm
import typer

from ante.cohort import catchable_cases
from ante.config import PROCESSED_DATA_DIR
from ante.reports.common import write_private_json

app = typer.Typer(help=__doc__.splitlines()[0])

N_TRAIN, N_TEST = 7_000, 1_500
ALPHA, POWER = 0.05, 0.80
N_BOOT = 2_000  # resamples per bootstrap interval, fixed by the pre-registration
BASELINE_RECALL = (0.10, 0.20, 0.30, 0.40)
DISCORDANCE = (0.10, 0.20, 0.30, 0.40)
CONDITIONAL = (0.5, 0.7, 0.9)  # P(model catches | rule catches)
DELTA_STEP = 0.005
SEED = 20261212
EPS = 1e-12  # slack for floating-point rounding in the feasibility checks

# At delta = 0 the discordance cells do not depend on the rule's recall, which only has to make
# every discordance feasible (discordance <= 2 x recall). The largest grid recall does.
NULL_SIZE_RULE_RECALL = max(BASELINE_RECALL)

WINDOW_DAYS, MIN_LEAD_DAYS = 30, 7
LAST_CUTOFFS = 52  # weekly cutoffs in the cohort flow's last 364 days
REVIEW_CAPACITY = 0.05  # share of eligible accounts reviewed per week
ELIGIBLE_STEP = "follow-up complete for at least"  # name prefix of the cohort flow's last filter
TRAIN_COLUMNS = ["player_id", "cutoff", "days_to_first_se", "followup_complete_30d"]
TEST_COLUMNS = ["player_id", "cutoff"]

Cells = tuple[float, float, float]  # probabilities of model only, rule only, and the rest
CellFn = Callable[[float, float, float], "Cells | None"]


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


def eligible_step(flow: dict) -> dict:
    """The cohort flow's last filter step (the eligible rows of protocol section 3.3)."""
    steps = [s for s in flow["steps"] if s["step"].startswith(ELIGIBLE_STEP)]
    if len(steps) != 1:
        raise ValueError(f"Expected one cohort-flow step starting with {ELIGIBLE_STEP!r}")
    return steps[0]


def training_case_counts(rows: pd.DataFrame, flow: dict) -> dict:
    """Catchable A and B cases on Training, checked against the published cohort flow."""
    full = catchable_cases(rows, WINDOW_DAYS, MIN_LEAD_DAYS)
    any_followup = catchable_cases(rows, WINDOW_DAYS, MIN_LEAD_DAYS, followup_column=None)
    best = full["best_lead_days"]
    fa = flow["first_activations"]
    out = {
        "first_activations": int(fa["accounts_with_first_activation"]),
        "A_catchable_any_followup": len(any_followup),
        "A_catchable_full_30d_followup": len(full),
        "B_catchable_7d_any_followup": int(any_followup["catchable_b"].sum()),
        "B_catchable_7d_full_30d_followup": int(full["catchable_b"].sum()),
        "A_cases_best_lead_lt_1d": int((best < 1).sum()),
        "A_cases_best_lead_lt_3d": int((best < 3).sum()),
        "A_cases_best_lead_ge_7d": int((best >= 7).sum()),
    }

    # Consistency with the published cohort flow (`catchability` in `ante.snapshots`).
    published = {
        "A_catchable_any_followup": fa["catchable"],
        "A_catchable_full_30d_followup": fa["catchable_with_complete_30d_followup_row"],
        "B_catchable_7d_any_followup": fa["catchable_at_least_7d_before"],
    }
    for key, value in published.items():
        if out[key] != value:
            raise ValueError(f"{key}: {out[key]} from the snapshot rows, {value} in the flow")
    return out


def internal_test_scale(rows: pd.DataFrame, sidecar: dict, flow: dict) -> dict:
    """Eligible rows per weekly cutoff on Internal Test against Training. No labels.

    Training rows are risk-set filtered (no activation at or before the cutoff). Internal Test
    rows can't be, because its outcomes are withheld, so they still hold the post-activation
    weeks of its SE accounts. The sidecar says which applies, and when the filters differ, the
    Internal Test figures and the ratios are upper bounds.
    """
    per = rows.groupby("cutoff").size().sort_index()
    train_last = float(flow["workload"]["last_364d"]["mean_eligible_accounts_per_cutoff"])
    train_rows = eligible_step(flow)["rows"]
    test_last = float(per.iloc[-LAST_CUTOFFS:].mean())
    filtered = sidecar.get("risk_set_filter_applied")
    note = (
        "Both partitions are risk-set filtered."
        if filtered
        else (
            "Internal Test rows are not risk-set filtered (post-activation weeks are still "
            "in), while Training rows are, so the Internal Test row counts, the ratios, and "
            "the capacity are upper bounds."
        )
    )
    return {
        "rows": len(rows),
        "accounts": int(rows["player_id"].nunique()),
        "cutoffs": len(per),
        "mean_eligible_accounts_per_cutoff_all": float(per.mean()),
        "mean_eligible_accounts_per_cutoff_last_52": test_last,
        "training_mean_eligible_accounts_per_cutoff_last_52": train_last,
        "ratio_test_to_train_last_52": test_last / train_last,
        "ratio_test_to_train_rows": len(rows) / train_rows,
        "split_ratio": N_TEST / N_TRAIN,
        "capacity_5pct_accounts_per_week_last_52": REVIEW_CAPACITY * test_last,
        "internal_test_risk_set_filter_applied": filtered,
        "comparability": note,
    }


def expected_cases(k: int, n_fa: int, n_accounts: int) -> dict:
    """Expected catchable cases among `n_accounts` held-out accounts.

    The split is stratified by SE status, so the number of first activations in the partition is
    fixed near n_fa * n_accounts / N_TRAIN. Catchability is not a stratum, so the count of
    catchable cases varies. Range: 95% beta-binomial predictive interval, which carries both the
    sampling of the partition and the uncertainty of the Training catchable share (Jeffreys
    posterior). The binomial interval with the share fixed is given for reference.
    """
    m = round(n_fa * n_accounts / N_TRAIN)
    share = k / n_fa
    bb = stats.betabinom(m, k + 0.5, n_fa - k + 0.5)
    bi = stats.binom(m, share)
    return {
        "first_activations_expected": n_fa * n_accounts / N_TRAIN,
        "first_activations_used": m,
        "catchable_share_training": share,
        "expected": m * share,
        "low": int(bb.ppf(0.025)),
        "central": round(m * share),
        "high": int(bb.ppf(0.975)),
        "binomial_fixed_share_95": [int(bi.ppf(0.025)), int(bi.ppf(0.975))],
    }


# --------------------------------------------------------------------------------------------
# Tests and their power
# --------------------------------------------------------------------------------------------


@cache
def boot_reject(n: int) -> np.ndarray:
    """reject[a, b]: the paired bootstrap 95% percentile interval of the recall difference lies
    entirely above 0, given `a` cases caught by the model only and `b` by the rule only among `n`.

    The per-case difference takes values +1, -1, 0, so a bootstrap resample of `n` cases is a
    multinomial draw of the three counts, and the interval depends on (a, b) only.
    """
    rng = np.random.default_rng(SEED + n)
    rej = np.zeros((n + 1, n + 1), dtype=bool)
    for a in range(1, n + 1):
        for b in range(min(a, n - a + 1)):
            m = rng.multinomial(n, [a / n, b / n, (n - a - b) / n], size=N_BOOT)
            diff = (m[:, 0] - m[:, 1]) / n
            rej[a, b] = np.quantile(diff, ALPHA / 2) > 0
    return rej


@cache
def mcnemar_reject(n: int) -> np.ndarray:
    """reject[a, b]: exact two-sided McNemar test at ALPHA with the model ahead (a > b)."""
    rej = np.zeros((n + 1, n + 1), dtype=bool)
    for a in range(1, n + 1):
        for b in range(min(a, n - a + 1)):
            rej[a, b] = stats.binomtest(a, a + b, 0.5).pvalue < ALPHA
    return rej


def exact_power(n: int, pc: Cells, rej: np.ndarray) -> float:
    """Probability that `n` cases with cell probabilities `pc` land on a rejecting (a, b).

    `pc` holds the probabilities of model only, rule only, and the rest. Cell probabilities
    within rounding below 0 are treated as 0.
    """
    a, b = np.nonzero(rej)
    if not a.size:
        return 0.0
    p = np.clip(np.asarray(pc, dtype="float64"), 0.0, None)
    rest = n - a - b
    log_pmf = (
        gammaln(n + 1)
        - gammaln(a + 1)
        - gammaln(b + 1)
        - gammaln(rest + 1)
        + xlogy(a, p[0])
        + xlogy(b, p[1])
        + xlogy(rest, p[2])
    )
    return float(np.exp(log_pmf).sum())


# --------------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------------


def discordance_cells(p_rule: float, disc: float, delta: float) -> Cells | None:
    """Discordance parameterization: cell probabilities (model only, rule only, rest).

    `disc` is the share of cases caught by exactly one method, held fixed as `delta` varies.
    The cells don't depend on `p_rule`, which only decides whether they are feasible. Returns
    None if they are not.
    """
    p01, p10 = (disc + delta) / 2, (disc - delta) / 2
    p11 = p_rule - p10
    p00 = 1 - p_rule - p01
    if delta > disc + EPS or p11 < -EPS or p00 < -EPS:
        return None
    return p01, p10, max(0.0, 1 - p01 - p10)


def conditional_cells(p_rule: float, rho: float, delta: float) -> Cells | None:
    """Conditional parameterization: `rho` = P(model catches | rule catches)."""
    p10 = (1 - rho) * p_rule
    p01 = p10 + delta
    if 1 - p_rule - p01 < -EPS:
        return None
    return p01, p10, max(0.0, 1 - p01 - p10)


INFEASIBLE_NOTES = {
    discordance_cells: "discordance > 2 x baseline recall under H0",
    conditional_cells: "rule-only and model-only shares exceed 1 - baseline recall under H0",
}


def delta_grid(p_rule: float) -> np.ndarray:
    """Differences tried for a rule recall; every grid is a prefix of the widest one."""
    return np.arange(DELTA_STEP, 1 - p_rule + 1e-9, DELTA_STEP)


def feasible_cells(cell_fn: CellFn, p_rule: float, param: float) -> list[tuple[float, Cells]]:
    """(delta, cells) over the grid up to the first infeasible difference."""
    out = []
    for delta in delta_grid(p_rule):
        pc = cell_fn(p_rule, param, float(delta))
        if pc is None:
            break
        out.append((float(delta), pc))
    return out


def power_curve(n: int, scenario: list[tuple[float, Cells]]) -> tuple[np.ndarray, np.ndarray]:
    """Exact power of the bootstrap test and of McNemar's test at each (delta, cells)."""
    boot, mcn = boot_reject(n), mcnemar_reject(n)
    return (
        np.array([exact_power(n, pc, boot) for _, pc in scenario]),
        np.array([exact_power(n, pc, mcn) for _, pc in scenario]),
    )


def mdd_summary(deltas: list[float], boot: np.ndarray, mcn: np.ndarray) -> dict:
    """Smallest difference with power >= POWER for both tests, and the largest feasible one."""
    reached_boot = np.flatnonzero(boot >= POWER)
    reached_mcn = np.flatnonzero(mcn >= POWER)
    res: dict = {"status": "not_reached"}
    if reached_boot.size:
        i = reached_boot[0]
        res = {"status": "ok", "mdd_bootstrap": round(deltas[i], 3), "power": float(boot[i])}
    res["mdd_mcnemar_exact"] = round(deltas[reached_mcn[0]], 3) if reached_mcn.size else None
    res["max_delta_feasible"] = round(deltas[-1], 3) if deltas else 0.0
    return res


def mdd(n: int, cell_fn: CellFn, p_rule: float, param: float, curve=None) -> dict:
    """MDD at one scenario. `curve` reuses powers computed for a scenario with the same cells
    (its first values must belong to this scenario's feasible differences)."""
    if cell_fn(p_rule, param, 0.0) is None:
        return {"status": "infeasible", "note": INFEASIBLE_NOTES[cell_fn]}
    scenario = feasible_cells(cell_fn, p_rule, param)
    boot, mcn = curve if curve is not None else power_curve(n, scenario)
    m = len(scenario)
    return mdd_summary([d for d, _ in scenario], boot[:m], mcn[:m])


def grid(n: int) -> dict:
    """MDD for every scenario of both parameterizations at `n` cases."""
    by_discordance = []
    for d in DISCORDANCE:
        # The cells don't depend on the rule's recall, so the powers are computed once over the
        # widest feasible range and each recall reads its own feasible prefix.
        widest = max((feasible_cells(discordance_cells, p, d) for p in BASELINE_RECALL), key=len)
        curve = power_curve(n, widest)
        for p in BASELINE_RECALL:
            row = mdd(n, discordance_cells, p, d, curve)
            by_discordance.append({"n_cases": n, "rule_recall": p, "discordance": d, **row})
    by_conditional = [
        {
            "n_cases": n,
            "rule_recall": p,
            "p_model_given_rule": r,
            **mdd(n, conditional_cells, p, r),
        }
        for p in BASELINE_RECALL
        for r in CONDITIONAL
    ]
    by_discordance.sort(key=lambda r: (r["rule_recall"], r["discordance"]))
    return {"by_discordance": by_discordance, "by_conditional_catch": by_conditional}


def null_size(n: int) -> list[dict]:
    """Two-sided type I error at delta = 0 (twice the exact one-sided rejection rate)."""
    out = []
    for d in DISCORDANCE:
        pc = discordance_cells(NULL_SIZE_RULE_RECALL, d, 0.0)
        out.append(
            {
                "n_cases": n,
                "discordance": d,
                "bootstrap": 2 * exact_power(n, pc, boot_reject(n)),
                "mcnemar_exact": 2 * exact_power(n, pc, mcnemar_reject(n)),
            }
        )
    return out


def mdd_pivot(tab: pd.DataFrame, col: str) -> pd.DataFrame:
    """Pivot of 'bootstrap MDD (McNemar MDD)'; '>x' = not reached by the largest feasible x."""

    def cell(r: pd.Series) -> str:
        if r["status"] == "infeasible":
            return "n/a"
        boot = (
            f"{r['mdd_bootstrap']:.3f}"
            if r["status"] == "ok"
            else f">{r['max_delta_feasible']:.2f}"
        )
        mcn = r["mdd_mcnemar_exact"]
        return f"{boot} ({mcn:.3f})" if pd.notna(mcn) else f"{boot} (-)"

    return tab.assign(cell=tab.apply(cell, axis=1)).pivot(
        index="rule_recall", columns=col, values="cell"
    )


@app.command()
def main(
    data_dir: Annotated[
        Path, typer.Option(help="Folder with the snapshot tables and the cohort flow")
    ] = PROCESSED_DATA_DIR,
    output: Annotated[Path, typer.Option(help="JSON output (mode 600)")] = (
        PROCESSED_DATA_DIR / "power_analysis.json"
    ),
) -> None:
    """Compute the H6 minimum detectable differences for endpoints A and B."""
    flow = json.loads((data_dir / "cohort_flow_train_r7d.json").read_text())
    train_rows = pd.read_parquet(data_dir / "snapshots_train_r7d.parquet", columns=TRAIN_COLUMNS)
    test_path = data_dir / "snapshots_internal_test_r7d.parquet"
    test_rows = pd.read_parquet(test_path, columns=TEST_COLUMNS)
    test_sidecar = json.loads(test_path.with_suffix(".json").read_text())

    train = training_case_counts(train_rows, flow)
    scale = internal_test_scale(test_rows, test_sidecar, flow)
    if not scale["internal_test_risk_set_filter_applied"]:
        logger.warning(scale["comparability"])
    n_fa = train["first_activations"]
    k = {
        "A": train["A_catchable_full_30d_followup"],
        "B": train["B_catchable_7d_full_30d_followup"],
    }
    counts = {e: expected_cases(k[e], n_fa, N_TEST) for e in k}
    pooled = {e: expected_cases(k[e], n_fa, 2 * N_TEST) for e in k}

    levels = {
        (e, lvl): counts[e][lvl] for e in ("A", "B") for lvl in ("low", "central", "high")
    } | {(e, "pooled_central"): pooled[e]["central"] for e in ("A", "B")}
    results: dict = {"A": {}, "B": {}}
    for (e, lvl), n in tqdm(levels.items(), desc="MDD grids"):
        results[e][lvl] = grid(n)
    for e in ("A", "B"):
        results[e]["type_i_error_central"] = null_size(counts[e]["central"])

    out = {
        "purpose": "H6 pre-registration minimum detectable difference; no model fitted or scored",
        "inputs_read": {
            "training": TRAIN_COLUMNS,
            "training_cohort_flow": ["steps", "workload", "first_activations"],
            "internal_test": TEST_COLUMNS,
            "internal_test_sidecar": ["risk_set_filter_applied"],
            "validation": [],
        },
        "settings": {
            "alpha_two_sided": ALPHA,
            "power": POWER,
            "bootstrap_resamples": N_BOOT,
            "power_computation": (
                "exact: multinomial probability of the rejecting discordant counts, both tests"
            ),
            "delta_step": DELTA_STEP,
            "seed": SEED,
            "test": "paired percentile bootstrap interval entirely above 0",
            "cross_check": "exact conditional McNemar (binomial on discordant pairs), exact power",
            "discordance": (
                "share of cases caught by exactly one method, held fixed as delta varies"
            ),
            "conditional_catch": "P(model catches | rule catches), held fixed as delta varies",
            "not_reached": "power < 0.80 even at the largest feasible delta",
        },
        "training_counts": train,
        "internal_test_scale": scale,
        "expected_cases_internal_test": counts,
        "expected_cases_pooled_validation_internal_test": pooled,
        "mdd": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_private_json(output, out)

    for e in ("A", "B"):
        c = counts[e]
        logger.info(
            f"{e}: expected {c['expected']:.1f}, low/central/high {c['low']}/{c['central']}/"
            f"{c['high']}; pooled central {pooled[e]['central']}"
        )
        size = pd.DataFrame(results[e]["type_i_error_central"]).round(3)
        logger.info(f"{e} type I error at the central count:\n{size}")
        for lvl in ("low", "central", "high", "pooled_central"):
            g = results[e][lvl]
            n = g["by_discordance"][0]["n_cases"]
            d = mdd_pivot(pd.DataFrame(g["by_discordance"]), "discordance")
            r = mdd_pivot(pd.DataFrame(g["by_conditional_catch"]), "p_model_given_rule")
            logger.info(f"{e} {lvl} (n={n}), MDD bootstrap (McNemar):\n{d}\n{r}")
    logger.success(f"Wrote {output}")


if __name__ == "__main__":
    app()
