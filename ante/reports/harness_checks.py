"""Check the evaluation harness on Training (harness checks, not results of any method).

Each check gets a `passed` flag: the counts equal the Training cohort flow, the catchable cases
equal the ones derived from the snapshot's own columns, a random ranking matches its analytic
values, and oracle-like scores reach the maxima the metrics allow. A paired comparison of
label-free noise scores is reported without a flag. Validation and Internal Test are not read.

Outputs (the report holds aggregates only, and every count passes `ante.disclosure`):

- `reports/harness-checks.md`, the report;
- `data/processed/harness_checks_train.json` (mode 600), every check with its flag.

Exits with status 1 when any check fails.

Run: `uv run python -m ante.reports.harness_checks`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer

from ante.cohort import catchable_cases
from ante.config import PROCESSED_DATA_DIR, PROJECT_MAP_FILE, REPORTS_DIR
from ante.disclosure import count_text, suppress
from ante.evaluation import (
    CAPACITY_DECIMALS,
    EvalConfig,
    EvalData,
    MethodResult,
    capacity_label,
    compare,
    evaluate,
    load_eval_data,
)
from ante.reports.common import (
    N_BOOT,
    Markdown,
    provenance,
    sha256_file,
    short_digest,
    write_private_json,
    write_public_text,
)
from ante.reports.evaluation_common import (
    capacity_text,
    case_counts,
    code_bullet,
    fmt_ci,
    fmt_number,
    follow_up_counts,
    project_queues,
    queue_text,
    tenure_band_text,
)
from ante.utils import jsonable

app = typer.Typer(help=__doc__.splitlines()[0])

NOISE_SEED = 20261212
N_NOISE = 6  # label-free noise scores in the paired comparison
TOLERANCE = 1e-9  # analytic values and exact maxima agree up to floating-point rounding
ELIGIBLE_STEP = "follow-up complete for at least"  # name prefix of the cohort flow's last filter
CODE_FILES = ("ante/evaluation.py", "ante/reports/harness_checks.py")
PACKAGES = ("numpy", "pandas", "pyarrow", "scipy")
CAPACITY_METRICS = (
    "A",
    "B",
    "recall_all",
    "curve/7d",
    "median_lead_days",
    "precision",
    "mean_flag_prob_pos",
    "s2026/A",
    "s2026/B",
)
POOLED_METRICS = ("roc_auc", "pr_auc", "nc_auc")


# --------------------------------------------------------------------------------------------
# Check bookkeeping
# --------------------------------------------------------------------------------------------


def check(value, expected, tolerance: float = TOLERANCE) -> dict:
    """One check: the value, what it should be, the tolerance, and whether it passed.

    A missing value (e.g., an undefined metric) fails.
    """
    passed = value is not None and expected is not None and abs(value - expected) <= tolerance
    return {"value": value, "expected": expected, "tolerance": tolerance, "passed": bool(passed)}


def failed_names(checks: dict, prefix: str = "", *, all_checks: bool = False) -> list[str]:
    """Dotted names of the checks that failed (of every check with `all_checks`)."""
    if "passed" in checks and not isinstance(checks["passed"], dict):
        return [] if checks["passed"] and not all_checks else [prefix]
    out = []
    for k, v in checks.items():
        if isinstance(v, dict):
            out += failed_names(v, f"{prefix}.{k}" if prefix else k, all_checks=all_checks)
    return out


def all_passed(checks: dict) -> bool:
    """True when every check in a (possibly nested) dict of checks passed."""
    return not failed_names(checks)


def metric_keys(config: EvalConfig) -> list[str]:
    """The metrics recorded for each score: every capacity metric, then the pooled ones."""
    keys = [f"{capacity_label(p)}/{m}" for p in config.capacities for m in CAPACITY_METRICS]
    return keys + list(POOLED_METRICS)


def estimates(result: MethodResult, keys, confidence: float) -> dict:
    """The point estimates and intervals of `keys` from one method's metrics."""
    metrics = result.metrics(confidence)
    return {k: metrics[k] for k in keys}


def estimate(result: MethodResult, key: str) -> float | None:
    """The full-sample estimate of one metric (None when it is not finite)."""
    value = result.replicates[key].estimate
    return float(value) if np.isfinite(value) else None


# --------------------------------------------------------------------------------------------
# 1. Counts against the cohort flow
# --------------------------------------------------------------------------------------------


def eligible_step(flow: dict) -> dict:
    """The cohort flow's last filter step (the eligible rows of protocol section 3.3)."""
    steps = [s for s in flow["steps"] if s["step"].startswith(ELIGIBLE_STEP)]
    if len(steps) != 1:
        raise ValueError(f"Expected one cohort-flow step starting with {ELIGIBLE_STEP!r}")
    return steps[0]


def flow_horizon(flow: dict, days: int) -> dict:
    """The cohort flow's counts for one label horizon."""
    horizon = next((h for h in flow["horizons"] if h["horizon_days"] == days), None)
    if horizon is None:
        raise ValueError(f"The cohort flow has no {days}-day horizon")
    return horizon


def count_checks(counts: dict, flow: dict, window_days: int = 30) -> dict:
    """The harness counts against the Training cohort flow (exact equality)."""
    step = eligible_step(flow)
    horizon = flow_horizon(flow, window_days)
    activations = flow["first_activations"]
    pairs = {
        "rows": (counts["rows"], step["rows"]),
        "accounts_with_rows": (counts["accounts_with_rows"], step["accounts"]),
        "weeks": (counts["weeks"], flow["workload"]["all"]["cutoffs"]),
        "rows_complete_30d": (counts["rows_complete_30d"], horizon["rows"]),
        "accounts_complete_30d": (counts["accounts_complete_30d"], horizon["accounts"]),
        "positive_rows_30d": (counts["positive_rows_30d"], horizon["positive_rows"]),
        "positive_accounts_30d": (counts["positive_accounts_30d"], horizon["positive_accounts"]),
        "first_activations": (
            counts["first_activations"],
            activations["accounts_with_first_activation"],
        ),
        "catchable_a": (
            counts["catchable_a"],
            activations["catchable_with_complete_30d_followup_row"],
        ),
    }
    return {name: check(value, expected, 0) for name, (value, expected) in pairs.items()}


# --------------------------------------------------------------------------------------------
# 2. Catchable sets against the snapshot's own lead column
# --------------------------------------------------------------------------------------------


def cohort_cross_check(data: EvalData, snapshot_rows: pd.DataFrame) -> dict:
    """The harness's A and B case sets against `catchable_cases` on the snapshot's columns.

    The harness derives leads from the activation table; `snapshot_rows` holds `player_id`,
    `days_to_first_se`, and `followup_complete_30d` as written by the snapshot builder.
    """
    cases = catchable_cases(
        snapshot_rows.assign(player_id=snapshot_rows["player_id"].astype(str)),
        window_days=data.config.window_days,
        min_lead_days=data.config.min_lead_days,
    )
    has_a = set(data.account_ids[np.unique(data.row_account[data.counted_a])])
    has_b = set(data.account_ids[np.unique(data.row_account[data.counted_b])])
    return {
        "cohort_catchable_a": len(cases),
        "cohort_catchable_b": int(cases["catchable_b"].sum()),
        "checks": {
            "same_a_set": {"passed": set(cases.index) == has_a},
            "same_b_set": {"passed": set(cases.index[cases["catchable_b"]]) == has_b},
        },
    }


# --------------------------------------------------------------------------------------------
# 3. Random ranking
# --------------------------------------------------------------------------------------------


def positive_share(data: EvalData) -> float:
    """Positive share of the rows with complete 30-day follow-up."""
    return float((data.label == 1).sum() / data.complete.sum())


def counted_cutoffs(data: EvalData, counted: np.ndarray) -> np.ndarray:
    """Number of counted cutoffs per case (cases only)."""
    k = np.bincount(data.row_account[counted], minlength=data.n_accounts)
    return k[k > 0]


def random_analytic(data: EvalData, capacity: float) -> dict:
    """Expected metrics of random ranking.

    A case with `k` counted cutoffs is caught with probability `1 - (1 - p)^k`.
    """
    a = 1 - (1 - capacity) ** counted_cutoffs(data, data.counted_a)
    b = 1 - (1 - capacity) ** counted_cutoffs(data, data.counted_b)
    return {
        "A_analytic": float(a.mean()),
        "B_analytic": float(b.mean()),
        "recall_all_analytic": float(a.sum() / data.account_se.sum()),
        "precision_analytic": positive_share(data),
        "mean_flag_prob_pos_analytic": capacity,
    }


def random_checks(data: EvalData, keys: list[str]) -> dict:
    """Random ranking against its analytic values."""
    result = evaluate(data, np.zeros(data.n_rows), "random")
    share = positive_share(data)

    analytic, checks = {}, {}
    for p in data.config.capacities:
        lab = capacity_label(p)
        analytic[lab] = random_analytic(data, p)
        checks[lab] = {
            m: check(estimate(result, f"{lab}/{m}"), analytic[lab][f"{m}_analytic"])
            for m in ("A", "B", "recall_all", "precision", "mean_flag_prob_pos")
        }
    checks["roc_auc"] = check(estimate(result, "roc_auc"), 0.5)
    checks["nc_auc"] = check(estimate(result, "nc_auc"), 0.5)
    checks["pr_auc"] = check(estimate(result, "pr_auc"), share)

    by_k = np.unique(counted_cutoffs(data, data.counted_a), return_counts=True)
    return {
        "metrics": estimates(result, keys, data.config.confidence),
        "analytic": analytic,
        "positive_share_complete_rows": share,
        "cases_by_counted_cutoffs_a": {str(k): int(v) for k, v in zip(*by_k, strict=True)},
        "checks": checks,
    }


# --------------------------------------------------------------------------------------------
# 4. Oracle-like scores
# --------------------------------------------------------------------------------------------


def queue_ceiling(data: EvalData, capacity: float) -> tuple[float, int]:
    """The largest mean flag probability at positive rows, and the queues over capacity.

    A queue of `n` rows flags `p n` rows in expectation (rounded as in `flag_probabilities`),
    so at most `min(positives, p n)` of its positives.
    """
    n_queues = data.queue.max() + 1
    positives = np.bincount(data.queue[data.label == 1], minlength=n_queues)
    flagged = np.round(capacity * np.bincount(data.queue, minlength=n_queues), CAPACITY_DECIMALS)
    ceiling = float(np.minimum(positives, flagged).sum() / positives.sum())
    return ceiling, int((positives > flagged).sum())


def oracle_checks(data: EvalData, keys: list[str]) -> tuple[dict, dict]:
    """The label oracle and the SE-cohort indicator against their maxima."""
    label_oracle = evaluate(data, np.nan_to_num(data.label, nan=0.0), "label_oracle")
    cohort = evaluate(data, data.account_se[data.row_account].astype(float), "se_cohort_indicator")
    # Recall over all first activations can reach at most the catchable share.
    recall_ceiling = np.unique(data.row_account[data.counted_a]).size / data.account_se.sum()

    over_capacity, checks = {}, {}
    for p in data.config.capacities:
        lab = capacity_label(p)
        ceiling, over = queue_ceiling(data, p)
        over_capacity[lab] = over
        flag_prob = estimate(label_oracle, f"{lab}/mean_flag_prob_pos")
        checks[lab] = {"mean_flag_prob_pos": check(flag_prob, ceiling)}
        # With a queue over capacity, the maxima of A and B depend on the cases' cutoffs.
        if over == 0:
            for m in ("A", "B"):
                checks[lab][m] = check(estimate(label_oracle, f"{lab}/{m}"), 1.0)
            recall = estimate(label_oracle, f"{lab}/recall_all")
            checks[lab]["recall_all"] = check(recall, recall_ceiling)
    checks["roc_auc"] = check(estimate(label_oracle, "roc_auc"), 1.0)
    checks["pr_auc"] = check(estimate(label_oracle, "pr_auc"), 1.0)

    confidence = data.config.confidence
    oracle_section = {
        "metrics": estimates(label_oracle, keys, confidence),
        "queues_with_more_positives_than_capacity": over_capacity,
        "not_checked": [
            f"{lab}/{m}"
            for lab, over in over_capacity.items()
            if over
            for m in ("A", "B", "recall_all")
        ],
        "checks": checks,
    }
    cohort_section = {
        "metrics": estimates(cohort, keys, confidence),
        "checks": {"nc_auc": check(estimate(cohort, "nc_auc"), 1.0)},
    }
    return oracle_section, cohort_section


# --------------------------------------------------------------------------------------------
# 5. Paired comparison of noise scores
# --------------------------------------------------------------------------------------------


def noise_comparison(data: EvalData) -> dict:
    """Endpoint A at the smallest capacity for label-free noise scores, on paired resamples."""
    rng = np.random.default_rng(NOISE_SEED)
    noise = {f"noise{i}": rng.normal(size=data.n_rows) for i in range(N_NOISE)}
    comparison = compare(data, noise)
    payload = comparison.to_dict()

    capacity = min(data.config.capacities)
    key = f"{capacity_label(capacity)}/A"
    first_pair = " - ".join(comparison.pairs[0])
    return {
        "seed": NOISE_SEED,
        "methods": len(noise),
        "pairs": len(comparison.pairs),
        "capacity": capacity,
        "A": {k: v["metrics"][key] for k, v in payload["methods"].items()},
        "first_pair": first_pair,
        "first_pair_A_difference": payload["differences"][first_pair][key],
    }


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def passed_text(passed: bool) -> str:
    return "passed" if passed else "**failed**"


def counted_cutoff_bins(by_k: dict[str, int], top: int = 4) -> list[tuple[str, int]]:
    """Cases by number of counted cutoffs, with `top` or more pooled into one bin."""
    bins: dict[str, int] = {}
    for k, n in sorted(by_k.items(), key=lambda kv: int(kv[0])):
        label = f"{top} or more" if int(k) >= top else k
        bins[label] = bins.get(label, 0) + n
    return list(bins.items())


def render_header(md: Markdown, out: dict) -> None:
    prov, cfg = out["data_provenance"], out["eval_config"]
    if out["passed"]:
        result = f"all {out['n_checks']} checks passed."
    else:
        result = (
            f"not all {out['n_checks']} checks passed. Failed: {', '.join(out['failed_checks'])}."
        )

    md.heading("Evaluation harness checks on Training", 1)
    md.paragraph(
        "**Status:** generated by `ante/reports/harness_checks.py` on ",
        f"{out['generated_utc'][:10]}. ",
        "These are checks of the evaluation harness (`ante/evaluation.py`), not results of any ",
        "method. The oracle-like scores in section 3 use Training labels on purpose, to check ",
        "that the metrics reach their maxima. Validation and Internal Test are not read.",
    )
    md.bullets(
        [
            code_bullet(out["code"]),
            (
                f"**Inputs:** Training snapshot sha256 {short_digest(prov['snapshot_sha256'])}. "
                "The Training outcomes (`SHA256SUMS` sha256 "
                f"{short_digest(prov['outcomes_sha256sums_sha256'])}) and Common sessions "
                f"({short_digest(prov.get('common_sha256sums_sha256'))}) are verified against "
                "their checksums before use."
            ),
            (
                f"**Configuration:** {queue_text(out['queues'])}, {cfg['n_boot']:,} resamples, "
                f"seed {cfg['seed']}, {100 * cfg['confidence']:g}% BCa intervals. Checks pass "
                f"within {out['tolerance']:g}, and counts must match exactly."
            ),
            f"**Result:** {result}",
        ]
    )


COUNT_LABELS = {
    "rows": "Eligible rows",
    "accounts_with_rows": "Accounts with an eligible row",
    "weeks": "Weekly cutoffs with rows",
    "rows_complete_30d": "Rows with complete 30-day follow-up",
    "accounts_complete_30d": "Accounts with such a row",
    "positive_rows_30d": "Positive rows, 30 days",
    "positive_accounts_30d": "Accounts with a positive row",
    "first_activations": "First activations",
    "catchable_a": "Catchable, A",
}


def count_texts(counts: dict) -> dict[str, str]:
    """Each count as text, with the cases and the follow-up rows suppressed as groups."""
    texts = {k: count_text(v) for k, v in counts.items() if isinstance(v, int)}
    texts.update(case_counts(counts))
    texts["rows_complete_30d"] = follow_up_counts(counts)["complete"]
    return texts


def count_table(out: dict) -> pd.DataFrame:
    """Each harness count next to the cohort flow's, with small cells suppressed."""
    counts, checks = out["counts"], out["count_checks"]
    flow = {**counts, **{k: chk["expected"] for k, chk in checks.items()}}
    flow["not_catchable"] = flow["first_activations"] - flow["catchable_a"]
    harness_text, flow_text = count_texts(counts), count_texts(flow)
    rows = [
        [text, harness_text[k], flow_text[k], passed_text(checks[k]["passed"])]
        for k, text in COUNT_LABELS.items()
    ]
    return pd.DataFrame(rows, columns=["Quantity", "Harness", "Cohort flow", "Check"])


def render_counts(md: Markdown, out: dict) -> None:
    c, cross = out["counts"], out["cohort_cross_check"]
    same = all_passed(cross["checks"])
    md.heading("1. Counts (protocol sections 3.3 and 3.5)")
    md.paragraph(
        "The harness builds its rows and cases from the snapshot table and the activation table. ",
        "Each count must equal the Training cohort flow written by `ante.snapshots`.",
    )
    md.table(count_table(out), "lrrl")

    match = "are the same as" if same else "**differ from**"
    md.bullets(
        [
            (
                f"Catchable 7 days ahead (B): {count_text(c['catchable_b'])}. Not catchable: "
                f"{case_counts(c)['not_catchable']}. The bootstrap universe (accounts with an "
                "eligible row or a first activation) has "
                f"{count_text(c['accounts_bootstrap_universe'])} "
                f"accounts in {c['strata']} strata, and the rows form {c['queues']:,} queues."
            ),
            (
                f"The A and B case sets {match} the ones `ante.cohort.catchable_cases` derives "
                "from the snapshot's own `days_to_first_se` and follow-up columns."
            ),
        ]
    )


def render_subsets(md: Markdown, out: dict) -> None:
    subsets = out["counts"]["subsets"]
    names = {"s2026": "2026-only (cutoffs from 2026-01-05)"}
    for band in out["eval_config"]["tenure_bands"]:
        names[f"tenure_{band['label']}"] = tenure_band_text(band)

    md.heading("Sensitivity subsets (protocol section 8.2)", 3)
    rows = [
        [
            text,
            f"{subsets[k]['rows']:,}",
            count_text(subsets[k]["cases_a"]),
            count_text(subsets[k]["cases_b"]),
        ]
        for k, text in names.items()
        if k in subsets
    ]
    md.table(pd.DataFrame(rows, columns=["Subset", "Rows", "A cases", "B cases"]), "lrrr")
    md.paragraph(
        "A case whose counted cutoffs fall in more than one tenure band counts in each of them, ",
        "so the band counts can add up to more than the A cases.",
    )


def render_negative_control(md: Markdown, out: dict) -> None:
    c = out["counts"]
    cases, controls = c["nc_future_se_accounts"], c["nc_never_se_accounts"]
    md.heading("Negative-control population (protocol section 8.1)", 3)
    md.bullets(
        [
            (
                "Future-SE rows more than 90 days before the first activation: "
                f"{count_text(c['nc_future_se_rows'], cases)} rows from {count_text(cases)} "
                "accounts."
            ),
            (
                f"Never-SE rows: {count_text(c['nc_never_se_rows'], controls)} rows from "
                f"{count_text(controls)} accounts."
            ),
            f"Pairs within one queue: {count_text(c['nc_pairs'], min(cases, controls))}.",
        ]
    )


def random_table(r: dict, capacities: list[float]) -> pd.DataFrame:
    """Each random-ranking metric per capacity: the harness value, the analytic one, the check."""
    metrics = {
        "A": "A",
        "B": "B",
        "recall_all": "Recall over all first activations",
        "precision": "Precision at capacity",
        "mean_flag_prob_pos": "Mean flag probability, positive rows",
    }
    header = ["Metric"]
    for p in capacities:
        cap = capacity_text(p)
        header += [f"{cap}: harness [95% BCa]", f"{cap}: analytic", f"{cap}: check"]
    rows = []
    for m, text in metrics.items():
        row = [text]
        for p in capacities:
            lab = capacity_label(p)
            chk = r["checks"][lab][m]
            row += [fmt_ci(r["metrics"].get(f"{lab}/{m}"), 4), fmt_number(chk["expected"], 4)]
            row.append(passed_text(chk["passed"]))
        rows.append(row)
    return pd.DataFrame(rows, columns=header)


def render_random(md: Markdown, out: dict) -> None:
    r = out["random"]
    bins = counted_cutoff_bins(r["cases_by_counted_cutoffs_a"])
    # The bins add up to the published A cases, so a small bin hides a complement with it.
    shown = suppress(pd.Series(dict(bins)), total_known=True, disjoint=True)
    split = ", ".join(f"{shown[label]} with {label}" for label, _ in bins)

    md.heading("2. Random ranking (all scores tied)")
    md.paragraph(
        "Every row is flagged with probability `p`, so a case with `k` counted cutoffs is caught ",
        "with probability `1 - (1 - p)^k`, and A is the mean of that over the cases, not `p`. ",
        f"By number of counted cutoffs, the A cases split into {split}.",
    )
    capacities = out["eval_config"]["capacities"]
    table = random_table(r, capacities)
    md.table(table, "l" + "lrl" * len(capacities))
    md.paragraph(
        f"ROC-AUC is {fmt_number(r['checks']['roc_auc']['value'], 4)} and the negative-control ",
        f"AUC is {fmt_number(r['checks']['nc_auc']['value'], 4)} (both should be 0.5). PR-AUC is ",
        f"{fmt_number(r['checks']['pr_auc']['value'], 4)}, the positive share of rows with ",
        f"complete 30-day follow-up ({fmt_number(r['positive_share_complete_rows'], 4)}).",
    )


def oracle_cell(oracle: dict, lab: str, metric: str) -> str:
    """One label-oracle cell: the value with its check, or the value marked not checked."""
    chk = oracle["checks"][lab]
    if metric not in chk:
        return f"{fmt_number(oracle['metrics'][f'{lab}/{metric}']['estimate'], 4)} (not checked)"
    return f"{fmt_number(chk[metric]['value'], 4)} ({passed_text(chk[metric]['passed'])})"


def oracle_table(oracle: dict, capacities: list[float]) -> pd.DataFrame:
    rows = []
    for p in capacities:
        lab = capacity_label(p)
        over = oracle["queues_with_more_positives_than_capacity"][lab]
        cells = [
            oracle_cell(oracle, lab, m) for m in ("mean_flag_prob_pos", "A", "B", "recall_all")
        ]
        rows.append([capacity_text(p), str(over), *cells])
    header = [
        "Capacity",
        "Queues over capacity",
        "Mean flag probability, positive rows",
        "A",
        "B",
        "Recall over all first activations",
    ]
    return pd.DataFrame(rows, columns=header)


def render_oracle(md: Markdown, out: dict) -> None:
    o, se = out["label_oracle"], out["se_cohort_indicator"]
    capacities = out["eval_config"]["capacities"]
    low, high = min(capacities), max(capacities)
    se_a = {
        p: fmt_number(se["metrics"][f"{capacity_label(p)}/A"]["estimate"]) for p in (low, high)
    }
    se_nc = se["checks"]["nc_auc"]

    md.heading("3. Oracle-like scores (harness checks only)")
    md.paragraph(
        "**Label oracle** (score = the 30-day label, unknown set to 0). A queue can flag at most ",
        "`p n` rows, so the mean flag probability at positive rows can reach at most ",
        "`sum over queues of min(positives, p n) / positives`. Where no queue holds more ",
        "positives than it can flag, A, B, and the mean flag probability must be 1, and recall ",
        "over all first activations must equal the catchable share.",
    )
    md.table(oracle_table(o, capacities), "lrllll")
    md.paragraph(
        f"ROC-AUC is {fmt_number(o['checks']['roc_auc']['value'], 4)} and PR-AUC is ",
        f"{fmt_number(o['checks']['pr_auc']['value'], 4)} (both should be 1).",
    )
    md.paragraph(
        "**SE-cohort indicator** (score = 1 for every account with a first activation in the ",
        f"partition). Its negative-control AUC is {fmt_number(se_nc['value'], 4)} ",
        f"({passed_text(se_nc['passed'])}), as it must be for a score that only recognizes the ",
        f"sampled cohort. The same score gets A = {se_a[low]} at {capacity_text(low)} and ",
        f"{se_a[high]} at {capacity_text(high)}, with a ROC-AUC of ",
        f"{fmt_number(se['metrics']['roc_auc']['estimate'])}. That is how much of each endpoint ",
        "a pure cohort recognizer collects on this case-control sample, which is why the ",
        "negative control and the 2026-only window are reported for every method.",
    )


def render_noise(md: Markdown, out: dict) -> None:
    n = out["noise_comparison"]
    values = [v["estimate"] for v in n["A"].values()]
    md.heading("4. Paired comparison of noise scores")
    md.paragraph(
        f"{n['methods']} label-free noise scores (seed {n['seed']}) were evaluated on the same ",
        f"resamples, giving {n['pairs']} paired differences. Their A at ",
        f"{capacity_text(n['capacity'])} ranges from {fmt_number(min(values))} to ",
        f"{fmt_number(max(values))}, around the random-ranking value, and the ",
        f"`{n['first_pair']}` difference is {fmt_ci(n['first_pair_A_difference'])}.",
    )


def render_notes(md: Markdown) -> None:
    md.heading("5. How the harness reports two metrics")
    md.bullets(
        [
            (
                "**Lead-time curve.** The curve is a step function with steps at the cases' "
                "exact leads. It is reported at every whole day from 0 to 30, which evaluates "
                "the step function exactly at those points. The steps themselves are not "
                "published, because they reveal individual cases' activation times."
            ),
            (
                "**Median lead time.** The largest whole day `L` with `R(L) >= R(0) / 2`. The "
                "curve is non-increasing, so this is the exact median of protocol section 6 "
                "rounded down to a whole day, for the estimate and for every resample."
            ),
        ]
    )


def render(out: dict) -> str:
    """The Markdown report of a harness-checks payload (aggregates only)."""
    md = Markdown()
    render_header(md, out)
    render_counts(md, out)
    render_subsets(md, out)
    render_negative_control(md, out)
    render_random(md, out)
    render_oracle(md, out)
    render_noise(md, out)
    render_notes(md)
    return md.text()


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def run_checks(data: EvalData, flow: dict, snapshot_rows: pd.DataFrame) -> dict:
    """Every check and its section of the results (unflagged sections included)."""
    keys = metric_keys(data.config)
    counts = data.counts()
    random = random_checks(data, keys)
    label_oracle, se_cohort = oracle_checks(data, keys)
    return {
        "counts": counts,
        "count_checks": count_checks(counts, flow, data.config.window_days),
        "cohort_cross_check": cohort_cross_check(data, snapshot_rows),
        "random": random,
        "label_oracle": label_oracle,
        "se_cohort_indicator": se_cohort,
        "noise_comparison": noise_comparison(data),
    }


def build_payload(results: dict, data: EvalData, queues: dict, generated_utc: str) -> dict:
    """The JSON payload of the report: every result, its pass flags, and provenance."""
    sections = {
        "counts": results["count_checks"],
        "cohort_cross_check": results["cohort_cross_check"]["checks"],
        "random": results["random"]["checks"],
        "label_oracle": results["label_oracle"]["checks"],
        "se_cohort_indicator": results["se_cohort_indicator"]["checks"],
    }
    failed = failed_names(sections)
    return jsonable(
        {
            "schema": "ante.harness_checks/v1",
            "generated_utc": generated_utc,
            "note": "Harness checks on Training. Oracle scores use labels: not method results.",
            "passed": not failed,
            "passed_by_section": {name: all_passed(c) for name, c in sections.items()},
            "n_checks": len(failed_names(sections, all_checks=True)),
            "failed_checks": failed,
            "tolerance": TOLERANCE,
            "code": provenance(CODE_FILES, PACKAGES),
            "queues": queues,
            "eval_config": data.config.to_dict(),
            "data_provenance": data.provenance,
            **results,
        }
    )


@app.command()
def main(
    snapshots: Annotated[Path, typer.Option(help="Training snapshot table")] = (
        PROCESSED_DATA_DIR / "snapshots_train_r7d.parquet"
    ),
    cohort_flow: Annotated[Path, typer.Option(help="Training cohort flow (JSON)")] = (
        PROCESSED_DATA_DIR / "cohort_flow_train_r7d.json"
    ),
    project_map: Annotated[
        Path, typer.Option(help="player_id -> net_id mapping (CSV or Parquet)")
    ] = PROJECT_MAP_FILE,
    pooled: Annotated[
        bool, typer.Option(help="Use one pooled queue per week instead of project-week queues")
    ] = False,
    report: Annotated[Path, typer.Option(help="Markdown report to write")] = (
        REPORTS_DIR / "harness-checks.md"
    ),
    output: Annotated[Path, typer.Option(help="JSON output (mode 600)")] = (
        PROCESSED_DATA_DIR / "harness_checks_train.json"
    ),
    n_boot: Annotated[int, typer.Option(help="Bootstrap resamples")] = N_BOOT,
) -> None:
    """Run the harness checks on Training, write the report, and exit 1 if any check fails."""
    started = pd.Timestamp.now(tz="UTC").isoformat()
    project, queues = project_queues(project_map, pooled)
    config = EvalConfig(n_boot=n_boot)
    data = load_eval_data("train", snapshot_path=snapshots, project=project, config=config)
    flow = json.loads(cohort_flow.read_text())
    lead_columns = ["player_id", "days_to_first_se", "followup_complete_30d"]
    snapshot_rows = pq.read_table(snapshots, columns=lead_columns).to_pandas()

    results = run_checks(data, flow, snapshot_rows)
    out = build_payload(results, data, queues, started)
    out["cohort_flow_sha256"] = sha256_file(cohort_flow)
    write_private_json(output, out)
    write_public_text(report, render(out))
    logger.info(f"Wrote {report} and {output}")

    for name, ok in out["passed_by_section"].items():
        logger.info(f"{name}: {'passed' if ok else 'FAILED'}")
    if not out["passed"]:
        logger.error(
            f"{len(out['failed_checks'])} checks failed: {', '.join(out['failed_checks'])}"
        )
        raise typer.Exit(code=1)
    logger.success("All harness checks passed")


if __name__ == "__main__":
    app()
