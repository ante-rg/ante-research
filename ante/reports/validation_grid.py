"""Render the Validation grid report from the payload of `ante/modeling/train.py`.

The payload holds aggregates and provenance only. Every count goes through `ante.disclosure`,
and a metric over fewer than `K_MIN` cases is suppressed.
"""

from __future__ import annotations

import pandas as pd

from ante.disclosure import K_MIN, count_text
from ante.evaluation import capacity_label
from ante.reports.common import Markdown, pct, short_digest, text_table
from ante.reports.evaluation_common import (
    capacity_text,
    case_counts,
    code_bullet,
    fmt_ci,
    fmt_number,
    queue_text,
    tenure_band_text,
)

LABELS = {"lgbm": "LightGBM", "logreg": "Logistic regression"}
CHOSEN_ORDER = ("lgbm", "logreg")
GRID_KEYS = ("p05/A", "p05/B", "p20/A", "p20/B", "pr_auc", "roc_auc", "nc_auc")
GRID_HEADER = ["Setting", "A 5%", "B 5%", "A 20%", "B 20%", "PR-AUC", "ROC-AUC", "NC AUC"]

# (row text, metric key under the capacity, subset whose case count guards the row).
CAPACITY_ROWS = (
    ("A", "A", None),
    ("B", "B", None),
    ("Recall, all first activations", "recall_all", None),
    ("Precision at capacity", "precision", None),
    ("Mean flag probability, positive rows", "mean_flag_prob_pos", None),
    ("Recall at lead 7 days", "curve/7d", None),
    ("Recall at lead 14 days", "curve/14d", None),
    ("Median lead (days)", "median_lead_days", None),
    ("2026-only A", "s2026/A", ("s2026", "cases_a")),
    ("2026-only B", "s2026/B", ("s2026", "cases_b")),
)
CAPACITY_FREE_ROWS = (
    ("PR-AUC", "pr_auc"),
    ("ROC-AUC", "roc_auc"),
    ("Negative-control AUC", "nc_auc"),
)


def check_text(passed: bool) -> str:
    """A check's outcome, with a failure in capitals so that it stands out."""
    return "yes" if passed else "NO"


def chosen_metrics(payload: dict) -> dict[str, dict]:
    """The Validation metric summaries of each family's chosen setting."""
    return {
        family: payload["grid"][payload["selection"][family]["chosen"]]["metrics"]
        for family in CHOSEN_ORDER
    }


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------


def grid_table(payload: dict, family: str) -> pd.DataFrame:
    """Every grid point of one family at its Validation point estimates."""
    chosen = payload["selection"][family]["chosen"]
    if family == "lgbm":
        seeds = "/".join(str(s) for s in payload["config"]["run_grid"]["seeds"])
        extra = [f"Best iterations ({seeds})", "Fit s"]
    else:
        extra = ["Iterations", "Converged", "Fit s"]

    rows = []
    for mid, entry in payload["grid"].items():
        if entry["family"] != family:
            continue
        params = entry["params"]
        if family == "lgbm":
            name = (
                f"leaves {params['num_leaves']}, lr {params['learning_rate']:g}, "
                f"mcs {params['min_child_samples']}"
            )
            fit = ["/".join(str(i) for i in entry["best_iterations"])]
        else:
            name = f"C = {params['C']:g}"
            fit = [str(entry["fit"]["n_iter"]), "yes" if entry["fit"]["converged"] else "no"]
        if mid == chosen:
            name = f"**{name} (chosen)**"
        metrics = [fmt_number(entry["metrics"][key]["estimate"]) for key in GRID_KEYS]
        rows.append([name, *metrics, *fit, f"{entry['fit_seconds']:.0f}"])
    return text_table(GRID_HEADER + extra, rows)


def capacity_rows(payload: dict) -> list[tuple[str, str, tuple[str, str] | None]]:
    """The rows of a capacity table: the fixed rows, then A and B within each tenure band."""
    rows = list(CAPACITY_ROWS)
    for band in payload["config"]["evaluation"]["tenure_bands"]:
        subset = f"tenure_{band['label']}"
        for ep in ("A", "B"):
            text = f"{tenure_band_text(band)}, {ep}"
            rows.append((text, f"{subset}/{ep}", (subset, f"cases_{ep.lower()}")))
    return rows


def capacity_table(
    payload: dict, capacity: float, methods: dict[str, dict], subsets: dict[str, dict]
) -> pd.DataFrame:
    """Every capacity metric of `methods` (metrics by column name), as `estimate [interval]`.

    `subsets` holds the case counts of the sensitivity subsets.
    """
    label = capacity_label(capacity)

    rows = []
    for text, key, subset in capacity_rows(payload):
        # A metric over fewer than K_MIN cases would describe those few accounts.
        if subset is not None and subsets[subset[0]][subset[1]] < K_MIN:
            cells = [f"suppressed (<{K_MIN} cases)"] * len(methods)
        else:
            digits = 1 if key == "median_lead_days" else 3
            cells = [fmt_ci(m.get(f"{label}/{key}"), digits) for m in methods.values()]
        rows.append([text, *cells])
    return text_table(["Metric", *methods], rows)


def capacity_free_table(methods: dict[str, dict]) -> pd.DataFrame:
    """The metrics that don't depend on a capacity, for `methods` as in `capacity_table`."""
    rows = [
        [text, *(fmt_ci(m[key]) for m in methods.values())] for text, key in CAPACITY_FREE_ROWS
    ]
    return text_table(["Metric", *methods], rows)


def gain_table(payload: dict) -> pd.DataFrame:
    """The chosen LightGBM's split-gain shares, per seed and pooled over the seeds."""
    lgbm = payload["history_length"]["lgbm"]
    seeds = payload["config"]["run_grid"]["seeds"]
    named = [(f"Seed {s}", g) for s, g in zip(seeds, lgbm["per_seed"])]
    named.append(("Pooled (gain summed over seeds)", lgbm["pooled"]))
    rows = [
        [name, pct(g["chg_few_ref"]), pct(g["chg"]), pct(g["combined"]), f"{g['features_used']:,}"]
        for name, g in named
    ]
    return text_table(["Model", "`chg_few_ref`", "`chg`", "Combined", "Features used"], rows)


def coefficient_table(payload: dict) -> pd.DataFrame:
    """The chosen logistic regression's shares of summed absolute standardized coefficients."""
    logreg = payload["history_length"]["logreg"]
    rows = [
        [text, pct(v["chg_few_ref"]), pct(v["chg"]), pct(v["combined"]), pct(v["all"])]
        for text, v in (("Values", logreg["value"]), ("Missing indicators", logreg["indicator"]))
    ]
    combined = pct(logreg["chg_and_chg_few_ref_values_and_indicators"])
    rows.append(["Values and indicators", "", "", combined, "100.0%"])
    return text_table(["Columns", "`chg_few_ref`", "`chg`", "Combined", "All of this kind"], rows)


# --------------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------------


def render_header(md: Markdown, payload: dict) -> None:
    cfg = payload["config"]
    artifacts = payload["artifacts"]
    smoke = " - SMOKE RUN, not a result" if cfg["smoke"] else ""
    md.heading("Validation grid: logistic regression and LightGBM on F0+F1", 1)
    md.paragraph(
        f"**Status:** generated {payload['generated_utc'][:10]} by `ante/modeling/train.py` ",
        f"(run `{cfg['run_id']}`){smoke}. Validation selects only what ",
        "the registration documents say it selects: the setting within each family. Section 4 ",
        "is descriptive. Internal Test was scored label-free and is not evaluated here.",
    )
    snapshots = ", ".join(f"{p} {short_digest(s['sha256'])}" for p, s in cfg["snapshots"].items())
    md.bullets(
        [
            "**Registration:** "
            + ", ".join(
                f"[`{doc['file']}`](../{doc['file']}) (sha256 {short_digest(doc['sha256'])})"
                for doc in cfg["method_docs"].values()
            )
            + ".",
            (
                f"**Outputs:** `{artifacts['run_dir']}/` (models, kept columns, `config.json`, "
                "scores, and `manifest.json` with the SHA-256 of every file; mode 700 and 600), and "
                f"`{artifacts['json_file']}` (mode 600)."
            ),
            f"**Snapshots (sha256):** {snapshots}.",
            f"**Manifest sha256:** {short_digest(artifacts['manifest_sha256'])}.",
            (
                f"**Queues:** {queue_text(cfg['queues'])}. **Bootstrap:** "
                f"{cfg['evaluation']['n_boot']:,} account resamples, seed "
                f"{cfg['evaluation']['seed']}, 95% BCa."
            ),
        ]
    )


def render_setup(md: Markdown, payload: dict) -> None:
    cfg = payload["config"]
    fit, es, pruning = cfg["fit_rows"], cfg["early_stopping_rows"], cfg["pruning"]
    run, registered = cfg["run_grid"], cfg["registered"]
    fixed, logreg = registered["lgbm"]["fixed"], registered["logreg"]
    counts = payload["validation_counts"]
    sklearn = cfg["provenance"]["packages"].get("scikit-learn")
    md.heading("1. Setup")
    md.bullets(
        [
            (
                f"**Fit rows:** {count_text(fit['n'], fit['accounts'])} Training rows with "
                f"complete 30-day follow-up ({count_text(fit['positives'], fit['positive_accounts'])} "
                "positive), label `y_30`, unweighted."
            ),
            (
                f"**Inputs:** the {pruning['candidates']:,} registered `feat__` columns passed "
                "the column guard (the registered list and forbidden-name patterns, protocol "
                "section 4)."
            ),
            (
                f"**Column pruning, fit on the fit rows:** {pruning['dropped_all_null']} all-null, "
                f"{pruning['dropped_constant']} constant (null counted as a value), and "
                f"{pruning['dropped_duplicate']} exact duplicates of an earlier column dropped; "
                f"**{pruning['kept']:,} kept** (list sha256 {short_digest(pruning['kept_sha256'])})."
            ),
            (
                f"**Early stopping (LightGBM):** log loss on the {count_text(es['n'], es['accounts'])} "
                f"Validation rows with a 30-day label, patience {run['patience']}, up to "
                f"{run['max_trees']:,} trees. Seeds {', '.join(map(str, run['seeds']))}, "
                f"`deterministic={fixed['deterministic']}`, "
                f"`force_row_wise={fixed['force_row_wise']}`, {run['num_threads']} threads, "
                f"`feature_fraction` {fixed['feature_fraction']}, other settings at the "
                "LightGBM default."
            ),
            (
                "**Logistic regression:** median imputation with missing-value indicators, then "
                f"standardization, then L2 with solver `{logreg['solver']}`, `max_iter` "
                f"{run['lr_max_iter']:,}, `tol` {logreg['tol']:g}. scikit-learn {sklearn} "
                "deprecates `C`, so the pipeline sets `alpha = 1 / C`."
            ),
            (
                "**Matrices:** both models are fit on float32 copies of the kept columns. "
                "Pruning judges the columns on their float64 values."
            ),
            (
                "**Validation population:** "
                f"{count_text(counts['rows'], counts['accounts_with_rows'])} eligible rows from "
                f"{count_text(counts['accounts_with_rows'])} accounts (all scored, rows without a "
                f"label included), {case_counts(counts)['catchable_a']} catchable A cases and "
                f"{count_text(counts['catchable_b'])} B cases."
            ),
        ]
    )


def render_grid(md: Markdown, payload: dict) -> None:
    md.heading("2. Grid (Validation point estimates)")
    md.paragraph(
        "A and B are early recall at 5% and 20% capacity. NC AUC is the negative-control AUC. ",
        "LightGBM metrics use the mean of the seed probabilities. The LightGBM numbers are ",
        "doubly optimistic on Validation: Validation chose both the stopping iteration and ",
        "the setting.",
    )
    md.heading("Logistic regression", 3)
    md.table(grid_table(payload, "logreg"), "lrrrrrrrrrr")
    md.heading("LightGBM", 3)
    md.table(grid_table(payload, "lgbm"), "lrrrrrrrrr")


def trace_items(trace: list[dict]) -> str:
    """The selection steps, as nested bullets under the choice they led to."""
    lines = []
    for step in trace:
        tied = ", ".join(step["tied"])
        if step["metric"] == "simplicity":
            lines.append(f"  - {step['criterion']}: {tied}")
        else:
            lines.append(f"  - {step['criterion']}: best {step['best']:.6f}, held by {tied}")
    return "\n".join(lines)


def render_selection(md: Markdown, payload: dict) -> None:
    selection = payload["selection"]
    md.heading("3. Selection (registered rule)")
    md.paragraph(
        "Rule: highest Validation A at 20%, then A at 5%, then PR-AUC, then the simpler ",
        "setting (exact ties only).",
    )
    md.bullets(
        [
            f"**Logistic regression: {selection['logreg']['chosen']}**\n"
            + trace_items(selection["logreg"]["trace"]),
            f"**LightGBM: {selection['lgbm']['chosen']}**\n"
            + trace_items(selection["lgbm"]["trace"]),
        ]
    )


def render_chosen(md: Markdown, payload: dict) -> None:
    md.heading("4. Chosen models on Validation (descriptive)")
    methods = {LABELS[family]: m for family, m in chosen_metrics(payload).items()}
    subsets = payload["validation_counts"]["subsets"]
    for capacity in payload["config"]["evaluation"]["capacities"]:
        md.heading(f"{capacity_text(capacity)} capacity", 3)
        md.table(capacity_table(payload, capacity, methods, subsets), "lll")
    md.heading("Capacity-free metrics", 3)
    md.table(capacity_free_table(methods), "lll")


def render_history_length(md: Markdown, payload: dict) -> None:
    hl = payload["history_length"]
    kept, candidates = hl["kept_columns"], hl["candidate_columns"]
    md.heading("5. Reliance on the history-length inputs")
    md.paragraph(
        f"`chg_few_ref` columns: {kept['chg_few_ref']} kept of {candidates['chg_few_ref']}. ",
        f"`chg` columns (excluding `chg_few_ref`): {kept['chg']} kept of {candidates['chg']}.",
    )
    md.paragraph(
        f"**LightGBM ({hl['lgbm']['setting']}), share of total split gain** (at each seed's ",
        "best iteration):",
    )
    md.table(gain_table(payload), "lrrrr")
    md.paragraph(
        f"**Logistic regression ({hl['logreg']['setting']}), share of summed absolute ",
        "standardized coefficients:**",
    )
    md.table(coefficient_table(payload), "lrrrr")
    md.paragraph("**Top 20 inputs, LightGBM by pooled gain:**")
    md.raw("\n".join(f"{i}. `{n}`" for i, n in enumerate(hl["lgbm"]["top"], 1)))
    md.paragraph("**Top 20 inputs, logistic regression by absolute standardized coefficient:**")
    md.raw("\n".join(f"{i}. `{n}`" for i, n in enumerate(hl["logreg"]["top"], 1)))


def render_checks(md: Markdown, payload: dict) -> None:
    refit = payload["checks"]["lgbm_refit"]
    convergence = "; ".join(
        f"C = {e['params']['C']:g}: {e['fit']['n_iter']} iterations, "
        f"{len(e['fit']['convergence_warnings'])} convergence warnings"
        for e in payload["grid"].values()
        if e["family"] == "logreg"
    )
    md.heading("6. Checks")
    md.bullets(
        [
            (
                "The saved models of both chosen settings reload to identical Validation "
                "predictions (the run stops otherwise)."
            ),
            (
                f"Refitting the chosen LightGBM's seed {refit['seed']} on a fresh Dataset gives "
                f"identical predictions: {check_text(refit['equal'])} (same best iteration: "
                f"{check_text(refit['same_best_iteration'])})."
            ),
            f"Logistic regression convergence: {convergence}.",
        ]
    )


def render_resources(md: Markdown, payload: dict) -> None:
    res = payload["resources"]
    grid_minutes = (res["logreg_grid_seconds"] + res["lgbm_grid_seconds"]) / 60
    md.heading("7. Time and memory")
    md.bullets(
        [
            (
                f"Pruning pass: {res['pruning_seconds']:.0f} s. Logistic regression grid: "
                f"{res['logreg_grid_seconds']:.0f} s. LightGBM grid: "
                f"{res['lgbm_grid_seconds']:.0f} s (grid total {grid_minutes:.1f} min, including "
                "Validation scoring and evaluation of every grid point)."
            ),
            (
                f"Peak resident memory: {res['peak_rss_gb_before_grid']:.2f} GB before the grid, "
                f"{res['peak_rss_gb_after_grid']:.2f} GB after it, {res['peak_rss_gb_total']:.2f} "
                f"GB for the whole run ({res['cpu_count']} cores). Whole run: "
                f"{res['total_seconds'] / 60:.1f} min."
            ),
        ]
    )


def render_provenance(md: Markdown, payload: dict) -> None:
    cfg = payload["config"]
    packages = ", ".join(
        f"{k} {v}"
        for k, v in cfg["provenance"]["packages"].items()
        if k not in ("threadpools", "platform")
    )
    sidecars = ", ".join(
        f"{p} {short_digest(s['sidecar_sha256'])}" for p, s in cfg["snapshots"].items()
    )
    md.heading("8. Provenance")
    md.bullets(
        [
            code_bullet(cfg["provenance"]),
            f"Packages: {packages}.",
            (
                f"Seeds: LightGBM {', '.join(map(str, cfg['seeds']['lgbm']))}; bootstrap "
                f"{cfg['seeds']['bootstrap']}."
            ),
            f"Snapshot sidecars (sha256): {sidecars}.",
        ]
    )


def render(payload: dict) -> str:
    """The Markdown report of a JSON-safe `validation_grid.json` payload."""
    md = Markdown()
    render_header(md, payload)
    render_setup(md, payload)
    render_grid(md, payload)
    render_selection(md, payload)
    render_chosen(md, payload)
    render_history_length(md, payload)
    render_checks(md, payload)
    render_resources(md, payload)
    render_provenance(md, payload)
    return md.text()
