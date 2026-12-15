"""Render the report on the descriptive model variants.

The payload of `ante/modeling/train_variants.py` holds aggregates and provenance only. The metric
tables are those of the Validation grid report, which suppress small subsets.
"""

from __future__ import annotations

import pandas as pd

from ante.disclosure import count_text
from ante.modeling.variants import VARIANTS
from ante.reports.common import Markdown, pct, short_digest, text_table
from ante.reports.evaluation_common import (
    capacity_text,
    case_counts,
    code_bullet,
    fmt_ci,
    fmt_number,
    queue_text,
)
from ante.reports.validation_grid import (
    GRID_HEADER,
    GRID_KEYS,
    LABELS,
    capacity_free_table,
    capacity_table,
    check_text,
    grid_table,
)

MARKER_RULE = "marker_rule"
# (metric key, column name) of the difference tables.
DIFFERENCE_KEYS = (
    ("p05/A", "A 5%"),
    ("p05/B", "B 5%"),
    ("p20/A", "A 20%"),
    ("p20/B", "B 20%"),
    ("roc_auc", "ROC-AUC"),
    ("nc_auc", "NC AUC"),
)


def method_key(variant: str | None, family: str) -> str:
    """The comparison's name of a variant's model, or of the registered model (None)."""
    return f"{variant or 'registered'}/{family}"


def family_metrics(payload: dict, family: str) -> dict[str, dict]:
    """Metrics of one family's registered model and variants, and the marker rule, by label."""
    keys = {
        "Registered": method_key(None, family),
        **{v.label: method_key(v.key, family) for v in VARIANTS},
        "Marker rule": MARKER_RULE,
    }
    methods = payload["comparison"]["methods"]
    return {label: methods[key]["metrics"] for label, key in keys.items()}


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------


def headline_table(payload: dict) -> pd.DataFrame:
    """The setting and point estimates of every compared method."""
    cfg = payload["config"]

    # (row label, method, setting) of every method, the registered model first in each family.
    entries = []
    for family, label in LABELS.items():
        setting = cfg["core_run"]["chosen"][family]
        entries.append((f"{label}, registered", method_key(None, family), f"`{setting}`"))
        for variant in VARIANTS:
            setting = cfg["chosen"][variant.key][family]
            name = f"{label}, {variant.label}"
            entries.append((name, method_key(variant.key, family), f"`{setting}`"))
    entries.append(("Marker rule", MARKER_RULE, ""))

    rows = []
    for name, method, setting in entries:
        metrics = payload["comparison"]["methods"][method]["metrics"]
        rows.append([name, setting, *(fmt_number(metrics[k]["estimate"]) for k in GRID_KEYS)])
    return text_table(["Method", *GRID_HEADER], rows)


def difference_table(payload: dict, marker: bool) -> pd.DataFrame:
    """Each variant minus the marker rule, or minus the registered model of its kind."""
    rows = []
    for family, family_label in LABELS.items():
        reference = MARKER_RULE if marker else method_key(None, family)
        for variant in VARIANTS:
            pair = f"{method_key(variant.key, family)} - {reference}"
            difference = payload["comparison"]["differences"][pair]
            cells = [fmt_ci(difference[key]) for key, _ in DIFFERENCE_KEYS]
            rows.append([f"{family_label}, {variant.label}", *cells])
    return text_table(["Variant", *(name for _, name in DIFFERENCE_KEYS)], rows)


def inputs_table(payload: dict) -> pd.DataFrame:
    """Each variant's candidate and kept columns, and its reliance on history length."""
    rows = []
    for variant in VARIANTS:
        fitted = payload["variants"][variant.key]
        pruning, history = fitted["pruning"], fitted["history_length"]
        rows.append(
            [
                variant.label,
                f"{pruning['candidates']:,}",
                f"{pruning['kept']:,}",
                short_digest(pruning["kept_sha256"]),
                pct(history["lgbm"]["pooled"]["combined"]),
                pct(history["logreg"]["chg_and_chg_few_ref_values_and_indicators"]),
            ]
        )
    header = ["Variant", "Input columns", "Kept", "Kept list (sha256)"]
    return text_table([*header, "LightGBM gain share", "Coefficient share"], rows)


# --------------------------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------------------------


def render_header(md: Markdown, payload: dict) -> None:
    cfg, artifacts = payload["config"], payload["artifacts"]
    doc, core_run = cfg["method_doc"], cfg["core_run"]
    smoke = " - SMOKE RUN, not a result" if cfg["smoke"] else ""
    md.heading("Descriptive model variants on Validation", 1)
    md.paragraph(
        f"**Status:** generated {payload['generated_utc'][:10]} by ",
        f"`ante/modeling/train_variants.py` (run `{cfg['run_id']}`){smoke}. Everything here is ",
        "descriptive. It makes no claims and changes nothing in the registered methods. ",
        "Internal Test was scored label-free and is not evaluated here.",
    )
    md.bullets(
        [
            (
                f"**Definitions:** [`{doc['file']}`](../{doc['file']}) (sha256 "
                f"{short_digest(doc['sha256'])})."
            ),
            (
                f"**Registered models:** run `{core_run['run_id']}` (manifest sha256 "
                f"{short_digest(core_run['manifest_sha256'])}), from the "
                "[Validation grid](validation-grid.md)."
            ),
            (
                f"**Outputs:** `{artifacts['run_dir']}/` (manifest sha256 "
                f"{short_digest(artifacts['manifest_sha256'])}) and `{artifacts['json_file']}`, "
                "both private."
            ),
            (
                f"**Queues:** {queue_text(cfg['queues'])}. **Bootstrap:** "
                f"{cfg['evaluation']['n_boot']:,} account resamples, seed "
                f"{cfg['evaluation']['seed']}, 95% BCa, shared by every method."
            ),
        ]
    )


def render_inputs(md: Markdown, payload: dict) -> None:
    fitted = payload["variants"][VARIANTS[0].key]
    counts = payload["comparison"]["data"]["counts"]
    fit = fitted["fit_rows"]
    md.heading("1. Inputs")
    md.paragraph(
        f"Every variant is fit on the same {count_text(fit['n'], fit['accounts'])} Training rows ",
        "as the registered models and evaluated on the same ",
        f"{count_text(counts['rows'], counts['accounts_with_rows'])} Validation rows, with ",
        f"{case_counts(counts)['catchable_a']} catchable A cases and ",
        f"{count_text(counts['catchable_b'])} B cases. The last two columns are the shares of ",
        "the chosen models' split gain and of their absolute standardized coefficients on the ",
        "history-length inputs (`chg` and `chg_few_ref`).",
    )
    md.table(inputs_table(payload), "lrrlrr")


def render_results(md: Markdown, payload: dict) -> None:
    md.heading("2. Results")
    md.paragraph(
        "Point estimates. A and B are early recall at 5% and 20% capacity. NC AUC is the ",
        "negative-control AUC, where higher means stronger recognition of the sampled ",
        "self-exclusion cohort. Validation chose every learned setting here, so all learned ",
        "models are optimistic.",
    )
    md.table(headline_table(payload), "llrrrrrrr")
    md.heading("3. Paired differences")
    md.paragraph(
        "Differences with 95% intervals. They are many and uncorrected, and an interval ",
        "doesn't account for the choice of settings on the same data. A variant that looks ",
        "better here is therefore not evidence that it is better, and no variant replaces a ",
        "registered model.",
    )
    md.heading("Variant minus the registered model of the same kind", 3)
    md.table(difference_table(payload, marker=False), "lllllll")
    md.heading("Variant minus the marker rule", 3)
    md.table(difference_table(payload, marker=True), "lllllll")


def render_metrics(md: Markdown, payload: dict) -> None:
    subsets = payload["comparison"]["data"]["counts"]["subsets"]
    md.heading("4. All metrics")
    for family, label in LABELS.items():
        metrics = family_metrics(payload, family)
        for capacity in payload["config"]["evaluation"]["capacities"]:
            md.heading(f"{label}, {capacity_text(capacity)} capacity", 3)
            md.table(capacity_table(payload, capacity, metrics, subsets), "lllllll")

        md.heading(f"{label}, capacity-free metrics", 3)
        md.table(capacity_free_table(metrics), "lllllll")


def render_grids(md: Markdown, payload: dict) -> None:
    md.heading("5. Grids (Validation point estimates)")
    for variant in VARIANTS:
        fitted = {**payload["variants"][variant.key], "config": payload["config"]}
        md.heading(f"{variant.label}, logistic regression", 3)
        md.table(grid_table(fitted, "logreg"), "lrrrrrrrrrr")
        md.heading(f"{variant.label}, LightGBM", 3)
        md.table(grid_table(fitted, "lgbm"), "lrrrrrrrrr")


def render_checks(md: Markdown, payload: dict) -> None:
    refits = [payload["variants"][v.key]["checks"]["lgbm_refit"] for v in VARIANTS]
    converged = [
        entry["fit"]["converged"]
        for v in VARIANTS
        for entry in payload["variants"][v.key]["grid"].values()
        if entry["family"] == "logreg"
    ]
    md.heading("6. Checks")
    md.bullets(
        [
            (
                "Every file of the registered run matched its manifest before and after this run, "
                "and the published metrics of the registered models and the marker rule were "
                "reproduced exactly (the run stops otherwise)."
            ),
            "The saved models reload to identical Validation predictions (the run stops otherwise).",
            (
                "Refitting one seed of each chosen LightGBM gives identical predictions: "
                f"{check_text(all(r['equal'] for r in refits))}."
            ),
            f"Every logistic regression converged: {check_text(all(converged))}.",
        ]
    )


def render_provenance(md: Markdown, payload: dict) -> None:
    cfg, resources = payload["config"], payload["resources"]
    packages = ", ".join(
        f"{k} {v}" for k, v in cfg["provenance"]["packages"].items() if k != "platform"
    )
    snapshots = ", ".join(f"{p} {short_digest(s['sha256'])}" for p, s in cfg["snapshots"].items())
    md.heading("7. Provenance")
    md.bullets(
        [
            code_bullet(cfg["provenance"]),
            f"Packages: {packages}.",
            f"Snapshots (sha256): {snapshots}.",
            (
                f"Seeds: LightGBM {', '.join(map(str, cfg['seeds']['lgbm']))}; bootstrap "
                f"{cfg['seeds']['bootstrap']}."
            ),
            (
                f"Whole run: {resources['total_seconds'] / 60:.1f} min, peak resident memory "
                f"{resources['peak_rss_gb']:.2f} GB."
            ),
        ]
    )


def render(payload: dict) -> str:
    """The Markdown report of a JSON-safe `model_variants.json` payload."""
    md = Markdown()
    render_header(md, payload)
    render_inputs(md, payload)
    render_results(md, payload)
    render_metrics(md, payload)
    render_grids(md, payload)
    render_checks(md, payload)
    render_provenance(md, payload)
    return md.text()
