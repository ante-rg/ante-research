"""Render the H6 report from the payload of `ante/modeling/compare_h6.py`.

The payload holds aggregates and provenance only. The metric tables are those of the Validation
grid report, which suppress small subsets.
"""

from __future__ import annotations

from ante.disclosure import count_text
from ante.reports.common import Markdown, short_digest, text_table
from ante.reports.evaluation_common import (
    capacity_text,
    case_counts,
    code_bullet,
    fmt_ci,
    fmt_number,
    queue_text,
)
from ante.reports.validation_grid import capacity_free_table, capacity_table

# (metric key, name) of the per-seed table.
SEED_KEYS = (
    ("p05/A", "A 5%"),
    ("p05/B", "B 5%"),
    ("p20/A", "A 20%"),
    ("p20/B", "B 20%"),
    ("p05/s2026/A", "2026-only A 5%"),
    ("nc_auc", "NC AUC"),
)


def render_header(md: Markdown, payload: dict) -> None:
    cfg, artifacts = payload["config"], payload["artifacts"]
    docs = ", ".join(
        f"[`{doc['file']}`](../{doc['file']}) (sha256 {short_digest(doc['sha256'])})"
        for doc in cfg["method_docs"].values()
    )
    md.heading("H6: LightGBM vs. the marker rule on Training", 1)
    md.paragraph(
        f"**Status:** generated {payload['generated_utc'][:10]} by ",
        f"`ante/modeling/compare_h6.py` (run `{cfg['run_id']}`). This is an exploratory test on ",
        "Training, by cross-validation. It does not select the final model.",
    )
    md.bullets(
        [
            f"**Definitions:** {docs}.",
            (
                f"**Outputs:** `{artifacts['run_dir']}/` (manifest sha256 "
                f"{short_digest(artifacts['manifest_sha256'])}) and `{artifacts['json_file']}`, "
                "both private."
            ),
            (
                f"**Queues:** {queue_text(cfg['queues'])}. **Bootstrap:** "
                f"{cfg['evaluation']['n_boot']:,} account resamples, seed "
                f"{cfg['evaluation']['seed']}, shared by both methods."
            ),
        ]
    )


def render_decision(md: Markdown, payload: dict) -> None:
    difference, decision = payload["difference"], payload["decision"]
    conditions = decision["conditions"]

    # Conditions 2 and 3 compare an estimate with a limit, so they need more digits.
    rows = [
        (
            "1. Better recall",
            "A difference at 5%, interval above 0",
            fmt_ci(difference["p05/A"]),
            conditions["better_recall"],
        ),
        (
            "2. Same direction in 2026",
            "2026-only A difference at 5%, above 0",
            fmt_number(difference["p05/s2026/A"]["estimate"], 5),
            conditions["same_direction_2026"],
        ),
        (
            "3. No stronger cohort recognition",
            f"Negative-control AUC difference, at most {payload['config']['max_cohort_gap']:g}",
            fmt_number(difference["nc_auc"]["estimate"], 5),
            conditions["no_stronger_cohort_recognition"],
        ),
    ]
    md.heading("1. Result")
    md.paragraph(f"**H6 is {decision['outcome']} (exploratory).**")
    md.table(
        text_table(
            ["Condition", "Measure", "LightGBM minus marker rule", "Holds"],
            [[*row[:3], "yes" if row[3] else "no"] for row in rows],
        )
    )

    lead = fmt_ci(difference["p05/B"])
    if decision["outcome"] == "Supported":
        claim = (
            "The claim covers flags at least 7 days ahead"
            if decision["covers_7_days_ahead"]
            else "The result is a win on late flags only"
        )
        md.paragraph(f"{claim} (B difference at 5%: {lead}).")
    else:
        md.paragraph(
            f"The B difference at 5%, flags at least 7 days ahead, is {lead}. It doesn't affect ",
            "the result.",
        )


def render_metrics(md: Markdown, payload: dict) -> None:
    counts = payload["counts"]
    methods = {
        "LightGBM": payload["lgbm"],
        "Marker rule": payload["marker_rule"],
        "Difference": payload["difference"],
    }
    md.heading("2. All metrics")
    md.paragraph(
        f"{count_text(counts['rows'], counts['accounts_with_rows'])} Training rows, with ",
        f"{case_counts(counts)['catchable_a']} catchable A cases and ",
        f"{count_text(counts['catchable_b'])} B cases. LightGBM and the difference are means ",
        "over the fold seeds, with intervals widened for the choice of folds. The marker rule ",
        "learns nothing, so it has one value.",
    )
    for capacity in payload["config"]["evaluation"]["capacities"]:
        md.heading(f"{capacity_text(capacity)} capacity", 3)
        md.table(capacity_table(payload, capacity, methods, counts["subsets"]), "llll")
    md.heading("Capacity-free metrics", 3)
    md.table(capacity_free_table(methods), "llll")


def render_seeds(md: Markdown, payload: dict) -> None:
    seeds = payload["config"]["folds"]["seeds"]
    rows = []
    for i, seed in enumerate(seeds):
        trees = [n for fit in payload["fits"] if fit["fold_seed"] == seed for n in fit["trees"]]
        values = [fmt_number(payload["lgbm"][key]["per_seed"][i]) for key, _ in SEED_KEYS]
        rows.append([str(seed), *values, f"{min(trees)} to {max(trees)}"])
    marker = [fmt_number(payload["marker_rule"][key]["estimate"]) for key, _ in SEED_KEYS]
    rows.append(["Marker rule", *marker, ""])

    md.heading("3. Fold seeds")
    md.paragraph("LightGBM's point estimates under each fold seed, and its range of tree counts.")
    header = ["Fold seed", *(name for _, name in SEED_KEYS), "Trees"]
    md.table(text_table(header, rows), "lrrrrrrr")


def render_provenance(md: Markdown, payload: dict) -> None:
    cfg = payload["config"]
    packages = ", ".join(
        f"{k} {v}" for k, v in cfg["provenance"]["packages"].items() if k != "platform"
    )
    md.heading("4. Provenance")
    md.bullets(
        [
            (
                "The marker rule's published Training metrics were reproduced exactly (the run "
                "stops otherwise)."
            ),
            code_bullet(cfg["provenance"]),
            f"Packages: {packages}.",
            f"Training snapshot (sha256): {short_digest(cfg['snapshot']['sha256'])}.",
            (
                f"LightGBM setting `{cfg['setting']}`, seeds "
                f"{', '.join(map(str, cfg['lgbm_seeds']))}."
            ),
            f"Whole run: {payload['total_seconds'] / 60:.1f} min.",
        ]
    )


def render(payload: dict) -> str:
    """The Markdown report of a JSON-safe `h6_comparison.json` payload."""
    md = Markdown()
    render_header(md, payload)
    render_decision(md, payload)
    render_metrics(md, payload)
    render_seeds(md, payload)
    render_provenance(md, payload)
    return md.text()
