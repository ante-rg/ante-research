"""Score the three registered baselines and evaluate them on Training and Validation.

Implements `docs/baselines.md` and refuses to run on any other version of it. Every partition
is scored without labels; Training and Validation are then evaluated with the harness on paired
resamples, together with the marker rule's "2 or more markers" operating point. Internal Test
scores stay private until the one-time evaluation. Nothing is selected from these results.

Outputs (the report holds aggregates only, and every count passes `ante.disclosure`):

- `reports/baselines.md`, the report;
- `data/processed/baselines.json` (mode 600), the aggregates with the provenance of every input;
- `data/processed/baseline_scores_<partition>.parquet` (mode 600), the per-row scores.

Run: `uv run python -m ante.reports.baselines`
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from loguru import logger
import numpy as np
import pandas as pd
import typer

from ante import baselines as bl
from ante.config import PROCESSED_DATA_DIR, PROJ_ROOT, PROJECT_MAP_FILE, REPORTS_DIR
from ante.disclosure import (
    K_MIN,
    SUPPRESSED,
    count_text,
    format_count,
    format_counts,
    is_small,
    linked_mask,
    share_text,
    small_label,
    suppress,
)
from ante.evaluation import (
    EvalConfig,
    EvalData,
    align_scores,
    capacity_label,
    compare,
    day_label,
    flag_metrics,
    load_eval_data,
    ratio_replicates,
    read_snapshot,
)
from ante.reports.common import (
    N_BOOT,
    Markdown,
    pct,
    provenance,
    sha256_file,
    short_digest,
    write_private_json,
    write_private_parquet,
    write_public_text,
)
from ante.reports.evaluation_common import (
    capacity_text,
    case_counts,
    code_bullet,
    fmt_ci,
    follow_up_counts,
    project_queues,
    queue_text,
    tenure_band_text,
)
from ante.utils import jsonable

app = typer.Typer(help=__doc__.splitlines()[0])

PARTITIONS = ("train", "validation", "internal_test")
EVALUATED = ("train", "validation")
NAMES = {"train": "Training", "validation": "Validation", "internal_test": "Internal Test"}
LABELS = {
    "random": "Random",
    "activity_volume": "Activity volume",
    "marker_rule": "Marker rule",
}
# Paired differences `a - b`: the marker rule against each other baseline, then the rest.
PAIRS = [
    ("marker_rule", "random"),
    ("marker_rule", "activity_volume"),
    ("activity_volume", "random"),
]
METHOD_DOC = PROJ_ROOT / "docs" / "baselines.md"
# Fingerprint of the registered method document; scoring refuses to run on any other version.
METHOD_DOC_SHA256 = "2ab0d3fbeb69ef3287e0f37a35618feff8b97f3bcb7ce66150e0e60625c038c3"
# Label-free share quoted in the method document, checked again here.
DOCUMENTED_GE2_TRAIN = 0.089
GE2_THRESHOLD = 2  # the operating point alerts when at least this many markers fire
COARSE_SCORES = 10  # a score with at most this many distinct values fills its queue by ties
SNAPSHOT_FILE = "snapshots_{partition}_r7d.parquet"
SCORES_FILE = "baseline_scores_{partition}.parquet"
CODE_FILES = ("ante/baselines.py", "ante/evaluation.py", "ante/reports/baselines.py")
PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "typer", "loguru")

# The marker-score cells the report publishes (0 to 3 markers fired, and "2 or more"), and the
# additive relations among them: the cells sum to the rows, "2 or more" is the sum of the cells
# from 2 up, and so the cells below 2 plus "2 or more" also sum to the rows.
SCORE_VALUES = tuple(str(k) for k in range(len(bl.MARKERS) + 1))
SCORE_CELLS = (*SCORE_VALUES, "ge2")
SCORE_GROUPS = (
    SCORE_VALUES,
    (*SCORE_VALUES[GE2_THRESHOLD:], "ge2"),
    (*SCORE_VALUES[:GE2_THRESHOLD], "ge2"),
)


# --------------------------------------------------------------------------------------------
# Scoring (label-free)
# --------------------------------------------------------------------------------------------


def check_method_doc() -> str:
    """The SHA-256 of `docs/baselines.md`; raises unless it is the registered version."""
    digest = sha256_file(METHOD_DOC)
    if digest != METHOD_DOC_SHA256:
        raise typer.BadParameter(
            f"{METHOD_DOC.name} has sha256 {digest}, but the baselines are pinned to the "
            f"registered version ({METHOD_DOC_SHA256})."
        )
    return digest


def score_partition(
    partition: str, snapshot_dir: Path, scores_dir: Path
) -> tuple[pd.DataFrame, dict]:
    """Score every snapshot row of a partition with the three baselines (no label is read).

    Writes the scores and per-marker window counts to `scores_dir` (mode 600) and returns them
    with the provenance of the snapshot, the markers, and the scores file.
    """
    path = snapshot_dir / SNAPSHOT_FILE.format(partition=partition)
    columns = ["player_id", "cutoff", bl.ACTIVITY_COLUMN]
    features, snapshot = read_snapshot(path, partition, columns)
    units, marker_provenance = bl.read_marker_units(partition)

    table = bl.marker_rule_table(features[["player_id", "cutoff"]], units)
    scores = bl.baseline_scores(features, table)
    scored = pd.concat([scores, table.drop(columns="score")], axis=1)

    scores_path = scores_dir / SCORES_FILE.format(partition=partition)
    digest = write_private_parquet(scored, scores_path)
    logger.info(f"Wrote {scores_path.name} ({len(scored)} rows)")
    return scored, {
        "snapshot": snapshot,
        "markers": marker_provenance,
        "scores_file": {"file": scores_path.name, "sha256": digest, "rows": len(scored)},
    }


def _accounts(pid: np.ndarray, mask: np.ndarray) -> int:
    return int(np.unique(pid[mask]).size)


def distribution(pid: np.ndarray, values: np.ndarray, n_values: int) -> dict:
    """Rows and accounts for each value `0..n_values - 1` of a per-row count."""
    return {
        str(k): {"rows": int((values == k).sum()), "accounts": _accounts(pid, values == k)}
        for k in range(n_values)
    }


def marker_summary(scored: pd.DataFrame, marker: bl.Marker, pid: np.ndarray) -> dict:
    """How often one marker has a unit in the window, is evaluable, and fires."""
    has = scored[f"{marker.short}_units"].to_numpy() > 0
    evaluable = scored[f"{marker.short}_evaluable"].to_numpy()
    fired = scored[f"{marker.short}_fired"].to_numpy()
    return {
        "hypothesis": marker.hypothesis,
        "rows_with_unit": int(has.sum()),
        "rows_evaluable": int(evaluable.sum()),
        "rows_fired": int(fired.sum()),
        "accounts_with_unit": _accounts(pid, has),
        "accounts_evaluable": _accounts(pid, evaluable),
        "accounts_fired": _accounts(pid, fired),
        "share_with_unit": float(has.mean()),
        "share_evaluable": float(evaluable.mean()),
        "share_fired": float(fired.mean()),
        "share_fired_among_evaluable": float(fired[evaluable].mean()) if evaluable.any() else None,
    }


def label_free_summary(partition: str, scored: pd.DataFrame) -> dict:
    """Marker evaluability and firing (counts with their account counts, for suppression).

    Internal Test gets its row and account counts only.
    """
    pid = scored["player_id"].to_numpy()
    out = {"rows": len(scored), "accounts": int(np.unique(pid).size)}
    if partition not in EVALUATED:
        return out

    n_values = len(bl.MARKERS) + 1
    score = scored["marker_rule"].to_numpy()
    ge2 = score >= GE2_THRESHOLD
    out["markers"] = {m.column: marker_summary(scored, m, pid) for m in bl.MARKERS}
    out["marker_score"] = distribution(pid, score, n_values)
    out["marker_evaluable_count"] = distribution(
        pid, scored["n_markers_evaluable"].to_numpy(), n_values
    )
    out["marker_ge2"] = {
        "rows": int(ge2.sum()),
        "accounts": _accounts(pid, ge2),
        "share_rows": float(ge2.mean()),
    }
    if partition == "train":
        out["marker_ge2"]["documented_share_rows"] = DOCUMENTED_GE2_TRAIN
    return out


# --------------------------------------------------------------------------------------------
# Evaluation (Training and Validation)
# --------------------------------------------------------------------------------------------


def operating_point(data: EvalData, marker_scores: np.ndarray) -> dict:
    """Alert on every row with at least `GE2_THRESHOLD` markers fired (its own alert volume)."""
    flags = (marker_scores >= GE2_THRESHOLD).astype("float64")
    reps = flag_metrics(data, flags, curve=False, subsets=False)
    rows_per_account = np.bincount(data.row_account, minlength=data.n_accounts)
    alerts_per_account = np.bincount(data.row_account, weights=flags, minlength=data.n_accounts)
    reps |= ratio_replicates(data, {"alert_share_rows": (alerts_per_account, rows_per_account)})

    per_queue = pd.Series(flags).groupby(data.queue).mean()
    return {
        "threshold": GE2_THRESHOLD,
        "alerts_rows": int(flags.sum()),
        "alerts_accounts": data.accounts_with(flags == 1),
        "alert_share_rows": float(flags.mean()),
        "alert_share_complete_rows": float(flags[data.complete].mean()),
        "queue_alert_share": {
            "median": float(per_queue.median()),
            "q1": float(per_queue.quantile(0.25)),
            "q3": float(per_queue.quantile(0.75)),
        },
        "metrics": {k: r.summary(data.config.confidence) for k, r in reps.items()},
    }


def evaluate_partition(
    partition: str,
    scored: pd.DataFrame,
    snapshot: dict,
    snapshot_dir: Path,
    config: EvalConfig,
    project: pd.Series | None,
) -> dict:
    """Evaluate the three baselines on one labeled partition, plus the "2 or more" rule.

    All methods share the bootstrap resamples of `config`, so their differences are paired.
    `snapshot` is the provenance from scoring, so the table is not hashed twice.
    """
    data = load_eval_data(
        partition,
        snapshot_path=snapshot_dir / SNAPSHOT_FILE.format(partition=partition),
        snapshot_sha256=snapshot["snapshot_sha256"],
        project=project,
        config=config,
    )
    scores = {name: align_scores(data, scored, name) for name in bl.METHODS}
    source = {"module": "ante.baselines", "config_sha256": bl.config_sha256()}
    sources = {k: {**source, "method": k} for k in scores}
    comparison = compare(data, scores, sources=sources, pairs=PAIRS)
    return {
        "comparison": comparison.to_dict(),
        "operating_point_ge2": operating_point(data, scores["marker_rule"]),
    }


# --------------------------------------------------------------------------------------------
# Disclosure control for the published tables
# --------------------------------------------------------------------------------------------


def score_distribution(summary: dict) -> pd.DataFrame:
    """Rows, accounts, row share, and the hidden flag of each marker-score cell of a partition."""
    cells = {**summary["marker_score"], "ge2": summary["marker_ge2"]}
    frame = pd.DataFrame(
        {
            "rows": [cells[c]["rows"] for c in SCORE_CELLS],
            "accounts": [cells[c]["accounts"] for c in SCORE_CELLS],
        },
        index=list(SCORE_CELLS),
    )
    frame["share"] = frame["rows"] / summary["rows"]
    frame["hidden"] = linked_mask(frame["accounts"], SCORE_GROUPS)
    return frame


# --------------------------------------------------------------------------------------------
# Report: tables
# --------------------------------------------------------------------------------------------


def _table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(columns))


def metric_rows(payload: dict, label: str) -> list[tuple[str, str, tuple[str, str] | None]]:
    """The rows of a capacity table: text, metric key, and the subset whose cases it covers."""
    config = payload["config"]
    rows = [
        ("A", f"{label}/A", None),
        ("B", f"{label}/B", None),
        ("Recall, all first activations", f"{label}/recall_all", None),
        ("Precision at capacity", f"{label}/precision", None),
        ("Mean flag prob., positive rows", f"{label}/mean_flag_prob_pos", None),
    ]
    for lead in config["report_leads_days"]:
        rows.append((f"Recall at lead {lead:g} d", f"{label}/curve/{day_label(lead)}", None))
    rows.append(("Median lead (days, rounded down)", f"{label}/median_lead_days", None))
    for ep in ("A", "B"):
        rows.append((f"2026-only {ep}", f"{label}/s2026/{ep}", ("s2026", f"cases_{ep.lower()}")))
    for band in config["tenure_bands"]:
        subset = f"tenure_{band['label']}"
        for ep in ("A", "B"):
            text = f"{tenure_band_text(band)}, {ep}"
            rows.append((text, f"{label}/{subset}/{ep}", (subset, f"cases_{ep.lower()}")))
    return rows


def metric_table(payload: dict, label: str) -> pd.DataFrame:
    """Every capacity metric of every baseline at one capacity, as `estimate [interval]`."""
    methods = payload["methods"]
    subsets = payload["data"]["counts"]["subsets"]
    rows = []
    for text, key, subset in metric_rows(payload, label):
        # A metric over fewer than K_MIN cases would describe those few accounts.
        if subset is not None and subsets[subset[0]][subset[1]] < K_MIN:
            cells = [f"suppressed (<{K_MIN} cases)"] * len(methods)
        else:
            digits = 2 if key.endswith("median_lead_days") else 3
            cells = [fmt_ci(methods[m]["metrics"].get(key), digits) for m in methods]
        rows.append([text, *cells])
    return _table(["Metric", *(LABELS[m] for m in methods)], rows)


def auc_table(payload: dict) -> pd.DataFrame:
    methods = payload["methods"]
    keys = (("PR-AUC", "pr_auc"), ("ROC-AUC", "roc_auc"), ("Negative-control AUC", "nc_auc"))
    rows = [[text, *(fmt_ci(methods[m]["metrics"][key]) for m in methods)] for text, key in keys]
    rows.append(
        ["Distinct scores", *(str(methods[m]["extras"]["distinct_scores"]) for m in methods)]
    )
    return _table(["Metric", *(LABELS[m] for m in methods)], rows)


def difference_table(payload: dict) -> pd.DataFrame:
    capacities = payload["config"]["capacities"]
    cols = [(p, ep) for p in capacities for ep in ("A", "B")]
    rows = []
    for pair, diff in payload["differences"].items():
        a, b = pair.split(" - ")
        cells = [fmt_ci(diff[f"{capacity_label(p)}/{ep}"]) for p, ep in cols]
        rows.append([f"{LABELS[a]} - {LABELS[b]}", *cells, fmt_ci(diff["nc_auc"])])
    header = [f"{ep} at {capacity_text(p)}" for p, ep in cols]
    return _table(["Difference", *header, "Negative-control AUC"], rows)


def count_items(payload: dict) -> list[str]:
    """The count bullets of one partition, each count suppressed by accounts."""
    c = payload["data"]["counts"]
    sub = c["subsets"]
    acc = c["accounts_with_rows"]
    cases = case_counts(c)
    complete = follow_up_counts(c)["complete"]
    per = "project and week" if payload["data"]["queues"] == "project-week" else "week"
    nc_case, nc_control = c["nc_future_se_accounts"], c["nc_never_se_accounts"]
    bands = []
    for band in payload["config"]["tenure_bands"]:
        cases_in_band = sub[f"tenure_{band['label']}"]
        a, b = count_text(cases_in_band["cases_a"]), count_text(cases_in_band["cases_b"])
        bands.append(f"{tenure_band_text(band).lower()} {a} / {b}")
    tenure = "; ".join(bands)
    return [
        (
            f"Eligible rows: {count_text(c['rows'], acc)} from {count_text(acc)} accounts, in "
            f"{count_text(c['weeks'], acc)} weeks and {count_text(c['queues'], acc)} queues "
            f"(one per {per}). Rows with complete 30-day follow-up: {complete}."
        ),
        (
            f"First activations: {cases['first_activations']}. Catchable A: "
            f"{cases['catchable_a']}. Catchable B: {count_text(c['catchable_b'])}. Not "
            f"catchable: {cases['not_catchable']}."
        ),
        (
            f"2026-only cases: A {count_text(sub['s2026']['cases_a'])}, B "
            f"{count_text(sub['s2026']['cases_b'])}. Cases by tenure band (A / B): {tenure}. A "
            "case whose counted cutoffs fall in more than one band counts in each of them."
        ),
        (
            f"Negative control: {count_text(c['nc_future_se_rows'], nc_case)} future-SE rows "
            f"({count_text(nc_case)} accounts) more than 90 days before activation vs. "
            f"{count_text(c['nc_never_se_rows'], nc_control)} never-SE rows "
            f"({count_text(nc_control)} accounts), "
            f"{count_text(c['nc_pairs'], min(nc_case, nc_control))} pairs within one queue."
        ),
    ]


def marker_table(summaries: dict) -> pd.DataFrame:
    rows = []
    for m in bl.MARKERS:
        for p in EVALUATED:
            s = summaries[p]["markers"][m.column]
            rows.append(
                [
                    f"{m.hypothesis} `{m.column}`",
                    NAMES[p],
                    share_text(s["share_with_unit"], s["accounts_with_unit"]),
                    share_text(s["share_evaluable"], s["accounts_evaluable"]),
                    share_text(s["share_fired"], s["accounts_fired"]),
                    share_text(s["share_fired_among_evaluable"], s["accounts_fired"]),
                ]
            )
    header = ["Marker", "Partition", "Rows with a unit", "Evaluable", "Fired"]
    return _table([*header, "Fired among evaluable"], rows)


def score_tables(summaries: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The marker-score distribution and the evaluable-marker counts, by partition."""
    labels = {**{v: v for v in SCORE_VALUES}, "ge2": f"{GE2_THRESHOLD} or more"}
    scores = pd.DataFrame({"Markers fired": list(labels.values())})
    evaluable = pd.DataFrame({"Evaluable markers": list(SCORE_VALUES)})
    for p in EVALUATED:
        dist = score_distribution(summaries[p])
        counts = format_counts(dist["rows"], dist["hidden"], dist["accounts"])
        scores[f"{NAMES[p]} rows"] = [
            counts[c] if dist.at[c, "hidden"] else f"{counts[c]} ({pct(dist.at[c, 'share'])})"
            for c in labels
        ]
        cells = summaries[p]["marker_evaluable_count"]
        rows = pd.Series({k: v["rows"] for k, v in cells.items()})
        accounts = pd.Series({k: v["accounts"] for k, v in cells.items()})
        # The cells sum to the partition's eligible rows, which section 3 or 4 publishes.
        evaluable[NAMES[p]] = suppress(rows, accounts, total_known=True).to_numpy()
    return scores, evaluable


def operating_point_table(out: dict) -> pd.DataFrame:
    rows = []
    for p in EVALUATED:
        op = out["partitions"][p]["evaluation"]["operating_point_ge2"]
        share, metrics = op["queue_alert_share"], op["metrics"]
        # The alert rows are the "2 or more" cell of the score distribution: hide them together.
        dist = score_distribution(out["partitions"][p]["label_free"])
        small = is_small(op["alerts_accounts"])
        if dist.at["ge2", "hidden"] or small:
            alerts = format_count(op["alerts_rows"], hidden=True, small=small)
        else:
            alerts = f"{op['alerts_rows']:,} ({pct(op['alert_share_rows'])})"
        rows.append(
            [
                NAMES[p],
                alerts,
                f"{pct(share['median'])} [{pct(share['q1'])}, {pct(share['q3'])}]",
                *(fmt_ci(metrics[k]) for k in ("A", "B", "recall_all", "precision")),
            ]
        )
    header = [
        "Partition",
        "Alert rows (share of rows)",
        "Alert share per queue, median [Q1, Q3]",
        "A",
        "B",
        "Recall, all first activations",
        "Precision",
    ]
    return _table(header, rows)


# --------------------------------------------------------------------------------------------
# Report: prose
# --------------------------------------------------------------------------------------------


def ge2_paragraph(summary: dict) -> str:
    quoted = pct(DOCUMENTED_GE2_TRAIN)
    share = summary["marker_ge2"]["share_rows"]
    if score_distribution(summary).at["ge2", "hidden"]:
        return (
            f"The Training share with {GE2_THRESHOLD} or more markers is suppressed (it covers "
            f"fewer than {K_MIN} accounts). The method document quotes {quoted}."
        )
    agreement = "quotes" if round(share, 3) == DOCUMENTED_GE2_TRAIN else "**differs**: it quotes"
    return (
        f"The Training share with {GE2_THRESHOLD} or more markers is {pct(share, 2)} (the "
        f"method document {agreement} {quoted})."
    )


def coarse_note(out: dict) -> str | None:
    methods = out["partitions"]["train"]["evaluation"]["comparison"]["methods"]
    coarse = [
        f"the {LABELS[m].lower()} has {v['extras']['distinct_scores']} distinct scores"
        for m, v in methods.items()
        if m != "random" and v["extras"]["distinct_scores"] <= COARSE_SCORES
    ]
    if not coarse:
        return None
    return (
        f"**Coarse scores.** On Training, {' and '.join(coarse)}, so a large part of a queue "
        "is filled by tie-sharing at the capacity boundary. The metrics are expectations over "
        "that tie-break."
    )


# --------------------------------------------------------------------------------------------
# Report: sections
# --------------------------------------------------------------------------------------------


def provenance_bullets(out: dict, files: dict[str, str]) -> list[str]:
    cfg, parts = out["eval_config"], out["partitions"]
    snapshots = ", ".join(
        f"{NAMES[p]} {short_digest(parts[p]['provenance']['snapshot']['snapshot_sha256'])}"
        for p in PARTITIONS
    )
    # Every marker of a partition comes from the same release, so the first one names it.
    manifests = ", ".join(
        f"{NAMES[p]} "
        + short_digest(
            next(iter(parts[p]["provenance"]["markers"]["markers"].values()))[
                "release_manifest_sha256"
            ]
        )
        for p in PARTITIONS
    )
    capacities = ", ".join(capacity_text(p) for p in cfg["capacities"])
    return [
        code_bullet(out["code"]),
        (
            f"**Baseline configuration** sha256 {short_digest(out['baseline_config_sha256'])} "
            "(canonical JSON of `ante.baselines.baseline_config()`)."
        ),
        f"**Snapshots:** {snapshots}.",
        (
            f"**Markers:** read through the verified release reader (release manifest "
            f"{manifests}). Per-marker digests of the keys and values used are in the JSON."
        ),
        (
            f"**Evaluation:** {queue_text(out['queues'])}, capacities {capacities}, "
            f"{cfg['n_boot']:,} account-level bootstrap resamples, seed {cfg['seed']}, "
            f"{100 * cfg['confidence']:g}% BCa intervals. All three baselines share the same "
            "resamples, so differences are paired. There are no tie-break seeds: flag "
            "probabilities are analytic (protocol section 5)."
        ),
        (
            f"**Outputs:** `{files['json']}` and `{files['scores']}` (mode 600). Cells with "
            f"fewer than {K_MIN} accounts or cases are suppressed below, together with any "
            "cell that would let one be derived from the published totals."
        ),
    ]


def render_header(md: Markdown, out: dict, files: dict[str, str]) -> None:
    md.heading("Baselines: Training and Validation", 1)
    md.paragraph(
        f"**Status:** generated by `ante/reports/baselines.py` on {out['generated_utc'][:10]}. ",
        "The three baselines of [`docs/baselines.md`](../docs/baselines.md) (sha256 ",
        f"{short_digest(out['method_doc_sha256'])}), scored and evaluated with the harness ",
        "(`ante/evaluation.py`). Nothing is selected from these results. Internal Test rows ",
        "were scored label-free, and none of their results are reported here.",
    )
    md.bullets(provenance_bullets(out, files))


def render_definitions(md: Markdown) -> None:
    md.heading("1. Definitions")
    rows = [
        ["Random ranking", "Constant (all rows tied, each flagged with probability `p`)"],
        ["Activity volume", f"`{bl.ACTIVITY_COLUMN}`"],
        [
            "Marker rule",
            (
                "Number of the three markers equal to 1 in at least one unit that ended in "
                "`(c - 7 days, c - 1 hour)` (0 to 3)"
            ),
        ],
    ]
    md.table(_table(["Baseline", "Score"], rows), "ll")
    markers = "; ".join(f"{m.hypothesis} `{m.column}` ({m.scope})" for m in bl.MARKERS)
    md.paragraph(
        f"Markers: {markers}. State units are dated by their session's `last_activity_utc`. ",
        "The H3 transition is dated by the `last_activity_utc` of its destination session. ",
        "Both window bounds are strict. Null counts as not fired.",
    )


def render_label_free(md: Markdown, out: dict) -> None:
    summaries = {p: out["partitions"][p]["label_free"] for p in EVALUATED}
    md.heading("2. Label-free checks")

    md.heading("Marker evaluability and firing (share of eligible rows)", 3)
    md.paragraph(
        "A marker is evaluable at a row if at least one unit in the window has a non-null ",
        "value. `LONG_SESSION.all` is defined for every session, so it is always evaluable.",
    )
    md.table(marker_table(summaries), "llrrrr")

    md.heading("Marker-rule score distribution", 3)
    scores, evaluable = score_tables(summaries)
    md.table(scores, "r" * scores.shape[1])
    md.table(evaluable, "r" * evaluable.shape[1])
    md.paragraph(
        f"`{small_label()}` marks a cell that covers fewer than {K_MIN} accounts, and "
        f"`{SUPPRESSED}` a cell hidden with it because the table's totals would reveal it. ",
        "A hidden cell's share is hidden too.",
    )
    md.paragraph(ge2_paragraph(summaries["train"]))


def render_partition(md: Markdown, out: dict, partition: str, number: int) -> None:
    payload = out["partitions"][partition]["evaluation"]["comparison"]
    name = NAMES[partition]
    note = " (nothing is selected)" if partition == "validation" else ""
    n_cols = 1 + len(payload["methods"])
    md.heading(f"{number}. {name}{note}")
    md.bullets(count_items(payload))

    for p in out["eval_config"]["capacities"]:
        md.heading(f"{name}, {capacity_text(p)} capacity", 3)
        md.paragraph(
            f"Estimates with {100 * out['eval_config']['confidence']:g}% BCa intervals. `n/a` ",
            "means the interval is undefined (e.g., every resample equals the estimate).",
        )
        md.table(metric_table(payload, capacity_label(p)), "l" * n_cols)

    md.heading(f"{name}, pooled AUCs (rows with complete 30-day follow-up)", 3)
    md.table(auc_table(payload), "l" * n_cols)
    md.heading(f"{name}, paired differences", 3)
    differences = difference_table(payload)
    md.table(differences, "l" * differences.shape[1])


def render_operating_point(md: Markdown, out: dict) -> None:
    md.heading(f'5. Marker rule, operating point "{GE2_THRESHOLD} or more markers"')
    md.paragraph(
        f"Every row with {GE2_THRESHOLD} or more markers fired is alerted, so the alert volume ",
        "is the rule's own, not a fixed capacity. This is reported separately from the ",
        "equal-capacity comparison. Intervals use the same resamples as above.",
    )
    md.table(operating_point_table(out), "lrlllll")


def render_notes(md: Markdown, out: dict) -> None:
    counts = {
        p: out["partitions"][p]["evaluation"]["comparison"]["data"]["counts"] for p in EVALUATED
    }
    fewer = counts["validation"]["catchable_a"] < counts["train"]["catchable_a"]
    validation = "Validation has fewer catchable cases than Training, so its intervals are wider. "
    items = [
        (
            "**Sensitivities and denominators** (protocol section 8.2). The 2026-only and "
            "tenure-band rows keep the full queues and restrict only the counted cutoffs. Recall "
            "over all first activations counts every first activation in the partition, "
            "including accounts with no eligible row."
        ),
        (
            "**Random floor.** A for random ranking is the mean of `1 - (1 - p)^k` over cases, "
            "not `p`."
        ),
        coarse_note(out),
        (
            "**Prevalence.** Precision and PR-AUC depend on the 10% SE sampling share, and are "
            "only valid for comparing methods on this sample (protocol section 6)."
        ),
        (
            "**Negative control.** An AUC far from 0.5 means the score separates future-SE rows "
            "more than 90 days before activation from never-SE rows in the same queue, which the "
            "protocol reads as recognizing the sampled cohort rather than imminent harm."
        ),
        f"**Validation.** {validation if fewer else ''}Its numbers select nothing.",
    ]
    md.heading("6. Reading notes")
    md.bullets([item for item in items if item is not None])


def _display_path(path: Path) -> str:
    """`path` relative to the project root when it lies inside it."""
    try:
        return path.resolve().relative_to(PROJ_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def render(
    out: dict,
    json_path: Path = PROCESSED_DATA_DIR / "baselines.json",
    scores_dir: Path = PROCESSED_DATA_DIR,
) -> str:
    """The Markdown report of a `baselines.json` payload (aggregates only)."""
    files = {
        "json": _display_path(json_path),
        "scores": _display_path(scores_dir / SCORES_FILE.format(partition="<partition>")),
    }
    md = Markdown()
    render_header(md, out, files)
    render_definitions(md)
    render_label_free(md, out)
    render_partition(md, out, "train", 3)
    render_partition(md, out, "validation", 4)
    render_operating_point(md, out)
    render_notes(md, out)
    return md.text()


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def process_partition(
    partition: str,
    snapshot_dir: Path,
    scores_dir: Path,
    config: EvalConfig,
    project: pd.Series | None,
) -> dict:
    """Score one partition, summarize it label-free, and evaluate it if it is labeled."""
    logger.info(f"Scoring {partition}")
    scored, scored_provenance = score_partition(partition, snapshot_dir, scores_dir)
    entry = {"provenance": scored_provenance, "label_free": label_free_summary(partition, scored)}
    if partition in EVALUATED:
        logger.info(f"Evaluating {partition}")
        snapshot = scored_provenance["snapshot"]
        entry["evaluation"] = evaluate_partition(
            partition, scored, snapshot, snapshot_dir, config, project
        )
    return entry


def build_payload(
    partitions: dict, config: EvalConfig, queues: dict, method_doc_sha256: str, generated_utc: str
) -> dict:
    """The JSON payload of the report: the partitions' results with their provenance."""
    return jsonable(
        {
            "schema": "ante.baselines/v1",
            "generated_utc": generated_utc,
            "method_doc_sha256": method_doc_sha256,
            "queues": queues,
            "code": provenance(CODE_FILES, PACKAGES),
            "baseline_config": bl.baseline_config(),
            "baseline_config_sha256": bl.config_sha256(),
            "eval_config": config.to_dict(),
            "seeds": {"bootstrap": config.seed, "tie_break": None},
            "partitions": partitions,
        }
    )


@app.command()
def main(
    output: Annotated[
        Path, typer.Option(help="Aggregates and provenance as JSON (mode 600)")
    ] = PROCESSED_DATA_DIR / "baselines.json",
    report: Annotated[Path, typer.Option(help="Markdown report (aggregates only)")] = REPORTS_DIR
    / "baselines.md",
    snapshot_dir: Annotated[
        Path, typer.Option(help="Folder with the snapshots_<partition>_r7d.parquet tables")
    ] = PROCESSED_DATA_DIR,
    scores_dir: Annotated[
        Path, typer.Option(help="Folder for the per-row baseline_scores_<partition>.parquet")
    ] = PROCESSED_DATA_DIR,
    project_map: Annotated[
        Path, typer.Option(help="player_id -> net_id mapping (CSV or Parquet)")
    ] = PROJECT_MAP_FILE,
    pooled: Annotated[
        bool, typer.Option(help="Use one pooled queue per week instead of project-week queues")
    ] = False,
    n_boot: Annotated[int, typer.Option(help="Account-level bootstrap resamples")] = N_BOOT,
) -> None:
    """Score the baselines, evaluate them on Training and Validation, and write the report."""
    started = pd.Timestamp.now(tz="UTC").isoformat()
    method_doc_sha256 = check_method_doc()
    project, queues = project_queues(project_map, pooled)
    config = EvalConfig(n_boot=n_boot)

    partitions = {
        p: process_partition(p, snapshot_dir, scores_dir, config, project) for p in PARTITIONS
    }
    out = build_payload(partitions, config, queues, method_doc_sha256, started)
    write_private_json(output, out)
    logger.success(f"Wrote {output}")
    write_public_text(report, render(out, output, scores_dir))
    logger.success(f"Wrote {report}")


if __name__ == "__main__":
    app()
