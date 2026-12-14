"""Choices and text shared by the reports built on the evaluation harness."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from ante.disclosure import suppress
from ante.evaluation import read_project_map
from ante.reports.common import short_digest
from ante.utils import sha256_file


def project_queues(project_map: Path, pooled: bool) -> tuple[pd.Series | None, dict]:
    """The project mapping to queue by (None when pooled), and how the queues were chosen.

    Protocol section 5 queues by project whenever the mapping is available, so a missing
    mapping is an error unless pooled queues are asked for.
    """
    if pooled:
        return None, {"mode": "pooled week", "map_file": None, "map_sha256": None}
    if not project_map.exists():
        raise typer.BadParameter(
            f"{project_map} does not exist. Protocol section 5 queues by project when the "
            "mapping is available; pass --pooled to use one pooled queue per week instead."
        )
    return read_project_map(project_map), {
        "mode": "project-week",
        "map_file": project_map.name,
        "map_sha256": sha256_file(project_map),
    }


def queue_text(queues: dict) -> str:
    """How the queues and the bootstrap strata were formed, for a report's header."""
    if queues["mode"] != "project-week":
        return "one pooled queue per week, bootstrap resamples stratified by SE status"
    return (
        f"one queue per project and week (project mapping `{queues['map_file']}`, sha256 "
        f"{short_digest(queues['map_sha256'])}), bootstrap resamples stratified by project "
        "and SE status"
    )


def code_bullet(code: dict) -> str:
    """The `**Code:**` bullet: each file's digest and the Git state it ran from."""
    files = ", ".join(f"`{f}` (sha256 {short_digest(d)})" for f, d in code["sha256"].items())
    commit = (code["git"]["commit"] or "n/a")[:7]
    dirty = " plus uncommitted changes" if code["git"]["dirty"] else ""
    return f"**Code:** {files}. Git HEAD `{commit}`{dirty}."


def capacity_text(capacity: float) -> str:
    """A capacity as a percentage, e.g., 0.05 -> `5%`."""
    return f"{100 * capacity:g}%"


def tenure_band_text(band: dict) -> str:
    """A tenure band of `EvalConfig.to_dict()`, e.g., `Tenure 30 to 179 days`."""
    lo, hi = band["from_days"], band["to_days"]
    if hi is None:
        return f"Tenure {lo:g} days or more"
    if lo == 0:
        return f"Tenure under {hi:g} days"
    return f"Tenure {lo:g} to {hi - 1:g} days"


def fmt_number(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def fmt_ci(summary: dict | None, digits: int = 3) -> str:
    """`estimate [low, high]` of a metric summary, with `n/a` for what is undefined."""
    if summary is None or summary.get("estimate") is None:
        return "n/a"
    estimate = fmt_number(summary["estimate"], digits)
    lo, hi = summary.get("ci_low"), summary.get("ci_high")
    if lo is None or hi is None:
        return f"{estimate} [n/a]"
    return f"{estimate} [{fmt_number(lo, digits)}, {fmt_number(hi, digits)}]"


def case_counts(counts: dict) -> pd.Series:
    """First activations, catchable A, and not catchable as text, suppressed as one group.

    Catchable A and not catchable split the first activations, so the three are an additive
    group with a published total, and their accounts are disjoint.
    """
    keys = ("first_activations", "catchable_a", "not_catchable")
    return suppress(pd.Series({k: counts[k] for k in keys}), total_known=True, disjoint=True)


def follow_up_counts(counts: dict) -> pd.Series:
    """Rows with complete and incomplete 30-day follow-up as text, suppressed as one group.

    The eligible rows are published, so either count reveals the other.
    """
    rows = pd.Series(
        {
            "complete": counts["rows_complete_30d"],
            "incomplete": counts["rows"] - counts["rows_complete_30d"],
        }
    )
    accounts = pd.Series(
        {
            "complete": counts["accounts_complete_30d"],
            "incomplete": counts["accounts_incomplete_30d"],
        }
    )
    return suppress(rows, accounts, total_known=True)
