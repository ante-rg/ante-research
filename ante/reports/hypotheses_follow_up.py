"""Run the registered follow-up checks of the exploratory hypothesis tests on Training.

Implements `docs/exploratory-hypothesis-follow-up.md` exactly: descriptive checks of tenure,
within-account change, overlap among the primaries, and restricted comparisons. No p-values
and no outcomes. Reads only the Training snapshot table, its sidecar, and the Training Common
sessions (for tenure). Validation and Internal Test are not read.

Outputs (aggregates only; every published count passes the same disclosure log as the
exploratory-tests report):

- `reports/exploratory-follow-up.md`, the report;
- `reports/exploratory-follow-up.json`, the results with provenance, configuration, and seed.

Run: `uv run python -m ante.reports.hypotheses_follow_up`
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
import platform
from typing import Annotated

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow as pa
import scipy
from scipy.stats import spearmanr
from tqdm import tqdm
import typer

from ante import hypotheses as hyp
from ante.cohort import days_since
from ante.config import PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from ante.ml_release import git_state, read_common
from ante.reports import hypotheses as rep
from ante.reports.common import Markdown, jsonable, sha256_file, write_public_text

FOLLOW_UP_DOC = rep.FOLLOW_UP_DOC
# Fingerprint of the approved registration; the checks refuse to run on any other version.
FOLLOW_UP_SHA256 = "c465d45d5528f5bc4cad33a7647dc0028f306690f2a2ffe1a48a73033dd402b7"

# Tenure bands of protocol section 8.2, in days: under 30, 30 to 179, and 180 or more.
TENURE_EDGES = (30, 180)
TENURE_BANDS = ("under 30", "30 to 179", "180 or more")
TENURE_QUANTILES = (10, 25, 50, 75, 90)

# Never-SE reference (registration section 4.2): the last cutoff with complete 30-day
# follow-up, the pseudo-activation offset, and the case and cohort windows before it.
REFERENCE_LAST_CUTOFF = pd.Timestamp("2026-09-28", tz="UTC")
PSEUDO_OFFSET = pd.Timedelta(days=7)
CASE_WINDOW = pd.Timedelta(days=30)
COHORT_GAP = pd.Timedelta(days=90)

DEPOSITS = "feat__f0__deposit_count__mean_7d"
REAL_LOSS = rep.REAL_LOSS_7D
LINKS = "feat__f1__REAL_loss_deposit_links__mean_7d"
REAL_ROUNDS = "feat__f0__REAL_rounds__mean_7d"
SESSIONS = "feat__act__n_sessions_7d"
N_QUINTILES = 5
MAX_SESSIONS = 5  # sessions in the 7-day window, with 5 or more pooled

PRIMARIES = {s.h: s for s in rep.SPECS if s.primary}

app = typer.Typer(help=__doc__.splitlines()[0])


@dataclass(frozen=True)
class Context:
    """The Training rows and everything every check shares."""

    df: pd.DataFrame
    groups: rep.Groups
    counts: np.ndarray  # bootstrap draw counts, accounts x resamples
    log: rep.Disclosure
    population: dict
    tenure: np.ndarray  # days from the first Common session start to the cutoff

    @property
    def band(self) -> np.ndarray:
        return tenure_band(self.tenure)

    @property
    def week(self) -> np.ndarray:
        return self.groups.stratum

    def positive(self, column: str) -> np.ndarray:
        """Rows where `column` is above 0 (a null is not above 0)."""
        return np.nan_to_num(self.df[column].to_numpy(dtype=np.float64), nan=0.0) > 0

    def values(self, column: str) -> np.ndarray:
        return self.df[column].to_numpy(dtype=np.float64)


# --------------------------------------------------------------------------------------------
# Strata and row sets
# --------------------------------------------------------------------------------------------


def tenure_band(tenure: np.ndarray) -> np.ndarray:
    """0, 1, or 2 for the bands under 30, 30 to 179, and 180 or more days."""
    return np.digitize(np.asarray(tenure, dtype=np.float64), TENURE_EDGES)


def cross(week: np.ndarray, other: np.ndarray, n_other: int) -> np.ndarray:
    """Stratum codes of week x another code with values 0 to `n_other - 1`."""
    return np.asarray(week, dtype=np.int64) * n_other + np.asarray(other, dtype=np.int64)


def session_code(sessions: np.ndarray) -> np.ndarray:
    """0 to 4 for 1, 2, 3, 4, and 5 or more sessions in the window."""
    return np.clip(np.asarray(sessions, dtype=np.float64), 1, MAX_SESSIONS).astype(np.int64) - 1


def quintile_edges(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The 20th, 40th, 60th, and 80th percentiles of `values` on `rows` (non-null)."""
    x = values[rows & ~np.isnan(values)]
    return np.quantile(x, np.arange(1, N_QUINTILES) / N_QUINTILES, method="linear")


def reference_rows(df: pd.DataFrame, control: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pseudo-case and pseudo-cohort rows of the never-SE reference (registration 4.2).

    For an account whose last eligible cutoff `c_last` is on or before the last cutoff with
    complete 30-day follow-up, the pseudo-activation is `a' = c_last + 7 days`. Pseudo-case
    rows are its control rows in `[a' - 30 days, a')`, pseudo-cohort rows those before
    `a' - 90 days`.
    """
    cutoff = df["cutoff"]
    last = cutoff.groupby(df["player_id"]).transform("max")
    pseudo = last + PSEUDO_OFFSET
    kept = control & (last <= REFERENCE_LAST_CUTOFF).to_numpy()
    case = kept & ((cutoff >= pseudo - CASE_WINDOW) & (cutoff < pseudo)).to_numpy()
    cohort = kept & (cutoff < pseudo - COHORT_GAP).to_numpy()
    return case, cohort


# --------------------------------------------------------------------------------------------
# Comparisons
# --------------------------------------------------------------------------------------------


def no_p_values(b: dict | None) -> dict | None:
    """An interval without its p-values: the checks register none."""
    if b is None:
        return None
    return {k: v for k, v in b.items() if k not in ("p", "p_opp")}


def run(ctx: Context, values, positive, rows, stratum) -> tuple[hyp.RatioEstimate, np.ndarray]:
    """The AUC of `positive` rows against the other `rows` where `values` is non-null."""
    keep = rows & ~np.isnan(values)
    est = hyp.estimate(
        values[keep], positive[keep], stratum[keep], ctx.groups.account[keep], ctx.counts
    )
    return est, keep


def summary(ctx: Context, name: str, est, keep, positive, *, strata: bool = True) -> dict:
    """Pairs and accounts behind one AUC, as published (strata dropped when they are accounts)."""
    paired = rep.paired_rows(keep, est)
    out = rep.comparison_summary(name, est, paired & positive, paired & ~positive, ctx.log)
    if not strata:
        del out["weeks"]
    return out


def compare(ctx: Context, name: str, values, rows, stratum, *, cohort: bool = True) -> dict:
    """Case against control rows, and (if `cohort`) cohort against control rows and `D`."""
    g = ctx.groups
    main, keep = run(ctx, values, g.case, (g.case | g.control) & rows, stratum)
    main_ok = hyp.evaluable(main)
    out = {
        "comparison": summary(ctx, f"{name} case vs control", main, keep, g.case),
        "evaluable": main_ok,
        "auc": no_p_values(rep.interval(main)) if main_ok else None,
    }
    if not cohort:
        return out

    coh, keep_coh = run(ctx, values, g.cohort, (g.cohort | g.control) & rows, stratum)
    coh_ok = hyp.evaluable(coh)
    both = main_ok and coh_ok
    out.update(
        cohort_comparison=summary(ctx, f"{name} cohort vs control", coh, keep_coh, g.cohort),
        cohort_evaluable=coh_ok,
        auc_coh=no_p_values(rep.interval(coh)) if coh_ok else None,
        d=no_p_values(rep.difference_interval(main, coh)) if both else None,
    )
    return out


# --------------------------------------------------------------------------------------------
# 4.1 Tenure
# --------------------------------------------------------------------------------------------


def tenure_by_group(ctx: Context) -> dict:
    """Tenure quantiles and the rows of each band, for case, control, and cohort rows."""
    out = {}
    band = ctx.band
    for name, mask in ctx.groups.compared.items():
        rows = {b: mask & (band == i) for i, b in enumerate(TENURE_BANDS)}
        counts = {b: int(m.sum()) for b, m in rows.items()}
        accounts = {b: rep.n_accounts(ctx.groups.account[m]) for b, m in rows.items()}
        # The bands partition the group's rows, whose total the Population table publishes.
        shown = ctx.log.hide(f"{name} tenure bands", counts, accounts, total_known=True)
        total = ctx.population[name]["rows"]
        shares = {}
        for b, m in rows.items():
            exact = not isinstance(shown[b], str) and not isinstance(total, str)
            if not isinstance(shown[b], str):
                ctx.log.register(f"{name} {b} rows", "rows", m)
            shares[b] = shown[b] / total if exact else None
        quantiles = np.percentile(ctx.tenure[mask], TENURE_QUANTILES)
        out[name] = {
            "quantiles": dict(zip(map(str, TENURE_QUANTILES), quantiles.tolist(), strict=True)),
            "band_rows": shown,
            "band_shares": shares,
        }
    return out


def tenure_check(ctx: Context) -> dict:
    """Week-only and week x tenure-band AUC, AUC_coh, and D, and the AUC within each band."""
    banded = cross(ctx.week, ctx.band, len(TENURE_BANDS))
    out = {}
    for h, spec in PRIMARIES.items():
        x, rows = ctx.values(spec.column), rep.defined_rows(spec, ctx.df)
        out[h] = {
            "week": compare(ctx, f"tenure {h} week", x, rows, ctx.week),
            "banded": compare(ctx, f"tenure {h} banded", x, rows, banded),
            "within_band": {
                b: compare(
                    ctx, f"tenure {h} {b}", x, rows & (ctx.band == i), ctx.week, cohort=False
                )
                for i, b in enumerate(TENURE_BANDS)
            },
        }
    return out


# --------------------------------------------------------------------------------------------
# 4.2 Within-account change
# --------------------------------------------------------------------------------------------


def within_account(ctx: Context, name: str, values, later, earlier, rows) -> dict:
    """The AUC of an account's `later` rows against its own `earlier` rows (account strata)."""
    est, keep = run(ctx, values, later, (later | earlier) & rows, ctx.groups.account)
    ok = hyp.evaluable(est)
    return {
        "comparison": summary(ctx, name, est, keep, later, strata=False),
        "evaluable": ok,
        "auc": no_p_values(rep.interval(est)) if ok else None,
        "estimate": est,  # removed before publishing
    }


def within_check(ctx: Context) -> dict:
    """SE accounts' case against cohort rows, the never-SE reference, and `D_within`."""
    g = ctx.groups
    ref_case, ref_cohort = reference_rows(ctx.df, g.control)
    out = {}
    for h, spec in PRIMARIES.items():
        x, rows = ctx.values(spec.column), rep.defined_rows(spec, ctx.df)
        se = within_account(ctx, f"within {h} SE", x, g.case, g.cohort, rows)
        ref = within_account(ctx, f"within {h} reference", x, ref_case, ref_cohort, rows)
        both = se["evaluable"] and ref["evaluable"]
        d = rep.difference_interval(se["estimate"], ref["estimate"]) if both else None
        del se["estimate"], ref["estimate"]
        out[h] = {"se": se, "reference": ref, "d_within": no_p_values(d)}
    return out


# --------------------------------------------------------------------------------------------
# 4.3 Overlap among the primaries
# --------------------------------------------------------------------------------------------


def correlations(ctx: Context) -> list[dict]:
    """Spearman correlations among the primaries on control and on case rows (pairwise)."""
    order = rep.PRIMARY_ORDER
    out = []
    for group in ("control", "case"):
        mask = ctx.groups.compared[group]
        for i, a in enumerate(order):
            for b in order[i + 1 :]:
                sa, sb = PRIMARIES[a], PRIMARIES[b]
                rows = mask & rep.defined_rows(sa, ctx.df) & rep.defined_rows(sb, ctx.df)
                n = ctx.log.show(f"correlation {group} {a} {b} rows", "rows", rows)
                rho = None
                if not isinstance(n, str) and n > 2:
                    rho = float(
                        spearmanr(ctx.values(sa.column)[rows], ctx.values(sb.column)[rows])[0]
                    )
                out.append({"group": group, "a": a, "b": b, "rows": n, "rho": rho})
    return out


def participation(ctx: Context) -> dict:
    """Shares of rows with a deposit, a real-money losing run, or both, and their AUCs."""
    deposit, real = ctx.positive(DEPOSITS), ctx.positive(REAL_LOSS)
    indicators = {"deposit": deposit, "real_loss_run": real, "both": deposit & real}
    every = np.ones(len(ctx.df), dtype=bool)
    out = {}
    for ind, mask in indicators.items():
        coverage = {
            name: rep.coverage_cells(
                f"participation {ind} {name}", rows, mask, ctx.population[name], ctx.log
            )
            for name, rows in ctx.groups.compared.items()
        }
        res = compare(ctx, f"participation {ind}", mask.astype(np.float64), every, ctx.week)
        del res["d"]  # registered: AUC and AUC_coh only
        out[ind] = {"coverage": coverage, **res}
    return out


# --------------------------------------------------------------------------------------------
# 4.4 Restricted and adjusted comparisons
# --------------------------------------------------------------------------------------------

# What each check holds fixed, as its reading names it (registration section 5).
FACTORS = {
    "4.4.1": "whether a player deposits and plays with real money",
    "4.4.2": "whether a player deposits",
    "4.4.3": "how many deposits a player makes",
    "4.4.4": "real-money rounds per session",
    "4.4.5": "the number of sessions",
}


def restricted_check(ctx: Context) -> tuple[list[dict], list[float]]:
    """Checks 4.4.1 to 4.4.5, and the quintile edges of 4.4.4."""
    g = ctx.groups
    deposit, real = ctx.positive(DEPOSITS), ctx.positive(REAL_LOSS)
    out = []

    def add(check: str, h: str, label: str, values, rows, stratum) -> None:
        res = compare(ctx, f"{check} {h}", values, rows, stratum)
        out.append({"check": check, "h": h, "label": label, **res})

    for h, spec in PRIMARIES.items():
        rows = rep.defined_rows(spec, ctx.df) & deposit & real
        add(
            "4.4.1",
            h,
            "deposit and real-money losing run",
            ctx.values(spec.column),
            rows,
            ctx.week,
        )

    h2 = PRIMARIES["H2"]
    rows = rep.defined_rows(h2, ctx.df) & deposit
    add("4.4.2", "H2", "deposit", ctx.values(h2.column), rows, ctx.week)

    links, deposits = ctx.values(LINKS), ctx.values(DEPOSITS)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(deposit, links / np.where(deposit, deposits, 1.0), np.nan)
    rows = deposit & real & ~np.isnan(links)
    add(
        "4.4.3",
        "H1",
        "links per deposit; deposit and real-money losing run",
        ratio,
        rows,
        ctx.week,
    )

    h3 = PRIMARIES["H3"]
    rounds = ctx.values(REAL_ROUNDS)
    rows = rep.defined_rows(h3, ctx.df) & ~np.isnan(rounds)
    edges = quintile_edges(rounds, g.control & rows)
    stratum = cross(ctx.week, np.digitize(np.nan_to_num(rounds), edges), N_QUINTILES)
    add("4.4.4", "H3", "week x real-money rounds quintile", ctx.values(h3.column), rows, stratum)

    h5 = PRIMARIES["H5"]
    sessions = ctx.values(SESSIONS)
    rows = rep.defined_rows(h5, ctx.df) & ~np.isnan(sessions)
    stratum = cross(ctx.week, session_code(np.nan_to_num(sessions, nan=1.0)), MAX_SESSIONS)
    add("4.4.5", "H5", "week x sessions", ctx.values(h5.column), rows, stratum)

    return out, edges.tolist()


# --------------------------------------------------------------------------------------------
# Readings (registration section 5, applied mechanically)
# --------------------------------------------------------------------------------------------


def above(b: dict | None, value: float) -> bool:
    return b is not None and b["lo"] is not None and b["lo"] > value


def below(b: dict | None, value: float) -> bool:
    return b is not None and b["hi"] is not None and b["hi"] < value


def contains(b: dict | None, value: float) -> bool:
    return b is not None and not above(b, value) and not below(b, value) and b["lo"] is not None


def tenure_reading(r: dict) -> str:
    d = r["banded"]["d"]
    if d is None:
        return "The banded D is not evaluable."
    if above(d, 0.0):
        return "The banded D interval lies above 0: tenure does not explain the cohort check."
    return (
        "The banded D interval does not lie above 0, so this check does not rule tenure out "
        f"(banded D {rep.fmt_interval(d)}, week-only D {rep.fmt_interval(r['week']['d'])})."
    )


def within_reading(r: dict) -> list[str]:
    se, d = r["se"]["auc"], r["d_within"]
    if se is None:
        return ["The SE within-account AUC is not evaluable."]
    out = []
    if above(se, 0.5):
        out.append("A rise before self-exclusion (SE AUC interval above 0.5).")
    if below(se, 0.5):
        out.append("A fall before self-exclusion (SE AUC interval below 0.5).")
    if d is None:
        out.append("D_within is not evaluable.")
    elif contains(se, 0.5) and above(d, 0.0):
        out.append(
            "The absence of the usual decline, not a rise (SE AUC interval contains 0.5, "
            "D_within interval above 0)."
        )
    elif contains(d, 0.0):
        out.append(
            "No evidence of change within a player beyond what the reference shows "
            "(D_within interval contains 0)."
        )
    return out or ["No registered reading applies."]


def restricted_reading(r: dict) -> str:
    d, factor = r["d"], FACTORS[r["check"]]
    if d is None:
        return "D is not evaluable."
    if above(d, 0.0):
        return f"The difference is not only a matter of {factor} (D interval above 0)."
    if contains(d, 0.0):
        return (
            f"The Supported outcome is read as mainly a difference in {factor} "
            "(D interval contains 0)."
        )
    return "No registered reading applies (D interval below 0)."


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def fmt_days(x: float) -> str:
    return f"{x:,.0f}"


def fmt_rho(r: dict) -> str:
    if r["rho"] is None:
        return f"- ({rep.fmt_count(r['rows'])} rows)"
    return f"{r['rho']:+.2f} ({rep.fmt_count(r['rows'])} rows)"


def accounts_cell(cmp: dict) -> str:
    return f"{rep.fmt_count(cmp['positive_accounts'])} / {rep.fmt_count(cmp['control_accounts'])}"


def render_tenure(md: Markdown, payload: dict) -> None:
    md.heading("4.1 Tenure")
    md.paragraph(
        "Tenure is the days from the account's first recorded Common session start to the ",
        "cutoff (protocol section 8.2). Rows of each group, with the share of the group.",
    )
    rows = []
    for name, t in payload["tenure_by_group"].items():
        row = {"Group": name.capitalize()}
        row |= {f"P{q}": fmt_days(v) for q, v in t["quantiles"].items()}
        row |= {
            f"Tenure {b}": rep.fmt_share(t["band_rows"][b], t["band_shares"][b])
            for b in TENURE_BANDS
        }
        rows.append(row)
    md.table(rep.frame(rows), "l" + "r" * (len(TENURE_QUANTILES) + len(TENURE_BANDS)))

    md.paragraph(
        "Each primary with week strata (as in the report) and with week x tenure-band strata."
    )
    rows = []
    for h, r in payload["tenure"].items():
        w, b = r["week"], r["banded"]
        rows.append(
            {
                "H": h,
                "AUC, week": rep.fmt_interval(w["auc"]),
                "AUC, banded": rep.fmt_interval(b["auc"]),
                "AUC_coh, week": rep.fmt_interval(w["auc_coh"]),
                "AUC_coh, banded": rep.fmt_interval(b["auc_coh"]),
                "D, week": rep.fmt_interval(w["d"]),
                "D, banded": rep.fmt_interval(b["d"]),
            }
        )
    md.table(rep.frame(rows), "l" * 7)

    md.paragraph(
        "Case against control rows within each tenure band (week strata). Accounts: case / "
        "control accounts with a pair."
    )
    rows = []
    for h, r in payload["tenure"].items():
        row = {"H": h}
        for b, res in r["within_band"].items():
            row[f"AUC, {b}"] = rep.fmt_interval(res["auc"])
            row[f"Accounts, {b}"] = accounts_cell(res["comparison"])
        rows.append(row)
    md.table(rep.frame(rows), "l" + "lr" * len(TENURE_BANDS))


def render_within(md: Markdown, payload: dict) -> None:
    md.heading("4.2 Within-account change")
    md.paragraph(
        "The within-account AUC: the stratum is the account, and an account's later rows are ",
        "compared with its own earlier rows. SE: case rows against cohort rows. Reference: ",
        "never-SE accounts whose last eligible cutoff is on or before ",
        f"{REFERENCE_LAST_CUTOFF:%Y-%m-%d}, with pseudo-activation 7 days after it; rows in the ",
        "30 days before it against rows more than 90 days before it. Accounts: accounts with ",
        "a pair. `D_within` = SE AUC - reference AUC.",
    )
    rows = []
    for h, r in payload["within"].items():
        rows.append(
            {
                "H": h,
                "SE accounts": rep.fmt_count(r["se"]["comparison"]["positive_accounts"]),
                "SE AUC [95% CI]": rep.fmt_interval(r["se"]["auc"]),
                "Reference accounts": rep.fmt_count(
                    r["reference"]["comparison"]["positive_accounts"]
                ),
                "Reference AUC [95% CI]": rep.fmt_interval(r["reference"]["auc"]),
                "D_within [95% CI]": rep.fmt_interval(r["d_within"]),
            }
        )
    md.table(rep.frame(rows), "lrlrll")


def render_overlap(md: Markdown, payload: dict) -> None:
    md.heading("4.3 Overlap among the primaries")
    md.paragraph(
        "Spearman correlations, pairwise complete, on each primary's compared rows. Point ",
        "estimates without intervals: rows of one account are not independent.",
    )
    corr = payload["correlations"]
    rows = [
        {
            "Pair": f"{r['a']} ~ {r['b']}",
            "Control rows": fmt_rho(r),
            "Case rows": fmt_rho(
                next(
                    c
                    for c in corr
                    if c["group"] == "case" and (c["a"], c["b"]) == (r["a"], r["b"])
                )
            ),
        }
        for r in corr
        if r["group"] == "control"
    ]
    md.table(rep.frame(rows), "lrr")

    md.paragraph(
        f"Participation: rows with `{DEPOSITS}` > 0 (deposit), with `{REAL_LOSS}` > 0 ",
        "(real-money losing run), and with both, within each group. AUC and AUC_coh are the ",
        "within-week AUCs of the 0/1 indicator (case or cohort rows against control rows).",
    )
    names = {"deposit": "Deposit", "real_loss_run": "Real-money losing run", "both": "Both"}
    rows = []
    for ind, r in payload["participation"].items():
        row = {"Indicator": names[ind]}
        for g in ("case", "control", "cohort"):
            c = r["coverage"][g]
            row[f"{g.capitalize()} rows"] = rep.fmt_share(
                c["rows_defined"], c["share_rows_defined"]
            )
        row["AUC [95% CI]"] = rep.fmt_interval(r["auc"])
        row["AUC_coh [95% CI]"] = rep.fmt_interval(r["auc_coh"])
        rows.append(row)
    md.table(rep.frame(rows), "lrrrll")


def render_restricted(md: Markdown, payload: dict) -> None:
    md.heading("4.4 Restricted and adjusted comparisons")
    edges = ", ".join(f"{e:.3g}" for e in payload["real_rounds_quintile_edges"])
    md.paragraph(
        "Accounts: case (or cohort) / control accounts with a pair. 4.4.3 compares ",
        "`REAL_loss_deposit_links` / `deposit_count` (7-day means over the same sessions). ",
        f"4.4.4 quintile edges of `{REAL_ROUNDS}` on control rows: {edges}.",
    )
    rows = [
        {
            "Check": r["check"],
            "H": r["h"],
            "Rows or strata": r["label"],
            "Accounts": accounts_cell(r["comparison"]),
            "AUC [95% CI]": rep.fmt_interval(r["auc"]),
            "Cohort accounts": accounts_cell(r["cohort_comparison"]),
            "AUC_coh [95% CI]": rep.fmt_interval(r["auc_coh"]),
            "D [95% CI]": rep.fmt_interval(r["d"]),
        }
        for r in payload["restricted"]
    ]
    md.table(rep.frame(rows), "llllllll")


def render_readings(md: Markdown, payload: dict) -> None:
    md.heading("Readings (registration section 5, applied mechanically)")
    md.paragraph("Descriptive. No reading changes an outcome of the exploratory tests.")
    items = [f"**4.1, {h}.** {tenure_reading(r)}" for h, r in payload["tenure"].items()]
    items += [f"**4.2, {h}.** {' '.join(within_reading(r))}" for h, r in payload["within"].items()]
    items += [
        f"**{r['check']}, {r['h']}.** {restricted_reading(r)}" for r in payload["restricted"]
    ]
    md.bullets(items)


def render_provenance(md: Markdown, payload: dict) -> None:
    prov, cfg = payload["provenance"], payload["config"]
    git = prov["code"]["git"]
    if git["dirty"] is None:
        tree = " (working tree state unknown)"
    else:
        tree = " plus uncommitted changes" if git["dirty"] else ""
    code = ", ".join(f"`{k}` sha256 `{v}`" for k, v in prov["code"]["sha256"].items())
    packages = ", ".join(f"{k} {v}" for k, v in prov["packages"].items())
    md.heading("Provenance")
    md.bullets(
        [
            (
                f"Snapshot: `data/processed/{prov['snapshot_file']}`, sha256 "
                f"`{prov['snapshot_sha256']}`. Tenure from the Training Common sessions."
            ),
            (
                f"Registration sha256 `{prov['follow_up_doc_sha256']}`. Design doc sha256 "
                f"`{prov['design_doc_sha256']}`."
            ),
            f"Code: ante-research HEAD `{git['commit'] or 'unknown'}`{tree}. {code}.",
            (
                f"Bootstrap: {cfg['n_boot']:,} account resamples, seed {cfg['seed']}, the same "
                "resamples as the exploratory tests. Interval: two-sided 95% BCa. Evaluability "
                f"minimum: {cfg['min_accounts']} accounts per side."
            ),
            f"Packages: {packages}. Run finished {prov['run_finished_utc'][:19]} UTC.",
            "Full results: `reports/exploratory-follow-up.json`.",
        ]
    )


def render(payload: dict, disclosure_checked: bool = False) -> str:
    md = Markdown()
    md.heading("Follow-up checks of the exploratory hypothesis tests (descriptive)", 1)
    doc = payload["provenance"]["follow_up_doc"]
    md.paragraph(
        f"**Registration:** [{doc}](../{doc}). **Qualifies:** ",
        "[exploratory-tests.md](exploratory-tests.md). Descriptive only: no p-values and no ",
        "outcomes, and nothing here changes an outcome of the exploratory tests or selects a ",
        "feature. Intervals are uncorrected.",
    )
    render_provenance(md, payload)
    md.heading("Population")
    md.raw(rep.population_table(payload["population"]))
    render_tenure(md, payload)
    render_within(md, payload)
    render_overlap(md, payload)
    render_restricted(md, payload)
    render_readings(md, payload)
    notes = [
        (
            "Ties count one half, and every pair has equal weight, so accounts with more rows "
            "weigh more."
        ),
        "Within-account comparisons publish no stratum count, because their strata are accounts.",
        (
            f"`{rep.SMALL}` marks a cell of 1 to 4 accounts; `{rep.SUPPRESSED}` a larger cell "
            "hidden so that a small one cannot be derived."
        ),
    ]
    if disclosure_checked:
        notes.append(
            "No published cell covers fewer than 5 accounts, and neither does a complement or "
            "the difference between two nested published counts (checked before writing)."
        )
    md.heading("Method notes")
    md.bullets(notes)
    return md.text()


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


def check_registration() -> str:
    """The registration's SHA-256, after checking it is the approved version."""
    sha = sha256_file(FOLLOW_UP_DOC)
    if sha != FOLLOW_UP_SHA256:
        raise ValueError(
            f"{FOLLOW_UP_DOC.name} has sha256 {sha}, but the checks are pinned to the approved "
            f"version ({FOLLOW_UP_SHA256})."
        )
    return sha


def training_tenure(df: pd.DataFrame) -> np.ndarray:
    """Days from each account's first Training Common session start to the row's cutoff."""
    sess = read_common("train", "sessions", ["player_id", "start_utc"])
    sess = sess[sess["player_id"].isin(df["player_id"].unique())]
    return days_since(sess.groupby("player_id")["start_utc"].min(), df)


def analyze(ctx: Context) -> dict:
    steps = ["tenure", "within", "overlap", "restricted"]
    out = {}
    for step in tqdm(steps, desc="checks"):
        if step == "tenure":
            out["tenure_by_group"] = tenure_by_group(ctx)
            out["tenure"] = tenure_check(ctx)
        elif step == "within":
            out["within"] = within_check(ctx)
        elif step == "overlap":
            out["correlations"] = correlations(ctx)
            out["participation"] = participation(ctx)
        else:
            out["restricted"], out["real_rounds_quintile_edges"] = restricted_check(ctx)
    return out


def build_provenance(started: datetime, snapshots: Path, train_sha: str, sha: dict) -> dict:
    return {
        "run_started_utc": started.isoformat(),
        "run_finished_utc": datetime.now(UTC).isoformat(),
        "snapshot_file": snapshots.name,
        "snapshot_sha256": train_sha,
        "follow_up_doc": FOLLOW_UP_DOC.relative_to(PROJ_ROOT).as_posix(),
        "follow_up_doc_sha256": sha["follow_up"],
        "design_doc_sha256": sha["design"],
        "code": {
            "git": git_state(PROJ_ROOT),
            "sha256": {
                "ante/hypotheses.py": sha256_file(Path(hyp.__file__)),
                "ante/reports/hypotheses.py": sha256_file(Path(rep.__file__)),
                "ante/reports/hypotheses_follow_up.py": sha256_file(Path(__file__)),
            },
        },
        "packages": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
    }


@app.command()
def main(
    snapshots: Annotated[
        Path, typer.Option(help="Training snapshot table; must be the locked file (hash-checked).")
    ] = PROCESSED_DATA_DIR / "snapshots_train_r7d.parquet",
    report: Annotated[Path, typer.Option(help="Markdown report to write.")] = REPORTS_DIR
    / "exploratory-follow-up.md",
    results: Annotated[Path, typer.Option(help="JSON results to write.")] = REPORTS_DIR
    / "exploratory-follow-up.json",
    n_boot: Annotated[int, typer.Option(help="Account bootstrap resamples.")] = hyp.N_BOOT,
    seed: Annotated[int, typer.Option(help="Seed of the bootstrap generator.")] = hyp.SEED,
):
    """Run the registered follow-up checks on Training and write the report."""
    started = datetime.now(UTC)
    sha = {"follow_up": check_registration(), "design": rep.check_design()}
    df, _, train_sha = rep.load_training(snapshots)
    groups = rep.define_groups(df)
    log = rep.Disclosure(groups.account, groups.n_se + groups.n_never)
    population = rep.describe_population(groups, log)

    logger.info("Reading Training Common sessions for tenure")
    tenure = training_tenure(df)

    logger.info(f"Drawing {n_boot} account resamples (seed {seed})")
    counts = hyp.bootstrap_counts(groups.n_se, groups.n_never, n_boot=n_boot, seed=seed)
    ctx = Context(df, groups, counts, log, population, tenure)
    out = analyze(ctx)
    log.check()

    payload = {
        "provenance": build_provenance(started, snapshots, train_sha, sha),
        "config": {"n_boot": n_boot, "seed": seed, "min_accounts": hyp.MIN_ACCOUNTS},
        "population": population,
        **out,
    }
    write_public_text(results, json.dumps(jsonable(payload), indent=2, allow_nan=False) + "\n")
    write_public_text(report, render(payload, disclosure_checked=True))
    logger.success(f"Wrote {report} and {results}")


if __name__ == "__main__":
    app()
