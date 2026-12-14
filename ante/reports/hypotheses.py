"""Run the exploratory Training tests of H1, H2, H3, and H5.

Implements the pre-registered design in `docs/exploratory-hypothesis-tests.md` exactly.
Reads only the Training snapshot table (the needed columns) and its sidecar. Validation and
Internal Test are not read.

Outputs (aggregates only; every published count passes `ante.disclosure`, with complementary
suppression wherever a group total is published or derivable):

- `reports/exploratory-tests.md`, the report;
- `reports/exploratory-tests.json`, the results with provenance, configuration, and seed.

Run: `uv run python -m ante.reports.hypotheses`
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
import pyarrow.parquet as pq
import scipy
from tqdm import tqdm
import typer

from ante import hypotheses as hyp
from ante.config import PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from ante.disclosure import (
    K_MIN,
    DisclosureError,
    check_complements,
    is_small,
    small_label,
    suppression_mask,
)
from ante.ml_release import git_state
from ante.reports.common import Markdown, jsonable, md_table, sha256_file, write_public_text
from ante.snapshots import LOCKED_TRAIN_SHA256

DESIGN_DOC = PROJ_ROOT / "docs" / "exploratory-hypothesis-tests.md"
# Descriptive checks of how the outcomes may be read, registered after this report.
FOLLOW_UP_DOC = PROJ_ROOT / "docs" / "exploratory-hypothesis-follow-up.md"
FEATURE_SETS_FILE = PROJ_ROOT / "docs" / "exploratory-hypothesis-tests-feature-sets.json"
# Fingerprint of the pre-registered design; the tests refuse to run on any other version.
DESIGN_SHA256 = "63d2f125f09da17213027467d575836b5370effce6659ae653786aa39d7c1763"
# Counts of the locked Training table, the exact table the design was written for.
EXPECTED = {"rows": 35_276, "case_rows": 439, "case_accounts": 257, "se": 360, "never": 6_276}

# A defined-share difference is listed in the notes once |evaluability AUC - 0.5| reaches this
# (the evaluability AUC is 0.5 + half the difference, so 0.05 means 10 percentage points).
EVALUABILITY_NOTE_MIN = 0.05

SMALL = small_label()  # a cell of 1 to K_MIN - 1 accounts
SUPPRESSED = "suppressed"  # a larger cell hidden so that a small one cannot be derived from it

app = typer.Typer(help=__doc__.splitlines()[0])


# --------------------------------------------------------------------------------------------
# Tested columns (design section 2)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    h: str
    column: str
    condition: str | None  # compared among rows where this column is > 0
    expected: str  # "higher" or "lower" in case rows
    primary: bool = False

    @property
    def history_conditioned(self) -> bool:
        return "__chg_" in self.column


# Loss-run conditions: compare only rows with at least one losing run to chase.
REAL_LOSS_7D = "feat__f1__REAL_loss_runs__mean_7d"
REAL_LOSS_30D = "feat__f1__REAL_loss_runs__mean_30d"
BONUS_LOSS_7D = "feat__f1__BONUS_loss_runs__mean_7d"

# Rows of the tables in design sections 2.1 (primaries) and 2.2 (secondaries), in that order.
SPECS = [
    # Primaries
    Spec("H1", "feat__f1__REAL_loss_deposit_links__mean_7d", REAL_LOSS_7D, "higher", True),
    Spec("H2", "feat__f0__deposit_count__mean_7d", None, "higher", True),
    Spec("H3", "feat__f0__REAL_stake_cv__mean_7d", None, "higher", True),
    Spec("H5", "feat__act__n_rounds_7d", None, "higher", True),
    # H1 secondaries
    Spec("H1", "feat__f1__REAL_loss_deposit_links__mean_7d", None, "higher"),
    Spec("H1", "feat__f1__REAL_loss_deposit_links__max_7d", REAL_LOSS_7D, "higher"),
    Spec("H1", "feat__f1__REAL_loss_deposit_links__mean_30d", REAL_LOSS_30D, "higher"),
    Spec("H1", "feat__f1__BONUS_loss_deposit_links__mean_7d", BONUS_LOSS_7D, "higher"),
    Spec("H1", "feat__f1__REAL_mean_loss_to_deposit_seconds__mean_7d", None, "lower"),
    Spec("H1", "feat__f1__REAL_loss_deposit_links__chg_7d", None, "higher"),
    # H2 secondaries
    Spec("H2", "feat__act__deposit_eur_7d", None, "higher"),
    Spec("H2", "feat__f0__deposit_amount_eur__mean_7d", None, "higher"),
    Spec("H2", "feat__act__deposit_eur_30d", None, "higher"),
    Spec("H2", "feat__f0__deposit_count__max_7d", None, "higher"),
    Spec("H2", "feat__f0__deposit_count__mean_30d", None, "higher"),
    Spec("H2", "feat__f0__mean_deposit_gap_seconds__mean_7d", None, "lower"),
    Spec("H2", "feat__f0__deposit_count__chg_7d", None, "higher"),
    # H3 secondaries
    Spec("H3", "feat__f0__REAL_mean_stake_eur__mean_7d", None, "higher"),
    Spec("H3", "feat__f0__REAL_median_stake_eur__mean_7d", None, "higher"),
    Spec("H3", "feat__f0__REAL_max_stake_eur__max_7d", None, "higher"),
    Spec("H3", "feat__f0__REAL_std_stake_sample_eur__mean_7d", None, "higher"),
    Spec("H3", "feat__f0__BONUS_stake_cv__mean_7d", None, "higher"),
    Spec("H3", "feat__f1__REAL_game_adjacent_same_game_change_fraction__mean_7d", None, "higher"),
    Spec("H3", "feat__f0__REAL_mean_stake_eur__chg_7d", None, "higher"),
    Spec("H3", "feat__f0__REAL_stake_cv__chg_7d", None, "higher"),
    # H5 secondaries
    Spec("H5", "feat__act__n_sessions_7d", None, "higher"),
    Spec("H5", "feat__act__n_rounds_30d", None, "higher"),
    Spec("H5", "feat__f0__REAL_rounds__mean_7d", None, "higher"),
    Spec("H5", "feat__f0__session_duration_seconds__mean_7d", None, "higher"),
    Spec("H5", "feat__f0__REAL_rounds_per_minute__mean_7d", None, "higher"),
    Spec("H5", "feat__f0__REAL_rounds__chg_7d", None, "higher"),
]
PRIMARY_ORDER = ["H1", "H2", "H3", "H5"]
ID_COLUMNS = ["player_id", "cutoff", "net_id", "followup_complete_30d", "days_to_first_se", "y_30"]


# --------------------------------------------------------------------------------------------
# Disclosure
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """An exact count shown in the report, and the rows or accounts behind it."""

    name: str
    kind: str  # "rows" or "accounts"
    members: np.ndarray  # mask over Training rows, or over bootstrap accounts


class Disclosure:
    """Decides which counts are shown exactly, and checks everything shown before writing.

    No shown number may reveal a set of 1 to `K_MIN - 1` accounts:

    - A partition with a published total (the Population table) goes through `hide`, with
      complementary suppression.
    - Any other count goes through `show`. It is shown only if it covers no small set itself,
      and if it differs by no small set from a shown count of the same kind that it is nested
      in or contains, because the larger minus the smaller gives that difference away. Counts
      are decided in the order they are offered, so earlier ones take precedence.
    """

    def __init__(self, account: np.ndarray, n_all: int) -> None:
        self.account = account  # bootstrap account index of each Training row
        self.n_all = n_all
        self.partitions: list[tuple[str, pd.Series]] = []
        self.cells: list[Cell] = []

    def accounts_of(self, rows: np.ndarray) -> np.ndarray:
        """The accounts behind some rows, as a mask over bootstrap accounts."""
        out = np.zeros(self.n_all, dtype=bool)
        out[self.account[rows]] = True
        return out

    def accounts_behind(self, kind: str, members: np.ndarray) -> int:
        return int(members.sum()) if kind == "accounts" else n_accounts(self.account[members])

    def hide(
        self,
        name: str,
        counts: dict,
        accounts: dict | None = None,
        *,
        total_known: bool = False,
    ) -> dict:
        """`counts` with each cell of 1 to 4 accounts, and its complements, replaced by a marker.

        `accounts` gives the distinct accounts behind each cell and defaults to the counts
        (for counts of accounts). `total_known` says the group's total is published, so the
        hidden set must be large enough that the total cannot give a small cell back. Shown
        cells must still be passed to `register` to take part in the nesting checks.
        """
        acc = pd.Series(counts if accounts is None else accounts, dtype=np.int64)
        hidden = suppression_mask(acc, total_known=total_known)

        shown = acc[~hidden]
        if total_known and hidden.any():
            # Total minus the shown cells gives the sum of the hidden ones.
            shown = pd.concat([shown, pd.Series({"hidden cells": int(acc[hidden].sum())})])
        self.partitions.append((name, shown))

        return {
            key: (SMALL if is_small(acc[key]) else SUPPRESSED) if hidden[key] else int(value)
            for key, value in counts.items()
        }

    def register(self, name: str, kind: str, members: np.ndarray) -> None:
        """Note a count already shown, so that later counts are checked against it."""
        self.cells.append(Cell(name, kind, members))

    def show(self, name: str, kind: str, members: np.ndarray) -> int | str:
        """The exact count of `members`, or its marker if showing it could reveal a small set."""
        if is_small(self.accounts_behind(kind, members)):
            return SMALL

        cell = Cell(name, kind, members)
        if self.small_difference(cell, self.cells) is not None:
            return SUPPRESSED

        self.cells.append(cell)
        return int(members.sum())

    def small_difference(self, cell: Cell, shown: list[Cell]) -> Cell | None:
        """A count in `shown` that is nested with `cell` and differs from it by a small set."""
        for other in shown:
            if other.kind != cell.kind:
                continue
            if not (cell.members & ~other.members).any():
                difference = other.members & ~cell.members
            elif not (other.members & ~cell.members).any():
                difference = cell.members & ~other.members
            else:
                continue  # not nested: neither count minus the other is a set of accounts
            if is_small(self.accounts_behind(cell.kind, difference)):
                return other
        return None

    def check(self) -> None:
        """Raise `DisclosureError` if a shown or derivable count covers 1 to 4 accounts."""
        check_complements(self.partitions)
        for i, cell in enumerate(self.cells):
            if is_small(self.accounts_behind(cell.kind, cell.members)):
                raise DisclosureError(f"{cell.name}: a count of 1 to {K_MIN - 1} accounts")
            other = self.small_difference(cell, self.cells[:i])
            if other is not None:
                raise DisclosureError(f"{cell.name} and {other.name} differ by a small set")


def n_accounts(account: np.ndarray) -> int:
    return len(np.unique(account))


def coverage_cells(
    name: str, mask: np.ndarray, defined: np.ndarray, total: dict, log: Disclosure
) -> dict:
    """Rows and accounts of one group on which a column is defined, as published.

    `total` is the group's published row and account count from the Population table.
    """
    rows = log.show(f"{name} rows defined", "rows", mask & defined)
    accounts = log.show(f"{name} accounts defined", "accounts", log.accounts_of(mask & defined))

    def share(count: int | str, base: int | str) -> float | None:
        # A share with a hidden base or count would give the hidden number back.
        exact = not isinstance(count, str) and not isinstance(base, str) and base > 0
        return count / base if exact else None

    return {
        "rows": total["rows"],
        "rows_defined": rows,
        "share_rows_defined": share(rows, total["rows"]),
        "accounts": total["accounts"],
        "accounts_defined": accounts,
        "share_accounts_defined": share(accounts, total["accounts"]),
    }


def comparison_summary(
    name: str,
    est: hyp.RatioEstimate,
    positive_rows: np.ndarray,
    control_rows: np.ndarray,
    log: Disclosure,
) -> dict:
    """Weeks, pairs, and accounts behind one AUC; pairs and accounts hidden if a side is small.

    `positive_rows` and `control_rows` are the Training rows of each side that are in a pair.
    """
    if is_small(est.pos_accounts) or is_small(est.neg_accounts):
        hidden = f"{SMALL} accounts"
        return {
            "weeks": est.weeks,
            "pairs": hidden,
            "positive_accounts": hidden,
            "control_accounts": hidden,
        }

    positive = log.accounts_of(positive_rows)
    control = log.accounts_of(control_rows)
    return {
        "weeks": est.weeks,
        "pairs": est.pairs,
        "positive_accounts": log.show(f"{name} positive accounts", "accounts", positive),
        "control_accounts": log.show(f"{name} control accounts", "accounts", control),
    }


# --------------------------------------------------------------------------------------------
# Inputs: design, feature sets, and Training table
# --------------------------------------------------------------------------------------------


def check_design() -> str:
    """The design doc's SHA-256, after checking it is the pre-registered version."""
    design_sha = sha256_file(DESIGN_DOC)
    if design_sha != DESIGN_SHA256:
        raise ValueError(
            f"{DESIGN_DOC.name} has sha256 {design_sha}, but the tests are pinned to the "
            f"pre-registered version ({DESIGN_SHA256})."
        )
    return design_sha


def check_feature_sets() -> None:
    """Every tested column belongs to its hypothesis's pre-registered column set."""
    sets = json.loads(FEATURE_SETS_FILE.read_text())["hypotheses"]
    outside = [s for s in SPECS if s.column not in sets[s.h]["columns"]]
    if outside:
        listed = ", ".join(f"{s.h} {s.column}" for s in outside)
        raise ValueError(f"Not in the {FEATURE_SETS_FILE.name} column sets: {listed}")


def load_training(snapshots: Path) -> tuple[pd.DataFrame, dict, str]:
    """The needed Training columns, the sidecar, and the table's SHA-256, after every check."""
    meta = json.loads(snapshots.with_suffix(".json").read_text())
    if meta["partition"] != "train":
        raise ValueError("The exploratory tests run on Training only")

    logger.info("Hashing the snapshot table")
    train_sha = sha256_file(snapshots)
    if train_sha != LOCKED_TRAIN_SHA256:
        raise ValueError(
            f"{snapshots} has sha256 {train_sha}, but the pre-registered design is pinned to "
            f"the locked Training table ({LOCKED_TRAIN_SHA256}). --snapshots can only point to a "
            "copy of that exact file; running the tests on any other table needs a new design."
        )

    columns = sorted({s.column for s in SPECS} | {s.condition for s in SPECS if s.condition})
    table = pq.read_table(snapshots, columns=ID_COLUMNS + columns)
    for column in columns:
        if table.schema.field(column).type != pa.float64():
            raise TypeError(f"{column} is not float64")

    df = table.to_pandas()
    if len(df) != EXPECTED["rows"]:
        raise ValueError(f"Expected {EXPECTED['rows']} rows, got {len(df)}")
    return df, meta, train_sha


# --------------------------------------------------------------------------------------------
# Groups (design section 3)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Groups:
    """Row masks and indexes shared by every test, aligned with the Training rows."""

    case: np.ndarray
    control: np.ndarray
    cohort: np.ndarray
    excluded: np.ndarray
    stratum: np.ndarray
    account: np.ndarray  # bootstrap index: SE accounts first, each block sorted by player_id
    n_se: int
    n_never: int

    @property
    def compared(self) -> dict[str, np.ndarray]:
        return {"case": self.case, "control": self.control, "cohort": self.cohort}


def week_strata(df: pd.DataFrame) -> np.ndarray:
    """The pooled cutoff week (protocol section 5); a project mapping is not supported yet."""
    if df["net_id"].notna().any():
        raise NotImplementedError(
            "net_id is attached: the design then needs project-week as the primary stratum "
            "with the pooled result next to it; extend this script before running"
        )
    return hyp.stratum_codes(df["cutoff"].to_numpy().astype("datetime64[ns]").view("i8"))


def account_index(df: pd.DataFrame) -> tuple[np.ndarray, int, int]:
    """Each row's bootstrap account index, and the numbers of SE and never-SE accounts.

    SE accounts (a first activation after an eligible cutoff) come first, then never-SE
    accounts, each block sorted by `player_id` (design appendix A, Resampling).
    """
    se_flag = df["days_to_first_se"].notna().groupby(df["player_id"]).any()
    se_ids = np.sort(se_flag.index[se_flag].to_numpy().astype(str))
    never_ids = np.sort(se_flag.index[~se_flag].to_numpy().astype(str))

    index = pd.Series(np.arange(len(se_ids) + len(never_ids)), index=np.r_[se_ids, never_ids])
    account = index.loc[df["player_id"].astype(str)].to_numpy()
    return account, len(se_ids), len(never_ids)


def check_expected_counts(groups: Groups) -> None:
    """The groups have the sizes of the locked Training table the design was written for."""
    actual = {
        "case_rows": int(groups.case.sum()),
        "case_accounts": n_accounts(groups.account[groups.case]),
        "se": groups.n_se,
        "never": groups.n_never,
    }
    for key, value in actual.items():
        if value != EXPECTED[key]:
            raise ValueError(f"{key}: expected {EXPECTED[key]}, got {value}")


def define_groups(df: pd.DataFrame) -> Groups:
    """Case, control, cohort, and excluded rows, the week strata, and the account index."""
    account, n_se, n_never = account_index(df)
    se_row = account < n_se

    days_to_se = df["days_to_first_se"].to_numpy(dtype=np.float64)
    follow = df["followup_complete_30d"].to_numpy(dtype=bool)
    case = df["y_30"].to_numpy() == 1
    control = ~se_row & follow
    cohort = se_row & (np.nan_to_num(days_to_se, nan=-1.0) > 90)

    if not follow[case].all():
        raise ValueError("A case row lacks complete 30-day follow-up")
    if (case & ~se_row).any() or (case & cohort).any():
        raise ValueError("Case rows must be SE-account rows and disjoint from cohort rows")

    groups = Groups(
        case=case,
        control=control,
        cohort=cohort,
        excluded=~(case | control | cohort),
        stratum=week_strata(df),
        account=account,
        n_se=n_se,
        n_never=n_never,
    )
    check_expected_counts(groups)
    return groups


def register_totals(groups: Groups, status: dict, log: Disclosure) -> None:
    """Note the shown Training totals: all rows, all accounts, and SE and never-SE accounts."""
    log.register("all rows", "rows", np.ones(len(groups.account), dtype=bool))
    log.register("all accounts", "accounts", np.ones(log.n_all, dtype=bool))

    se_accounts = np.arange(log.n_all) < groups.n_se
    for name, members in (("se", se_accounts), ("never", ~se_accounts)):
        if not isinstance(status[name], str):
            log.register(f"{name} accounts", "accounts", members)


def describe_population(groups: Groups, log: Disclosure) -> dict:
    """Rows and accounts per group and in total, as published."""
    masks = {**groups.compared, "excluded": groups.excluded}
    rows = {name: int(mask.sum()) for name, mask in masks.items()}
    accounts = {name: n_accounts(groups.account[mask]) for name, mask in masks.items()}
    n_all = groups.n_se + groups.n_never

    status = log.hide("SE status", {"se": groups.n_se, "never": groups.n_never}, total_known=True)
    register_totals(groups, status, log)

    # The four groups partition the Training rows, whose total is published.
    shown_rows = log.hide("population rows", rows, accounts, total_known=True)
    for name, mask in masks.items():
        if not isinstance(shown_rows[name], str):
            log.register(f"{name} rows", "rows", mask)

    # Each group's accounts lie within a published total, so the accounts outside it are
    # derivable: case and cohort within SE accounts, control within never-SE, excluded within
    # all. A count that survives that is also checked against every other shown account count.
    parents = {"case": groups.n_se, "control": groups.n_never, "cohort": groups.n_se}
    shown_accounts = {}
    for name, n in accounts.items():
        outside = parents.get(name, n_all) - n
        shown = log.hide(f"{name} accounts", {"in": n, "out": outside}, total_known=True)["in"]
        if not isinstance(shown, str):
            shown = log.show(f"{name} accounts", "accounts", log.accounts_of(masks[name]))
        shown_accounts[name] = shown

    # Case accounts that also have cohort rows. The cohort check compares case rows with the
    # cohort rows of a partly different set of accounts, and this count says how different.
    both = log.accounts_of(groups.case) & log.accounts_of(groups.cohort)
    case_with_cohort = log.show("case accounts with cohort rows", "accounts", both)

    return {
        **{name: {"rows": shown_rows[name], "accounts": shown_accounts[name]} for name in masks},
        "case_accounts_with_cohort_rows": case_with_cohort,
        "se_accounts": status["se"],
        "never_se_accounts": status["never"],
        "all_accounts": n_all,
        "all_rows": len(groups.account),
        "weeks": len(np.unique(groups.stratum)),
        "case_weeks": len(np.unique(groups.stratum[groups.case])),
    }


# --------------------------------------------------------------------------------------------
# Analysis (design section 4)
# --------------------------------------------------------------------------------------------

# The p-values each statistic publishes. Only primaries are tested: the AUC both ways (p for
# Holm, p_opp for "Rejected") and D one-sided (p_D); AUC_coh and the evaluability AUC get
# intervals only (design sections 2.2, 2.4, 4.3, and 4.4).
P_VALUES_PRIMARY = {"auc": ("p", "p_opp"), "d": ("p",)}


def defined_rows(spec: Spec, df: pd.DataFrame) -> np.ndarray:
    """Rows on which the column is non-null and, if it has one, meets its condition."""
    defined = df[spec.column].notna().to_numpy()
    if spec.condition:
        condition = df[spec.condition].to_numpy(dtype=np.float64)
        defined = defined & (np.nan_to_num(condition, nan=0.0) > 0)
    return defined


def interval(est: hyp.RatioEstimate, null: float = 0.5) -> dict | None:
    """The BCa interval and p-values of one AUC estimate (None if no resample has a pair)."""
    if not np.isfinite(est.boot).any():
        return None
    return hyp.bca(est.theta, est.boot, est.jack, null=null).to_dict()


def difference_interval(main: hyp.RatioEstimate, coh: hyp.RatioEstimate) -> dict:
    """The BCa interval and p-values of `D = AUC - AUC_coh`, with both terms recomputed."""
    return hyp.bca(
        main.theta - coh.theta, main.boot - coh.boot, main.jack - coh.jack, null=0.0
    ).to_dict()


def keep_registered_p_values(res: dict, primary: bool) -> None:
    """Drop, in place, every p-value the design does not register for this column."""
    keep = P_VALUES_PRIMARY if primary else {}
    for key in ("auc", "auc_coh", "d", "evaluability_auc"):
        if res[key] is None:
            continue
        for p in ("p", "p_opp"):
            if p not in keep.get(key, ()):
                del res[key][p]


def paired_rows(kept: np.ndarray, est: hyp.RatioEstimate) -> np.ndarray:
    """The Training rows in a pair, from an estimate made on the `kept` rows."""
    out = np.zeros(len(kept), dtype=bool)
    out[np.flatnonzero(kept)[est.in_pair]] = True
    return out


def analyze(
    spec: Spec,
    df: pd.DataFrame,
    groups: Groups,
    counts: np.ndarray,
    population: dict,
    log: Disclosure,
) -> dict:
    """Every statistic of one column (design sections 2.4 and 4)."""
    x = df[spec.column].to_numpy(dtype=np.float64)  # as stored, never float32
    defined = defined_rows(spec, df)
    case, control, cohort = groups.case, groups.control, groups.cohort

    def run(positive, values, keep):
        return hyp.estimate(
            values[keep], positive[keep], groups.stratum[keep], groups.account[keep], counts
        )

    main_rows = (case | control) & defined
    coh_rows = (cohort | control) & defined
    main = run(case, x, main_rows)
    coh = run(cohort, x, coh_rows)
    ev = run(case, defined.astype(np.float64), case | control)
    main_ok, coh_ok = hyp.evaluable(main), hyp.evaluable(coh)

    # Counts are offered to the disclosure log in reading order: coverage, then comparisons.
    tag = f"{spec.h} {spec.column}"
    coverage = {
        name: coverage_cells(f"{tag} {name}", mask, defined, population[name], log)
        for name, mask in groups.compared.items()
    }
    main_paired = paired_rows(main_rows, main)
    coh_paired = paired_rows(coh_rows, coh)
    comparison = comparison_summary(
        f"{tag} case vs control", main, main_paired & case, main_paired & control, log
    )
    cohort_comparison = comparison_summary(
        f"{tag} cohort vs control", coh, coh_paired & cohort, coh_paired & control, log
    )

    res = {
        "h": spec.h,
        "column": spec.column,
        "primary": spec.primary,
        "condition": spec.condition,
        "expected": spec.expected,
        "history_conditioned": spec.history_conditioned,
        "coverage": coverage,
        "comparison": comparison,
        "cohort_comparison": cohort_comparison,
        "evaluable": main_ok,
        "cohort_evaluable": coh_ok,
        "auc": interval(main) if main_ok else None,
        "auc_coh": interval(coh) if main_ok and coh_ok else None,
        "d": difference_interval(main, coh) if main_ok and coh_ok else None,
        "evaluability_auc": interval(ev),
    }
    keep_registered_p_values(res, spec.primary)
    return res


def consistency(r: dict, alpha: float) -> dict:
    """Whether each p-value agrees with the matching one-sided BCa bound at `alpha`."""
    out = {}
    if r["d"] is not None:
        out["p_d_le_alpha"] = r["p_d"] <= alpha
        out["d_lower_one_sided_gt_0"] = r["d"]["lower_one_sided"] > 0
    if r["auc"] is not None:
        out["p_le_alpha"] = r["auc"]["p"] <= alpha
        out["auc_lower_one_sided_gt_half"] = r["auc"]["lower_one_sided"] > 0.5
    return out


def apply_holm(results: list[dict], alpha: float = hyp.ALPHA) -> None:
    """Holm over the primaries, then the outcome rule of design section 5, in place."""
    prim = {r["h"]: r for r in results if r["primary"]}

    # A non-evaluable primary enters Holm with p = 1.
    p_raw = [prim[h]["auc"]["p"] if prim[h]["evaluable"] else 1.0 for h in PRIMARY_ORDER]
    p_opp = [prim[h]["auc"]["p_opp"] if prim[h]["evaluable"] else 1.0 for h in PRIMARY_ORDER]
    p_holm, p_opp_holm = hyp.holm(p_raw), hyp.holm(p_opp)

    for i, h in enumerate(PRIMARY_ORDER):
        r = prim[h]
        r["p"], r["p_holm"] = p_raw[i], float(p_holm[i])
        r["p_opp"], r["p_opp_holm"] = p_opp[i], float(p_opp_holm[i])
        r["p_d"] = r["d"]["p"] if r["d"] is not None else None
        r["outcome"], r["reason"] = hyp.outcome(
            r["evaluable"], r["p_holm"], r["p_opp_holm"], r["cohort_evaluable"], r["p_d"], alpha
        )
        checks = consistency(r, alpha)
        if checks:
            r["consistency"] = checks


def build_provenance(
    started: datetime, snapshots: Path, meta: dict, train_sha: str, design_sha: str
) -> dict:
    git = git_state(PROJ_ROOT)
    return {
        "run_started_utc": started.isoformat(),
        "run_finished_utc": datetime.now(UTC).isoformat(),
        "snapshot_file": snapshots.name,
        "snapshot_sha256": train_sha,
        "snapshot_sidecar_provenance": meta["provenance"],
        "snapshot_config": meta["config"],
        "design_doc": DESIGN_DOC.relative_to(PROJ_ROOT).as_posix(),
        "design_doc_sha256": design_sha,
        "feature_sets_file": FEATURE_SETS_FILE.relative_to(PROJ_ROOT).as_posix(),
        "feature_sets_sha256": sha256_file(FEATURE_SETS_FILE),
        "code": {
            "git": {**git, "note": "HEAD plus uncommitted changes" if git["dirty"] else None},
            "sha256": {
                "ante/hypotheses.py": sha256_file(Path(hyp.__file__)),
                "ante/reports/hypotheses.py": sha256_file(Path(__file__)),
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


def build_config(n_boot: int, seed: int) -> dict:
    return {
        "n_boot": n_boot,
        "seed": seed,
        "rng": "numpy.random.default_rng(seed); per resample Generator.integers(0, n_se, n_se) "
        "then Generator.integers(0, n_never, n_never), accounts sorted by player_id",
        "alpha": hyp.ALPHA,
        "interval": "two-sided 95% BCa, numpy.quantile linear",
        "min_accounts": hyp.MIN_ACCOUNTS,
        "stratum": "cutoff week (pooled weekly queue, protocol section 5); net_id is null on every row",
        "holm_m": len(PRIMARY_ORDER),
        "disclosure_min_accounts": K_MIN,
    }


# --------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------


def fmt_estimate(x: float | None) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.3f}"


def fmt_p(x: float | None) -> str:
    return "-" if x is None else f"{x:.4f}"


def fmt_count(value: int | str) -> str:
    """A published count, or its suppression marker as is."""
    return value if isinstance(value, str) else f"{int(value):,}"


def fmt_share(count: int | str, share: float | None) -> str:
    if isinstance(count, str):
        return count
    return f"{count:,}" if share is None else f"{count:,} ({100 * share:.1f}%)"


def fmt_yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def fmt_at_most(p: float | None, alpha: float) -> str:
    """Whether a p-value is at most `alpha`, or "-" if there is none."""
    return "-" if p is None else fmt_yes_no(p <= alpha)


def has_bounds(b: dict | None, *keys: str) -> bool:
    """Whether a BCa result exists and has every one of `keys` (non-finite values are None)."""
    return b is not None and all(b.get(k) is not None for k in keys)


def fmt_interval(b: dict | None, shift: float = 0.0) -> str:
    """`estimate [lo, hi]` of a BCa result, minus `shift`."""
    if b is None:
        return "not evaluable"
    if not has_bounds(b, "estimate", "lo", "hi"):
        return "n/a"
    flag = " (percentile)" if b["percentile_fallback"] else ""
    return f"{b['estimate'] - shift:.3f} [{b['lo'] - shift:.3f}, {b['hi'] - shift:.3f}]{flag}"


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, dtype=object)


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------


def coverage_row(r: dict) -> dict:
    """The defined rows and accounts of each compared group, with their share of the group."""
    cells = {}
    for group in ("case", "control", "cohort"):
        c = r["coverage"][group]
        cells[f"{group} rows"] = fmt_share(c["rows_defined"], c["share_rows_defined"])
        cells[f"{group} accounts"] = fmt_share(c["accounts_defined"], c["share_accounts_defined"])
    return cells


def population_table(pop: dict) -> str:
    rows = [
        {
            "Group": name.capitalize(),
            "Rows": fmt_count(pop[name]["rows"]),
            "Accounts": fmt_count(pop[name]["accounts"]),
        }
        for name in ("case", "control", "cohort", "excluded")
    ]
    return md_table(frame(rows), "lrr")


def secondary_row(r: dict) -> dict:
    cmp = r["comparison"]
    return {
        "Column": f"`{r['column']}`",
        "Compared among": f"`{r['condition']}` > 0" if r["condition"] else "non-null",
        "Expected": r["expected"].capitalize(),
        "Weeks": cmp["weeks"],
        "Pairs": fmt_count(cmp["pairs"]),
        "Case acc.": fmt_count(cmp["positive_accounts"]),
        "Control acc.": fmt_count(cmp["control_accounts"]),
        "AUC [95% CI]": fmt_interval(r["auc"]),
        "AUC_coh [95% CI]": fmt_interval(r["auc_coh"]) if r["evaluable"] else "-",
        "D [95% CI]": fmt_interval(r["d"]) if r["evaluable"] else "-",
        "Evaluability AUC [95% CI]": fmt_interval(r["evaluability_auc"]),
    }


def secondary_table(rows: list[dict]) -> str:
    return md_table(frame([secondary_row(r) for r in rows]), "lllrrrrllll")


def secondary_coverage(rows: list[dict]) -> str:
    table = [{"Column": f"`{r['column']}`", **coverage_row(r)} for r in rows]
    return md_table(frame(table), "l" + "r" * 6)


# --------------------------------------------------------------------------------------------
# Notes: mechanical observations, each criterion stated in its line's wording
# --------------------------------------------------------------------------------------------


def note_tag(r: dict) -> str:
    tag = f"{r['h']} {'primary' if r['primary'] else 'secondary'} `{r['column']}`"
    if r["condition"] and not r["primary"]:
        tag += " (conditional)"
    return tag


def auc_notes(r: dict, min_accounts: int) -> list[str]:
    """An AUC interval against the hypothesis, a resampling fallback, or no evaluation."""
    out = []
    auc = r["auc"]
    if has_bounds(auc, "lo", "hi"):
        opposite = auc["hi"] < 0.5 if r["expected"] == "higher" else auc["lo"] > 0.5
        if opposite:
            out.append(
                f"the 95% interval of the AUC ({auc['lo']:.3f} to {auc['hi']:.3f}) lies "
                "entirely on the side opposite to the hypothesized direction "
                f"({r['expected']} in case rows)."
            )
    if auc is not None and (auc["percentile_fallback"] or auc["n_boot_dropped"]):
        out.append("percentile fallback or dropped resamples in the AUC.")
    if auc is None and not r["evaluable"]:
        out.append(f"not evaluable (fewer than {min_accounts} case or control accounts).")
    return out


def evaluability_notes(r: dict) -> list[str]:
    """A clear difference in defined share between case and control rows."""
    ev = r["evaluability_auc"]
    if not has_bounds(ev, "estimate", "lo", "hi"):
        return []

    excludes_half = ev["lo"] > 0.5 or ev["hi"] < 0.5
    if not excludes_half or abs(ev["estimate"] - 0.5) < EVALUABILITY_NOTE_MIN:
        return []

    diff = 2 * (ev["estimate"] - 0.5) * 100
    direction = "higher" if diff > 0 else "lower"
    note = (
        f"evaluability differs; the within-week defined share is {abs(diff):.1f} points "
        f"{direction} in case rows than in control rows "
        f"(evaluability AUC {ev['estimate']:.3f}, 95% CI {ev['lo']:.3f} to {ev['hi']:.3f})."
    )
    return [note]


def cohort_notes(r: dict) -> list[str]:
    """A negative D, or a primary whose cohort check cannot be evaluated."""
    out = []
    d = r["d"]
    if r["primary"] and has_bounds(d, "estimate") and d["estimate"] < 0:
        out.append(f"the point estimate of D is negative ({d['estimate']:.3f}).")
    if has_bounds(d, "lo", "hi") and d["hi"] < 0:
        out.append(
            f"the 95% interval of D ({d['lo']:.3f} to {d['hi']:.3f}) lies entirely below 0 "
            f"(AUC_coh {fmt_estimate(r['auc_coh']['estimate'])} above AUC "
            f"{fmt_estimate(r['auc']['estimate'])})."
        )
    if r["primary"] and r["evaluable"] and not r["cohort_evaluable"]:
        out.append("cohort check not evaluable.")
    return out


def consistency_notes(r: dict, alpha: float) -> list[str]:
    """A primary whose p-value and one-sided BCa bound disagree."""
    if not r["primary"] or "consistency" not in r:
        return []
    c = r["consistency"]
    auc_agrees = c.get("p_le_alpha") == c.get("auc_lower_one_sided_gt_half")
    d_agrees = c.get("p_d_le_alpha") == c.get("d_lower_one_sided_gt_0")
    if auc_agrees and d_agrees:
        return []
    return [f"p-value and one-sided BCa bound disagree at {alpha}."]


def notes(payload: dict) -> list[str]:
    """Every note of every column, prefixed with the column it is about."""
    alpha = payload["config"]["alpha"]
    min_accounts = payload["config"]["min_accounts"]
    out = []
    for r in payload["results"]:
        lines = [
            *auc_notes(r, min_accounts),
            *evaluability_notes(r),
            *cohort_notes(r),
            *consistency_notes(r, alpha),
        ]
        out.extend(f"{note_tag(r)}: {line}" for line in lines)
    return out


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def primaries(payload: dict) -> dict[str, dict]:
    return {r["h"]: r for r in payload["results"] if r["primary"]}


def render_header(md: Markdown, payload: dict) -> None:
    md.heading("Exploratory hypothesis tests on Training (H1, H2, H3, H5)", 1)
    design = payload["provenance"]["design_doc"]
    md.paragraph(f"**Design:** [{design}](../{design}).")


def render_provenance(md: Markdown, payload: dict) -> None:
    prov, cfg = payload["provenance"], payload["config"]
    git, code_sha = prov["code"]["git"], prov["code"]["sha256"]
    snapshots_sha = prov["snapshot_sidecar_provenance"]["code"]["sha256"]["snapshots.py"]
    if git["dirty"] is None:
        tree = " (working tree state unknown)"
    else:
        tree = " plus uncommitted changes" if git["dirty"] else ""
    packages = ", ".join(f"{k} {v}" for k, v in prov["packages"].items())

    snapshot = (
        f"Snapshot: `data/processed/{prov['snapshot_file']}`, sha256 "
        f"`{prov['snapshot_sha256']}`. Sidecar provenance is copied in full into the JSON "
        f"results (snapshots.py sha256 `{snapshots_sha}`)."
    )
    design = (
        f"Design doc sha256 `{prov['design_doc_sha256']}`. "
        f"`{prov['feature_sets_file']}` sha256 `{prov['feature_sets_sha256']}`."
    )
    code = (
        f"Code: ante-research HEAD `{git['commit'] or 'unknown'}`{tree}. "
        f"`ante/hypotheses.py` sha256 `{code_sha['ante/hypotheses.py']}`, "
        f"`ante/reports/hypotheses.py` sha256 "
        f"`{code_sha['ante/reports/hypotheses.py']}`."
    )
    bootstrap = (
        f"Bootstrap: {cfg['n_boot']:,} account resamples, seed {cfg['seed']}; "
        f"{cfg['rng']}. Same resamples for every column and statistic."
    )
    method = (
        f"Stratum: {cfg['stratum']}. Interval: {cfg['interval']}. "
        f"Evaluability minimum: {cfg['min_accounts']} accounts per group."
    )
    run = f"Packages: {packages}. Run finished {prov['run_finished_utc'][:19]} UTC."
    results = "Full results: `reports/exploratory-tests.json`."

    md.heading("Provenance")
    md.bullets([snapshot, design, code, bootstrap, method, run, results])


def render_population(md: Markdown, payload: dict) -> None:
    pop = payload["population"]
    md.heading("Population")
    md.raw(population_table(pop))
    md.paragraph(
        f"SE accounts: {fmt_count(pop['se_accounts'])}. ",
        f"Never-SE accounts: {fmt_count(pop['never_se_accounts'])}. ",
        f"Training rows: {pop['all_rows']:,} in {pop['weeks']} cutoff weeks ",
        f"({pop['case_weeks']} weeks have a case row). Case and cohort rows are disjoint.",
    )


def render_primary_results(md: Markdown, payload: dict) -> None:
    prim = primaries(payload)
    md.heading("Primary results")
    md.paragraph(
        "AUC is the within-week AUC of case rows against control rows; `AUC - 0.5` is the ",
        "effect size. `p` and `p_opp` are one-sided BCa-inverted p-values for AUC > 0.5 and ",
        f"AUC < 0.5; Holm is over m = {payload['config']['holm_m']}.",
    )
    rows = [
        {
            "H": h,
            "Primary column": f"`{prim[h]['column']}`",
            "AUC [95% CI]": fmt_interval(prim[h]["auc"]),
            "AUC - 0.5 [95% CI]": fmt_interval(prim[h]["auc"], 0.5),
            "p": fmt_p(prim[h]["p"]),
            "Holm p": fmt_p(prim[h]["p_holm"]),
            "p_opp": fmt_p(prim[h]["p_opp"]),
            "Holm p_opp": fmt_p(prim[h]["p_opp_holm"]),
        }
        for h in PRIMARY_ORDER
    ]
    md.table(frame(rows), "llllrrrr")


def contribution_row(h: str, label: str, cmp: dict, ok: bool) -> dict:
    return {
        "H": h,
        "Comparison": label,
        "Weeks": cmp["weeks"],
        "Pairs": fmt_count(cmp["pairs"]),
        "Case or cohort accounts": fmt_count(cmp["positive_accounts"]),
        "Control accounts": fmt_count(cmp["control_accounts"]),
        "Evaluable": fmt_yes_no(ok),
    }


def render_contributions(md: Markdown, payload: dict) -> None:
    prim = primaries(payload)
    rows = []
    for h in PRIMARY_ORDER:
        r = prim[h]
        rows.append(contribution_row(h, "case vs control", r["comparison"], r["evaluable"]))
        rows.append(
            contribution_row(h, "cohort vs control", r["cohort_comparison"], r["cohort_evaluable"])
        )
    md.heading("Contributing weeks, pairs, and accounts", 3)
    md.table(frame(rows), "llrrrrl")


def render_cohort_check(md: Markdown, payload: dict) -> None:
    prim = primaries(payload)
    md.heading("Cohort check", 3)
    md.paragraph(
        "`AUC_coh` compares cohort rows (SE accounts, more than 90 days before activation) ",
        "with the same control rows. `D = AUC - AUC_coh`; `p_D` is one-sided for D > 0. ",
        "Reading note (design section 4.4): cohort rows come from accounts with more than 90 ",
        "days of history before activation, so they tend to have longer tenure than case rows, ",
        "and D is partly confounded by tenure (protocol section 4, history length).",
    )
    rows = []
    for h in PRIMARY_ORDER:
        d = prim[h]["d"]
        rows.append(
            {
                "H": h,
                "AUC_coh [95% CI]": fmt_interval(prim[h]["auc_coh"]),
                "D [95% CI]": fmt_interval(d),
                "D one-sided 95% lower bound": fmt_estimate(d["lower_one_sided"] if d else None),
                "p_D": fmt_p(prim[h]["p_d"]),
            }
        )
    md.table(frame(rows), "lllrr")


def render_defined_shares(md: Markdown, payload: dict) -> None:
    prim = primaries(payload)
    # Conditional primaries are defined only where their condition column is positive.
    conditions = "".join(
        f"; for {s.h}, also `{s.condition}` > 0" for s in SPECS if s.primary and s.condition
    )
    md.heading("Defined shares and evaluability", 3)
    md.paragraph(
        "Rows (accounts) on which the primary is defined, within each group, with the share of ",
        f"the group. Defined means non-null{conditions}. ",
        "The evaluability AUC is the within-week AUC of the 0/1 indicator 'defined' between ",
        "all case rows and all control rows (0.5 + half the difference in defined share).",
    )
    rows = [
        {
            "H": h,
            **coverage_row(prim[h]),
            "Evaluability AUC [95% CI]": fmt_interval(prim[h]["evaluability_auc"]),
        }
        for h in PRIMARY_ORDER
    ]
    md.table(frame(rows), "l" + "r" * 6 + "l")


def render_outcomes(md: Markdown, payload: dict) -> None:
    prim = primaries(payload)
    alpha = payload["config"]["alpha"]
    rows = [
        {
            "H": h + (" (variability)" if h == "H3" else ""),
            "Primary evaluable": fmt_yes_no(prim[h]["evaluable"]),
            f"Holm p <= {alpha}": fmt_at_most(prim[h]["p_holm"], alpha),
            "Cohort check evaluable": fmt_yes_no(prim[h]["cohort_evaluable"]),
            f"p_D <= {alpha}": fmt_at_most(prim[h]["p_d"], alpha),
            f"Holm p_opp <= {alpha}": fmt_at_most(prim[h]["p_opp_holm"], alpha),
            "Outcome": prim[h]["outcome"],
            "Reason": prim[h]["reason"],
        }
        for h in PRIMARY_ORDER
    ]
    md.heading("Outcomes (rule of design section 5, applied mechanically)", 3)
    md.table(frame(rows), "l" * 8)
    md.paragraph(
        "H2's outcome refers to deposit count per session, and H3's to stake variability. ",
        "An Inconclusive result whose interval contains 0.5 does not show that there is no ",
        "effect.",
    )


def between_accounts_note(pop: dict) -> str:
    """How far the cohort check compares different accounts, from the published counts."""
    n_case, n_both = pop["case"]["accounts"], pop["case_accounts_with_cohort_rows"]
    if isinstance(n_case, str) or isinstance(n_both, str):
        overlap = "Only part of the case accounts also have cohort rows"
    else:
        overlap = (
            f"Of the {n_case:,} case accounts, {n_both:,} also have cohort rows; the other "
            f"{n_case - n_both:,} have no eligible row more than 90 days before their first "
            "activation and enter only the case side"
        )
    return (
        "**Between players, not within a player.** A Supported outcome shows that case rows "
        "differ from control rows of the same week, and by more than cohort rows do. It does "
        "not show that a player's own behavior rises before self-exclusion, which is what the "
        f"hypotheses state. `D` compares partly different accounts. {overlap}. A positive `D` "
        "can therefore come from players who self-exclude soon after they start being more "
        "intense from the start, as well as from a rise before self-exclusion."
    )


def conditional_note(prim: dict[str, dict]) -> str | None:
    """The defined-share gap of the conditional primaries, from the published shares."""
    parts = []
    for h in ("H1", "H3"):
        r = prim[h]
        if r["evaluability_auc"] is None:
            continue
        cov = r["coverage"]
        case = cov["case"]["share_rows_defined"]
        control = cov["control"]["share_rows_defined"]
        shares = (
            f"{case:.0%} of case rows and {control:.0%} of control rows"
            if case is not None and control is not None
            else "shares hidden for disclosure"
        )
        parts.append(f"{h} ({shares}; evaluability AUC {fmt_interval(r['evaluability_auc'])})")
    if not parts:
        return None
    return (
        "**Conditional primaries.** H1 and H3 are compared only among rows with real-money "
        f"play (for H1, a real-money losing run): {'; '.join(parts)}. Their outcomes "
        "describe players who play with real money. Whether a row plays with real money at all is itself a large part of how case rows "
        "differ from control rows, and it is not part of either outcome."
    )


def render_interpretation(md: Markdown, payload: dict) -> None:
    prim = primaries(payload)
    follow_up = FOLLOW_UP_DOC.relative_to(PROJ_ROOT).as_posix()
    shared = (
        "**One factor, four outcomes.** Deposits per session (H2), deposits during a losing "
        "run (H1), stake variability (H3), and rounds (H5) all grow with how much a player "
        "plays and deposits real money, so the four outcomes may largely reflect one "
        "difference in real-money engagement rather than four separate behaviors. Holm "
        "controls the family-wise error however the tests are correlated, but it does not "
        "make the four outcomes independent evidence."
    )
    tenure = (
        "**Tenure and project.** Self-exclusion tends to come early in an account's life, "
        "and play and deposits fall with tenure among never-SE accounts (training cohort "
        "report, section 6), so case rows are compared with older control rows. `net_id` is "
        "null, so project is not controlled; the cohort check removes project effects only "
        "to the extent that case and cohort accounts share a project mix."
    )
    items = [between_accounts_note(payload["population"]), shared]
    conditional = conditional_note(prim)
    if conditional:
        items.append(conditional)
    items.append(tenure)

    md.heading("Reading the outcomes", 3)
    md.paragraph(
        "The outcomes above follow the design's rule, and nothing in this section changes ",
        "them. It states what the rule can and cannot establish.",
    )
    md.bullets(items)
    md.paragraph(
        f"[{follow_up}](../{follow_up}) registers descriptive checks of each point: ",
        "within-account change, tenure-banded strata, overlap between the primaries, and ",
        "comparisons restricted to real-money players. Those checks have no outcomes and ",
        "change nothing here.",
    )


def render_secondaries(md: Markdown, payload: dict) -> None:
    md.heading("Secondary columns (exploratory, no p-values, no outcomes)")
    md.paragraph(
        "Uncorrected 95% BCa intervals. 'Expected' is the direction the hypothesis predicts in ",
        "case rows; AUC above 0.5 means case rows tend to be higher. `D` and `AUC_coh` are ",
        "shown when both comparisons are evaluable.",
    )
    for h in PRIMARY_ORDER:
        rows = [r for r in payload["results"] if r["h"] == h and not r["primary"]]
        full = [r for r in rows if not r["history_conditioned"]]
        history = [r for r in rows if r["history_conditioned"]]

        md.heading(h, 3)
        md.raw(secondary_table(full))
        md.paragraph("Defined shares:")
        md.raw(secondary_coverage(full))

        if history:
            md.heading(f"{h}, history-conditioned", 4)
            md.paragraph(
                "A `chg` value exists only on rows with enough earlier history (longer ",
                "tenure). Not compared with the full-row results, and never read as support ",
                "for a hypothesis (protocol section 4, history length).",
            )
            md.raw(secondary_table(history))
            md.raw(secondary_coverage(history))


def render_method_notes(md: Markdown, payload: dict, disclosure_checked: bool) -> None:
    holm = "A primary that is not evaluable enters Holm with p = 1. Secondaries are not corrected."
    bca = (
        "BCa: `z0` from the share of resamples below (half of those equal to) the estimate; "
        "acceleration from the exact leave-one-account-out jackknife over all "
        f"{payload['population']['all_accounts']:,} accounts "
        "(`(S - s_i) / (P - p_i)`; for D both terms are recomputed). If `z0` is not finite, "
        "the percentile interval and percentile p-values are used and flagged '(percentile)'."
    )
    p_values = (
        "p-values: `q = (#{AUC* <= 0.5} + 1) / (B + 1)`, inverted through the BCa map (design "
        "appendix A). If every resample lies on the null side (`q = 1`), p = q = 1."
    )
    markers = (
        f"`{SMALL}` marks a cell of 1 to {K_MIN - 1} accounts; `{SUPPRESSED}` marks a larger "
        "cell hidden so that a small one cannot be derived from a published total or from a "
        "published count it is nested in or contains."
    )

    items = [holm, bca, p_values, markers]
    if disclosure_checked:
        items.append(
            f"No published cell covers fewer than {K_MIN} accounts, and neither does the "
            "complement of a cell within a published total or the difference between two "
            "nested published counts (checked before writing)."
        )

    md.heading("Method notes")
    md.bullets(items)


def render_notes(md: Markdown, payload: dict) -> None:
    md.heading("Notes")
    md.paragraph("Mechanical observations, listed without interpretation:")
    md.bullets(notes(payload) or ["None."])


def render(payload: dict, disclosure_checked: bool = False) -> str:
    """The Markdown report. `disclosure_checked` says `Disclosure.check` passed on the payload."""
    md = Markdown()
    render_header(md, payload)
    render_provenance(md, payload)
    render_population(md, payload)
    render_primary_results(md, payload)
    render_contributions(md, payload)
    render_cohort_check(md, payload)
    render_defined_shares(md, payload)
    render_outcomes(md, payload)
    render_interpretation(md, payload)
    render_secondaries(md, payload)
    render_method_notes(md, payload, disclosure_checked)
    render_notes(md, payload)
    return md.text()


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


@app.command()
def main(
    snapshots: Annotated[
        Path, typer.Option(help="Training snapshot table; must be the locked file (hash-checked).")
    ] = PROCESSED_DATA_DIR / "snapshots_train_r7d.parquet",
    report: Annotated[Path, typer.Option(help="Markdown report to write.")] = REPORTS_DIR
    / "exploratory-tests.md",
    results: Annotated[Path, typer.Option(help="JSON results to write.")] = REPORTS_DIR
    / "exploratory-tests.json",
    n_boot: Annotated[int, typer.Option(help="Account bootstrap resamples.")] = hyp.N_BOOT,
    seed: Annotated[int, typer.Option(help="Seed of the bootstrap generator.")] = hyp.SEED,
):
    """Run the pre-registered exploratory tests on Training and write the report.

    Tests H1, H2, H3, and H5 as within-week AUCs of case rows against control rows, with
    account-bootstrap BCa intervals, Holm over the four primaries, and the cohort check. The
    design document, its column sets, and the Training table are all checked before anything
    is computed.
    """
    started = datetime.now(UTC)
    design_sha = check_design()
    check_feature_sets()
    df, meta, train_sha = load_training(snapshots)

    groups = define_groups(df)
    log = Disclosure(groups.account, groups.n_se + groups.n_never)
    population = describe_population(groups, log)

    logger.info(f"Drawing {n_boot} account resamples (seed {seed})")
    counts = hyp.bootstrap_counts(groups.n_se, groups.n_never, n_boot=n_boot, seed=seed)
    out = [
        analyze(spec, df, groups, counts, population, log) for spec in tqdm(SPECS, desc="columns")
    ]
    apply_holm(out)
    log.check()

    payload = {
        "provenance": build_provenance(started, snapshots, meta, train_sha, design_sha),
        "config": build_config(n_boot, seed),
        "population": population,
        "results": out,
    }

    # Both files hold aggregates only (the JSON passed the same disclosure check).
    write_public_text(results, json.dumps(jsonable(payload), indent=2, allow_nan=False) + "\n")
    write_public_text(report, render(payload, disclosure_checked=True))
    logger.success(f"Wrote {report} and {results}")


if __name__ == "__main__":
    app()
