"""Tests of the exploratory-tests report: disclosure, formatting, and rendering (synthetic)."""

import json

import numpy as np
import pandas as pd
import pytest

from ante import hypotheses as hyp
from ante.disclosure import DisclosureError
from ante.reports import hypotheses as rep

# --------------------------------------------------------------------------------------------
# Coverage cells
# --------------------------------------------------------------------------------------------


def group(n_accounts: int, n_defined: int):
    """One row per account, the first `n_defined` defined."""
    mask = np.ones(n_accounts, dtype=bool)
    defined = np.arange(n_accounts) < n_defined
    return mask, defined, np.arange(n_accounts)


def log_with_totals(account: np.ndarray, mask: np.ndarray, *, known: bool = True):
    """A disclosure log that has shown the group's row and account totals (if `known`)."""
    log = rep.Disclosure(account, int(account.max()) + 1)
    if known:
        log.register("case rows", "rows", mask)
        log.register("case accounts", "accounts", log.accounts_of(mask))
    rows, accounts = (int(mask.sum()), len(np.unique(account[mask])))
    total = {"rows": rows, "accounts": accounts} if known else {"rows": "x", "accounts": "x"}
    return log, total


def test_coverage_hides_a_small_complement():
    mask, defined, account = group(257, 255)  # 2 undefined accounts
    log, total = log_with_totals(account, mask)
    out = rep.coverage_cells("case", mask, defined, total, log)
    assert out["rows_defined"] == rep.SUPPRESSED
    assert out["accounts_defined"] == rep.SUPPRESSED
    assert out["share_rows_defined"] is None and out["share_accounts_defined"] is None
    log.check()


def test_coverage_hides_a_small_defined_cell():
    mask, defined, account = group(100, 3)
    log, total = log_with_totals(account, mask)
    out = rep.coverage_cells("case", mask, defined, total, log)
    assert out["accounts_defined"] == rep.SMALL and out["rows_defined"] == rep.SMALL
    assert out["share_accounts_defined"] is None
    log.check()


def test_coverage_shows_large_cells_with_shares():
    mask, defined, account = group(100, 40)
    log, total = log_with_totals(account, mask)
    out = rep.coverage_cells("case", mask, defined, total, log)
    assert out["accounts_defined"] == 40 and out["share_accounts_defined"] == pytest.approx(0.4)
    cells = rep.coverage_row({"coverage": {g: out for g in ("case", "control", "cohort")}})
    assert cells["case accounts"] == "40 (40.0%)"
    log.check()


def test_coverage_rows_use_the_accounts_behind_undefined_rows():
    # 50 accounts with 2 rows each; 3 accounts have their second row undefined. Six undefined
    # rows is not small, but they come from 3 accounts, so the row count is hidden.
    account = np.repeat(np.arange(50), 2)
    defined = ~np.isin(np.arange(100), [1, 3, 5])
    mask = np.ones(100, dtype=bool)
    log, total = log_with_totals(account, mask)
    out = rep.coverage_cells("case", mask, defined, total, log)
    assert out["rows_defined"] == rep.SUPPRESSED
    assert out["accounts_defined"] == 50  # every account has a defined row
    log.check()


def test_coverage_with_a_hidden_total_shows_no_share():
    mask, defined, account = group(100, 98)
    log, total = log_with_totals(account, mask, known=False)
    out = rep.coverage_cells("case", mask, defined, total, log)
    # The complement is not derivable without the total, so the defined count may be shown.
    assert out["accounts_defined"] == 98 and out["share_accounts_defined"] is None
    log.check()


def test_a_count_nested_in_a_shown_count_is_hidden_when_they_differ_by_a_small_set():
    # The review's case: 100 defined accounts are shown, and 97 of them are in a pair.
    account = np.arange(200)
    log = rep.Disclosure(account, 200)
    defined = np.arange(200) < 100
    assert log.show("defined", "accounts", defined) == 100
    assert log.show("in pair", "accounts", np.arange(200) < 97) == rep.SUPPRESSED
    assert log.show("in pair, larger gap", "accounts", np.arange(200) < 90) == 90
    # Containment works the other way too, and across columns: a superset 2 accounts larger.
    assert log.show("other column", "accounts", np.arange(200) < 102) == rep.SUPPRESSED
    # Sets that are not nested do not constrain each other.
    assert log.show("disjoint", "accounts", np.arange(200) >= 197) == rep.SMALL
    assert log.show("overlapping", "accounts", (np.arange(200) >= 50) & (account < 152)) == 102
    log.check()


def test_comparison_accounts_are_checked_against_coverage():
    groups, _ = make_groups()
    log = rep.Disclosure(groups.account, groups.n_se + groups.n_never)
    defined = np.ones(len(groups.account), dtype=bool)
    case_rows = groups.case & defined
    log.register("case accounts", "accounts", log.accounts_of(groups.case))
    # All 80 case accounts are in a pair but 2.
    paired = case_rows & ~np.isin(groups.account, [0, 1])
    est = hyp.estimate(
        np.zeros(int(case_rows.sum())),
        np.ones(int(case_rows.sum()), dtype=bool),
        np.zeros(int(case_rows.sum())),
        groups.account[case_rows],
        counts=None,
    )
    est.pos_accounts, est.neg_accounts = 78, 50
    out = rep.comparison_summary("H case vs control", est, paired, groups.control, log)
    assert out["positive_accounts"] == rep.SUPPRESSED
    log.check()


def test_check_fails_closed_on_a_small_shown_count():
    log = rep.Disclosure(np.arange(40), 40)
    log.register("hand-made", "accounts", np.arange(40) < 3)
    with pytest.raises(DisclosureError):
        log.check()


def test_check_fails_closed_on_a_small_nested_difference():
    log = rep.Disclosure(np.arange(40), 40)
    log.register("larger", "accounts", np.arange(40) < 30)
    log.register("smaller", "accounts", np.arange(40) < 28)
    with pytest.raises(DisclosureError, match="differ by a small set"):
        log.check()


# --------------------------------------------------------------------------------------------
# Population
# --------------------------------------------------------------------------------------------


def make_groups(n_se: int = 80, n_never: int = 80, weeks: int = 4, seed: int = 0):
    """Synthetic Training rows: one row per account and week."""
    rng = np.random.default_rng(seed)
    account = np.repeat(np.arange(n_se + n_never), weeks)
    stratum = np.tile(np.arange(weeks), n_se + n_never)
    se_row = account < n_se
    case = se_row & (stratum == weeks - 1)
    cohort = se_row & (stratum == 0)
    control = ~se_row & (rng.random(len(account)) < 0.9)
    groups = rep.Groups(
        case=case,
        control=control,
        cohort=cohort,
        excluded=~(case | control | cohort),
        stratum=stratum,
        account=account,
        n_se=n_se,
        n_never=n_never,
    )
    return groups, rng


def test_population_hides_a_small_group_and_its_complement():
    groups, _ = make_groups()
    # Every row is compared except 3 never-SE rows (of 3 accounts).
    se_row = groups.account < groups.n_se
    excluded = np.isin(np.arange(len(se_row)), np.flatnonzero(~se_row)[[0, 5, 9]])
    groups = rep.Groups(
        case=se_row & (groups.stratum % 2 == 1),
        control=~se_row & ~excluded,
        cohort=se_row & (groups.stratum % 2 == 0),
        excluded=excluded,
        stratum=groups.stratum,
        account=groups.account,
        n_se=groups.n_se,
        n_never=groups.n_never,
    )
    assert groups.excluded.sum() == 3
    log = rep.Disclosure(groups.account, groups.n_se + groups.n_never)
    pop = rep.describe_population(groups, log)
    assert pop["excluded"]["rows"] == rep.SMALL
    assert pop["excluded"]["accounts"] == rep.SMALL
    # The rows add up to a published total, so a second row cell is hidden too.
    hidden = [g for g in ("case", "control", "cohort") if isinstance(pop[g]["rows"], str)]
    assert len(hidden) == 1
    log.check()

    table = rep.population_table(pop)
    assert f"| Excluded | {rep.SMALL} | {rep.SMALL} |" in table
    assert rep.SUPPRESSED in table


def test_population_hides_a_complement_within_the_parent_total():
    groups, _ = make_groups()
    # Every never-SE account but 2 has a control row: control accounts = never-SE minus 2.
    control = groups.control.copy()
    control[~(groups.account < groups.n_se)] = True
    control[np.isin(groups.account, [groups.n_se, groups.n_se + 1])] = False
    groups = rep.Groups(
        case=groups.case,
        control=control,
        cohort=groups.cohort,
        excluded=~(groups.case | control | groups.cohort),
        stratum=groups.stratum,
        account=groups.account,
        n_se=groups.n_se,
        n_never=groups.n_never,
    )
    log = rep.Disclosure(groups.account, groups.n_se + groups.n_never)
    pop = rep.describe_population(groups, log)
    assert pop["control"]["accounts"] == rep.SUPPRESSED
    assert pop["case"]["accounts"] == groups.n_se
    # The excluded accounts are every SE account plus the 2 never-SE ones: nested in a shown
    # count and 2 accounts apart, so they are hidden too.
    assert pop["excluded"]["accounts"] == rep.SUPPRESSED
    log.check()


# --------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------


def bca(**kw) -> dict:
    base = {"estimate": 0.6, "lo": 0.55, "hi": 0.65, "percentile_fallback": False}
    return base | kw


def test_interval_with_missing_bounds_is_na():
    assert rep.fmt_interval(None) == "not evaluable"
    assert rep.fmt_interval(bca(lo=None)) == "n/a"
    assert rep.fmt_interval(bca(hi=None)) == "n/a"
    assert rep.fmt_interval(bca(estimate=None)) == "n/a"
    assert rep.fmt_interval(bca()) == "0.600 [0.550, 0.650]"
    assert rep.fmt_interval(bca(percentile_fallback=True), 0.5).endswith("(percentile)")


def test_counts_and_shares():
    assert rep.fmt_count(1234) == "1,234"
    assert rep.fmt_count(rep.SMALL) == rep.SMALL
    assert rep.fmt_share(40, 0.4) == "40 (40.0%)"
    assert rep.fmt_share(rep.SUPPRESSED, None) == rep.SUPPRESSED


# --------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------


def synthetic_payload(n_boot: int = 49) -> dict:
    groups, rng = make_groups()
    n = len(groups.account)
    columns = {s.column for s in rep.SPECS} | {s.condition for s in rep.SPECS if s.condition}
    df = pd.DataFrame({c: rng.normal(size=n) for c in sorted(columns)})
    df.iloc[rng.random(n) < 0.2, 0] = np.nan
    counts = hyp.bootstrap_counts(groups.n_se, groups.n_never, n_boot=n_boot, seed=1)

    log = rep.Disclosure(groups.account, groups.n_se + groups.n_never)
    population = rep.describe_population(groups, log)
    results = [rep.analyze(s, df, groups, counts, population, log) for s in rep.SPECS]
    rep.apply_holm(results)
    log.check()

    git = {"commit": None, "dirty": None, "note": None}
    sha = {"ante/hypotheses.py": "x", "ante/reports/hypotheses.py": "y"}
    provenance = {
        "run_started_utc": "2026-01-01T00:00:00+00:00",
        "run_finished_utc": "2026-01-01T00:01:00+00:00",
        "snapshot_file": "synthetic.parquet",
        "snapshot_sha256": "0" * 64,
        "snapshot_sidecar_provenance": {"code": {"sha256": {"snapshots.py": "z"}}},
        "snapshot_config": {},
        "design_doc": "docs/exploratory-hypothesis-tests.md",
        "design_doc_sha256": "1" * 64,
        "feature_sets_file": "docs/exploratory-hypothesis-tests-feature-sets.json",
        "feature_sets_sha256": "2" * 64,
        "code": {"git": git, "sha256": sha},
        "packages": {"python": "3"},
    }
    return {
        "provenance": provenance,
        "config": rep.build_config(n_boot, 1),
        "population": population,
        "results": results,
    }


def test_render_and_json_on_synthetic_data():
    payload = synthetic_payload()
    text = rep.render(payload, disclosure_checked=True)
    assert "HEAD `unknown` (working tree state unknown)" in text
    assert "None" not in text
    assert "Holm is over m = 4" in text
    assert "Defined means non-null; for H1, also `feat__f1__REAL_loss_runs__mean_7d` > 0." in text
    assert "No published cell covers" in text
    assert "No published cell covers" not in rep.render(payload)

    encoded = json.dumps(rep.jsonable(payload), allow_nan=False)
    assert "NaN" not in encoded
    primary = [r for r in payload["results"] if r["primary"]]
    assert all("p" not in r["evaluability_auc"] for r in primary)
    secondary = [r for r in payload["results"] if not r["primary"] and r["auc"] is not None]
    assert secondary and all("p" not in r["auc"] for r in secondary)


def test_population_counts_case_accounts_with_cohort_rows():
    groups, _ = make_groups()
    # Half of the SE accounts lose their cohort rows: 40 of 80 case accounts keep them.
    cohort = groups.cohort & (groups.account < groups.n_se // 2)
    groups = rep.Groups(
        case=groups.case,
        control=groups.control,
        cohort=cohort,
        excluded=~(groups.case | groups.control | cohort),
        stratum=groups.stratum,
        account=groups.account,
        n_se=groups.n_se,
        n_never=groups.n_never,
    )
    log = rep.Disclosure(groups.account, groups.n_se + groups.n_never)
    pop = rep.describe_population(groups, log)
    assert pop["case_accounts_with_cohort_rows"] == 40
    log.check()
    note = rep.between_accounts_note(pop)
    assert "Of the 80 case accounts, 40 also have cohort rows; the other 40 have" in note


def test_between_accounts_note_reveals_no_hidden_count():
    pop = {"case": {"accounts": 257}, "case_accounts_with_cohort_rows": rep.SUPPRESSED}
    note = rep.between_accounts_note(pop)
    assert "Only part of the case accounts also have cohort rows" in note
    assert "257" not in note


def test_render_includes_the_reading_section():
    text = rep.render(synthetic_payload())
    reading = text.index("### Reading the outcomes")
    assert text.index("### Outcomes") < reading < text.index("## Secondary columns")
    assert "**Between players, not within a player.**" in text
    assert "**Conditional primaries.** H1 and H3" in text
    assert "docs/exploratory-hypothesis-follow-up.md" in text


def test_only_registered_p_values_are_published():
    payload = synthetic_payload()
    tested = [r for r in payload["results"] if r["d"] is not None]
    assert any(r["primary"] for r in tested) and any(not r["primary"] for r in tested)
    for r in tested:
        p_values = {k: {"p", "p_opp"} & set(r[k]) for k in ("auc", "auc_coh", "d")}
        if r["primary"]:
            assert p_values == {"auc": {"p", "p_opp"}, "auc_coh": set(), "d": {"p"}}
        else:
            assert p_values == {"auc": set(), "auc_coh": set(), "d": set()}


def test_tested_columns_are_in_the_pre_registered_sets():
    rep.check_feature_sets()


def test_a_column_with_no_pairs_is_reported_not_evaluable():
    groups, rng = make_groups()
    n = len(groups.account)
    columns = {s.column for s in rep.SPECS} | {s.condition for s in rep.SPECS if s.condition}
    df = pd.DataFrame({c: rng.normal(size=n) for c in sorted(columns)})
    spec = rep.SPECS[1]
    df[spec.column] = np.nan  # never defined, so no case-control pair at all

    # Controls only in weeks without a case row: even the evaluability AUC has no pair.
    no_overlap = rep.Groups(
        case=groups.case,
        control=groups.control & (groups.stratum != groups.stratum[groups.case][0]),
        cohort=groups.cohort,
        excluded=groups.excluded,
        stratum=groups.stratum,
        account=groups.account,
        n_se=groups.n_se,
        n_never=groups.n_never,
    )
    counts = hyp.bootstrap_counts(groups.n_se, groups.n_never, n_boot=9, seed=1)
    log = rep.Disclosure(groups.account, groups.n_se + groups.n_never)
    population = rep.describe_population(no_overlap, log)
    res = rep.analyze(spec, df, no_overlap, counts, population, log)
    assert not res["evaluable"]
    assert res["auc"] is None and res["d"] is None and res["evaluability_auc"] is None
    assert rep.fmt_interval(res["evaluability_auc"]) == "not evaluable"
