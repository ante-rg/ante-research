"""Tests of the follow-up checks of the exploratory hypothesis tests (synthetic data)."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from ante import hypotheses as hyp
from ante.reports import hypotheses as rep
from ante.reports import hypotheses_follow_up as fu

# --------------------------------------------------------------------------------------------
# Strata and row sets
# --------------------------------------------------------------------------------------------


def test_tenure_bands_follow_the_protocol_edges():
    tenure = np.array([0.5, 29.9, 30.0, 179.9, 180.0, 900.0])
    assert fu.tenure_band(tenure).tolist() == [0, 0, 1, 1, 2, 2]


def test_session_codes_pool_five_or_more():
    assert fu.session_code(np.array([1.0, 2.0, 4.0, 5.0, 12.0])).tolist() == [0, 1, 3, 4, 4]


def test_cross_gives_distinct_codes():
    week = np.array([0, 0, 1, 1])
    other = np.array([0, 2, 0, 2])
    assert len(np.unique(fu.cross(week, other, 3))) == 4


def test_quintile_edges_use_the_given_rows_only():
    values = np.r_[np.arange(1.0, 101.0), [1e9, np.nan]]
    rows = np.r_[np.ones(100, bool), False, True]
    assert fu.quintile_edges(values, rows) == pytest.approx([20.8, 40.6, 60.4, 80.2])


def test_reference_rows_use_the_last_eligible_cutoff():
    start = pd.Timestamp("2026-01-05", tz="UTC")
    weeks = 20
    cutoffs = [start + pd.Timedelta(weeks=w) for w in range(weeks)]
    late = [fu.REFERENCE_LAST_CUTOFF + pd.Timedelta(weeks=w) for w in (-2, -1, 0, 1)]
    df = pd.DataFrame(
        {
            "player_id": ["a"] * weeks + ["b"] * len(late),
            "cutoff": cutoffs + late,
        }
    )
    control = np.ones(len(df), dtype=bool)
    case, cohort = fu.reference_rows(df, control)

    last = cutoffs[-1]
    pseudo = last + pd.Timedelta(days=7)
    expected_case = [pseudo - pd.Timedelta(days=30) <= c < pseudo for c in cutoffs]
    expected_cohort = [c < pseudo - pd.Timedelta(days=90) for c in cutoffs]
    assert case[:weeks].tolist() == expected_case
    assert cohort[:weeks].tolist() == expected_cohort
    assert sum(expected_case) == 4 and sum(expected_cohort) == 8
    # Account b's last eligible cutoff is after the last cutoff with complete follow-up.
    assert not case[weeks:].any() and not cohort[weeks:].any()


def test_reference_rows_are_control_rows_only():
    start = pd.Timestamp("2026-01-05", tz="UTC")
    df = pd.DataFrame(
        {"player_id": ["a"] * 20, "cutoff": [start + pd.Timedelta(weeks=w) for w in range(20)]}
    )
    control = np.ones(20, dtype=bool)
    control[-1] = False
    case, _ = fu.reference_rows(df, control)
    assert not case[-1]


# --------------------------------------------------------------------------------------------
# Readings (registration section 5)
# --------------------------------------------------------------------------------------------


def b(lo: float, hi: float) -> dict:
    return {"estimate": (lo + hi) / 2, "lo": lo, "hi": hi, "percentile_fallback": False}


def test_within_readings():
    rise = fu.within_reading({"se": {"auc": b(0.55, 0.7)}, "d_within": b(0.1, 0.3)})
    assert rise == ["A rise before self-exclusion (SE AUC interval above 0.5)."]

    no_decline = fu.within_reading({"se": {"auc": b(0.4, 0.6)}, "d_within": b(0.05, 0.2)})
    assert no_decline[0].startswith("The absence of the usual decline, not a rise")

    nothing = fu.within_reading({"se": {"auc": b(0.4, 0.6)}, "d_within": b(-0.1, 0.1)})
    assert nothing[0].startswith("No evidence of change within a player")

    fall = fu.within_reading({"se": {"auc": b(0.25, 0.45)}, "d_within": b(-0.2, 0.1)})
    assert fall[0].startswith("A fall") and fall[1].startswith("No evidence of change")

    unread = fu.within_reading({"se": {"auc": b(0.4, 0.6)}, "d_within": b(-0.3, -0.1)})
    assert unread == ["No registered reading applies."]

    missing = fu.within_reading({"se": {"auc": None}, "d_within": None})
    assert missing == ["The SE within-account AUC is not evaluable."]


def test_restricted_readings():
    r = {"check": "4.4.2", "d": b(0.02, 0.1)}
    assert "not only a matter of whether a player deposits" in fu.restricted_reading(r)
    r = {"check": "4.4.1", "d": b(-0.02, 0.1)}
    assert "mainly a difference in whether a player deposits and plays" in fu.restricted_reading(r)
    assert "below 0" in fu.restricted_reading({"check": "4.4.5", "d": b(-0.2, -0.1)})
    assert fu.restricted_reading({"check": "4.4.3", "d": None}) == "D is not evaluable."


def test_tenure_readings():
    above = {"banded": {"d": b(0.01, 0.1)}, "week": {"d": b(0.02, 0.1)}}
    assert "does not explain" in fu.tenure_reading(above)
    reaches = {"banded": {"d": b(-0.01, 0.1)}, "week": {"d": b(0.02, 0.1)}}
    assert "does not rule tenure out" in fu.tenure_reading(reaches)


def test_no_p_values():
    assert fu.no_p_values({"lo": 0.1, "p": 0.01, "p_opp": 0.9}) == {"lo": 0.1}
    assert fu.no_p_values(None) is None


# --------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------


def synthetic_context(n_se: int = 80, n_never: int = 80, weeks: int = 20, n_boot: int = 49):
    """Weekly rows of SE and never-SE accounts with every column the checks read."""
    rng = np.random.default_rng(0)
    n_acc = n_se + n_never
    account = np.repeat(np.arange(n_acc), weeks)
    week = np.tile(np.arange(weeks), n_acc)
    se_row = account < n_se
    case = se_row & (week >= weeks - 2)
    cohort = se_row & (week < 4)
    control = ~se_row & (rng.random(len(account)) < 0.9)
    groups = rep.Groups(
        case=case,
        control=control,
        cohort=cohort,
        excluded=~(case | control | cohort),
        stratum=week,
        account=account,
        n_se=n_se,
        n_never=n_never,
    )

    start = pd.Timestamp("2025-01-06", tz="UTC")
    columns = {s.column for s in rep.SPECS} | {s.condition for s in rep.SPECS if s.condition}
    df = pd.DataFrame({c: rng.normal(size=len(account)) for c in sorted(columns)})
    df[fu.SESSIONS] = rng.integers(1, 8, size=len(account)).astype(np.float64)
    df[fu.DEPOSITS] = np.where(rng.random(len(account)) < 0.4, 0.0, rng.random(len(account)))
    df["player_id"] = account.astype(str)
    df["cutoff"] = start + pd.to_timedelta(week * 7, unit="D")
    tenure = week * 7.0 + rng.integers(1, 400, size=n_acc)[account]

    counts = hyp.bootstrap_counts(n_se, n_never, n_boot=n_boot, seed=1)
    log = rep.Disclosure(account, n_acc)
    population = rep.describe_population(groups, log)
    return fu.Context(df, groups, counts, log, population, tenure)


@pytest.fixture(scope="module")
def payload():
    ctx = synthetic_context()
    out = fu.analyze(ctx)
    ctx.log.check()
    provenance = {
        "run_started_utc": "2026-01-01T00:00:00+00:00",
        "run_finished_utc": "2026-01-01T00:01:00+00:00",
        "snapshot_file": "synthetic.parquet",
        "snapshot_sha256": "0" * 64,
        "follow_up_doc": "docs/exploratory-hypothesis-follow-up.md",
        "follow_up_doc_sha256": "1" * 64,
        "design_doc_sha256": "2" * 64,
        "code": {"git": {"commit": None, "dirty": None}, "sha256": {"x.py": "3"}},
        "packages": {"python": "3"},
    }
    config = {"n_boot": 49, "seed": 1, "min_accounts": hyp.MIN_ACCOUNTS}
    return {"provenance": provenance, "config": config, "population": ctx.population, **out}


def test_every_registered_check_is_reported(payload):
    assert set(payload["tenure"]) == set(rep.PRIMARY_ORDER)
    assert set(payload["within"]) == set(rep.PRIMARY_ORDER)
    checks = [(r["check"], r["h"]) for r in payload["restricted"]]
    assert checks == [
        ("4.4.1", "H1"),
        ("4.4.1", "H2"),
        ("4.4.1", "H3"),
        ("4.4.1", "H5"),
        ("4.4.2", "H2"),
        ("4.4.3", "H1"),
        ("4.4.4", "H3"),
        ("4.4.5", "H5"),
    ]
    assert len(payload["correlations"]) == 12  # 6 pairs on control and on case rows
    assert set(payload["participation"]) == {"deposit", "real_loss_run", "both"}
    assert len(payload["real_rounds_quintile_edges"]) == 4


def test_within_account_comparisons_are_evaluable_and_publish_no_strata(payload):
    for r in payload["within"].values():
        assert r["se"]["evaluable"] and r["reference"]["evaluable"]
        assert r["d_within"] is not None
        assert "weeks" not in r["se"]["comparison"]
        assert "weeks" not in r["reference"]["comparison"]


def test_no_p_values_are_published(payload):
    encoded = json.dumps(rep.jsonable(payload), allow_nan=False)
    assert '"p":' not in encoded and '"p_opp":' not in encoded
    assert "NaN" not in encoded


def test_participation_publishes_no_d(payload):
    assert all("d" not in r for r in payload["participation"].values())


def test_render(payload):
    text = fu.render(payload, disclosure_checked=True)
    for heading in (
        "## 4.1 Tenure",
        "## 4.2 Within-account change",
        "## 4.3 Overlap among the primaries",
        "## 4.4 Restricted and adjusted comparisons",
        "## Readings (registration section 5, applied mechanically)",
    ):
        assert heading in text
    assert not re.search(r"\b(None|nan|NaN)\b", text)
    assert "**4.2, H1.**" in text and "**4.4.5, H5.**" in text
    assert "No published cell covers" in text
    assert "No published cell covers" not in fu.render(payload)


def test_check_registration_refuses_another_version(monkeypatch):
    monkeypatch.setattr(fu, "FOLLOW_UP_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="pinned to the approved version"):
        fu.check_registration()


def test_registration_hash_matches_the_approved_doc():
    assert fu.check_registration() == fu.FOLLOW_UP_SHA256
