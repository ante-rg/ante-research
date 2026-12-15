"""Tests of the H6 power analysis. Every input is synthetic and built by hand."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ante.reports import power_h6 as ph

C1, C2 = pd.to_datetime(["2026-03-09", "2026-03-16"], utc=True)


def test_exact_power_matches_scipy_multinomial():
    n, pc = 20, (0.3, 0.05, 0.65)
    rej = ph.mcnemar_reject(n)
    a, b = np.nonzero(rej)
    expected = np.exp(stats.multinomial.logpmf(np.stack([a, b, n - a - b], 1), n, pc)).sum()
    assert ph.exact_power(n, pc, rej) == pytest.approx(expected, rel=1e-10)


def test_exact_bootstrap_power_agrees_with_monte_carlo():
    # The former estimate: the share of simulated partitions whose (a, b) the table rejects.
    n, pc, reps = 20, (0.35, 0.05, 0.60), 20_000
    rej = ph.boot_reject(n)
    draws = np.random.default_rng(ph.SEED).multinomial(n, pc, size=reps)
    monte_carlo = rej[draws[:, 0], draws[:, 1]].mean()
    exact = ph.exact_power(n, pc, rej)
    assert abs(exact - monte_carlo) < 4 * np.sqrt(exact * (1 - exact) / reps)


def test_discordance_grid_reuses_powers_without_changing_results():
    n = 20
    rows = ph.grid(n)["by_discordance"]
    for row in rows:
        direct = ph.mdd(n, ph.discordance_cells, row["rule_recall"], row["discordance"])
        assert {k: row[k] for k in direct} == direct
    assert [(r["rule_recall"], r["discordance"]) for r in rows] == [
        (p, d) for p in ph.BASELINE_RECALL for d in ph.DISCORDANCE
    ]


def test_infeasible_notes_name_their_parameterization():
    assert "discordance" in ph.mdd(20, ph.discordance_cells, 0.1, 0.3)["note"]
    assert ph.conditional_cells(0.4, 0.0, 0.0) is not None
    assert "discordance" not in ph.INFEASIBLE_NOTES[ph.conditional_cells]


def test_null_size_does_not_depend_on_the_rule_recall():
    n = 20
    for d, row in zip(ph.DISCORDANCE, ph.null_size(n), strict=True):
        smallest_feasible = ph.discordance_cells(d / 2, d, 0.0)
        assert smallest_feasible == ph.discordance_cells(ph.NULL_SIZE_RULE_RECALL, d, 0.0)
        assert row["mcnemar_exact"] == 2 * ph.exact_power(
            n, smallest_feasible, ph.mcnemar_reject(n)
        )


def power_rows() -> pd.DataFrame:
    # A: leads 3 and 10 (complete); B: lead 10; X: lead 20 without complete follow-up.
    return pd.DataFrame(
        {
            "player_id": ["A", "A", "B", "X", "N"],
            "cutoff": [C1, C2, C1, C1, C1],
            "days_to_first_se": [10.0, 3.0, 10.0, 20.0, np.nan],
            "followup_complete_30d": [True, True, True, False, True],
        }
    )


def power_flow(**first_activations) -> dict:
    fa = {
        "accounts_with_first_activation": 4,
        "catchable": 3,
        "catchable_with_complete_30d_followup_row": 2,
        "catchable_at_least_7d_before": 3,
    } | first_activations
    return {
        "steps": [
            {"step": "follow-up complete for at least 7 days", "rows": 10, "accounts": 3},
            {"step": "a later diagnostic step", "rows": 1, "accounts": 1},
        ],
        "workload": {"last_364d": {"mean_eligible_accounts_per_cutoff": 2.0}},
        "first_activations": fa,
    }


def test_training_case_counts_reuse_catchable_cases():
    out = ph.training_case_counts(power_rows(), power_flow())
    assert out["A_catchable_full_30d_followup"] == 2
    assert out["B_catchable_7d_full_30d_followup"] == 2
    assert out["A_catchable_any_followup"] == 3
    assert out["A_cases_best_lead_ge_7d"] == 2
    with pytest.raises(ValueError, match="A_catchable_any_followup"):
        ph.training_case_counts(power_rows(), power_flow(catchable=4))


def test_internal_test_scale_states_the_risk_set_mismatch():
    rows = pd.DataFrame({"player_id": ["a", "b", "a"], "cutoff": [C1, C1, C2]})
    out = ph.internal_test_scale(rows, {"risk_set_filter_applied": False}, power_flow())
    assert out["ratio_test_to_train_rows"] == pytest.approx(3 / 10)  # by name, not the last step
    assert out["internal_test_risk_set_filter_applied"] is False
    assert "upper bounds" in out["comparability"]
    with pytest.raises(ValueError, match="cohort-flow step"):
        ph.internal_test_scale(rows, {}, {**power_flow(), "steps": []})
