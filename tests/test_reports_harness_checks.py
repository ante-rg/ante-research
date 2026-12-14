"""Tests of the harness checks report, on synthetic data built by hand (no real records)."""

import numpy as np
import pandas as pd
import pytest

from ante.evaluation import EvalConfig, build_eval_data
from ante.reports import harness_checks as hc

DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)

WEEKS = pd.date_range("2026-03-02", periods=8, freq="7D", tz="UTC")
DATA_END = WEEKS[-1] + 7 * DAY  # weeks 1 to 4 have complete 30-day follow-up
ACTIVATIONS = {
    "case0": WEEKS[1] + 3 * DAY,  # rows W1, W2: leads 10 and 3 days (A and B)
    "case1": WEEKS[2] + 12 * HOUR,  # rows W1 to W3: leads 14.5, 7.5, 0.5 days (A and B)
    "case2": WEEKS[3] + 20 * DAY,  # rows W1 to W6: complete leads 41, 34, 27, 20 (A and B)
    "case3": WEEKS[-1] + 120 * DAY,  # every row is more than 90 days ahead (negative control)
    "case4": WEEKS[0] - DAY,  # activated before any cutoff: no eligible row
}


def harness_rows() -> pd.DataFrame:
    out = []
    for pid in [f"n{i:02d}" for i in range(30)] + list(ACTIVATIONS):
        a = ACTIVATIONS.get(pid)
        for c in WEEKS:
            if a is not None and a <= c:
                continue
            complete = c + 30 * DAY <= DATA_END
            positive = a is not None and c < a <= c + 30 * DAY
            out.append(
                {
                    "player_id": pid,
                    "cutoff": c,
                    "followup_complete_30d": complete,
                    "y_30": (1.0 if positive else 0.0) if complete else np.nan,
                    "days_to_first_se": (a - c) / DAY if a is not None else np.nan,
                }
            )
    return pd.DataFrame(out)


@pytest.fixture(scope="module")
def harness_data():
    rows = harness_rows()
    first = pd.Series(ACTIVATIONS)
    data = build_eval_data(rows, first, config=EvalConfig(n_boot=50))
    return data, rows


def matching_flow(counts: dict) -> dict:
    return {
        "steps": [
            {"step": "all accounts", "rows": 0, "accounts": 0},
            {
                "step": "follow-up complete for at least 7 days",
                "rows": counts["rows"],
                "accounts": counts["accounts_with_rows"],
            },
        ],
        "horizons": [
            {
                "horizon_days": 30,
                "rows": counts["rows_complete_30d"],
                "accounts": counts["accounts_complete_30d"],
                "positive_rows": counts["positive_rows_30d"],
                "positive_accounts": counts["positive_accounts_30d"],
            }
        ],
        "workload": {"all": {"cutoffs": counts["weeks"]}},
        "first_activations": {
            "accounts_with_first_activation": counts["first_activations"],
            "catchable_with_complete_30d_followup_row": counts["catchable_a"],
        },
    }


def test_check_flags():
    assert hc.check(0.5 + 1e-12, 0.5)["passed"]
    assert not hc.check(0.51, 0.5)["passed"]
    assert not hc.check(None, 0.5)["passed"]
    assert hc.check(3, 3, 0)["passed"] and not hc.check(3, 4, 0)["passed"]


def test_all_passed_and_failed_names():
    checks = {"a": hc.check(1, 1), "b": {"c": hc.check(1, 2), "d": {"passed": True}}}
    assert not hc.all_passed(checks)
    assert hc.failed_names(checks) == ["b.c"]
    assert hc.all_passed({"a": hc.check(1, 1)})


def test_count_checks(harness_data):
    data, _ = harness_data
    counts = data.counts()
    assert counts["first_activations"] == 5 and counts["catchable_a"] == 3
    flow = matching_flow(counts)
    assert hc.all_passed(hc.count_checks(counts, flow))
    flow["first_activations"]["catchable_with_complete_30d_followup_row"] += 1
    assert hc.failed_names(hc.count_checks(counts, flow)) == ["catchable_a"]


def test_cohort_cross_check_reads_the_snapshot_column(harness_data):
    data, rows = harness_data
    snapshot = rows[["player_id", "days_to_first_se", "followup_complete_30d"]]
    result = hc.cohort_cross_check(data, snapshot)
    assert result["cohort_catchable_a"] == 3 and result["cohort_catchable_b"] == 3
    assert hc.all_passed(result["checks"])

    # A snapshot whose lead column disagrees with the activation table fails the check.
    shifted = snapshot.assign(days_to_first_se=snapshot["days_to_first_se"] + 40)
    assert not hc.all_passed(hc.cohort_cross_check(data, shifted)["checks"])


def test_random_and_oracle_checks_pass(harness_data):
    data, _ = harness_data
    keys = ["p05/A", "p20/A", "roc_auc"]
    random = hc.random_checks(data, keys)
    assert hc.all_passed(random["checks"]), hc.failed_names(random["checks"])

    oracle, cohort = hc.oracle_checks(data, keys)
    assert hc.all_passed(oracle["checks"]), hc.failed_names(oracle["checks"])
    assert hc.all_passed(cohort["checks"])
    # 30 rows per queue: 5% flags 1.5 to 1.8 rows, fewer than some queues' positives.
    assert oracle["queues_with_more_positives_than_capacity"]["p05"] > 0
    assert "p05/A" in oracle["not_checked"] and "A" in oracle["checks"]["p20"]


def test_queue_ceiling_is_a_hand_computed_share(harness_data):
    data, _ = harness_data
    ceiling, _ = hc.queue_ceiling(data, 1.0)
    assert ceiling == 1.0
    n_queues = data.queue.max() + 1
    pos = np.bincount(data.queue[data.label == 1], minlength=n_queues)
    rows = np.bincount(data.queue, minlength=n_queues)
    expected = np.minimum(pos, 0.05 * rows).sum() / pos.sum()
    assert hc.queue_ceiling(data, 0.05)[0] == pytest.approx(expected)


def test_failed_names_can_list_every_check():
    checks = {"a": hc.check(1, 1), "b": {"c": hc.check(1, 2)}}
    assert hc.failed_names(checks, all_checks=True) == ["a", "b.c"]


def test_counted_cutoff_bins_pool_the_tail():
    assert hc.counted_cutoff_bins({"1": 10, "2": 6, "4": 3, "7": 2}) == [
        ("1", 10),
        ("2", 6),
        ("4 or more", 5),
    ]


def payload(data, rows) -> dict:
    """A harness-checks payload for the fixture, as `main` assembles it."""
    snapshot = rows[["player_id", "days_to_first_se", "followup_complete_30d"]]
    results = hc.run_checks(data, matching_flow(data.counts()), snapshot)
    queues = {"mode": "pooled week", "map_file": None, "map_sha256": None}
    out = hc.build_payload(results, data, queues, "2026-12-01T00:00:00+00:00")
    digests = ("snapshot_sha256", "outcomes_sha256sums_sha256", "common_sha256sums_sha256")
    out["data_provenance"] = dict.fromkeys(digests, "a" * 64)  # a real run reads files
    return out


def test_metric_keys_follow_the_capacities():
    keys = hc.metric_keys(EvalConfig(capacities=(0.1,)))
    assert keys[0] == "p10/A" and keys[-3:] == ["roc_auc", "pr_auc", "nc_auc"]


def test_noise_comparison_uses_the_smallest_capacity(harness_data):
    data, _ = harness_data
    noise = hc.noise_comparison(data)
    assert noise["capacity"] == 0.05 and noise["first_pair"] == "noise0 - noise1"
    assert len(noise["A"]) == hc.N_NOISE


def test_flow_horizon_names_a_missing_horizon():
    with pytest.raises(ValueError, match="no 14-day horizon"):
        hc.flow_horizon({"horizons": [{"horizon_days": 30}]}, 14)


def test_render_suppresses_small_counts(harness_data):
    data, rows = harness_data
    text = hc.render(payload(data, rows))
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert [h.split(".")[0] for h in headings] == [f"## {i}" for i in range(1, 6)]
    assert "checks passed." in text and "**failed**" not in text
    assert "Code:** `ante/evaluation.py`" in text
    # 3 A cases and 2 never-catchable or control accounts: every small count is hidden.
    assert "Catchable 7 days ahead (B): <5. Not catchable: <5." in text
    assert "from <5 accounts" in text
    assert "\n\n\n" not in text and "\u2014" not in text
