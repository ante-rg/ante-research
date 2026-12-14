"""Hand-built evaluation fixture shared by the harness and report tests (no real records).

Four weekly queues of 10 accounts. The comments give each row's flag probability at 20%
capacity, from which the tests' expected values are worked out by hand.
"""

import pandas as pd

from ante.evaluation import EvalConfig

DAY = pd.Timedelta(days=1)
W1, W2, W3, W4 = pd.to_datetime(["2026-03-02", "2026-03-09", "2026-03-16", "2026-03-23"], utc=True)
NEVERS = [f"n{i}" for i in range(1, 9)]

# (week, account, score). Ten accounts per week.
SCORES = [
    # W1: case1 tied with n1-n3 at the top. At 20% (m = 2): 2 / 4 = 0.5 each.
    (W1, "case1", 9), (W1, "n1", 9), (W1, "n2", 9), (W1, "n3", 9), (W1, "case3", 1),
    (W1, "case5", 2), (W1, "n4", 0), (W1, "n5", 0), (W1, "n6", 0), (W1, "n7", 0),
    # W2: case2 and n1 on top (flag 1 each at 20%); case1 last (flag 0).
    (W2, "case2", 10), (W2, "case1", 0), (W2, "n1", 8), (W2, "case5", 5), (W2, "n2", 3),
    (W2, "n3", 3), (W2, "n4", 3), (W2, "n5", 3), (W2, "n6", 3), (W2, "n7", 3),
    # W3: n1 on top; case1 tied with n2, n3: (2 - 1) / 3 = 1/3 each at 20%.
    (W3, "n1", 9), (W3, "case1", 5), (W3, "n2", 5), (W3, "n3", 5), (W3, "case5", 1),
    (W3, "n4", 0), (W3, "n5", 0), (W3, "n6", 0), (W3, "n7", 0), (W3, "n8", 0),
    # W4: n1 on top; case1 tied with n2-n4: (2 - 1) / 4 = 1/4 each at 20%.
    (W4, "n1", 9), (W4, "case1", 5), (W4, "n2", 5), (W4, "n3", 5), (W4, "n4", 5),
    (W4, "case6", 0), (W4, "case5", 0), (W4, "n5", 0), (W4, "n6", 0), (W4, "n7", 0),
]  # fmt: skip

FIRST = pd.Series(
    pd.to_datetime(
        [
            "2026-03-25T12:00Z",  # case1: leads 23.5, 16.5, 9.5, 2.5 days, all counted for A
            "2026-03-10T06:00Z",  # case2: lead 1.25 days, A only (B needs 7 days)
            "2026-04-15T00:00Z",  # case3: lead 44 days, not catchable
            "2026-03-20T00:00Z",  # case4: no eligible row at all
            "2026-06-30T00:00Z",  # case5: leads 99 to 120 days, negative-control rows
            "2026-03-30T00:00Z",  # case6: lead 7 days but incomplete follow-up, not catchable
        ],
        utc=True,
    ),
    index=["case1", "case2", "case3", "case4", "case5", "case6"],
)
TENURE = {("case1", W1): 25, ("case1", W2): 32, ("case1", W3): 39, ("case1", W4): 46}
TENURE[("case2", W2)] = 200


def make_rows() -> pd.DataFrame:
    rows = pd.DataFrame(SCORES, columns=["cutoff", "player_id", "score"])
    rows["followup_complete_30d"] = rows["player_id"] != "case6"
    a = rows["player_id"].map(FIRST)
    lead = (a - rows["cutoff"]) / DAY
    rows["days_to_first_se"] = lead
    y = ((lead > 0) & (lead <= 30)).astype("Int8")
    y[~rows["followup_complete_30d"]] = pd.NA
    rows["y_30"] = y
    rows["tenure_days"] = [TENURE.get((p, c), 100) for p, c in zip(rows.player_id, rows.cutoff)]
    return rows


CONFIG = EvalConfig(n_boot=200, window_2026_start=pd.Timestamp("2026-03-16T00:00Z"))
