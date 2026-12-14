"""Tests of the baselines report: disclosure control and rendering, on synthetic data only."""

from evaluation_fixture import CONFIG
import numpy as np
import pandas as pd
import pytest

from ante import baselines as bl
from ante.disclosure import K_MIN, SUPPRESSED
from ante.evaluation import align_scores, compare
from ante.reports import baselines as rb
from ante.reports.evaluation_common import case_counts

# The relations among the score-distribution cells (0, 1, 2, 3, 2 or more) that the report
# publishes, as coefficients with the known right-hand side: the cells sum to the rows, and
# "2 or more" is the 2 cell plus the 3 cell.
SCORE_RELATIONS = np.array([[1, 1, 1, 1, 0], [0, 0, 1, 1, -1]])


def recoverable(hidden: np.ndarray, relations: np.ndarray) -> list[int]:
    """Hidden cells whose value follows from the published cells and relations."""
    a = relations[:, hidden]
    rank = np.linalg.matrix_rank(a)
    out = []
    for j, i in enumerate(np.flatnonzero(hidden)):
        unit = np.zeros(a.shape[1])
        unit[j] = 1
        if np.linalg.matrix_rank(np.vstack([a, unit])) == rank:
            out.append(int(i))
    return out


def hidden_sums_are_safe(hidden: np.ndarray, accounts: np.ndarray, relations) -> bool:
    """Every relation that touches a hidden cell hides 2 or more cells covering K_MIN accounts."""
    for coef in relations:
        cells = hidden & (coef != 0)
        if cells.any() and (cells.sum() < 2 or accounts[cells].sum() < K_MIN):
            return False
    return True


def score_summary(accounts: tuple[int, int, int, int]) -> dict:
    """A partition summary whose score cells cover `accounts` (three rows per account)."""
    rows = [3 * a for a in accounts]
    return {
        "rows": sum(rows),
        "accounts": sum(accounts),
        "marker_score": {
            str(k): {"rows": r, "accounts": a} for k, (r, a) in enumerate(zip(rows, accounts))
        },
        "marker_ge2": {
            "rows": rows[2] + rows[3],
            "accounts": accounts[2] + accounts[3],
            "share_rows": (rows[2] + rows[3]) / sum(rows),
        },
        "marker_evaluable_count": {
            "0": {"rows": 0, "accounts": 0},
            "1": {"rows": rows[0], "accounts": accounts[0]},
            "2": {"rows": rows[1], "accounts": accounts[1]},
            "3": {"rows": rows[2] + rows[3], "accounts": accounts[2] + accounts[3]},
        },
    }


@pytest.mark.parametrize(
    "accounts",
    [
        (900, 300, 40, 2),  # a small 3 cell, which "2 or more" minus the 2 cell would reveal
        (900, 300, 3, 2),  # small 2 and 3 cells, so "2 or more" is small too
        (900, 3, 40, 30),  # a small 1 cell, which the rows minus the others would reveal
        (900, 300, 0, 4),  # one small cell next to a zero
        (900, 300, 40, 30),  # nothing small
    ],
)
def test_score_distribution_hides_no_recoverable_cell(accounts):
    dist = rb.score_distribution(score_summary(accounts))
    hidden = dist["hidden"].to_numpy()
    acc = dist["accounts"].to_numpy()
    assert hidden[(acc > 0) & (acc < K_MIN)].all()
    assert recoverable(hidden, SCORE_RELATIONS) == []
    groups = [[c in g for c in rb.SCORE_CELLS] for g in rb.SCORE_GROUPS]
    assert hidden_sums_are_safe(hidden, acc, np.array(groups, dtype=int))
    if accounts == (900, 300, 40, 30):
        assert not hidden.any()


def test_score_table_hides_shares_with_counts():
    summary = score_summary((900, 300, 40, 2))
    scores, _ = rb.score_tables({"train": summary, "validation": summary})
    cells = dict(zip(scores["Markers fired"], scores["Training rows"]))
    assert cells["3"] == "<5" and cells["2"] == SUPPRESSED  # the 2 cell hides the 3 cell
    assert cells["0"] == "2,700 (72.5%)" and cells["2 or more"] == "126 (3.4%)"


@pytest.mark.parametrize("accounts", [(900, 300, 40, 2), (900, 3, 40, 30), (900, 300, 1, 1)])
def test_evaluable_markers_hide_no_recoverable_cell(accounts):
    summary = score_summary(accounts)
    _, table = rb.score_tables({"train": summary, "validation": summary})
    cells = summary["marker_evaluable_count"]
    acc = np.array([cells[str(k)]["accounts"] for k in range(4)])
    hidden = table["Training"].isin(["<5", SUPPRESSED]).to_numpy()
    assert hidden[(acc > 0) & (acc < K_MIN)].all()
    # The cells sum to the published partition rows.
    assert recoverable(hidden, np.array([[1, 1, 1, 1]])) == []


@pytest.mark.parametrize(
    "counts, shown",
    [
        ((6, 2, 4), ("6", "<5", "<5")),
        ((40, 37, 3), ("40", SUPPRESSED, "<5")),  # Catchable A would reveal Not catchable
        ((40, 30, 10), ("40", "30", "10")),
        ((3, 3, 0), ("<5", "<5", "0")),
    ],
)
def test_case_counts_are_one_additive_group(counts, shown):
    fa, ca, nc = counts
    cases = case_counts({"first_activations": fa, "catchable_a": ca, "not_catchable": nc})
    assert tuple(cases) == shown
    hidden = cases.isin(["<5", SUPPRESSED]).to_numpy()
    assert recoverable(hidden, np.array([[1, -1, -1]])) == []


def scored_frame(unit_accounts: int, rows_per_account: int) -> pd.DataFrame:
    """Synthetic scores of 40 accounts; `unit_accounts` of them have a unit of every marker."""
    n_accounts = 40
    pid = np.repeat([f"a{i}" for i in range(n_accounts)], rows_per_account)
    has = np.repeat(np.arange(n_accounts) < unit_accounts, rows_per_account)
    frame = pd.DataFrame(
        {
            "player_id": pid,
            "cutoff": pd.Timestamp("2026-03-02", tz="UTC"),
            "marker_rule": 0.0,
            "n_markers_evaluable": 0,
        }
    )
    for m in bl.MARKERS:
        frame[f"{m.short}_units"] = has.astype("int32")
        frame[f"{m.short}_evaluable"] = has
        frame[f"{m.short}_fired"] = False
    frame["n_markers_evaluable"] = 3 * has
    return frame


def test_unit_share_is_suppressed_by_accounts():
    # Two accounts with many rows each: the row count is large, the account count is not.
    summary = rb.label_free_summary("train", scored_frame(unit_accounts=2, rows_per_account=10))
    marker = summary["markers"][bl.MARKERS[0].column]
    assert marker["rows_with_unit"] == 20 and marker["accounts_with_unit"] == 2
    table = rb.marker_table({"train": summary, "validation": summary})
    assert (table["Rows with a unit"] == "<5 accounts").all()

    summary = rb.label_free_summary("train", scored_frame(unit_accounts=10, rows_per_account=1))
    table = rb.marker_table({"train": summary, "validation": summary})
    assert (table["Rows with a unit"] == "25.0%").all()


# ---------------------------------------------------------------------------- report on the
# hand-built fixture of the harness tests (`rows` and `data` come from conftest.py)


def test_report_count_items_suppress_small_cells(data, rows):
    """Every count in the report passes the under-5 suppression."""
    payload = compare(data, {"rule": rows["score"]}).to_dict()
    text = "\n".join(rb.count_items(payload))
    # The fixture has 6 first activations: 2 A cases (1 of them B) and 4 not catchable. The
    # two small parts of 6 are hidden together, so neither follows from the total.
    assert "First activations: 6. Catchable A: <5. Catchable B: <5. Not catchable: <5." in text
    assert "2026-only cases: A <5, B <5." in text
    # A zero is not suppressed.
    assert "tenure under 30 days <5 / <5; tenure 30 to 179 days <5 / <5;" in text
    assert "tenure 180 days or more <5 / 0." in text
    assert "<5 future-SE rows (<5 accounts)" in text
    assert "<5 pairs within one queue" in text
    assert "Eligible rows: 40 from 13 accounts" in text
    # One row lacks complete follow-up, so the complete rows (39 of 40) would reveal it.
    assert "Rows with complete 30-day follow-up: suppressed." in text  # 1 incomplete account


def _baselines_payload(data, rows) -> dict:
    """A `baselines.json`-shaped payload for the fixture, with the same rows in every partition."""
    score = rows["score"].to_numpy()
    scored = pd.DataFrame(
        {
            "player_id": rows["player_id"],
            "cutoff": rows["cutoff"],
            "random": 0.0,
            "activity_volume": score.astype(float),
            "marker_rule": (score % 4).astype(float),
        }
    )
    for m in bl.MARKERS:
        scored[f"{m.short}_units"] = 1
        scored[f"{m.short}_evaluable"] = True
        scored[f"{m.short}_fired"] = score % 2 == 1
    scored["n_markers_evaluable"] = len(bl.MARKERS)

    scores = {name: align_scores(data, scored, name) for name in bl.METHODS}
    evaluation = {
        "comparison": compare(data, scores, pairs=rb.PAIRS).to_dict(),
        "operating_point_ge2": rb.operating_point(data, scores["marker_rule"]),
    }
    prov = {
        "snapshot": {"snapshot_sha256": "a" * 64},
        "markers": {"markers": {"m": {"release_manifest_sha256": "b" * 64}}},
    }
    partitions = {}
    for p in rb.PARTITIONS:
        partitions[p] = {"provenance": prov, "label_free": rb.label_free_summary(p, scored)}
        if p in rb.EVALUATED:
            partitions[p]["evaluation"] = evaluation
    queues = {"mode": "pooled week", "map_file": None, "map_sha256": None}
    return rb.build_payload(partitions, CONFIG, queues, "f" * 64, "2026-12-01T00:00:00+00:00")


def test_render_report_sections_and_computed_prose(data, rows):
    text = rb.render(_baselines_payload(data, rows))
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert [h.split(".")[0] for h in headings] == [f"## {i}" for i in range(1, 7)]
    assert headings[3].startswith("## 4. Validation (nothing is selected)")
    assert "the marker rule has 4 distinct scores" in text
    assert f"suppressed (<{rb.K_MIN} cases)" in text
    assert "95% BCa intervals" in text
    assert "\n\n\n" not in text and "\u2014" not in text
    # The 2 cell is small and the 3 cell is hidden with it (their sum, "2 or more", is shown),
    # and the operating point shows the same alert rows.
    assert (
        "| 2 | <5 | <5 |\n| 3 | suppressed | suppressed |\n| 2 or more | 8 (20.0%) | 8 (20.0%) |"
        in text
    )
    assert "| Training | 8 (20.0%) |" in text
    assert "The Training share with 2 or more markers is 20.00%" in text
