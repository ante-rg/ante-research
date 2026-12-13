"""Tests of the disclosure-control helpers, on synthetic counts only."""

from itertools import pairwise, product

import numpy as np
import pandas as pd
import pytest

from ante import disclosure as D
from ante.disclosure import (
    DisclosureError,
    check_complements,
    count_text,
    grid_mask,
    share_text,
    suppress,
    suppress_grid,
    suppression_mask,
)


def test_primary_suppression_hides_one_to_four_and_shows_zero():
    out = suppress(pd.Series([0, 1, 4, 5, 1200]))
    assert out.tolist() == ["0", "<5", "<5", "5", "1,200"]


def test_accounts_decide_not_rows():
    out = suppress(pd.Series([12, 12]), pd.Series([3, 12]))
    assert out.tolist() == ["<5", "12"]


def test_misaligned_accounts_fail_closed():
    with pytest.raises(DisclosureError):
        suppress(pd.Series([3], index=["x"]), pd.Series([3], index=["y"]))


def test_missing_or_zero_accounts_fail_closed():
    with pytest.raises(DisclosureError):
        suppress(pd.Series([3, 8]), pd.Series([None, 8]))
    with pytest.raises(DisclosureError):
        suppress(pd.Series([3, 8]), pd.Series([0, 8]))


def test_complementary_suppression_hides_a_second_cell():
    mask = suppression_mask(pd.Series([800, 150, 47, 3]), total_known=True)
    assert mask.tolist() == [False, False, True, True]


def test_complementary_suppression_grows_until_the_hidden_sum_is_safe():
    # Two small cells sum to 4 accounts: a third cell has to go too.
    mask = suppression_mask(pd.Series([2, 2, 50, 60]), total_known=True)
    assert mask.tolist() == [True, True, True, False]


def test_no_complement_without_a_known_total():
    assert suppression_mask(pd.Series([800, 3])).tolist() == [False, True]


def test_grid_blocks_recovery_from_row_and_column_totals():
    # Columns: Non-SE, SE, Rows (= Non-SE + SE). The SE column total is published too.
    acc = pd.DataFrame(
        {"non_se": [18, 120, 400], "se": [3, 10, 28], "rows": [21, 130, 428]},
        index=["q1", "q2", "q3"],
    )
    mask = grid_mask(acc)
    for r in mask.index:
        assert mask.loc[r].sum() != 1
    for c in mask.columns:
        assert mask[c].sum() != 1
    assert mask.loc["q1", "se"]


def test_suppress_grid_formats_hidden_cells():
    counts = pd.DataFrame({"a": [18, 120], "b": [3, 10], "t": [21, 130]})
    out = suppress_grid(counts, column_groups=False)
    assert out.loc[0, "b"] == "<5" and out.loc[0, "a"] == "suppressed"
    assert out.loc[1].tolist() == ["120", "10", "130"]


def test_overlapping_cells_need_one_large_hidden_cell():
    # Two cells of 3 accounts each may hold the same 3 accounts, so hiding both is not enough.
    hidden = suppression_mask(pd.Series([3, 3, 40, 50]), total_known=True)
    assert hidden.tolist() == [True, True, True, False]
    disjoint = suppression_mask(pd.Series([3, 3, 40, 50]), total_known=True, disjoint=True)
    assert disjoint.tolist() == [True, True, False, False]


def test_text_helpers():
    assert count_text(3) == "<5" and count_text(30, accounts=2) == "<5"
    assert count_text(1234) == "1,234"
    assert share_text(0.006, accounts=1) == "<5 accounts"
    assert share_text(0.25, accounts=40) == "25.0%"


def test_check_complements_raises_on_an_exact_small_cell():
    check_complements([("ok", pd.Series([0, 10, 20]))])
    with pytest.raises(DisclosureError, match="lead bins"):
        check_complements([("lead bins", pd.Series([10, 3]))])


# --------------------------------------------------------------------------------------------
# Linked cells
# --------------------------------------------------------------------------------------------


def recoverable(published: np.ndarray, target: np.ndarray) -> bool:
    """True when `target` lies in the row space of `published` (an independent rank test)."""
    published = np.atleast_2d(np.asarray(published, dtype=float))
    if published.size == 0:
        return not np.any(target)
    rank = np.linalg.matrix_rank(published)
    return np.linalg.matrix_rank(np.vstack([published, target])) == rank


def feasible_values(n_unknown: int, equations: list[tuple[np.ndarray, int]], bound: int):
    """Every nonnegative integer solution (each value <= bound) of `w @ x == v`."""
    out = []
    for x in product(range(bound + 1), repeat=n_unknown):
        x = np.array(x)
        if all(int(w @ x) == v for w, v in equations):
            out.append(x)
    return np.array(out)


def single_cell_system(counts, members=None, total_known=True):
    """One group of cells (one atom each) whose total is published."""
    n = len(counts)
    if members is None:
        start = np.cumsum([0, *counts])
        members = [np.arange(a, b) for a, b in pairwise(start)]
    cells = D.CellBuilder(np.array(counts), members)
    for i in range(n):
        cells.add(i, [i])
    relations = [D.Relation(tuple(range(n)))] if total_known else []
    return cells.build(relations)


def test_derivable_detects_subtraction():
    total, first, second = [1, 1, 1], [1, 0, 0], [0, 1, 0]
    assert D.derivable(np.array([total, first, second]), [0, 0, 1])[0]
    assert not D.derivable(np.array([total, first]), [0, 0, 1])[0]
    assert not D.derivable(np.empty((0, 3)), [0, 0, 1])[0]


def test_protect_adds_a_complement_when_the_total_is_published():
    counts = [50, 3, 20, 40]
    system = single_cell_system(counts)
    hidden = D.protect(system)
    assert hidden.tolist() == [False, True, True, False]
    # The reader knows the total and the visible cells; the hidden pair can take many values.
    sol = feasible_values(2, [(np.ones(2, int), 23)], 23)
    assert len(set(sol[:, 0])) > 1


def test_protect_without_a_published_total_hides_only_small_cells():
    hidden = D.protect(single_cell_system([50, 3, 20], total_known=False))
    assert hidden.tolist() == [False, True, False]


def test_protect_counts_distinct_accounts_not_row_sums():
    # Two small cells of 3 rows each, but from the same 2 accounts: their sum (6 rows) would
    # still describe only 2 accounts, so a third cell must be hidden.
    members = [np.array([0, 1]), np.array([0, 1]), np.arange(2, 30), np.arange(30, 60)]
    system = single_cell_system([3, 3, 28, 30], members)
    hidden = D.protect(system)
    assert hidden[:2].all() and hidden.sum() == 3


def test_protect_fails_closed_when_the_total_itself_is_small():
    with pytest.raises(DisclosureError):
        D.protect(single_cell_system([2, 1]))


def test_protect_rejects_inconsistent_inputs():
    system = single_cell_system([3, 10])
    system.members[0] = np.empty(0, dtype=np.int64)
    with pytest.raises(DisclosureError):
        D.protect(system)


def test_protect_two_level_sums_leave_no_cell_recoverable():
    # Weeks (atoms) inside two quarters; quarters and the grand total are published.
    week_counts = np.array([30, 2, 25, 40, 1, 33])
    start = np.cumsum([0, *week_counts])
    members = [np.arange(a, b) for a, b in pairwise(start)]
    cells = D.CellBuilder(week_counts, members)
    for w in range(6):
        cells.add(("week", w), [w], priority=3)
    q1 = cells.add("q1", [0, 1, 2], priority=2)
    q2 = cells.add("q2", [3, 4, 5], priority=2)
    relations = [
        D.Relation((0, 1, 2), q1),
        D.Relation((3, 4, 5), q2),
        D.Relation((q1, q2)),
    ]
    system = cells.build(relations)
    hidden = D.protect(system)
    published = np.vstack([system.atoms[~hidden], system.atoms[[q1, q2]].sum(axis=0)])
    for i in np.flatnonzero(hidden):
        assert not recoverable(published, system.atoms[i].astype(float))
    assert hidden[1] and hidden[4]


def test_publish_in_order_respects_a_weighted_total():
    # Cases by number of counted cutoffs (1 to 5). Both the number of cases and the total
    # counted cutoffs (the y_30 rows) are published, which pins two hidden cells.
    counts = np.array([152, 51, 33, 19, 3])
    weights = np.arange(1, 6, dtype=float)
    cells = [(f"n{c}", np.eye(5)[c - 1]) for c in (1, 2, 3, 4, 5)]
    accepted = D.publish_in_order(counts, [("A", np.ones(5)), *cells], [weights])
    assert accepted == {"A", "n1", "n2"}
    # Brute force over n3, n4, n5 with everything the reader knows: n5 is not pinned.
    rest = counts[2:]
    sol = feasible_values(
        3,
        [(np.ones(3, int), int(rest.sum())), (np.array([3, 4, 5]), int(rest @ [3, 4, 5]))],
        int(rest.sum()),
    )
    assert len(set(sol[:, 2])) > 1 and len(set(sol[:, 1])) > 1


def test_small_set_derivable_finds_a_small_difference():
    counts = np.array([10, 3, 12])
    assert D.small_set_derivable(np.array([[1, 1, 1], [1, 0, 0], [0, 0, 1]]), counts)
    assert not D.small_set_derivable(np.array([[1, 1, 1], [1, 0, 0]]), counts)


def test_protect_breaks_a_leak_through_a_sum_over_other_cells():
    # Quarters q1 (small), q2, and q3 with a column total published elsewhere, and a second
    # cell equal to q2 (e.g., a year with one quarter). Every cell over q1's atom is hidden,
    # so the leak can only be closed by hiding a cell elsewhere in the sum.
    members = [np.arange(0, 3), np.arange(3, 43), np.arange(43, 93)]
    cells = D.CellBuilder(np.array([3, 40, 50]), members)
    q1, q2, q3 = (cells.add(q, [i]) for i, q in enumerate(("q1", "q2", "q3")))
    year = cells.add("year", [1])
    system = cells.build([D.Relation((q1, q2, q3)), D.Relation((q2,), year)])
    hidden = D.protect(system)
    published = np.vstack([system.atoms[~hidden], np.ones(3)])
    assert hidden[q1]
    assert not recoverable(published, system.atoms[q1].astype(float))
