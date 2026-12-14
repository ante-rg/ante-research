"""Disclosure control for published aggregates: no number may reveal a cell of 1 to 4 accounts.

Two kinds of suppression:

- **Primary.** A cell that covers 1 to `k - 1` distinct accounts is hidden and shown as `<k`.
  Zero is shown: an empty cell reveals no account.
- **Complementary.** When cells are linked by a published sum, hiding one cell is not enough:
  the reader gets it back as the total minus the other cells. More cells are hidden, shown as
  `suppressed`, until neither a single hidden cell nor the sum of the hidden cells is small.

Two interfaces:

- **Groups of account counts** (`suppress`, `suppression_mask`, `grid_mask`): for one additive
  group, or a table whose rows and columns are groups. Only account counts are known, so the
  accounts behind a hidden set are bounded from below by its largest cell, unless the caller
  declares that the cells hold disjoint accounts (`disjoint=True`), when they add up.
- **Linked cells** (`CellBuilder`, `protect`, `publish_in_order`): for counts linked by several
  published sums (weeks, quarters, years, totals). Cells are sums of disjoint atoms with known
  account sets, so the accounts behind a hidden set are counted exactly, and an exact linear
  algebra test checks that no small count is derivable from the published numbers.

Every function fails closed: account counts that are missing, negative, or not aligned with the
counts raise `DisclosureError` instead of being treated as large.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import combinations, pairwise

import numpy as np
import pandas as pd

K_MIN = 5  # no published cell may cover fewer than this many accounts
SUPPRESSED = "suppressed"  # a larger cell hidden so that a small one can't be derived from it


class DisclosureError(ValueError):
    """Inputs that would make suppression unreliable, or a leak that can't be closed."""


# --------------------------------------------------------------------------------------------
# Cells and labels
# --------------------------------------------------------------------------------------------


def small_label(k: int = K_MIN) -> str:
    """The marker printed in place of a cell of 1 to `k - 1` accounts."""
    return f"<{k}"


def is_small(accounts: int, k: int = K_MIN) -> bool:
    """True when a cell covers 1 to `k - 1` accounts."""
    if accounts is None or pd.isna(accounts) or accounts < 0:
        raise DisclosureError(f"Invalid account count: {accounts!r}")
    return 0 < accounts < k


def format_count(count: int, *, hidden: bool = False, small: bool = True, k: int = K_MIN) -> str:
    """A count with thousands separators, or its marker when hidden.

    A hidden cell shows `<k` when it is small itself and `suppressed` when it was hidden only to
    protect a small cell.
    """
    if not hidden:
        return f"{int(count):,}"
    return small_label(k) if small else SUPPRESSED


def format_counts(
    counts: pd.Series, hidden: pd.Series, accounts: pd.Series | None = None, k: int = K_MIN
) -> pd.Series:
    """Counts as strings, with the cells in `hidden` replaced by their markers.

    `accounts` tells small cells from complementary ones; without it, every hidden cell is
    marked `<k`.
    """
    if not hidden.index.equals(counts.index):
        raise DisclosureError("The mask is not aligned with the counts")
    small = hidden if accounts is None else (accounts > 0) & (accounts < k)
    return pd.Series(
        [format_count(c, hidden=h, small=s, k=k) for c, h, s in zip(counts, hidden, small)],
        index=counts.index,
    )


def count_text(count: int, accounts: int | None = None, k: int = K_MIN) -> str:
    """One count for running text, hidden when it covers 1 to `k - 1` accounts.

    Use this only for a count whose complement is not published; otherwise pass the whole
    group through `suppress(..., total_known=True)`.
    """
    return format_count(count, hidden=is_small(count if accounts is None else accounts, k), k=k)


def share_text(share: float | None, accounts: int, *, digits: int = 1, k: int = K_MIN) -> str:
    """A share for running text, hidden with its cell (share times base reveals the count)."""
    if is_small(accounts, k):
        return f"{small_label(k)} accounts"
    return "n/a" if share is None or pd.isna(share) else f"{100 * share:.{digits}f}%"


# --------------------------------------------------------------------------------------------
# Groups of account counts
# --------------------------------------------------------------------------------------------


def _checked_accounts(counts: pd.Series, accounts: pd.Series | None) -> pd.Series:
    if accounts is None:
        accounts = counts
    elif not accounts.index.equals(counts.index):
        raise DisclosureError("Account counts are not aligned with the counts")
    if accounts.isna().any() or (accounts < 0).any():
        raise DisclosureError("Account counts are missing or negative")
    if ((counts > 0) & (accounts == 0)).any():
        raise DisclosureError("A nonzero count has no accounts behind it")
    return accounts.astype(np.int64)


def grow_hidden(
    hidden: np.ndarray, accounts: np.ndarray, k: int = K_MIN, *, disjoint: bool = False
) -> np.ndarray:
    """Hide more cells of one group (smallest first) until its hidden set is safe.

    Safe means at least two hidden cells, covering at least `k` accounts. With overlapping
    cells, the accounts of the hidden set are only known to be at least its largest cell;
    with `disjoint=True`, they are the sum.
    """
    hidden = np.asarray(hidden, dtype=bool).copy()
    if not hidden.any():
        return hidden

    def covered() -> int:
        acc = accounts[hidden]
        return int(acc.sum() if disjoint else acc.max())

    for i in np.argsort(accounts, kind="stable"):
        if hidden.sum() >= 2 and covered() >= k:
            break
        if not hidden[i] and accounts[i] > 0:
            hidden[i] = True
    return hidden


def suppression_mask(
    accounts: pd.Series, *, total_known: bool = False, disjoint: bool = False, k: int = K_MIN
) -> pd.Series:
    """Which cells of one group to hide.

    `total_known` says that the group's total is published or derivable, which turns on
    complementary suppression. `disjoint` says that no account is in two cells.
    """
    acc = _checked_accounts(accounts, None).to_numpy()
    hidden = (acc > 0) & (acc < k)
    if total_known:
        hidden = grow_hidden(hidden, acc, k, disjoint=disjoint)
    return pd.Series(hidden, index=accounts.index)


def grid_mask(
    accounts: pd.DataFrame,
    *,
    row_groups: bool = True,
    column_groups: bool = True,
    disjoint: bool = False,
    k: int = K_MIN,
) -> pd.DataFrame:
    """Which cells of a table to hide, when its rows and/or columns are additive groups.

    A row group means the cells of a row are linked by a published relation (for example,
    `Rows = Non-SE rows + SE rows`, with all three columns shown). A column group means the
    column's total is published or derivable. Rows and columns are revisited until no group
    needs another hidden cell.
    """
    if accounts.isna().any().any() or (accounts < 0).any().any():
        raise DisclosureError("Account counts are missing or negative")
    acc = accounts.to_numpy(dtype=np.int64)
    hidden = (acc > 0) & (acc < k)
    changed = True
    while changed:
        before = hidden.copy()
        if row_groups:
            for r in range(acc.shape[0]):
                hidden[r] = grow_hidden(hidden[r], acc[r], k, disjoint=disjoint)
        if column_groups:
            for c in range(acc.shape[1]):
                hidden[:, c] = grow_hidden(hidden[:, c], acc[:, c], k, disjoint=disjoint)
        changed = not np.array_equal(before, hidden)
    return pd.DataFrame(hidden, index=accounts.index, columns=accounts.columns)


def linked_mask(accounts: pd.Series, groups: Sequence[Sequence[str]], k: int = K_MIN) -> pd.Series:
    """Which cells to hide when several overlapping additive relations among them are published.

    Each group lists the labels of the cells in one relation whose value is known (a sum equal
    to a published total, or a difference equal to another published cell). Starting from the
    small cells, every group is revisited until none needs another hidden cell.
    """
    hidden = suppression_mask(accounts, k=k).to_numpy().copy()  # also validates the counts
    acc = accounts.to_numpy(dtype=np.int64)
    position = {label: i for i, label in enumerate(accounts.index)}
    changed = True
    while changed:
        before = hidden.copy()
        for group in groups:
            idx = [position[label] for label in group]
            hidden[idx] = grow_hidden(hidden[idx], acc[idx], k)
        changed = not np.array_equal(before, hidden)
    return pd.Series(hidden, index=accounts.index)


def suppress(
    counts: pd.Series,
    accounts: pd.Series | None = None,
    *,
    total_known: bool = False,
    disjoint: bool = False,
    k: int = K_MIN,
) -> pd.Series:
    """Counts as strings, with small cells hidden (and their complements when `total_known`).

    `accounts` gives the distinct accounts behind each cell and must share the counts' index;
    it defaults to the counts themselves (for counts of accounts or cases).
    """
    acc = _checked_accounts(counts, accounts)
    hidden = suppression_mask(acc, total_known=total_known, disjoint=disjoint, k=k)
    return format_counts(counts, hidden, acc, k)


def suppress_grid(
    counts: pd.DataFrame,
    accounts: pd.DataFrame | None = None,
    *,
    row_groups: bool = True,
    column_groups: bool = True,
    disjoint: bool = False,
    k: int = K_MIN,
) -> pd.DataFrame:
    """`suppress` for a table whose rows and/or columns are additive groups (see `grid_mask`)."""
    acc = counts if accounts is None else accounts
    if not (acc.index.equals(counts.index) and acc.columns.equals(counts.columns)):
        raise DisclosureError("Account counts are not aligned with the counts")
    if ((counts > 0) & (acc == 0)).any().any():
        raise DisclosureError("A nonzero count has no accounts behind it")
    mask = grid_mask(
        acc, row_groups=row_groups, column_groups=column_groups, disjoint=disjoint, k=k
    )
    return pd.DataFrame(
        {c: format_counts(counts[c], mask[c], acc[c], k) for c in counts.columns},
        index=counts.index,
    )


def check_complements(groups: Iterable[tuple[str, pd.Series]], k: int = K_MIN) -> None:
    """Raise if any published group with a known total would let a small cell be recovered.

    Each item is `(name, accounts)` for a group whose cells are shown exactly and whose total
    is known. Use it as a final guard on numbers assembled by hand.
    """
    for name, accounts in groups:
        acc = _checked_accounts(accounts, None)
        if ((acc > 0) & (acc < k)).any():
            raise DisclosureError(f"{name}: a cell of 1 to {k - 1} accounts is shown exactly")


# --------------------------------------------------------------------------------------------
# Linked cells
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Relation:
    """A published sum: `total = sum(parts)`, over cell indices.

    `total` is a cell, or None when the sum is a number published elsewhere. With
    `prefer_total`, a hidden part hides the total first instead of more parts.
    """

    parts: tuple[int, ...]
    total: int | None = None
    prefer_total: bool = False


@dataclass
class CellSystem:
    """Published cells, each the sum of disjoint atoms (the finest counts).

    `atoms[i, a]` says whether cell `i` includes atom `a`; `members[i]` holds the account
    codes behind cell `i`. When a leak remains, extra cells are hidden in `priority` order
    (lower first), then by fewest accounts.
    """

    atoms: np.ndarray
    atom_counts: np.ndarray
    members: list[np.ndarray]
    relations: list[Relation] = field(default_factory=list)
    priority: np.ndarray | None = None

    @property
    def counts(self) -> np.ndarray:
        return self.atoms.astype(np.int64) @ self.atom_counts

    @property
    def accounts(self) -> np.ndarray:
        return np.array([len(m) for m in self.members], dtype=np.int64)


class CellBuilder:
    """Collects cells over a fixed set of atoms and looks them up by key."""

    def __init__(self, atom_counts: np.ndarray, atom_members: list[np.ndarray]) -> None:
        self.atom_counts = np.asarray(atom_counts, dtype=np.int64)
        self.atom_members = atom_members
        self.rows: list[np.ndarray] = []
        self.priority: list[int] = []
        self.index: dict = {}

    def add(self, key, atoms: Iterable[int], priority: int = 0) -> int:
        row = np.zeros(len(self.atom_counts), dtype=bool)
        row[list(atoms)] = True
        self.index[key] = len(self.rows)
        self.rows.append(row)
        self.priority.append(priority)
        return self.index[key]

    def build(self, relations: list[Relation]) -> CellSystem:
        empty = np.empty(0, dtype=np.int64)
        members = [
            np.unique(np.concatenate([empty, *(self.atom_members[a] for a in np.flatnonzero(r))]))
            for r in self.rows
        ]
        return CellSystem(
            atoms=np.array(self.rows, dtype=bool).reshape(len(self.rows), -1),
            atom_counts=self.atom_counts,
            members=members,
            relations=relations,
            priority=np.array(self.priority),
        )


def members_by(keys: np.ndarray, codes: np.ndarray, n: int) -> list[np.ndarray]:
    """The distinct account codes for each key in `0..n-1`."""
    order = np.argsort(keys, kind="stable")
    bounds = np.searchsorted(keys[order], np.arange(n + 1))
    return [np.unique(codes[order[a:b]]) for a, b in pairwise(bounds)]


def derivable(published: np.ndarray, targets: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Which rows of `targets` are linear combinations of the rows of `published`."""
    targets = np.atleast_2d(np.asarray(targets, dtype=float))
    published = np.asarray(published, dtype=float).reshape(-1, targets.shape[1])
    if published.shape[0] == 0 or not published.any():
        return ~targets.any(axis=1)
    _, s, vt = np.linalg.svd(published, full_matrices=False)
    basis = vt[s > s.max() * max(published.shape) * np.finfo(float).eps]
    resid = targets - (targets @ basis.T) @ basis
    return np.abs(resid).max(axis=1, initial=0.0) < tol


def _union_size(members: list[np.ndarray], cells: Iterable[int]) -> int:
    parts = [members[i] for i in cells]
    return len(np.unique(np.concatenate(parts))) if parts else 0


def _apply_relations(system: CellSystem, hidden: np.ndarray, k: int) -> None:
    """Hide cells until each published sum leaves its hidden parts unrecoverable.

    A sum with a known total needs at least two hidden parts covering at least `k` distinct
    accounts (else the total minus the visible parts gives a small cell away). A hidden total
    needs at least one hidden part (else it is the sum of the visible parts).
    """
    counts, accounts = system.counts, system.accounts
    changed = True
    while changed:
        changed = False
        for rel in system.relations:
            parts = np.array(rel.parts, dtype=np.int64)
            if not len(parts):
                continue
            some_hidden = hidden[parts].any()
            total_hidden = rel.total is not None and hidden[rel.total]
            if rel.prefer_total and some_hidden and rel.total is not None and not total_hidden:
                hidden[rel.total] = changed = True
                continue
            candidates = parts[~hidden[parts] & (counts[parts] > 0)]
            candidates = candidates[np.argsort(accounts[candidates], kind="stable")]
            if total_hidden:
                if not some_hidden and len(candidates):
                    hidden[candidates[0]] = changed = True
                continue
            if not some_hidden:
                continue
            for c in candidates:
                hidden_parts = parts[hidden[parts]]
                if len(hidden_parts) >= 2 and _union_size(system.members, hidden_parts) >= k:
                    break
                hidden[c] = changed = True


def _leaks(system: CellSystem, hidden: np.ndarray, k: int) -> list[np.ndarray]:
    """Atom sets of small hidden counts that the published numbers determine.

    Checks every hidden cell, every pair of small hidden cells with disjoint atoms, and the
    hidden parts of every published sum.
    """
    keep = system.atom_counts > 0
    cells = system.atoms[:, keep].astype(float)
    accounts = system.accounts
    constants = [cells[list(r.parts)].sum(axis=0) for r in system.relations if r.total is None]
    published = np.vstack([cells[~hidden], *constants]) if constants else cells[~hidden]

    targets: list[np.ndarray] = []
    hidden_idx = np.flatnonzero(hidden)
    targets += [cells[i] for i in hidden_idx]
    small = [i for i in hidden_idx if accounts[i] < k]
    for i, j in combinations(small, 2):
        disjoint = not (system.atoms[i] & system.atoms[j]).any()
        if disjoint and _union_size(system.members, (i, j)) < k:
            targets.append(cells[i] + cells[j])
    for rel in system.relations:
        if rel.total is not None and hidden[rel.total]:
            continue
        parts = [p for p in rel.parts if hidden[p]]
        if parts and 0 < _union_size(system.members, parts) < k:
            targets.append(cells[parts].sum(axis=0))
    if not targets:
        return []
    found = derivable(published, np.array(targets))
    full = np.zeros((len(targets), system.atoms.shape[1]), dtype=bool)
    full[:, keep] = np.array(targets) > 0
    return [full[t] for t in np.flatnonzero(found)]


def _candidate_tiers(system: CellSystem, hidden: np.ndarray, leak: np.ndarray) -> list[list[int]]:
    """Visible nonzero cells that may break a leak, nearest first.

    First the cells that overlap the leaked atoms, then the other cells of every published sum
    that touches them (a leak can run through a sum over other periods, e.g., a column total
    minus the visible quarters), then every other visible cell.
    """
    priority = system.priority if system.priority is not None else np.zeros(len(system.counts))
    visible = ~hidden & (system.counts > 0)
    overlap = system.atoms[:, leak].any(axis=1)
    linked = np.zeros_like(overlap)
    for rel in system.relations:
        cells = [*rel.parts, *([] if rel.total is None else [rel.total])]
        if overlap[cells].any():
            linked[cells] = True
    tiers, seen = [], np.zeros_like(overlap)
    for tier in (overlap, linked, np.ones_like(overlap)):
        members = np.flatnonzero(tier & visible & ~seen)
        seen |= tier
        tiers.append(sorted(members, key=lambda i: (priority[i], system.accounts[i])))
    return tiers


def _hide_for(system: CellSystem, hidden: np.ndarray, leak: np.ndarray) -> None:
    """Hide one more visible cell for a leak, preferring the nearest cell that breaks it.

    When no single cell breaks the leak, the nearest candidate is hidden and the caller looks
    again. When no visible cell is left, the leak can't be closed and `DisclosureError` is raised.
    """
    tiers = _candidate_tiers(system, hidden, leak)
    if not any(tiers):
        raise DisclosureError("A small count is recoverable and no visible cell can hide it")
    keep = system.atom_counts > 0
    target = leak[keep].astype(float)
    constants = [
        system.atoms[list(r.parts)][:, keep].sum(axis=0)
        for r in system.relations
        if r.total is None
    ]
    for c in (c for tier in tiers for c in tier):
        trial = hidden.copy()
        trial[c] = True
        published = np.vstack([system.atoms[~trial][:, keep], *constants]).astype(float)
        if not derivable(published, target)[0]:
            hidden[c] = True
            return
    hidden[next(c for tier in tiers for c in tier)] = True


def protect(system: CellSystem, k: int = K_MIN) -> np.ndarray:
    """Which cells to hide so that no count of 1 to `k - 1` accounts can be recovered.

    Small cells are hidden first; then each published sum gets its complementary cells; then
    any remaining leak (see `_leaks`) hides overlapping cells until none is left.
    """
    accounts = system.accounts
    if ((system.counts > 0) != (accounts > 0)).any():
        raise DisclosureError("Counts and account sets disagree on which cells are empty")
    hidden = (accounts > 0) & (accounts < k)
    while True:
        _apply_relations(system, hidden, k)
        leaks = _leaks(system, hidden, k)
        if not leaks:
            return hidden
        _hide_for(system, hidden, leaks[0])


def small_set_derivable(published: np.ndarray, atom_counts: np.ndarray, k: int = K_MIN) -> bool:
    """Whether the published rows determine the total of some atoms covering 1 to `k - 1`.

    Atoms must be disjoint groups of distinct accounts (so counts add up to accounts).
    """
    keep = atom_counts > 0
    counts = atom_counts[keep]
    small = np.flatnonzero(counts < k)
    targets = []
    for size in range(1, k):
        for combo in combinations(small, size):
            if counts[list(combo)].sum() < k:
                row = np.zeros(len(counts))
                row[list(combo)] = 1
                targets.append(row)
    if not targets:
        return False
    return bool(derivable(np.atleast_2d(published)[:, keep], np.array(targets)).any())


def publish_in_order(
    atom_counts: np.ndarray,
    candidates: Sequence[tuple[str, np.ndarray]],
    published: Sequence[np.ndarray] = (),
    k: int = K_MIN,
) -> set[str]:
    """Names of the candidate sums that can be published, accepted in the given order.

    Each candidate is a weight vector over the atoms. It is accepted when, together with
    `published` and the sums accepted before it, it determines no small set of atoms.
    """
    rows = [np.asarray(v, dtype=float) for v in published]
    if rows and small_set_derivable(np.vstack(rows), atom_counts, k):
        raise DisclosureError("Numbers published elsewhere already determine a small set")
    accepted = set()
    for name, vector in candidates:
        trial = [*rows, np.asarray(vector, dtype=float)]
        if not small_set_derivable(np.vstack(trial), atom_counts, k):
            rows = trial
            accepted.add(name)
    return accepted
