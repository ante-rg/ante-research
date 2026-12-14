"""Exploratory hypothesis tests: within-week AUC, account bootstrap, BCa, and Holm.

Implements `docs/exploratory-hypothesis-tests.md` sections 4 and 5 and appendix A:

- the within-week AUC, computed from weighted midranks within each stratum (cutoff week, or
  project-week when a project column exists), where ties score one half;
- the account-cluster bootstrap with a fixed draw order (SE accounts first, then never-SE
  accounts, each list sorted by `player_id`), expressed as per-account draw counts that act as
  row weights;
- the exact leave-one-account-out jackknife of a ratio of pair sums, for the BCa acceleration;
- the BCa interval and the one-sided p-values found by inverting it;
- Holm's step-down adjustment, the evaluability minimum, and the outcome rule.

All functions work on plain NumPy arrays so they can be tested on small hand-computed cases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import ndtr, ndtri

N_BOOT = 2000
SEED = 2026
ALPHA = 0.05  # family-wise level, and the two-sided interval is 1 - ALPHA
MIN_ACCOUNTS = 30  # evaluability minimum per group (design section 4.5)
CHUNK = 250  # resamples processed at once (memory bound)

SUPPORTED = "Supported (exploratory)"
REJECTED = "Rejected (exploratory)"
INCONCLUSIVE = "Inconclusive (exploratory)"


# --------------------------------------------------------------------------------------------
# Strata
# --------------------------------------------------------------------------------------------


def stratum_codes(cutoff, project=None) -> np.ndarray:
    """Integer codes of the pairing stratum: the cutoff, or (project, cutoff) if given.

    Under the pooled weekly queue (protocol section 5) `project` is None and the stratum is
    the week.
    """
    cutoff = np.asarray(cutoff)
    if project is None:
        _, codes = np.unique(cutoff, return_inverse=True)
        return codes.astype(np.int64)

    project = np.asarray(project, dtype=object)
    if any(p is None or (isinstance(p, float) and np.isnan(p)) for p in project):
        raise ValueError("The project column has nulls; use the pooled fallback instead")

    keys = np.array([f"{p}\x00{c}" for p, c in zip(project, cutoff)], dtype=object)
    _, codes = np.unique(keys, return_inverse=True)
    return codes.astype(np.int64)


# --------------------------------------------------------------------------------------------
# Within-week AUC from weighted midranks
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """Rows sorted by (stratum, value), with tie groups and strata located in sorted order."""

    order: np.ndarray  # sorted position -> original row
    positive: np.ndarray  # positive (case or cohort) flag, sorted
    group_start: np.ndarray  # sorted position where each tie group starts
    group_of_row: np.ndarray  # tie group of each sorted row
    week_of_group: np.ndarray  # stratum index (0..K-1) of each tie group
    week_first_group: np.ndarray  # first tie group of each stratum

    def __len__(self) -> int:
        return len(self.order)

    def to_original_order(self, sorted_values: np.ndarray) -> np.ndarray:
        """Per-row values given in sorted order, put back in the original row order."""
        out = np.empty_like(sorted_values)
        out[self.order] = sorted_values
        return out


def layout(values, positive, stratum) -> Layout:
    """Sort rows by stratum and value, and find tie groups (exact float64 equality)."""
    values = np.asarray(values, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    stratum = np.asarray(stratum)
    if not (len(values) == len(positive) == len(stratum)):
        raise ValueError("values, positive, and stratum must have the same length")
    if np.isnan(values).any():
        raise ValueError("Values must be defined (drop nulls before comparing)")

    if len(values) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return Layout(empty, np.zeros(0, bool), empty, empty, empty, empty)

    order = np.lexsort((values, stratum))
    v, s = values[order], stratum[order]

    # A tie group ends where the value or the stratum changes.
    new_week = np.r_[True, s[1:] != s[:-1]]
    new_group = new_week | np.r_[True, v[1:] != v[:-1]]
    group_start = np.flatnonzero(new_group)

    return Layout(
        order=order,
        positive=positive[order],
        group_start=group_start,
        group_of_row=np.cumsum(new_group) - 1,
        week_of_group=(np.cumsum(new_week) - 1)[group_start],
        week_first_group=np.flatnonzero(new_week[group_start]),
    )


def _below_in_stratum(lay: Layout, per_group: np.ndarray) -> np.ndarray:
    """For each tie group, the sum of `per_group` over the earlier groups of its stratum."""
    before = np.cumsum(per_group, axis=0) - per_group  # earlier groups of every stratum
    return before - before[lay.week_first_group][lay.week_of_group]


def _per_stratum(lay: Layout, per_group: np.ndarray) -> np.ndarray:
    """The sum of `per_group` over each stratum."""
    return np.add.reduceat(per_group, lay.week_first_group, axis=0)


def pair_sums(lay: Layout, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Total pair score `S` and pair count `P` over strata, for each column of `weights`.

    `weights` has shape (rows,) or (rows, B) in the original row order (None means 1). Within
    a stratum, a row of weight `k` counts as `k` repeated rows. With `R_C` the sum of the
    positive rows' midranks among the pooled rows of the stratum, the stratum's pair score is
    `R_C - W_C (W_C + 1) / 2`, and its pair count is `W_C * W_N`.
    """
    n = len(lay)
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    one_d = weights.ndim == 1
    w = weights.reshape(n, 1 if one_d else weights.shape[1])[lay.order]

    if n == 0:
        score = pairs = np.zeros(w.shape[1])
    else:
        # Weight of all rows and of positive rows in each tie group.
        total = np.add.reduceat(w, lay.group_start, axis=0)
        pos = np.add.reduceat(w * lay.positive[:, None], lay.group_start, axis=0)

        # Every row of a tie group shares the group's midrank within its stratum.
        midrank = _below_in_stratum(lay, total) + (total + 1.0) / 2.0

        rank_sum = _per_stratum(lay, pos * midrank)
        w_pos = _per_stratum(lay, pos)
        w_all = _per_stratum(lay, total)
        score = (rank_sum - w_pos * (w_pos + 1.0) / 2.0).sum(axis=0)
        pairs = (w_pos * (w_all - w_pos)).sum(axis=0)

    return (score[0], pairs[0]) if one_d else (score, pairs)


def within_week_auc(values, positive, stratum, weights=None):
    """Within-stratum AUC pooled over pairs: `S / P` (NaN when there is no pair)."""
    score, pairs = pair_sums(layout(values, positive, stratum), weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pairs > 0, score / np.where(pairs > 0, pairs, 1), np.nan)[()]


def row_contributions(lay: Layout) -> tuple[np.ndarray, np.ndarray]:
    """Pair score and pair count of the pairs that involve each row (unit weights).

    A positive row scores `(controls below) + 0.5 (controls tied)` and is in `W_N` pairs. A
    control row scores `(positives above) + 0.5 (positives tied)` and is in `W_C` pairs. Each
    of the two groups' contributions sums to `S` and `P`. Returned in the original row order.
    """
    if len(lay) == 0:
        return np.zeros(0), np.zeros(0)

    # Positive and control rows per tie group, below it, and in its whole stratum.
    is_pos = lay.positive.astype(np.float64)
    c_group = np.add.reduceat(is_pos, lay.group_start)
    n_group = np.add.reduceat(1.0 - is_pos, lay.group_start)
    c_below = _below_in_stratum(lay, c_group)
    n_below = _below_in_stratum(lay, n_group)
    c_week = _per_stratum(lay, c_group)[lay.week_of_group]
    n_week = _per_stratum(lay, n_group)[lay.week_of_group]

    # Score of a row of each kind in each tie group.
    s_pos = n_below + 0.5 * n_group
    s_neg = (c_week - c_below - c_group) + 0.5 * c_group

    g = lay.group_of_row
    s_sorted = np.where(lay.positive, s_pos[g], s_neg[g])
    p_sorted = np.where(lay.positive, n_week[g], c_week[g])
    return lay.to_original_order(s_sorted), lay.to_original_order(p_sorted)


# --------------------------------------------------------------------------------------------
# Account-cluster bootstrap and jackknife
# --------------------------------------------------------------------------------------------


def bootstrap_counts(n_se: int, n_never: int, n_boot: int = N_BOOT, seed: int = SEED):
    """Draw counts per account (rows) and resample (columns).

    Accounts are indexed SE first (0..n_se-1), then never-SE, each list sorted by
    `player_id` by the caller. Each resample draws, in this order, `n_se` SE accounts and then
    `n_never` never-SE accounts with replacement, with `numpy.random.default_rng(seed)` and
    `Generator.integers`.
    """
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_se + n_never, n_boot), dtype=np.int16)
    for b in range(n_boot):
        se = rng.integers(0, n_se, size=n_se)
        never = rng.integers(0, n_never, size=n_never)
        counts[:n_se, b] = np.bincount(se, minlength=n_se)
        counts[n_se:, b] = np.bincount(never, minlength=n_never)
    return counts


@dataclass
class RatioEstimate:
    """A within-stratum AUC with its bootstrap and jackknife pieces."""

    score: float  # S
    pairs: float  # P
    boot_score: np.ndarray  # S* per resample
    boot_pairs: np.ndarray  # P* per resample
    jack_score: np.ndarray  # s_i per account
    jack_pairs: np.ndarray  # p_i per account
    weeks: int  # strata with at least one pair
    pos_accounts: int  # positive-group accounts with at least one pair
    neg_accounts: int  # control accounts with at least one pair
    pos_rows: int  # positive rows in a stratum with a pair
    neg_rows: int
    in_pair: np.ndarray  # whether each input row is in at least one pair

    @property
    def theta(self) -> float:
        return self.score / self.pairs if self.pairs > 0 else np.nan

    @property
    def boot(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.boot_pairs > 0, self.boot_score / self.boot_pairs, np.nan)

    @property
    def jack(self) -> np.ndarray:
        """Leave-one-account-out values `(S - s_i) / (P - p_i)`."""
        rest = self.pairs - self.jack_pairs
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(rest > 0, (self.score - self.jack_score) / rest, np.nan)


def _bootstrap_pair_sums(
    lay: Layout, account: np.ndarray, counts: np.ndarray | None, chunk: int
) -> tuple[np.ndarray, np.ndarray]:
    """`S*` and `P*` per resample, with each row weighted by its account's draw count."""
    if counts is None:
        return np.zeros(0), np.zeros(0)

    n_boot = counts.shape[1]
    score, pairs = np.empty(n_boot), np.empty(n_boot)
    for lo in range(0, n_boot, chunk):
        hi = min(lo + chunk, n_boot)
        weights = counts[account, lo:hi].astype(np.float64)
        score[lo:hi], pairs[lo:hi] = pair_sums(lay, weights)
    return score, pairs


def _contributing_weeks(lay: Layout, in_pair: np.ndarray) -> int:
    """Number of strata with at least one row in a pair (`in_pair` in original row order)."""
    if len(lay) == 0:
        return 0
    week_of_row = lay.to_original_order(lay.week_of_group[lay.group_of_row])
    return len(np.unique(week_of_row[in_pair]))


def estimate(values, positive, stratum, account, counts, chunk: int = CHUNK) -> RatioEstimate:
    """Point estimate, bootstrap pair sums, and per-account jackknife pieces of one AUC.

    `account` indexes the rows of `counts` (the bootstrap accounts); `counts` is None to skip
    the bootstrap.
    """
    account = np.asarray(account, dtype=np.int64)
    pos = np.asarray(positive, dtype=bool)
    lay = layout(values, pos, stratum)
    score, pairs = pair_sums(lay)

    # Jackknife: the pairs each account takes away when it is left out.
    s_row, p_row = row_contributions(lay)
    n_accounts = counts.shape[0] if counts is not None else int(account.max(initial=-1)) + 1
    jack_score = np.bincount(account, weights=s_row, minlength=n_accounts)
    jack_pairs = np.bincount(account, weights=p_row, minlength=n_accounts)

    boot_score, boot_pairs = _bootstrap_pair_sums(lay, account, counts, chunk)

    in_pair = p_row > 0
    return RatioEstimate(
        score=float(score),
        pairs=float(pairs),
        boot_score=boot_score,
        boot_pairs=boot_pairs,
        jack_score=jack_score,
        jack_pairs=jack_pairs,
        weeks=_contributing_weeks(lay, in_pair),
        pos_accounts=len(np.unique(account[pos & in_pair])),
        neg_accounts=len(np.unique(account[~pos & in_pair])),
        pos_rows=int((pos & in_pair).sum()),
        neg_rows=int((~pos & in_pair).sum()),
        in_pair=in_pair,
    )


def evaluable(est: RatioEstimate, minimum: int = MIN_ACCOUNTS) -> bool:
    """At least `minimum` positive and `minimum` control accounts contribute a pair."""
    return est.pos_accounts >= minimum and est.neg_accounts >= minimum


# --------------------------------------------------------------------------------------------
# BCa interval and p-values
# --------------------------------------------------------------------------------------------


def acceleration(jack) -> float:
    """BCa acceleration from jackknife values (non-finite values are ignored)."""
    jack = np.asarray(jack, dtype=np.float64)
    jack = jack[np.isfinite(jack)]
    if len(jack) == 0:
        return 0.0
    d = jack.mean() - jack
    den = 6.0 * (d**2).sum() ** 1.5
    return float((d**3).sum() / den) if den > 0 else 0.0


def bias_correction(boot, theta_hat: float) -> float:
    """`z0 = Phi^-1((#{theta* < theta_hat} + 0.5 #{theta* = theta_hat}) / B)`."""
    boot = np.asarray(boot)
    share = ((boot < theta_hat).sum() + 0.5 * (boot == theta_hat).sum()) / len(boot)
    return float(ndtri(share))


def bca_level(level: float, z0: float, a: float) -> float:
    """BCa-adjusted quantile level for the nominal `level` (NaN if the map breaks down)."""
    z = ndtri(level)
    den = 1.0 - a * (z0 + z)
    if den <= 0:
        return np.nan
    return float(ndtr(z0 + (z0 + z) / den))


def p_greater(boot, null: float, z0: float, a: float) -> float:
    """One-sided p-value for `theta > null`, by inverting the BCa interval.

    `q = (#{theta* <= null} + 1) / (B + 1)`, `w = Phi^-1(q) - z0`, `u = w / (1 + a w)`, and
    `p = Phi(u - z0)`; `p = q` if `1 + a w <= 0`, or if `q = 1` (every resample at or below the
    null, so `w` is infinite).
    """
    boot = np.asarray(boot)
    q = ((boot <= null).sum() + 1.0) / (len(boot) + 1.0)
    w = ndtri(q) - z0
    if not np.isfinite(w) or 1.0 + a * w <= 0:
        return float(q)
    return float(ndtr(w / (1.0 + a * w) - z0))


def p_less(boot, null: float, z0: float, a: float) -> float:
    """One-sided p-value for `theta < null`, by inverting the BCa interval.

    `q' = (#{theta* >= null} + 1) / (B + 1)`, `w' = Phi^-1(1 - q') - z0`,
    `u' = w' / (1 + a w')`, and `p = 1 - Phi(u' - z0)`, with the same fallback to `q'`.
    """
    boot = np.asarray(boot)
    q = ((boot >= null).sum() + 1.0) / (len(boot) + 1.0)
    w = ndtri(1.0 - q) - z0
    if not np.isfinite(w) or 1.0 + a * w <= 0:
        return float(q)
    return float(1.0 - ndtr(w / (1.0 + a * w) - z0))


@dataclass
class BCa:
    estimate: float
    lo: float
    hi: float
    lower_one_sided: float  # one-sided (1 - alpha) BCa lower bound
    z0: float
    a: float
    p: float  # one-sided, theta > null
    p_opp: float  # one-sided, theta < null
    percentile_fallback: bool
    n_boot: int  # finite resamples used
    n_boot_dropped: int  # resamples with no pair (statistic undefined)

    def to_dict(self) -> dict:
        items = asdict(self).items()
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in items}


def bca(theta_hat: float, boot, jack, null: float, alpha: float = ALPHA) -> BCa:
    """95% BCa interval (for `alpha` = 0.05), its one-sided lower bound, and p-values.

    Quantiles use `numpy.quantile` with the linear method. If `z0` is not finite (all
    resamples on one side of the estimate) or the BCa map breaks down for a needed level, the
    percentile interval is used, the p-values are the percentile ones (`a = z0 = 0`), and
    `percentile_fallback` is set. `z0` and `a` are reported as computed either way.
    """
    boot = np.asarray(boot, dtype=np.float64)
    finite = boot[np.isfinite(boot)]
    if len(finite) == 0:
        raise ValueError("No resample has a defined statistic")

    z0 = bias_correction(finite, theta_hat)
    a = acceleration(jack)

    nominal = [alpha / 2, 1 - alpha / 2, alpha]  # two-sided bounds, then one-sided lower
    levels = [bca_level(x, z0, a) for x in nominal] if np.isfinite(z0) else [np.nan]
    fallback = not all(np.isfinite(x) for x in levels)
    if fallback:
        levels, z0_used, a_used = nominal, 0.0, 0.0
    else:
        z0_used, a_used = z0, a

    lo, hi, lower = np.quantile(finite, levels, method="linear")
    return BCa(
        estimate=float(theta_hat),
        lo=float(lo),
        hi=float(hi),
        lower_one_sided=float(lower),
        z0=z0,
        a=a,
        p=p_greater(finite, null, z0_used, a_used),
        p_opp=p_less(finite, null, z0_used, a_used),
        percentile_fallback=fallback,
        n_boot=len(finite),
        n_boot_dropped=len(boot) - len(finite),
    )


# --------------------------------------------------------------------------------------------
# Multiplicity and the outcome rule
# --------------------------------------------------------------------------------------------


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values: `p~_(k) = max_{j <= k} min(1, (m - j + 1) p_(j))`."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))

    out = np.empty(m)
    out[order] = adjusted
    return out


def outcome(
    primary_evaluable: bool,
    p_holm: float,
    p_opp_holm: float,
    cohort_evaluable: bool,
    p_d: float | None,
    alpha: float = ALPHA,
) -> tuple[str, str]:
    """Apply the design's section 5 rule. Returns (outcome, reason)."""
    if not primary_evaluable:
        return INCONCLUSIVE, "primary not evaluable"
    if p_holm <= alpha and cohort_evaluable and p_d is not None and p_d <= alpha:
        return SUPPORTED, "all four conditions hold"
    if p_opp_holm <= alpha:
        return REJECTED, f"case rows lower than control rows (Holm-adjusted p_opp <= {alpha})"
    if p_holm > alpha:
        return INCONCLUSIVE, "not significant after Holm"
    if not cohort_evaluable:
        return INCONCLUSIVE, "cohort check not evaluable"
    return INCONCLUSIVE, f"imminent effect not shown to exceed the cohort effect (p_D > {alpha})"
