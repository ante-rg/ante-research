"""Short reasons for a LightGBM score, from its TreeSHAP contributions.

1. **Contributions.** `pred_contrib` of each seed booster, in log-odds, averaged over the seeds.
   Per seed, the contributions plus the expected value must add up to the raw score. The score
   itself is the mean of the seed probabilities, so the averaged contributions explain the mean
   seed log-odds, which ranks rows almost the same way but is not the same number.
2. **Templates.** Each input column maps to one template, keyed by its base feature: the name
   without `feat__<group>__`, the funding prefix (REAL, BONUS, MIXED), and the statistic suffix.
   Templates describe behavior only, never a project, a currency, or a date. `chg_few_ref`
   states how many earlier sessions had a value to compare with. For features that every session
   has, that count partly reflects how long the player has been playing.
3. **Direction.** A positive contribution can come from a high or a low value, so the sentence
   states which. Level statistics compare the value with the Training distribution of the same
   column (player-weeks): "Higher ... than typical" above the median, "Much higher" above the
   90th percentile, and "Typical ..." at the median (and the same for lower values). `chg`
   compares with the player's own earlier sessions (its sign). A null value states what was
   missing (for example, "No real-money rounds played"). The reference uses no labels.
4. **Selection.** Per row, the largest contributions, up to `TOP_K`, that reach `DISPLAY_FLOOR`.
   Smaller ones say little about a score, so a row can have fewer reasons, or none.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re

import numpy as np

from ante.cohort import parse_column

FUNDINGS = ("REAL", "BONUS", "MIXED")
FUNDING_WORDS = {"REAL": "real-money ", "BONUS": "bonus ", "MIXED": "mixed-funding ", None: ""}
TOP_K = 3
ADDITIVITY_TOL = 1e-6
# Show a reason only when its mean log-odds contribution is at least this (fixed without labels).
DISPLAY_FLOOR = 0.05
# `chg_few_ref` is 1 when fewer than this many earlier non-null values exist
# (`ante.snapshots.SnapshotConfig.min_reference_sessions`).
MIN_REFERENCE_SESSIONS = 5
# Level values beyond these Training percentiles read as "Much higher" or "Much lower".
MUCH_QUANTILES = (0.10, 0.90)


# --------------------------------------------------------------------------------------------
# 1. Column names
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class InputColumn:
    """A model input column split into the parts the templates use."""

    column: str
    group: str  # act, f0, f1
    funding: str | None  # REAL, BONUS, MIXED, or None
    base: str  # template key: no prefix, funding, or statistic
    stat: str  # act, last, mean, max, chg, chg_few_ref, ndef
    window: int | None  # lookback days, or None

    @property
    def family(self) -> str:
        return {"act": "Activity", "f0": "F0", "f1": "F1"}[self.group]

    @property
    def stat_kind(self) -> str:
        """`chg_few_ref`, `chg`, or `level` (every other statistic)."""
        return self.stat if self.stat in ("chg", "chg_few_ref") else "level"


def parse_input(name: str) -> InputColumn:
    """Split a snapshot feature column into group, funding, base, statistic, and window."""
    p = parse_column(name)
    base = p["base"]
    funding = None
    if p["group"] == "act":
        base = re.sub(r"_\d+d$", "", base)
    else:
        head, _, rest = base.partition("_")
        if head in FUNDINGS and rest:
            funding, base = head, rest
    return InputColumn(name, p["group"], funding, base, p["stat"], p["window"])


# --------------------------------------------------------------------------------------------
# 2. Templates
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    """`noun` may contain `{fund}` (a funding word such as "real-money ", or empty).

    The sentence is `"<hi or lo> <noun> <comparison> (<window>)"`, with `much_hi` or `much_lo`
    beyond the Training 90th or 10th percentile. `null` is the sentence stem for a missing value
    (default: "Could not measure the <noun>").
    """

    noun: str
    hi: str = "Higher"
    lo: str = "Lower"
    null: str | None = None
    much_hi: str = "Much higher"
    much_lo: str = "Much lower"


_MORE = {"hi": "More", "lo": "Fewer", "much_hi": "Many more", "much_lo": "Far fewer"}
_AMOUNT = {"hi": "More", "lo": "Less", "much_hi": "Much more", "much_lo": "Much less"}
_TIME = {"hi": "Longer", "lo": "Shorter", "much_hi": "Much longer", "much_lo": "Much shorter"}
_SIZE = {"hi": "Larger", "lo": "Smaller", "much_hi": "Much larger", "much_lo": "Much smaller"}
# A null funding-level F0 stake or ratio over rounds means no eligible round of that funding in
# the span. The dictionary's other cause, no frozen EUR conversion, never occurs in this release
# (`ante.ml_release` refuses null F0 deposit amounts); a release where it can occur needs a
# separate stem. A null payout-to-stake ratio means the stakes summed to zero.
_NO_ROUNDS = "No {fund}rounds played"
_NO_STAKES = "No {fund}stakes placed"

TEMPLATES: dict[str, Template] = {
    # Activity columns (Common sessions)
    "deposit_eur": Template("total deposits"),
    "n_rounds": Template("rounds played", **_MORE),
    "n_sessions": Template("sessions", **_MORE),
    "hours_since_last_session": Template("time since the last session", **_TIME),
    # F0, per session
    "deposit_amount_eur": Template("deposit amounts"),
    "deposit_count": Template("deposits", **_MORE),
    "withdrawal_amount_eur": Template("withdrawal amounts"),
    "withdrawal_count": Template("withdrawals", **_MORE),
    "mean_deposit_gap_seconds": Template(
        "time between deposits", **_TIME, null="No session with two or more deposits"
    ),
    "bonus_credit_eur": Template("bonus credits received"),
    "bonus_debit_eur": Template("bonus balance removed"),
    "free_round_payout_eur": Template("free-round winnings"),
    "session_duration_seconds": Template("session length", **_TIME),
    # F0, per session and funding
    "mean_stake_eur": Template("average {fund}stake", null=_NO_ROUNDS),
    "median_stake_eur": Template("median {fund}stake", null=_NO_ROUNDS),
    "min_stake_eur": Template("smallest {fund}stake", null=_NO_ROUNDS),
    "max_stake_eur": Template("largest {fund}stake", null=_NO_ROUNDS),
    "std_stake_sample_eur": Template("variation in {fund}stake sizes", **_AMOUNT),
    "stake_cv": Template("relative variation in {fund}stake sizes", **_AMOUNT),
    "total_wagered_eur": Template("total {fund}stakes"),
    "total_winnings_eur": Template("total {fund}winnings"),
    "net_gambling_result_eur": Template("{fund}net result (winnings minus stakes)"),
    "rounds": Template("{fund}rounds played", **_MORE),
    "rounds_per_minute": Template("{fund}rounds per minute", **_MORE),
    "mean_round_gap_seconds": Template("time between {fund}rounds", **_TIME),
    "observed_games": Template("different {fund}games played", **_MORE),
    "unique_games_ratio": Template(
        "{fund}variety of games (different games per round)", **_AMOUNT, null=_NO_ROUNDS
    ),
    "losing_rounds": Template("{fund}losing rounds", **_MORE),
    "winning_rounds": Template("{fund}winning rounds", **_MORE),
    "break_even_rounds": Template("{fund}break-even rounds", **_MORE),
    "loss_round_ratio": Template("share of {fund}rounds lost", null=_NO_ROUNDS),
    "payout_to_stake_ratio": Template("{fund}payout per unit staked", null=_NO_STAKES),
    # F1, losing runs and responses to losses
    "loss_runs": Template("{fund}losing streaks", **_MORE),
    "max_observed_loss_run": Template("{fund}losing streak at its longest", **_TIME),
    "mean_observed_loss_run_length": Template("average {fund}losing streak", **_TIME),
    "observed_run_losses_eur": Template("money lost on {fund}losing rounds", **_AMOUNT),
    "loss_complete": Template("{fund}losses followed by several more rounds", **_MORE),
    "loss_truncated": Template("{fund}losses followed by few or no more rounds", **_MORE),
    "loss_truncated_observed": Template(
        "{fund}losses followed by only a few more rounds", **_MORE
    ),
    "loss_zero_followup": Template("{fund}losses after which play stopped", **_MORE),
    "loss_prepost_pairs": Template(
        "{fund}losses with enough rounds before and after to compare stakes", **_MORE
    ),
    "loss_mean_stake_change_complete": Template("{fund}stake change after a loss"),
    "loss_mean_stake_change_truncated": Template(
        "{fund}stake change in the few rounds after a loss"
    ),
    "loss_mean_prepost_stake_change": Template("{fund}stakes after a loss compared with before"),
    "loss_mean_prepost_intensity_change": Template(
        "{fund}speed-up of play after a loss", **_AMOUNT
    ),
    "game_loss_strict_complete_relative_mean": Template(
        "{fund}stake change after a loss, in the same game"
    ),
    "game_loss_matched_prepost_relative_mean": Template(
        "{fund}stake change after a loss, in the same games before and after"
    ),
    # F1, responses to big wins
    "win_triggers": Template("big {fund}wins", **_MORE),
    "win_complete": Template("big {fund}wins followed by several more rounds", **_MORE),
    "win_truncated": Template("big {fund}wins followed by few or no more rounds", **_MORE),
    "win_truncated_observed": Template(
        "big {fund}wins followed by only a few more rounds", **_MORE
    ),
    "loss_intensity_pairs": Template(
        "{fund}losses with enough rounds before and after to compare the pace of play", **_MORE
    ),
    "win_zero_followup": Template("big {fund}wins after which play stopped", **_MORE),
    "win_prepost_pairs": Template(
        "big {fund}wins with enough rounds before and after to compare stakes", **_MORE
    ),
    "win_mean_stake_change_complete": Template("{fund}stake change after a big win"),
    "win_mean_stake_change_truncated": Template(
        "{fund}stake change in the few rounds after a big win"
    ),
    "win_mean_prepost_stake_change": Template("{fund}stakes after a big win compared with before"),
    "win_mean_prepost_intensity_change": Template(
        "{fund}speed-up of play after a big win", **_AMOUNT
    ),
    "game_win_strict_complete_relative_mean": Template(
        "{fund}stake change after a big win, in the same game"
    ),
    "game_win_matched_prepost_relative_mean": Template(
        "{fund}stake change after a big win, in the same games before and after"
    ),
    "max_gross_payout_to_stake_multiple": Template("biggest {fund}win relative to the stake"),
    # F1, stake changes between rounds and games
    "game_adjacent_same_game_change_fraction": Template(
        "share of {fund}rounds with a stake change within the same game"
    ),
    "game_adjacent_cross_game_primary_increase_fraction": Template(
        "share of {fund}game switches with a large stake increase"
    ),
    "game_adjacent_cross_game_primary_decrease_fraction": Template(
        "share of {fund}game switches with a large stake decrease"
    ),
    # F1, deposits and bonus credits after losses (H1)
    "loss_deposit_links": Template("deposits during a {fund}losing run", **_MORE),
    "loss_deposit_in_complete_response": Template(
        "deposits during play after a {fund}loss", **_MORE
    ),
    "win_deposit_in_complete_response": Template(
        "deposits during play after a big {fund}win", **_MORE
    ),
    "mean_loss_to_deposit_seconds": Template("time from a {fund}loss to a deposit", **_TIME),
    "loss_mean_seconds_to_deposit_complete": Template(
        "time from a {fund}loss to a deposit", **_TIME
    ),
    "win_mean_seconds_to_deposit_complete": Template(
        "time from a big {fund}win to a deposit", **_TIME
    ),
    "deposit_after_loss_mean_deposit_eur": Template("deposits after a {fund}loss", **_SIZE),
    "deposit_after_loss_mean_observed_loss_eur": Template(
        "amount lost on {fund}rounds before a deposit", **_SIZE
    ),
    "deposit_after_loss_mean_loss_run_length": Template(
        "{fund}losing streaks before a deposit", **_TIME
    ),
    "deposit_after_loss_mean_deposit_to_round_seconds": Template(
        "time from a deposit after a {fund}loss to the next round", **_TIME
    ),
    "mean_first_stake_change_after_deposit": Template(
        "{fund}stake change from the last losing round to the first round after a deposit"
    ),
    "loss_deposit_links_beyond_gap": Template(
        "deposits that came after a pause following a {fund}losing run", **_MORE
    ),
    "deposit_after_loss_compatible_followup_count": Template(
        "deposits after a {fund}loss that were followed by more play", **_MORE
    ),
    "deposit_after_loss_same_block_followup_count": Template(
        "deposits after a {fund}loss that were followed by more play without a pause", **_MORE
    ),
    "bonus_credit_after_loss_beyond_gap_count": Template(
        "bonus credits that came after a pause following a {fund}loss", **_MORE
    ),
    "bonus_credit_after_loss_compatible_followup_count": Template(
        "bonus credits after a {fund}loss that were followed by more play", **_MORE
    ),
    "bonus_credit_after_loss_same_block_followup_count": Template(
        "bonus credits after a {fund}loss that were followed by more play without a pause",
        **_MORE,
    ),
    "bonus_credit_after_loss_count": Template("bonus credits after a {fund}loss", **_MORE),
    "bonus_credit_after_loss_mean_credit_eur": Template("bonus credits after a {fund}loss"),
    "bonus_credit_after_loss_mean_observed_loss_eur": Template(
        "amount lost on {fund}rounds before a bonus credit", **_SIZE
    ),
    "bonus_credit_after_loss_mean_loss_run_length": Template(
        "{fund}losing streaks before a bonus credit", **_TIME
    ),
    "bonus_credit_after_loss_mean_credit_to_round_seconds": Template(
        "time from a bonus credit after a {fund}loss to the next round", **_TIME
    ),
    "mean_loss_to_bonus_credit_seconds": Template(
        "time from a {fund}loss to a bonus credit", **_TIME
    ),
}


def readable_base(base: str) -> str:
    """A base feature name as words, for the generic fallback sentence."""
    words = re.sub(r"_(eur|seconds)$", r" (\1)", base).replace("_", " ")
    return words.replace("(eur)", "(EUR)")


AT_SCORING_TIME = "at the weekly scoring time"


def window_phrase(col: InputColumn) -> str:
    if col.stat == "last":
        return "latest session"
    if col.stat == "act":
        return f"last {col.window} days" if col.window else AT_SCORING_TIME
    if col.stat == "mean":
        return f"average per session, last {col.window} days"
    if col.stat == "max":
        return f"highest session, last {col.window} days"
    if col.stat == "chg":
        return f"per session, last {col.window} days"
    return f"last {col.window} days"


def span_phrase(col: InputColumn) -> str:
    """The time span of a column without the statistic, for "not measured" sentences."""
    if col.stat == "last":
        return "latest session"
    return f"last {col.window} days" if col.window else AT_SCORING_TIME


@dataclass(frozen=True)
class Reference:
    """Training distribution of one column (player-weeks).

    The median, the shares strictly below and above it, and the `MUCH_QUANTILES` percentiles
    (`low`, `high`; NaN when unknown).
    """

    median: float
    below: float
    above: float
    low: float = float("nan")
    high: float = float("nan")


def reference_table(x: np.ndarray, columns: Sequence[str]) -> dict[str, Reference]:
    """Per-column `Reference` over the non-null values of a (Training) matrix."""
    out = {}
    for j, name in enumerate(columns):
        v = np.asarray(x[:, j], dtype="float64")
        v = v[~np.isnan(v)]
        if v.size == 0:
            out[name] = Reference(float("nan"), 0.0, 0.0)
            continue
        m = float(np.median(v))
        lo, hi = (float(q) for q in np.quantile(v, MUCH_QUANTILES))
        out[name] = Reference(m, float((v < m).mean()), float((v > m).mean()), lo, hi)
    return out


def direction(col: InputColumn, value: float, ref: Reference | None) -> str:
    """`high`, `low`, `typical`, `same`, `null`, `few_ref`, or `enough_ref` for one value.

    `typical` is a level value equal to the Training median; `same` is a `chg` of zero.
    """
    if col.stat == "chg_few_ref":
        if np.isnan(value):
            return "null"
        return "few_ref" if value >= 0.5 else "enough_ref"
    if np.isnan(value):
        return "null"
    if col.stat == "chg":
        return "high" if value > 0 else "low" if value < 0 else "same"
    if ref is None or np.isnan(ref.median):
        return "high"
    if value > ref.median:
        return "high"
    if value < ref.median:
        return "low"
    return "typical"


def is_extreme(value: float, d: str, ref: Reference | None) -> bool:
    """Whether a level value is beyond the Training 90th (high) or 10th (low) percentile."""
    if ref is None:
        return False
    if d == "high":
        return not np.isnan(ref.high) and value > ref.high
    if d == "low":
        return not np.isnan(ref.low) and value < ref.low
    return False


def _level_word(template: Template, d: str, much: bool) -> str:
    if d == "high":
        return template.much_hi if much else template.hi
    return template.much_lo if much else template.lo


_NDEF = Template("", hi="More", lo="Fewer", much_hi="Many more", much_lo="Far fewer")


def reason_text(col: InputColumn, value: float, ref: Reference | None = None) -> tuple[str, str]:
    """`(code, text)` for one column and value."""
    d = direction(col, value, ref)
    code = f"{col.column.removeprefix('feat__')}:{d}"
    window = window_phrase(col)
    template = TEMPLATES.get(col.base)
    if template is None:
        return code, f"Unusual {readable_base(col.base)} ({window})"
    noun = template.noun.format(fund=FUNDING_WORDS[col.funding])
    no_comparison = f"No comparison with this player's earlier sessions for the {noun} ({window})"
    if col.stat == "chg_few_ref":
        earlier = (
            f"earlier sessions where the {noun} could be measured, to compare with"
            f" (before the last {col.window} days)"
        )
        if d == "few_ref":
            return code, f"Fewer than {MIN_REFERENCE_SESSIONS} {earlier}"
        if d == "enough_ref":
            return code, f"At least {MIN_REFERENCE_SESSIONS} {earlier}"
        return code, no_comparison
    if d == "null":
        if col.stat == "chg":
            # A null change can mean a missing window value or a missing earlier baseline.
            return code, no_comparison
        stem = (template.null or "Could not measure the {noun}").format(
            fund=FUNDING_WORDS[col.funding], noun=noun
        )
        return code, f"{stem} ({span_phrase(col)})"
    if col.stat == "chg":
        if d == "same":
            return code, f"About the same {noun} as in this player's earlier sessions ({window})"
        word = template.hi if d == "high" else template.lo
        return code, f"{word} {noun} than in this player's earlier sessions ({window})"
    if col.stat == "ndef":
        template, noun = _NDEF, f"sessions where the {noun} could be measured"
        if d == "typical":
            return code, f"Typical number of {noun} for players ({window})"
    elif d == "typical":
        return code, f"Typical {noun} for players ({window})"
    word = _level_word(template, d, is_extreme(value, d, ref))
    return code, f"{word} {noun} than typical ({window})"


# --------------------------------------------------------------------------------------------
# 3. Contributions
# --------------------------------------------------------------------------------------------


def seed_contributions(booster, x: np.ndarray) -> tuple[np.ndarray, float]:
    """TreeSHAP log-odds contributions of one booster, and the largest additivity error."""
    n, p = x.shape
    if booster.num_feature() != p:
        raise ValueError(f"Booster has {booster.num_feature()} inputs, matrix has {p}")
    raw = np.asarray(booster.predict(x, pred_contrib=True), dtype="float64")
    if raw.shape != (n, p + 1):
        raise ValueError(f"Unexpected contribution shape {raw.shape}, want {(n, p + 1)}")
    margin = booster.predict(x, raw_score=True)
    error = float(np.max(np.abs(raw.sum(axis=1) - margin))) if n else 0.0
    if error > ADDITIVITY_TOL:
        raise ValueError(f"Contributions do not add up to the raw score (max error {error:.2e})")
    return raw[:, :p], error


def mean_contributions(boosters: Sequence, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Mean contributions over the seed boosters, and the largest additivity error."""
    if not boosters:
        raise ValueError("No boosters")
    parts = [seed_contributions(b, x) for b in boosters]
    return np.mean([values for values, _ in parts], axis=0), max(error for _, error in parts)


# --------------------------------------------------------------------------------------------
# 4. Top reasons
# --------------------------------------------------------------------------------------------


def top_positive(phi: np.ndarray, k: int = TOP_K) -> tuple[np.ndarray, np.ndarray]:
    """Per row, column indices of the `k` largest contributions and whether each is positive.

    Ties are broken by column order (stable sort), so the result is deterministic.
    """
    order = np.argsort(-phi, axis=1, kind="stable")[:, :k]
    values = np.take_along_axis(phi, order, axis=1)
    return order, values > 0


def row_reasons(
    phi: np.ndarray,
    x: np.ndarray,
    columns: Sequence[str],
    references: Mapping[str, Reference] | None = None,
    k: int = TOP_K,
    digits: int = 4,
    floor: float = DISPLAY_FLOOR,
) -> list[list[dict]]:
    """Per row, up to `k` reasons `{code, text, weight}` for the largest positive contributions.

    `weight` is the mean log-odds contribution, rounded to `digits`. Only positive contributions
    of at least `floor` (before rounding) are kept, so a row can have `[]`.
    """
    if phi.shape != x.shape or phi.shape[1] != len(columns):
        raise ValueError("phi, x, and columns must line up")
    parsed = [parse_input(c) for c in columns]
    references = references or {}
    order, positive = top_positive(phi, k)
    out = []
    for r in range(phi.shape[0]):
        reasons = []
        for slot in range(order.shape[1]):
            j = int(order[r, slot])
            if not positive[r, slot] or phi[r, j] < floor:
                break
            code, text = reason_text(parsed[j], float(x[r, j]), references.get(columns[j]))
            reasons.append({"code": code, "text": text, "weight": round(float(phi[r, j]), digits)})
        out.append(reasons)
    return out
