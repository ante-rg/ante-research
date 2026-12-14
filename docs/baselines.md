# Baselines

This document defines three baselines under the [prediction protocol][protocol] (section 9.1), with each producing one score per eligible account-week. All baselines go through the protocol's queue rules (section 5). They are not fit on Training or tuned on Validation.

| Method          | Role                         |
| --------------- | ---------------------------- |
| Random ranking  | Floor set by chance alone    |
| Activity volume | Naive "plays a lot" signal   |
| Marker rule     | Transparent rule-based score |

## 1. Random ranking

Every account-week gets the same score. All rows tie, so every account is flagged with probability `p`, the review capacity.

## 2. Activity volume

The score is `feat__act__n_rounds_7d`: the total number of rounds (REAL, BONUS, and MIXED) in sessions that ended in `(c - 7 days, c - 1 hour)`.

## 3. Marker rule

The score is the number of three behavioral markers that fired in the past week, from 0 to 3. The rule is a transparent, label-free reference: a learned model should at least do better than it.

### 3.1 Markers

Each marker captures one behavior, within a session or between two consecutive sessions. All three are always used, with their thresholds as delivered with the feature release.

- **Deposit after a loss** (loss chasing). The player deposits after losing at least one REAL round in the same session, with no win, deposit, or change of funding in between. Column `F1.state.DEPOSIT_AFTER_LOSS.REAL`.
- **Stake increase** (escalation). The session's mean REAL stake, in fixed-FX EUR, is at least 25% higher than in the previous session, which must have a positive mean stake. Column `F0.transition.MEAN_STAKE_INCREASE_FROM_PREVIOUS.REAL.relative`.
- **Long session** (time spent). The session lasts at least 90 minutes from its first to its last activity. Sessions with only deposits or withdrawals count too. Column `F0.state.LONG_SESSION.all`.

### 3.2 Window and dating

A marker fires at cutoff `c` when it equals 1 in at least one unit that ended in `(c - 7 days, c - 1 hour)`. Both bounds are strict, and a null value counts as not fired.

The deposit-after-loss and long-session markers each belong to one session and are dated by that session's end (`last_activity_utc`). The stake-increase marker compares a session with the next one, so its value depends on the later session. It is dated by the end of that later session, and counts only if that session ended strictly before `c - 1 hour`. Dating it by the earlier session would use activity after the cutoff.

### 3.3 Operating point

Besides the equal-capacity comparison, the rule is reported at the operating point "alert when 2 or more markers fire", with its own alert volume: 8.9% of Training rows.

### 3.4 How the markers were chosen

The markers come from the behavioral marker catalog of the data-preparation pipeline, which publishes 234 markers designed independently. Their thresholds were approved in the pipeline's marker review, from descriptive counts on a 240-account Training pilot, without outcome labels. The 90-minute session length is a fixed value close to that pilot's 90th percentile of session length.

From the catalog, one marker was chosen for each of three behaviors that the account-based literature links to gambling harm and that the exploratory hypotheses also name: loss chasing (H1, [#2][#2]), stake escalation (H3, [#4][#4]), and time spent (H5, [#6][#6]). The choice was made before any label was joined to the markers. The rule is not based on the results of the exploratory hypothesis tests (protocol section 9.1).

- **Deposit after a loss** is the within-session chasing measure of the account-based literature: a top-up right after losing. Its cross-session variant needs the next session, and the learned motif markers depend on a learned vocabulary.
- **Stake increase** measures escalation against the previous session with a fixed magnitude. Change against the player's own median would need 5 earlier sessions, so it would carry history length. The stake-level marker uses an absolute EUR level, and the only stake-variability marker can't be explained to staff.
- **Long session** stands in for intensity. No marker measures bets per active day, and session length is defined for every session.
- **REAL funding only.** Bonus play dominates this population, and a bonus stake marker has a weak link to harm. With bonus funding included, the stake-increase marker would fire on about 34% of rows.

### 3.5 Limitations

- **No external framework.** The rule was not built from any regulatory or industry framework of harm indicators. It is one possible transparent rule, not the only rule-based approach to this problem.
- **Three behaviors only.** Deposit count and amount (H2, [#3][#3]) have no marker in the catalog. Time of day (H4, [#5][#5]) can't be measured, because the data carries UTC times only. Payment behavior, such as failed deposits or payment methods, and the use of safer-gambling tools are not in the data.
- **Borrowed thresholds.** The thresholds were chosen in the catalog's own review, by how often each marker fires on the pilot, not for this rule.
- **Equal weights.** Each marker counts once, with no weighting by strength of evidence.

## 4. History length

The stake-increase marker needs a previous session, so it can't fire in an account's first session. No other input of the baselines depends on history length (protocol section 4).

[protocol]: <prediction-protocol.md>
[#2]: <https://github.com/ante-rg/ante-research/issues/2>
[#3]: <https://github.com/ante-rg/ante-research/issues/3>
[#4]: <https://github.com/ante-rg/ante-research/issues/4>
[#5]: <https://github.com/ante-rg/ante-research/issues/5>
[#6]: <https://github.com/ante-rg/ante-research/issues/6>
