# Exploratory Hypothesis Tests on Training (Pre-Registration)

- **Status:** Approved
- **Last Updated:** 2026-12-14
- **Included:** [H1][H1], [H2][H2], [H3][H3], [H5][H5]
- **Excluded:** [H4][H4]

[H1]: <https://github.com/ante-rg/ante-research/issues/2>
[H2]: <https://github.com/ante-rg/ante-research/issues/3>
[H3]: <https://github.com/ante-rg/ante-research/issues/4>
[H4]: <https://github.com/ante-rg/ante-research/issues/5>
[H5]: <https://github.com/ante-rg/ante-research/issues/6>

## 1. Purpose

Each hypothesis says that some behavior is more pronounced shortly before a player's first self-exclusion. This document fixes, before any test statistic is computed, how that is tested on the Training partition: which column measures each hypothesis, which rows are compared, the statistic, the test, and the rule that turns the result into an outcome.

**Terms.**

- **Row:** one account at one weekly cutoff `c` (Monday 00:00 UTC). The Training snapshot table holds the eligible rows: the account had a session that ended in the 7 days before `c` and no activation at or before `c` (protocol section 3.3).
- **Activation:** a recorded self-exclusion; `a` is the account's first one. An **SE account** has a first activation after at least one of its rows, and a **never-SE account** has none in Training.
- **`y_30`, `followup_complete_30d`, `days_to_first_se`:** the label (1 if `a` falls in `(c, c + 30 days]`), whether the 30 days after `c` lie within the data, and the days from `c` to `a`.
- **Project (`net_id`):** the brand an account belongs to. It is null in the snapshot.
- **Feature columns:** `feat__act__*` are activity totals over a window (sessions, rounds, deposits). `feat__f0__*` and `feat__f1__*` summarize per-session features of the data release over a window: F0 holds base measures (stakes, rounds, deposits, session length), and F1 holds derived behavioral measures. For a per-session feature, `mean_<w>d` is its mean over the sessions that ended in the `w` days before `c`, `max_<w>d` is the maximum, and `chg_<w>d` is a change from the account's own history (section 2.3).
- **REAL, BONUS, and MIXED:** a round funded by real money, by bonus funds, or by both.
- **Loss run:** a sequence of consecutive losing rounds within a session.

## 2. Hypotheses and columns

### 2.1 Primary columns

Each hypothesis has one primary column, and its outcome rests on that column alone. All primaries use the 7-day window, because it is the window closest to the activation, the one the eligibility rule uses (protocol section 3.3), and the one where every non-conditional feature is defined on every eligible row. No primary is a `chg` or `chg_few_ref` column (section 2.3). Counts and scale-free measures are preferred to EUR amounts, which partly reflect currency, project, and affordability that pairing within the week cannot control.

| H   | Primary column                               | Compared among                                    | Direction           |
| --- | -------------------------------------------- | ------------------------------------------------- | ------------------- |
| H1  | `feat__f1__REAL_loss_deposit_links__mean_7d` | Rows with `feat__f1__REAL_loss_runs__mean_7d > 0` | Higher in case rows |
| H2  | `feat__f0__deposit_count__mean_7d`           | All rows                                          | Higher in case rows |
| H3  | `feat__f0__REAL_stake_cv__mean_7d`           | Rows where it is non-null                         | Higher in case rows |
| H5  | `feat__act__n_rounds_7d`                     | All rows                                          | Higher in case rows |

**H1, loss chasing.** The hypothesis defines chasing as topping up soon after the balance runs low. The balance field is not verified as own funds, so the measure is deposits per session made while a REAL-money losing run is active. The count is 0 both when there was no chasing and when there was nothing to chase, so the comparison is limited to rows with at least one REAL loss run; otherwise the test would mostly measure whether a player stakes real money at all.

**H2, deposits.** The hypothesis judges deposit count and amount separately. The primary is the count of deposits per session, the payment feature with the most consistent link to self-exclusion in Hopfgartner et al. (2023; 2024) and Auer & Griffiths (2022). The amount is a secondary, and H2's outcome refers to the deposit count.

**H3, stakes.** The hypothesis asks for stake level and variability to be judged separately. The primary is variability, the coefficient of variation of REAL stakes per session: it was the strongest predictor of self-exclusion in Finkenwirth et al. (2021), and it is scale-free. REAL funding is used because BONUS stakes are partly set by promotions. The outcome is labeled "H3 (variability)", and stake level cannot support H3 on its own.

**H4, night-time betting (not tested).** The snapshot has no time-of-day column. Its only clock-related column, `feat__act__hours_since_last_session`, is elapsed time, not an hour of day. The data carries only UTC timestamps, so a local "night" is not defined: projects may sit in different time zones, and the only stand-in for the time zone, currency, is a forbidden input (protocol section 4). Building an hour-of-day feature would be new feature engineering after the protocol was fixed, so H4 gets no test and no descriptive result.

**H5, intensity.** The hypothesis defines intensity as bets per active day, but the snapshot has no active-day count. The primary is total rounds in the 7-day window (REAL, BONUS, and MIXED), the "total number of bets" measure that best separated cases in Gray et al. (2012) and LaBrie & Shaffer (2011).

### 2.2 Secondary columns

Secondary columns describe each hypothesis more fully. They are reported with uncorrected intervals, no p-values, and no outcome, and they cannot change any outcome. Each is compared among rows where it is non-null, unless a condition is given. "Lower" means the hypothesis predicts lower values in case rows.

| H   | Column                                                            | Compared among                           | Expected | Why                                                                            |
| --- | ----------------------------------------------------------------- | ---------------------------------------- | -------- | ------------------------------------------------------------------------------ |
| H1  | `feat__f1__REAL_loss_deposit_links__mean_7d`                      | All rows                                 | Higher   | Unrestricted version of the primary                                            |
| H1  | `feat__f1__REAL_loss_deposit_links__max_7d`                       | `feat__f1__REAL_loss_runs__mean_7d > 0`  | Higher   | Worst session in the window                                                    |
| H1  | `feat__f1__REAL_loss_deposit_links__mean_30d`                     | `feat__f1__REAL_loss_runs__mean_30d > 0` | Higher   | Longer window                                                                  |
| H1  | `feat__f1__BONUS_loss_deposit_links__mean_7d`                     | `feat__f1__BONUS_loss_runs__mean_7d > 0` | Higher   | Top-up after losing bonus funds. This population plays mostly with bonus funds |
| H1  | `feat__f1__REAL_mean_loss_to_deposit_seconds__mean_7d`            | Non-null                                 | Lower    | "Soon after" in the hypothesis                                                 |
| H1  | `feat__f1__REAL_loss_deposit_links__chg_7d`                       | Non-null                                 | Higher   | Change from own history (section 2.3)                                          |
| H2  | `feat__act__deposit_eur_7d`                                       | All rows                                 | Higher   | Amount, judged separately from count                                           |
| H2  | `feat__f0__deposit_amount_eur__mean_7d`                           | All rows                                 | Higher   | Amount per session                                                             |
| H2  | `feat__act__deposit_eur_30d`                                      | All rows                                 | Higher   | Amount over a longer window                                                    |
| H2  | `feat__f0__deposit_count__max_7d`                                 | All rows                                 | Higher   | Most deposits in one session                                                   |
| H2  | `feat__f0__deposit_count__mean_30d`                               | All rows                                 | Higher   | Longer window                                                                  |
| H2  | `feat__f0__mean_deposit_gap_seconds__mean_7d`                     | Non-null                                 | Lower    | Repeated quick deposits                                                        |
| H2  | `feat__f0__deposit_count__chg_7d`                                 | Non-null                                 | Higher   | Change from own history (section 2.3)                                          |
| H3  | `feat__f0__REAL_mean_stake_eur__mean_7d`                          | Non-null                                 | Higher   | Stake level, the other half of H3                                              |
| H3  | `feat__f0__REAL_median_stake_eur__mean_7d`                        | Non-null                                 | Higher   | Robust level                                                                   |
| H3  | `feat__f0__REAL_max_stake_eur__max_7d`                            | Non-null                                 | Higher   | Upper stake                                                                    |
| H3  | `feat__f0__REAL_std_stake_sample_eur__mean_7d`                    | Non-null                                 | Higher   | Variability in EUR                                                             |
| H3  | `feat__f0__BONUS_stake_cv__mean_7d`                               | Non-null                                 | Higher   | Variability in bonus play, which covers more rows                              |
| H3  | `feat__f1__REAL_game_adjacent_same_game_change_fraction__mean_7d` | Non-null                                 | Higher   | Stake adjustment within one game, free of game choice                          |
| H3  | `feat__f0__REAL_mean_stake_eur__chg_7d`                           | Non-null                                 | Higher   | Escalation against own history (section 2.3)                                   |
| H3  | `feat__f0__REAL_stake_cv__chg_7d`                                 | Non-null                                 | Higher   | Variability against own history (section 2.3)                                  |
| H5  | `feat__act__n_sessions_7d`                                        | All rows                                 | Higher   | Play frequency, closest to active days                                         |
| H5  | `feat__act__n_rounds_30d`                                         | All rows                                 | Higher   | Longer window                                                                  |
| H5  | `feat__f0__REAL_rounds__mean_7d`                                  | All rows                                 | Higher   | Real-money bets per session                                                    |
| H5  | `feat__f0__session_duration_seconds__mean_7d`                     | All rows                                 | Higher   | Session length                                                                 |
| H5  | `feat__f0__REAL_rounds_per_minute__mean_7d`                       | Non-null                                 | Higher   | Pace of real-money play                                                        |
| H5  | `feat__f0__REAL_rounds__chg_7d`                                   | Non-null                                 | Higher   | Change from own history (section 2.3)                                          |

### 2.3 `chg` columns

A `chg_<L>d` value exists only when at least 5 earlier non-null values ended at or before `c - L days`. It is therefore compared among rows with enough history, which are longer-tenure rows, while self-exclusion tends to come early: whether it is defined carries history length (protocol section 4). Each `chg` result is reported under the heading "history-conditioned", with its defined shares and evaluability statistic next to it. It is not compared with the full-row results and is never read as support for a hypothesis. No `chg_few_ref` column is tested.

### 2.4 Missing values

Each column is compared only among rows where it is defined (and meets its condition). A null means "not evaluable", not zero, and nothing is imputed. Missingness is reported as a finding in its own right:

- For case, control, and cohort rows, the number and share of rows on which the column is defined, and the number and share of accounts with at least one defined row.
- The **evaluability statistic**: the within-week AUC (section 4.1) of the 0/1 indicator "defined" (for the H1 primary, "defined and at least one REAL loss run") between case and control rows, whether or not the column is defined there, with its 95% BCa interval. It equals 0.5 plus half the pair-weighted average, over weeks, of the difference in defined share between case and control rows.

## 3. Comparison groups

All rows come from the Training weekly snapshot table: eligible account-weeks with 7-day recency (protocol section 3.3). Each row is an account at a cutoff `c`, and `a` is the account's first activation.

| Group        | Rows                                                                                                               | Role                                    |
| ------------ | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------- |
| Case rows    | `y_30 == 1`: the first activation falls in `(c, c + 30 days]`. All have complete 30-day follow-up                  | The weeks just before self-exclusion    |
| Control rows | Rows of never-SE accounts (no activation in Training) with complete 30-day follow-up (`followup_complete_30d`)     | Compared with case rows and cohort rows |
| Cohort rows  | Rows of future-SE accounts with `days_to_first_se > 90`. Follow-up is complete by construction (`c + 90 days < a`) | The cohort check (section 4.4)          |
| Excluded     | Rows of future-SE accounts with `30 < days_to_first_se <= 90`, and rows without complete 30-day follow-up          | -                                       |

An account with an `SE` file suffix but no recorded activation is never-SE (protocol section 3.4). Case rows are exactly the counted cutoffs of catchable cases (protocol section 3.5), so the results describe catchable cases only.

**Pairing within the week.** Case and control rows are compared only within the same stratum: the cutoff week, as under the pooled weekly queue (protocol section 5). If the `net_id` mapping is attached before the tests run, the stratum is the project-week, the pooled result is reported next to it, and the report says which is primary.

## 4. Test

### 4.1 Statistic: the within-week AUC

For one column, the statistic is the probability that a case row has a higher value than a control row of the same week, with ties counted one half. Every within-week case-control pair has equal weight, so a week counts in proportion to its number of pairs. It is the statistic of the negative control (protocol section 8.1). Weeks with no defined case row or no defined control row have no pairs and drop out, and the report gives the number of contributing weeks, pairs, and accounts.

The effect size is `AUC - 0.5`. A positive value means case rows tend to be higher. Because ties count one half, a column with many zeros moves toward 0.5.

### 4.2 Bootstrap and intervals

Uncertainty comes from an account bootstrap with 2,000 resamples and seed 2026, stratified by SE accounts (`days_to_first_se` not null) and never-SE accounts. Each drawn account brings all its rows, so the rows of one account stay together, and every row keeps its own week. All columns and statistics use the same resamples, so differences are paired.

Intervals are 95% two-sided BCa intervals, as in protocol section 7. A resample in which a statistic is undefined (it has no pairs) is left out of that statistic's interval, and the results give the number left out. Appendix A gives the exact resampling order and the BCa computation.

### 4.3 p-values and multiplicity

Each primary gets a one-sided p-value for `AUC > 0.5`, found by inverting the BCa interval, so the test rejects at level `alpha` when the one-sided BCa lower bound is above 0.5 (the two agree up to the `+ 1` in `q` and the interpolation of quantiles). A second p-value, `p_opp`, tests the opposite direction (`AUC < 0.5`). Appendix A gives the formulas.

The tests are one-sided at 5% and then Holm-adjusted, while the reported intervals are two-sided 95%. A Supported primary can therefore have a two-sided interval that contains 0.5. The results also give each one-sided 95% lower bound.

This is preferred to a permutation test because SE and never-SE accounts are not exchangeable even without any imminent effect: they differ by sampling period, tenure, and project (protocol section 2), and case rows are a time-defined subset of SE accounts' rows. Permuting SE status would test a sharper null (account-level exchangeability) that the case-control design already breaks. The bootstrap-inverted p-value tests the parameter itself (`AUC = 0.5`).

**Multiplicity.** The four primary p-values (H1, H2, H3, H5) form one Holm family with family-wise alpha 0.05, and the four `p_opp` values form a second, used only for "Rejected". Each family always has `m = 4`. A primary that is not evaluable (section 4.5) enters with `p = 1`. Secondary columns get no p-values.

### 4.4 Cohort check

A difference between case and control rows could reflect only that SE accounts differ from never-SE accounts at any time (the sampled cohort, its project mix, and its period). The cohort check separates the two. `AUC_coh` is the within-week AUC with cohort rows (rows of SE accounts more than 90 days before activation) in place of case rows, against the same control rows. Cohort rows must meet the same column condition as case rows, such as H1's loss run. The check is `D = AUC - AUC_coh`, with its 95% BCa interval and a one-sided BCa-inverted p-value `p_D` for `D > 0`. `D` is computed only when both comparisons are evaluable. For secondary columns, `AUC_coh` and `D` are reported without p-values.

The accounts behind cohort rows played for more than 90 days before activation, while self-exclusion tends to come early, so cohort and case rows differ in tenure. `D` is therefore partly confounded by tenure (protocol section 4) and is read with that caveat.

### 4.5 Evaluability

A comparison is evaluable only if at least 30 case accounts and at least 30 control accounts contribute at least one within-week pair among defined rows. Otherwise it is reported as "not evaluable", with counts only. The cohort check is evaluable only if at least 30 cohort accounts and at least 30 control accounts contribute a within-week pair on the column.

## 5. Outcome rule

Every outcome is labeled exploratory, and all conditions use the primary column.

| Outcome                    | Condition                                                                                                                                                                                              |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Supported (exploratory)    | All hold: (1) the primary is evaluable; (2) the Holm-adjusted `p <= 0.05`; (3) the cohort check is evaluable; (4) `p_D <= 0.05`, i.e., the one-sided 95% BCa lower bound of `AUC - AUC_coh` is above 0 |
| Rejected (exploratory)     | The primary is evaluable and the Holm-adjusted `p_opp <= 0.05`: case rows are lower than control rows, against the hypothesized direction                                                              |
| Inconclusive (exploratory) | Anything else. The report gives the reason: not evaluable, not significant after Holm, cohort check not evaluable, or the imminent effect not shown to exceed the cohort effect                        |

- Condition (4) is stricter than "the point estimate of `D` is above 0". The cohort effect is estimated from fewer accounts, so a point comparison would let noise decide. A hypothesis whose imminent effect is significant but not separable from the cohort effect is Inconclusive, with the reason stated.
- An Inconclusive result whose interval contains 0.5 does not show that there is no effect. The interval bounds the plausible effect (protocol section 7).
- The hypotheses that are Supported have their column sets, fixed in [exploratory-hypothesis-tests-feature-sets.json](exploratory-hypothesis-tests-feature-sets.json), enter the descriptive H-feature models. If none is Supported, those models are not run. Nothing else is selected from these tests.

## Appendix A. Computation

### Values

Values are compared as stored (float64), and only exact equality is a tie. They are never cast to float32, which could create ties.

### AUC

For one column, let `C_w` be the case rows and `N_w` the control rows in stratum `w` on which the column is defined. For a case value `x` and a control value `y`, the pair score is `s(x, y) = 1` if `x > y`, `0.5` if `x == y`, and `0` if `x < y`.

```
AUC = sum_w sum_{i in C_w} sum_{j in N_w} s(x_i, y_j)  /  sum_w |C_w| * |N_w|
```

Within a week, `sum s = R_C - |C_w|(|C_w| + 1)/2`, where `R_C` is the sum of the midranks of the case values among the pooled defined rows of that week. In a bootstrap resample, an account drawn `k` times gives each of its rows weight `k`, and the statistic is the same expression on the data with those rows repeated `k` times (weighted midranks).

### Resampling

The generator is `numpy.random.default_rng(2026)`. Each resample draws, in this order, as many SE accounts as there are SE accounts and then as many never-SE accounts as there are never-SE accounts, with replacement, from lists sorted by `player_id`.

### Bootstrap confidence interval

With `B` resamples, the bias correction is `z0 = Phi^-1((#{theta* < theta_hat} + 0.5 #{theta* = theta_hat}) / B)`. The acceleration is `a = sum_i d_i^3 / (6 (sum_i d_i^2)^(3/2))`, with `d_i = mean(theta_(.)) - theta_(i)`, from the leave-one-account-out jackknife over all SE and never-SE accounts (without strata), and `a = 0` if the denominator is 0. Leaving out account `i` removes its pairs, so `theta_(i) = (S - s_i) / (P - p_i)`, where `S` and `P` are the total pair score and pair count, and `s_i` and `p_i` are those of the pairs that involve account `i`. Accounts whose `theta_(i)` is undefined are left out of `a`. For `D`, both terms are recomputed. Quantiles use `numpy.quantile` with the linear method. If `z0` is not finite (all resamples on one side), or the BCa map breaks down for a needed level (`1 - a (z0 + z) <= 0`), the percentile interval is used, the p-values are computed with `a = z0 = 0`, and the report flags it.

### p-values

Let `q = (#{AUC* <= 0.5} + 1) / (B + 1)`, `w = Phi^-1(q) - z0`, and `u = w / (1 + a w)`. Then `p = Phi(u - z0)`. With `a = z0 = 0`, this is `q`. For the opposite direction, `q' = (#{AUC* >= 0.5} + 1) / (B + 1)`, `w' = Phi^-1(1 - q') - z0`, `u' = w' / (1 + a w')`, and `p_opp = 1 - Phi(u' - z0)`. If `w` is not finite (`q = 1`) or `1 + a w <= 0`, then `p = q`, and likewise `p_opp = q'`. `p_D` is computed as `p`, with `D` in place of `AUC` and 0 in place of 0.5.

### Holm

Sort `p_(1) <= ... <= p_(4)`. The adjusted value is `p~_(k) = max_{j <= k} min(1, (5 - j) p_(j))`.
