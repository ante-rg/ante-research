# Prediction Protocol

## 1. Purpose and scope

This document defines the evaluation framework for early warning of recorded self-exclusion: the data and splits, the prediction task, the inputs a method may use, review capacity, endpoints and metrics, how methods are compared, the diagnostics, registration and the method lifecycle, and disclosure. Every method is evaluated under the same rules, so results are comparable across methods.

In outline: each week, a method scores the accounts that are currently playing and still at risk, then a fixed share of each weekly queue is flagged for review. A method succeeds when it flags an account in the 30 days before the account's first recorded self-exclusion. Methods registered for the Internal Test evaluation (section 9.1) are fit and tuned on separate partitions, frozen, and then evaluated once on held-out accounts.

## 2. Data and splits

**Data.** The protocol applies to the v4 population release of the data-preparation pipeline, specifically:

- the Common-only v2 session tables;
- the outcome tables;
- the feature release frozen on the Training partition (`fd20d19d...a26a`).

All data, in every partition, end at `DATA_END` = 2026-11-01 00:00 UTC (exclusive).

**Population.** The sample has 10,000 accounts in five projects. Self-excluded (SE) accounts are 1,000 of them (10%), and their share differs by project:

| Project | Accounts | SE accounts | SE share |
| ------- | -------: | ----------: | -------: |
| A       |    4,657 |         137 |     2.9% |
| B       |    3,372 |         386 |    11.4% |
| C       |      938 |         313 |    33.4% |
| D       |      789 |         164 |    20.8% |
| E       |      244 |           0 |     0.0% |

SE accounts were also drawn from an earlier period (median first session July 2025 vs. February 2026). Both facts come from the sampling design.

**Splits.** The split is locked and grouped by account: all rows of one account stay in one partition.

| Partition     | Accounts | Role                                                            | Outcome labels                                   |
| ------------- | -------: | --------------------------------------------------------------- | -------------------------------------------------|
| Training      |    7,000 | Exploratory analysis, method fitting, and learned preprocessing | Available for fitting and exploratory tests      |
| Validation    |    1,500 | Tune and select each method                                     | Available for tuning and selection               |
| Internal Test |    1,500 | One final evaluation of the final method(-s)                    | Withheld until freeze of the selected method(-s) |

## 3. Prediction task

### 3.1 Unit and cutoffs

The unit is an account-week `(account, c)`: one account at one cutoff `c`. Cutoffs are every Monday at 00:00 UTC. An activation is a self-exclusion recorded in the activation table of the outcome tables (section 3.4).

- **Fixed by the calendar.** Cutoffs cannot depend on any outcome or history end.
- **Weekly.** Weekly cutoffs match a weekly review queue.
- **Last cutoffs.** The last cutoff with 7 days of follow-up (section 3.3, rule 3) is Monday 19 October 2026. The last cutoff with complete 30-day follow-up is Monday 28 September 2026.

### 3.2 Availability

Information is available at `c` if it was recorded before `c - 1 hour`. A session is available at `c` if it ended strictly before `c - 1 hour`, and a `w`-day window holds the sessions that ended in `(c - w days, c - 1 hour)`.

A session ends after more than 60 minutes of idleness (without play, deposits, or withdrawals). The 1-hour delay is therefore a session-closure guard: a session available at `c` cannot grow later.

### 3.3 Eligibility

An account-week is eligible if:

1. **Recent activity.** At least one session ended in `(c - 7 days, c - 1 hour)`. The queue is for players who are currently playing.
2. **Still at risk.** No recorded activation at or before `c`. An activation exactly at `c` makes the row ineligible. The operator knows this at the cutoff, so it is not leakage.
3. **Follow-up.** `c + 7 days <= DATA_END`.

### 3.4 Label

The label of an eligible account-week at horizon `h` is:

- **Positive** if the account's first activation `a` falls in `(c, c + h days]` and follow-up is complete (`c + h days <= DATA_END`);
- **Negative** if no activation falls in `(c, c + h days]` and follow-up is complete, including when the account has no activity after `c`;
- **Unknown** (null) if follow-up is incomplete, even if an activation is already recorded in the window. Such rows are scored and queued, and left out of metrics that need the label.

The primary horizon is 30 days. The target is the first activation only; later activations are not targets.

Labels come only from the activation table. Its `selfexclusevOn` time is recorded when the player sets the exclusion, so it has no processing lag. Follow-up runs to the global data end, because per-account coverage is unverified, and the activation table is assumed complete up to `DATA_END` for every account. Two discordance counts are reported: SE-file accounts with no recorded activation, and non-SE accounts with an activation.

Results are reported as prediction of recorded self-exclusion, a proxy for harm (section 11).

### 3.5 Catchable cases

A case is a first activation at time `a`. Its counted cutoffs are its eligible cutoffs in `[a - 30 days, a)` with complete 30-day follow-up: the cutoffs at which a weekly queue can flag it within the primary horizon.

- A case is **catchable** if it has at least one counted cutoff.
- A case is **catchable 7 days ahead** if at least one counted cutoff satisfies `c <= a - 7 days`.

Numerator and denominator of each endpoint use the same follow-up condition.

## 4. Inputs

A method scores an account-week `(account, c)` using only information available at `c` (section 3.2), from these sources in the data release:

- the Common session tables (play, deposits, and withdrawals per session);
- the session-level feature families and derived behavioral markers.

Each method's document names the inputs it uses and how it turns session-level values into one value per account-week.

**Forbidden inputs.** These inputs encode how the sample was drawn, identify the account, or reveal the label:

| Input                                                        | Reason                                                             |
| ------------------------------------------------------------ | ------------------------------------------------------------------ |
| Project (`net_id`)                                           | SE share differs by project because of sampling (section 2)        |
| Currency, and monetary fields in native currency             | Currency identifies the project. Only fixed-FX EUR fields are used |
| Calendar date, week, month, or year of the cutoff            | SE accounts were sampled from an earlier period                    |
| Account age, tenure, session ordinal, time since first event | Tenure separates the two sampling periods                          |
| `player_id`, split membership, shard, file name              | Identifiers, and the `SE` file-name suffix encodes the label       |
| Outcome-derived or continuity diagnostics                    | They can reveal hidden activation rows                             |

**History length.** An input may carry an account's history length indirectly. One example is a statistic that stays undefined until enough earlier sessions exist. Such an input may be used only if the method's document discloses it, because tenure is otherwise forbidden. The tenure bands and the negative control (section 8) test its effect.

## 5. Review capacity

Every method produces one score per eligible account-week, and all methods go through the same queue rules.

- **Queue.** One queue per project per week. Ranking within a project stops a score from gaining by learning project base rates. Queues and bootstrap strata use the project of each account (the `player_id` to `net_id` mapping) when it is available at evaluation time. Otherwise, the primary analysis uses one pooled weekly queue across all projects, and the results state which queue was used.
- **Fractional capacity.** A queue with `n` eligible accounts flags exactly `m = p * n` accounts in expectation, with `p` = 5% (primary) or 20%. An account with `k` accounts scored strictly higher and `g` accounts (itself included) with an equal score is flagged with probability `min(1, max(0, (m - k) / g))`. In words, accounts are flagged in score order until `m` flags are used, and a group of equal scores that crosses that point shares the remaining flags equally.
- **Repeat alerts.** An account may be flagged again every week.
- **Caught.** Tie-breaking is uniform and independent across weeks. A case is caught with probability `1 - product over its counted cutoffs c of (1 - P(flagged at c))`.
- **Exact expectations.** All estimates are expectations over the tie-breaks, computed analytically, so they need no tie-break seeds.

The mean flag probability at rows with a positive 30-day label is reported next to the nominal `p`.

## 6. Endpoints and metrics

Every metric is computed on Internal Test, at 5% and 20% capacity, for each method registered for the Internal Test evaluation.

| Metric                            | Definition                                                                                                                                                               | Role                        |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------- |
| A: early recall                   | Mean caught probability over catchable cases                                                                                                                             | Primary, 5% capacity        |
| B: early recall, 7 days ahead     | Mean caught probability over cases catchable 7 days ahead, counting only flags with `c <= a - 7 days`                                                                    | Secondary                   |
| Recall-by-lead-time curve         | For each lead `l` from 0 to 30 days, the expected share of catchable cases flagged at a counted cutoff with `a - c >= l`. Reported at each whole day                     | Shows when cases are caught |
| Median lead time                  | The largest lead, on the exact curve, at which the curve is at least half its value at lead 0                                                                            | Context                     |
| Recall over all first activations | As A, with non-catchable cases counted as missed. The denominator is every first activation in the partition's activation table, including accounts with no eligible row | Context                     |
| Precision at capacity             | Expected positive 30-day labels among expected flags, over rows with complete 30-day follow-up                                                                           | Context                     |
| PR-AUC and ROC-AUC                | Pooled over rows with complete 30-day follow-up                                                                                                                          | Context                     |

**Why A is primary.** B is the cleaner measure of early warning, but it has about 40% fewer cases, so a primary test on B would very likely be inconclusive. A is therefore primary and B is the key secondary. The recall-by-lead-time curve and the lead-time limit on confirmatory claims (section 7) keep the 7-day requirement visible.

**Case-control caveat.** The SE share is set by sampling (section 2). Precision and PR-AUC both depend on prevalence, so both are inflated relative to a real population, and are valid only for comparing methods on this sample. ROC-AUC is independent of outcome-dependent sampling.

## 7. Comparing methods and making claims

**Intervals.** Intervals are 95% BCa intervals from 2,000 account-level bootstrap resamples. Each resample draws whole accounts with all their rows, stratified by project (except under the pooled queue) and by SE status (an account with a first activation in the partition, or none). Resamples are drawn from the accounts with at least one eligible row or a first activation in the partition. Differences between methods use the same resamples (paired). BCa is used because Internal Test has only about 55 catchable cases. A resample in which a statistic is undefined is left out of that statistic's interval, and each interval is reported with its number of valid resamples. In the BCa bias correction, resamples equal to the point estimate count one half. The bootstrap seed is 2026.

**Reading an interval.** An interval that contains 0 means that differences up to its bounds remain possible.

**Confirmatory and context comparisons.** A confirmatory comparison is registered in its own document (section 9.1), and it alone has a decision rule. All other comparisons are context, reported with intervals and without significance claims.

**Lead-time limit.** A confirmatory claim on endpoint A is limited to the lead time that B supports. For example, if a method wins on A but not on B, the result is reported as a win on late flags only.

## 8. Diagnostics

The diagnostics below are pre-registered and computed for every method registered for the Internal Test evaluation. They test whether a method's results come from how the sample was drawn.

### 8.1 Negative control

The negative control asks whether a method recognizes the sampled SE cohort rather than imminent harm. Within each project-week (or pooled week), it compares rows of future-SE accounts more than 90 days before their first activation with rows of never-SE accounts.

Its statistic is the within-week AUC, with pairs formed only inside the same project-week and tied pairs counted one half, and an account-bootstrap interval. Large separation means the method recognizes the cohort.

### 8.2 Sensitivities

| Sensitivity      | Change                                                                                                                           | Reason                                                    |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| 2026-only window | Endpoints A and B at cutoffs from Monday 5 January 2026 only                                                                     | SE and other accounts overlap in time there               |
| Tenure bands     | A and B within tenure bands at the cutoff: under 30, 30 to 179, and 180 or more days. Tenure stratifies results only (section 4) | Checks that results do not come from the sampling periods |

- **Tenure** is the number of days from the account's first recorded session start in the Common sessions to `c`.
- **Counted cutoffs.** Queues and flag probabilities always come from the full weekly queue. Each sensitivity keeps only the counted cutoffs that fall in its subset (`c >= 2026-01-05`, or the account's tenure band at `c`).
- **Subset denominators.** A case is in a subset's denominator if it has at least one counted cutoff in the subset. A case whose counted cutoffs fall in more than one tenure band appears in each of those bands, with only that band's cutoffs counted.

## 9. Registration and method lifecycle

### 9.1 Registration

Every method, and every confirmatory comparison between methods, is defined in its own document before it is scored against the label. That document cites this protocol by section.

- **Method documents** state the method's role (part of a confirmatory comparison, context, or descriptive), whether it is registered for the Internal Test evaluation, its inputs (section 4), how its score is computed, what it fits on Training, and its Validation selection criterion and tie-break, if any.
- **Comparison documents** state the methods compared, the endpoint and capacity, and the decision rule. A confirmatory comparison is registered before its challenger method is scored against the label, and before any Internal Test outcome is read. Its reference method may already have been scored under its own document, so that one baseline can serve several comparisons.
- **Descriptive analyses** make no claims and have no formal tests. Each is reported with intervals and labeled descriptive. An analysis that changes the cadence, the recency window, or the availability delay of the task is descriptive only.
- **Exploratory hypothesis tests** run on Training only and are reported as exploratory. Their results may select features for descriptive methods only, and select nothing in a method registered for the Internal Test evaluation.

### 9.2 Evaluation sequence

The evaluation runs in this order. Internal Test outcomes are read only from step 6 on.

1. **Snapshots.** Snapshot tables are built for all three partitions.
2. **Registration.** Each method's document is fixed before the method is scored (section 9.1).
3. **Fitting.** Models and learned preprocessing are fit on Training only.
4. **Selection.** Each method with settings to choose is tuned and selected on Validation by the criterion and tie-break declared in its document.
5. **Freeze.** Every method registered for the Internal Test evaluation is frozen. A hash of the models, rule definitions, and configuration is published before any Internal Test outcome is read. Descriptive methods to be evaluated on Internal Test are frozen at the same time.
6. **Internal Test evaluation.** Once every method registered for the Internal Test evaluation is frozen, the Internal Test labels become available (section 2). Post-activation rows are removed (section 3.3), and everything in sections 6 to 8 is computed in a single run. Frozen descriptive methods are evaluated in the same run and reported separately, as descriptive. The run happens once. Every pre-registered result is reported, whatever it shows.
7. **Other descriptive analyses.** Registered descriptive analyses that are not part of the single run follow it.

Every selection is made before step 6, so Internal Test results select nothing.

## 10. Traceability

Each result records the snapshot sidecar provenance, configuration, and seeds.

## 11. Limitations

- **Proxy label.** Self-exclusion is a partial and biased proxy for harm.
- **Case-control sample.** The SE share and the sampling periods are set by design (section 2). The negative control and the sensitivities reduce, but cannot remove, cohort effects.
- **History length.** The history-length inputs are related to the sampling cohort (section 4).
- **Availability.** Provider records completed after the fact (withdrawals, combined rounds, and funding assignment) may not match what was known at the cutoff. The 1-hour delay guards session closure only.
- **Follow-up and ascertainment.** Per-account coverage is unverified, so negative labels rest on the assumed completeness of the activation table up to `DATA_END` (section 3.4). An account that stops playing after a cutoff counts as negative.
- **Catchability.** Of 696 Training first activations, 257 are catchable at weekly cutoffs with complete 30-day follow-up. Many of the other 439 players self-exclude within an hour of their only or last session. Recall describes catchable cases only.
- **Power.** With about 55 catchable cases expected on Internal Test, only differences in recall of roughly 16 to 24 points or more between two methods are reliably detectable (80% power) when 20% to 40% of cases are caught by exactly one of the two methods.
- **Internal holdout.** The population was explored before the split, and earlier exploratory accounts were excluded from Internal Test only. Internal Test is therefore an internal holdout from the explored population.
- **One operator group.** Five projects of one operator. Transfer to other operators is not tested.
