# ANTE — A Framework for Weekly Player Review and Early Warning Evaluation

An analyst has five places for every 100 eligible accounts. Can a model flag more first self-exclusions at least a week in advance than a simple rule using the same five places?

**First count opportunities. Then compare rankings.** A better ranking cannot help in a week when an account was never eligible.

A flag invites human review. Self-exclusion records a player's request to restrict access. It cannot date a loss of control, establish a diagnosis or tell us whether intervention would help.

[Data checks](#data) / [Fictional account](#case) / [Evaluation](#evaluation) / [Validation results](#validation-results) / [Decisions](#decisions) / [Registered protocol][proto]

<a id="data"></a>

## 1. Can the data answer the question?

### Methodological framework

Write down who reviews the list, which accounts compete for the same places, the event, the prediction horizon and the minimum time needed to act. Set the horizon to a period in which a review could change what staff do. Allow enough lead time to check the case and respond. For ANTE, the horizon is 30 days and a timely warning allows at least seven. These are experimental choices.

For each row below, record the source field, units, clock, owner, coverage, check result and exclusions. Mark the requirement as verified, conditional or unavailable. Keep this mapping with the version of the extract used for the run.

| Required evidence | Check before fitting | If the check fails |
|---|---|---|
| Permission, sampling and queue membership | Confirm permitted use, retention and sharing. Document how accounts, sites and periods were selected. Reconcile selected counts with the source. | Resolve permission first. With an enriched sample, limit claims about real workload and positive rates. |
| Stable account key | Check for collisions across sites, unmatched joins and duplicate account-cutoff pairs. Keep all weeks of a key together. | Repair or exclude ambiguous links and count exclusions. Do not silently merge accounts. |
| Activity history available at decision time | Check event time, recording time, corrections, ordering, time zone and event type. Rebuild a cutoff without later records. | Delay or remove unreliable inputs. If historical availability is uncertain, qualify the analysis as retrospective. |
| Dated outcome history | Verify the meaning and time of the first activation. Check for earlier activations, including those before the extract starts. | A current status alone cannot establish event timing. A queue simulation is still possible, but early warning cannot be evaluated. |
| Observation coverage | Establish when outcome recording starts and ends, including interruptions. Check with the data owner whether the register still covers inactive accounts. | Treat an incomplete horizon as unknown. The last bet does not establish the end of observation. |

Require amounts, funding type, currency conversion, complete round outcomes and transaction sequence only where the chosen indicator needs them. For example, unordered deposits may support a total if the window and amounts are reliable. They cannot establish that a deposit followed a loss. If one method lacks an input, report the gap and define a common comparison population before scoring. Never give one method an easier queue by quietly dropping hard cases.

### ANTE reference implementation

ANTE uses pseudonymous keys and a [separate grant for outcomes][handoff]. Follow the [rules for storage and disclosure][dmp]. Check the [sampling design][population] for differences across periods and projects. The [Common v2 tables][common] connect accounts, sessions, session links, context events and gaming blocks. Join the [feature release][families] on its declared keys and keep the dated activation history apart from model inputs. Use project membership to form the queue. Exclude project, account ID, native currency, calendar date, tenure, file names and outcome diagnostics from [predictors][inputs]. Preserve the distinction between an observed zero and a missing measurement.

Apply these [eligibility and label rules][protocol] at each Monday 00:00 UTC cutoff, denoted by `c`. For predictors, only use information already recorded strictly before `c - 1 hour`.

1. Require at least one session ending **strictly after** `c - 7 days` and **strictly before** `c - 1 hour`. A Sunday end at 23:00 UTC misses the boundary. The delay allows session closure. [Late corrections][limits] to payments, rounds or funding may still differ from what the operator knew.
2. Exclude accounts with a recorded activation at or before `c`. In retrospective evaluation, require at least seven days to the common data end. The [snapshot builder][assemble] keeps withheld labels separate. Apply the prior-activation exclusion before evaluating any held-out queue.
3. With complete follow-up, set `y_30 = 1` for a first activation in `(c, c + 30 days]`, otherwise set it to 0. With at least seven but fewer than 30 days of follow-up, the row can still compete for a place. Its label stays unknown **even if an activation is already visible**. Exclude it from fitting and measures requiring a known label. [Check the boundary logic][time].

ANTE assumes the activation register covers each account up to a common end date. Individual coverage remains unverified. A new operator should document outages and account-specific gaps before assigning negatives. If the register cannot support this assumption, report how many labels remain unknown and limit conclusions accordingly.

<a id="case"></a>

## 2. What would an analyst see?

### Methodological framework

Choose the review day from the staffing schedule. Choose the lookback from how recently an account must have been active for a review to be useful. Before comparing accuracy, count **distinct accounts**, **candidate account-weeks** and **places required** for each plausible lookback. Longer windows can bring back the same accounts. Compare alternative schedules at the same staff-hours and record how repeat reviews consume capacity.

Turn each idea from the [literature review][lit] into a testable definition. Specify its unit, event order, thresholds, missing-value policy and the earliest time it can be used. Document how thresholds were set without consulting evaluation outcomes. Record the chosen comparator before joining labels.

### ANTE reference implementation

Monday is a common calendar decision, independent of when an account becomes active. The [activity-window check][screen] compares seven and 30 days of recency for workload. The [registered rule][rule] gives one point for each distinct marker observed at least once in the eligible week. Repetition adds no further points. A missing marker earns no point. Keep its missing status for the coverage audit.

| Idea | What the rule actually checks | What it cannot establish |
|---|---|---|
| Chasing a loss (H1) | A deposit follows a lost real-money round in the same session with no intervening win, deposit or change of funding. | The player's reason for depositing. |
| Stake escalation (H3 theme) | The session mean real-money stake in fixed-rate EUR is at least 25% above the preceding session's positive mean. Date the change to the later session. | An increase above a personal norm. The exploratory H3 test measures stake variability, a different quantity. |
| Time spent (H5 theme) | At least 90 minutes from the first to last qualifying activity, including sessions with payments alone. | How intensely the player bet throughout that time. |

The marker catalogue supplied the thresholds. A percentage change makes stake escalation comparable across stake levels, but a small preceding stake can inflate it. The exploratory tests did not select the rule. A new operator should check whether its own definition of a round, funding source and session break gives the same meaning to each marker. [Rule implementation][rulecode] · [Session boundaries][handoff]

### One fictional account, June 2026

All actions, amounts and queue positions below are invented. Assume continuous observation through 15 July, no prior activation and only one earlier session, on 6 June, with a mean stake of EUR 10. The deposit below is the only one in 30 days.

| Time (UTC) | Available information and decision |
|---|---|
| Sunday 14 June | Completed real-money rounds at 18:20, 19:10 and 20:00 have stakes of EUR 10, 11 and 12. The second round loses. The next event is a EUR 500 deposit at 19:11. No gap exceeds an hour. |
| Monday 15 June, 00:00 | One session in the last week, three rounds, EUR 500 deposited, four hours since the last activity. Duration is 100 minutes. The session mean is (10 + 11 + 12) / 3 = EUR 11. |
| At ranking | The deposit and duration each add one point. The increase from 10 to 11 is 10%, below 25%. **Rule score = 2 out of 3.** |
| At review | Five places for 100 eligible accounts. Three score higher and four, including this one, tie for the last two places. Each has a 2/4 or 50% chance of review. This is a selection probability, not a forecast of the event. If selected, the analyst might check the sequence and record "insufficient evidence". No automatic contact follows. |
| Monday 22 June, 00:00 | With no new activity, 14 June is outside the seven-day window. There is no new eligible row even if a dashboard still shows the deposit. |
| Thursday 25 June, 00:00 | A first activation is recorded. A 15 June flag would give ten days of warning. Once the full horizon is observable, the 15 June row gets label 1. The analyst's note never supplies the label. |

**What enters a model?** Keep one row per account and cutoff. Across [7, 14 and 30 days][snapconf], compute activity totals and summaries of [session statistics (F0) and behaviour (F1)][families]. For the example, the seven-day mean of session mean stakes is EUR 11. The rule uses an F1 marker for the loss followed by a deposit. Distinguish such binary markers from the underlying F1 measurements. For each measure, the personal change feature subtracts the median of up to 20 earlier defined values from the window mean. With only one earlier value, the minimum of five is unmet, so the change is missing and the short-history indicator is set. [Feature layout][feature] · [Reference median][change] · [Calculation][calc] · [Synthetic checks][example]

Treat the identifiers, outcome and follow-up checks as separate fields. The models learn from the underlying features. They do not consume the three-point total. A fitted transformation, full feature vector and trained model would be needed to quote a model score here.

**What does the app show?** The [v4 replay][app] counts days from each account's first event. The [deposit baseline][live] uses 30-day deposits divided by that amount plus EUR 2,000, once day 7 is reached. For this fictional history, 500 / 2,500 gives **0.20**. It is a priority score. The gap between two markers on the [timeline][ui] is not the time to self-exclusion. Before claiming model integration, match the version, account, cutoff, feature inputs and score against the research output on a synthetic case. A daily slider could show the last available weekly score with its date. [Contract][contract] · [Scoring][integrate] · [Parity check][parity]

<a id="evaluation"></a>

## 3. Which method uses the same places better?

### Methodological framework

1. **Set the comparison before scoring.** Agree the minimum useful lead, primary measure, capacity, meaningful improvement, handling of ties and allowed claims. Use a fixed count if staffing is fixed. A percentage makes the number of places rise with the queue size.
2. **Separate accounts.** Assign whole accounts to training, validation and a locked test. Check zero overlap and report exclusions. For a new brand or later deployment period, reserve a separate site or time period as well. A random account split alone cannot test either kind of transfer.
3. **Build a shared roster.** On each cutoff, store the account key, review group, available predictors and separate follow-up flags. Attach authorized outcomes only for the appropriate stage. Reconcile keys, feature timestamps, snapshot version and group mapping across methods. Stop a comparison if they disagree.
4. **Fit, tune and freeze.** Learn imputations, scaling, column filters and model weights on training data only. Tune within each family on validation data. Fix the rule, models, transformations and the comparison decision before opening the test. Evaluate all frozen methods once and report the full result.
5. **Account for uncertainty.** Resample whole accounts with their weeks, using the same draws for both methods. Estimate an interval for the difference. Two separate intervals cannot replace this paired comparison. ANTE uses 2,000 account resamples stratified by project and event status, with 95% bias-corrected and accelerated intervals.

### ANTE reference implementation

ANTE uses **A** (any warning) at 5% as its primary measure because more events are eligible. The [project's seven-day objective][goals] also requires **B** (timely warning) and lead time. A late flag can help A but earns no credit for B.

The [account split][population] reserves 70% for Training, 15% for Validation and 15% for Internal Test. The [snapshot workflow][steps] expects the ANTE data release. Another operator must map its own events and units first. Only rows with full 30-day labels enter [fitting][fitted]. Remove empty, constant and exactly duplicated columns using the fitting rows alone.

| Method | How it ranks an eligible row | Check |
|---|---|---|
| Marker rule | Count the three weekly indicators. Equal scores are common. | [Rule][rule] and [baseline evaluation][evalscript] |
| Regularized logistic regression | Impute medians, add missingness indicators, standardize and learn a weighted sum with an L2 penalty. A logistic transformation gives a score. | [Preprocessing and grid][lr] |
| LightGBM | Add successive decision trees that can represent interactions. Handle missing inputs directly and average predictions across three seeds. | [Grid and early stopping][lgb] |

The [selection routine][sel] chooses settings **within** each model family. ANTE uses A at 20% for tuning to reduce noise from very few places. Exact ties go to A at 5%, then area under the precision-recall curve, then the simpler setting. The primary evaluation is still A at 5%. Choosing a family is a [separate decision][choice]. See the [registered sequence][design].

### Count events, not successful weeks

For each first activation, look back 30 days. Count only eligible cutoffs strictly before the event with full 30-day follow-up. Keep all first events in the context total, including accounts that never qualified.

| Question | Denominator | What earns credit |
|---|---|---|
| A. Was there any warning? | Events with at least one counted cutoff | A flag at any such cutoff |
| B. Was there a week to act? | Events with a counted cutoff 7-30 days before the event | A flag at least seven days before it |
| How far does the service reach? | All first events in the partition | The same credit as A or B, with zero for events lacking the required opportunity |
| How much work produces a positive label? | Expected flags on fully observed account-weeks | Expected flags with a positive 30-day label (precision) |

**Capacity and repeats.** The [queue rules][queues] apply to each [project-week][map]. Allocate the stated fraction of eligible accounts in expectation. Subtract the number ranked higher, divide remaining places by the number tied and bound the share between zero and one. Repeated weekly flags use capacity each week. Each event earns credit once. With independent tie breaks, two 50% opportunities give a 75% chance of at least one flag. If only the first opportunity is seven days early, B gives it 50% credit. [Allocation and repeats][ties] · [Hand checks][testqueue]

**Lead time.** Increase the minimum lead from zero and retain the A denominator. The median is the greatest lead at which recall still reaches half its value at zero. This uses the [exact lead curve][lead]. B uses a smaller denominator whenever some cases had only late opportunities. A larger median can reflect different cases being found. [Metric definitions and paired intervals][metrics]

<a id="validation-results"></a>

### Validation at equal weekly review capacity

**How often was a timely warning possible?** Of [149 first recorded self-exclusions][base5], 60 had an eligible Monday in the preceding 30 days with complete follow-up (A). For 38, at least one such Monday was seven or more days before the event (B). Before limiting the number of reviews, the maximum share reachable a week early was therefore **38 / 149 = 25.5%**.

**How often did each method use that opportunity?** A counts any warning for the 60 eligible events. B counts only warnings at least a week ahead for the 38 events where this was possible. Both are expected percentages. The last column estimates the share of **all 149 events** flagged at least seven days ahead. Events with no timely opportunity earn zero credit.

**Precision** answers a different question. Of the flagged account-weeks with complete follow-up, what share had a positive label?

ANTE reports median lead times [rounded down to whole days][leadround].

| Capacity | Method and source | A, of 60 | B, of 38 | Median lead | Precision | Flagged 7+ days ahead, of 149 |
|---|---|---:|---:|---:|---:|---:|
| 5% | [Rule][base5] | 25.0% | 20.6% | 7 days | 4.9% | 5.3% |
| 5% | [Logistic regression][grid5] | 21.4% | 19.7% | 14 days | 4.0% | 5.0% |
| 5% | [LightGBM][grid5] | 25.2% | 24.2% | 12 days | 5.6% | 6.2% |
| 20% | [Rule][base20] | 62.2% | 54.5% | 9 days | 3.5% | 13.9% |
| 20% | [Logistic regression][grid20] | 56.5% | 49.3% | 8 days | 3.1% | 12.6% |
| 20% | [LightGBM][grid20] | 71.2% | 65.6% | 9 days | 4.2% | 16.7% |

#### Reproduce the comparison without player data

At [report revision 5866bfbf][tasksource], check that the [baseline][baseinput] and [model][fit] reports use the same Validation snapshot and project mapping. Follow each method link for A, B, median lead and precision. Multiply B by 38 and divide by 149. Cross-check with the seven-day point on the lead curve, which uses the A denominator of 60. For [LightGBM at 5%][grid5], both `24.2% × 38 / 149` and `15.3% × 60 / 149` give about **6.2%**. The two routes should agree within rounding.

**Interpretation.** At 5% capacity the rule and LightGBM had similar A values. LightGBM had a higher B estimate, based on only 38 events with a timely opportunity. The linked reports give 95% intervals for the original measures. Those intervals do not estimate the uncertainty of a difference between methods. Validation informed tuning, so these results cannot establish an advantage on unseen accounts.

The opportunity ceiling and the last column are descriptive calculations from published aggregates. The last column uses rounded inputs. If a denominator is zero in a new cohort, report the corresponding measure as undefined.

<a id="decisions"></a>

## 4. What can another operator conclude?

### Methodological framework

| Observation | Next decision | Evidence to collect locally |
|---|---|---|
| Few events have a timely opportunity | Check observation gaps, activity windows and staffing cadence before changing the ranker. | Count each exclusion reason and overlap. Re-evaluate any new schedule at comparable workload. |
| The paired interval includes zero | Keep the transparent comparator and report uncertainty. | Define a useful improvement and estimate whether enough eligible events are available to distinguish it. |
| A improves but B does not | Limit the claim to the timing supported by B. | Check the lead curve against the time analysts actually need. |
| A larger gain appears only at a larger capacity | Estimate the cost of the extra reviews before recommending expansion. | Compare expected flags, repeated cases, precision and staff-hours under local event rates. |
| The method separates groups months before the event | Investigate sampling and history-length effects. | Compare cohorts, periods, sites and tenure bands. Test on a fresh population before deployment. |

### ANTE reference implementation

Read the evidence in three stages.

- **Training.** [H6][h6] compares out-of-fold predictions from [account-grouped folds][cv] against the rule. The [negative control][diagnostic] asks whether a score separates future self-excluders more than 90 days before activation from accounts without an activation. Strong separation can indicate cohort recognition even when warning time is poor.
- **Validation.** [Tuning][grid] and LightGBM early stopping both use this partition. Treat performance here as descriptive. Check [how accounts were sampled][population] before interpreting precision as a real operating rate.
- **Internal Test.** The one-shot evaluation is pending at this report revision. Scoring rows without labels cannot establish performance. Follow [method freeze][freeze], [the single evaluation][once] and [the final report][final]. Do not use the test to revise settings.

**Before reuse**, ask the data owner to confirm outcome coverage, clocks and permission. Ask analysts to confirm the capacity and useful lead. Have another person reconstruct the example and the report calculation, check the exact version for [disclosure][dmp] and record what remains uncertain. Verify application parity separately. Evidence of intervention benefit would require a study that measures what happens after review.

**Boundary of the work.** Synthetic questionnaire responses are a [separate research idea][pgsi]. They do not measure actual player responses and supply no outcome here. The [project deliverable][scope] is a documented method with an experimental implementation. A reusable software package and independent validation at another operator remain future work.

[proto]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md
[handoff]: https://github.com/ante-rg/data-preparation/blob/abc85b7584837428032683270fa7842ccec2aee1/docs/ml_engineer_handoff.md#L13-L23
[dmp]: https://github.com/ante-rg/ante-docs/blob/1aba421dbf4b1ffa7901f7a145a61d29597b42d2/data_management_plan.md#L52-L81
[population]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L11-L37
[common]: https://github.com/ante-rg/data-preparation/blob/abc85b7584837428032683270fa7842ccec2aee1/docs/common_delivery.md#L26-L36
[families]: https://github.com/ante-rg/data-preparation/blob/abc85b7584837428032683270fa7842ccec2aee1/docs/ml_engineer_handoff.md#L34-L46
[inputs]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L86-L106
[protocol]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L41-L84
[limits]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L198-L208
[assemble]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L458-L496
[time]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L189-L247
[lit]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/literature-to-data-comparison.md#L47-L94
[screen]: https://github.com/ante-rg/ante-research/issues/37#issuecomment-7254821000
[rule]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/baselines.md#L19-L56
[rulecode]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/baselines.py#L151-L175
[snapconf]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L104-L126
[feature]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L258-L289
[change]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L314-L331
[calc]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L356-L393
[example]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/tests/test_snapshots.py#L142-L173
[app]: https://github.com/ante-rg/ante-app/pull/46
[live]: https://github.com/ante-rg/ante-app/pull/47
[ui]: https://github.com/ante-rg/ante-app/pull/49
[contract]: https://github.com/ante-rg/ante-research/issues/31
[integrate]: https://github.com/ante-rg/ante-app/issues/21
[parity]: https://github.com/ante-rg/ante-app/issues/22
[goals]: https://github.com/ante-rg/ante-docs/blob/1aba421dbf4b1ffa7901f7a145a61d29597b42d2/project_plan.md#L9-L14
[steps]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/README.md#L98-L113
[fitted]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/modeling/train.py#L273-L296
[evalscript]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/reports/baselines.py#L249-L276
[lr]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/model-logistic-regression.md#L3-L23
[lgb]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/model-lightgbm.md#L3-L24
[sel]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/modeling/train.py#L518-L533
[choice]: https://github.com/ante-rg/ante-research/issues/57
[design]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L169-L192
[queues]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L108-L116
[map]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/evaluation.py#L436-L464
[ties]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/evaluation.py#L141-L214
[testqueue]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/tests/test_evaluation.py#L35-L127
[lead]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/evaluation.py#L217-L274
[leadround]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/evaluation.py#L829-L845
[metrics]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L120-L146
[tasksource]: https://github.com/ante-rg/ante-research/tree/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports
[baseinput]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/baselines.md#L3-L9
[fit]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/validation-grid.md#L1-L19
[base5]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/baselines.md#L134-L154
[base20]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/baselines.md#L164-L179
[grid5]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/validation-grid.md#L60-L73
[grid20]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/validation-grid.md#L83-L94
[h6]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/h6-comparison.md#L1-L32
[cv]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/cross-validation.md#L1-L25
[diagnostic]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L148-L167
[grid]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/reports/validation-grid.md#L51-L94
[freeze]: https://github.com/ante-rg/ante-research/issues/51
[once]: https://github.com/ante-rg/ante-research/issues/53
[final]: https://github.com/ante-rg/ante-research/issues/55
[pgsi]: https://github.com/ante-rg/ante-research/issues/35
[scope]: https://github.com/ante-rg/ante-docs/blob/1aba421dbf4b1ffa7901f7a145a61d29597b42d2/meetings/2026-10-06-scope-and-roles.md#L23-L29
