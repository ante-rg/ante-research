# ANTE — A Framework for Weekly Player Review and Early Warning Evaluation

An analyst can review only a fraction of active accounts. Given that limit, would a model bring more accounts to the analyst's attention at least a week before their first recorded self-exclusion than a simple rule?

Two things must go right. The account must **qualify for review in time**. The method must then **rank it high enough** to earn a place. Count the opportunities first. A better ranking cannot recover a week in which the account never entered the queue.

This guide connects the [project objectives][goals] to the [ANTE protocol][proto]. Each step gives a decision for a new operator and a way to check the ANTE implementation. A flag invites human review. The event records a player's request to restrict access. It cannot date a loss of control, establish a diagnosis or tell us whether intervention would help.

## 1. Can the data answer the question?

### Methodological framework

Write down who reviews the list, which accounts compete for the same places, the event, the prediction horizon and the minimum time needed to act. For example, "At each review, rank eligible accounts for their first recorded event in the next H days. Count a timely warning only if it precedes the event by at least L days." Choose H and L with the review team before inspecting model results.

For each row below, record the source field, units, clock, owner, coverage, check result and exclusions. Mark the requirement as verified, conditional or unavailable. Keep this mapping with the version of the extract used for the run.

| Required evidence | Check before fitting | If the check fails |
|---|---|---|
| Permission, sampling and queue membership | Confirm permitted use, retention and sharing. Document how accounts, sites and periods were selected. Reconcile selected counts with the source. | Resolve permission first. With an enriched sample, limit claims about real workload and positive rates. |
| Stable account key | Check for collisions across sites, unmatched joins and duplicate account-cutoff pairs. Keep all weeks of a key together. | Repair or exclude ambiguous links and count exclusions. Do not silently merge accounts. |
| Activity history available at decision time | Check event time, recording time, corrections, ordering, time zone and event type. Rebuild a cutoff without later records. | Delay or remove unreliable inputs. If historical availability is uncertain, qualify the analysis as retrospective. |
| Dated outcome history | Verify the meaning and time of the first activation. Check for earlier activations, including those before the extract starts. | A current status alone cannot establish event timing. A queue simulation is still possible, but early warning cannot be evaluated. |
| Observation coverage | Establish when outcome recording starts and ends, including interruptions. Check with the data owner whether inactivity affects ascertainment. | Treat an incomplete horizon as unknown. The last bet does not establish the end of observation. |

Require amounts, funding type, currency conversion, complete round outcomes and transaction sequence only where the chosen indicator needs them. For example, unordered deposits may support a total if the window and amounts are reliable. They cannot establish that a deposit followed a loss. If one method lacks an input, report the gap and define a common comparison population before scoring. Never give one method an easier queue by quietly dropping hard cases.

### ANTE reference implementation

The [Common v2 tables][common] connect accounts, sessions, session links, context events and gaming blocks. Join the [feature release][families] on its declared keys and keep the [separately controlled activation history][handoff] apart from model inputs. Use project membership to form the queue. Exclude project, account ID, native currency, calendar date, tenure, file names and outcome diagnostics from [predictors][inputs]. Preserve the distinction between an observed zero and a missing measurement.

Apply these [eligibility and label rules][protocol] at each Monday 00:00 UTC cutoff, denoted by `c`.

1. Require at least one session ending **strictly after** `c - 7 days` and **strictly before** `c - 1 hour`. A Sunday end at 23:00 UTC misses the boundary. The delay allows session closure. [Late corrections][limits] to payments, rounds or funding may still differ from what the operator knew.
2. Exclude accounts with a recorded activation at or before `c`. In retrospective evaluation, require at least seven days to the common data end. The [snapshot builder][assemble] keeps withheld labels separate. Apply the prior-activation exclusion before evaluating any held-out queue.
3. With complete follow-up, set `y_30 = 1` for a first activation in `(c, c + 30 days]`, otherwise set it to 0. With at least seven but fewer than 30 days of follow-up, the row can still compete for a place. Its label stays unknown **even if an activation is already visible**. Exclude it from fitting and measures requiring a known label. [Check the boundary logic][time].

ANTE assumes the activation register covers each account up to a common end date. Individual coverage remains unverified. A new operator should document outages and account-specific gaps before assigning negatives. If the register cannot support this assumption, report how many labels remain unknown and limit conclusions accordingly.

[goals]: https://github.com/ante-rg/ante-docs/blob/1aba421dbf4b1ffa7901f7a145a61d29597b42d2/project_plan.md#L9-L14
[proto]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md
[common]: https://github.com/ante-rg/data-preparation/blob/abc85b7584837428032683270fa7842ccec2aee1/docs/common_delivery.md#L26-L36
[families]: https://github.com/ante-rg/data-preparation/blob/abc85b7584837428032683270fa7842ccec2aee1/docs/ml_engineer_handoff.md#L34-L46
[handoff]: https://github.com/ante-rg/data-preparation/blob/abc85b7584837428032683270fa7842ccec2aee1/docs/ml_engineer_handoff.md#L13-L23
[inputs]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L86-L106
[protocol]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L41-L84
[limits]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/docs/prediction-protocol.md#L198-L208
[assemble]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L458-L496
[time]: https://github.com/ante-rg/ante-research/blob/5866bfbfbcfd072246e6eb3acceab7681d6c86ff/ante/snapshots.py#L189-L247
