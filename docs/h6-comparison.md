# H6 Comparison: LightGBM vs. the Marker Rule

This document defines the test of H6 ([#11][#11]): does a gradient-boosted model flag players ahead of self-exclusion better than the rule-based score? It is an exploratory hypothesis test on Training (protocol section 9.1), under the [prediction protocol](prediction-protocol.md) and the [cross-validation design](cross-validation.md).

Like the tests of H1 to H5, it has an outcome rule fixed before the run, but its outcome is exploratory and makes no confirmatory claim.

> [!NOTE]
> H6 was first registered as a confirmatory comparison on Internal Test. It was moved to Training because Internal Test is reserved for the final evaluation of the selected method, and H6 doesn't depend on which method that is. The results of both methods on Validation, and of an earlier cross-validation on Training, were known when this change was made. [#11][#11] lists what changed and what those results were.

## 1. Comparison

| Item       | Definition                                                                                                                                                    |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Challenger | LightGBM on F0+F1 ([method document](model-lightgbm.md)), with the setting selected on Validation: 15 leaves, learning rate 0.03, and `min_child_samples` 100 |
| Reference  | The marker rule ([baselines document](baselines.md), section 3)                                                                                               |
| Endpoint   | A, early recall (protocol section 6)                                                                                                                          |
| Capacity   | 5%, with one queue per project and week (protocol section 5)                                                                                                  |
| Statistic  | A of LightGBM minus A of the marker rule, pooled over the fold seeds, with its 95% interval (cross-validation design, section 3)                              |
| Data       | Out-of-fold scores on Training                                                                                                                                |

LightGBM is refit within the folds. The number of trees comes from early stopping inside the fitting folds (cross-validation design, section 2), not from Validation. The setting itself comes from Validation, which slightly favors LightGBM (cross-validation design, section 2).

## 2. Decision rule

| Result        | Condition                                                                                |
| ------------- | ---------------------------------------------------------------------------------------- |
| Supported     | All three conditions below hold                                                          |
| Not supported | The interval of the A difference is entirely below 0, whatever the other conditions show |
| Inconclusive  | Any other result, including a value needed for the decision being undefined              |

H6 is Supported only if:

1. **Better recall.** The interval of the A difference is entirely above 0.
2. **Same direction in 2026.** The A difference in the 2026-only window (protocol section 8.2) is also above 0. A difference of 0 does not count. Only the point estimate is used, because the window has fewer cases.
3. **No stronger cohort recognition.** LightGBM's negative-control AUC (protocol section 8.1) is at most 0.05 above the marker rule's. Only point estimates are compared.

Conditions 2 and 3 guard against a model that wins by recognizing how the sample was drawn, including through its history-length inputs (protocol section 4), rather than by recognizing imminent self-exclusion. Both use a numerical tolerance of 1e-12, so that rounding cannot decide them.

**Lead-time limit.** If H6 is Supported, the B difference at 5% capacity limits the claim. If its interval is entirely above 0, the claim covers flags at least 7 days ahead. Otherwise, the result is reported as a win on late flags only. B never changes the result itself.

**Inconclusive** does not mean that the two methods are equivalent. The report states which conditions failed.

## 3. What the result decides

The result sets the Outcome of H6, labeled exploratory. It does not select the final model, and LightGBM stays a candidate whatever the result.

[#11]: <https://github.com/ante-rg/ante-research/issues/11>
