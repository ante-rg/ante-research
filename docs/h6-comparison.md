# H6 Comparison: LightGBM vs. the Marker Rule

This document registers the confirmatory comparison for H6 ([#11][#11]) under the [prediction protocol](prediction-protocol.md) (section 9.1).

> [!NOTE]
> This comparison was published after both methods were scored on Validation, but before any Internal Test outcome was read. Its decision rule dates from an unpublished design fixed before any scoring.

## 1. Comparison

| Item       | Definition                                                                                  |
| ---------- | ------------------------------------------------------------------------------------------- |
| Challenger | LightGBM on F0+F1, as defined in its [method document](model-lightgbm.md)                   |
| Reference  | The marker rule, as defined in the [baselines document](baselines.md) (section 3)           |
| Endpoint   | A, early recall (protocol section 6)                                                        |
| Capacity   | 5%, with one queue per project and week (protocol section 5)                                |
| Statistic  | A of LightGBM minus A of the marker rule, with its paired 95% interval (protocol section 7) |
| Data       | Internal Test, evaluated once after the freeze (protocol section 9.2)                       |

## 2. Decision rule

| Result        | Condition                                                                                |
| ------------- | ---------------------------------------------------------------------------------------- |
| Supported     | All three conditions below hold                                                          |
| Not supported | The interval of the A difference is entirely below 0, whatever the other conditions show |
| Inconclusive  | Any other result, including a value needed for the decision being undefined              |

H6 is Supported only if:

1. **Better recall.** The interval of the A difference is entirely above 0.
2. **Same direction in 2026.** The A difference in the 2026-only window (protocol section 8.2) is also above 0. A difference of exactly 0 does not count. Only the point estimate is used, because the window has fewer cases.
3. **No stronger cohort recognition.** LightGBM's negative-control AUC (protocol section 8.1) is at most 0.05 above the marker rule's. Point estimates are compared, with a numerical tolerance of 1e-12.

Conditions 2 and 3 guard against a model that wins by recognizing how the sample was drawn, including through its history-length inputs (protocol section 4), rather than by recognizing imminent self-exclusion.

**Lead-time limit** (protocol section 7). If H6 is Supported, the B difference at 5% capacity limits the claim. If its paired interval is entirely above 0, the claim covers flags at least 7 days ahead. Otherwise, the result is reported as a win on late flags only. B never changes the result itself.

**Inconclusive** does not mean that the two methods are equivalent. The report states which conditions failed.

## 3. Power

Internal Test is expected to have about 55 catchable cases for A (95% range 43 to 68) and 32 for B (22 to 44), scaled from the Training catchable shares. The table gives the smallest difference in recall that is detected with 80% power at those central counts. It depends on discordance, the share of cases caught by exactly one of the two methods.

| Discordance | A (55 cases) |   B (32 cases) |
| ----------: | -----------: | -------------: |
|         10% |    10 points | Not detectable |
|         20% |    16 points |      19 points |
|         30% |    20 points |      25 points |
|         40% |    24 points |      29 points |

Power is computed exactly, as the multinomial probability of the paired case outcomes whose percentile bootstrap interval lies entirely above 0, while the evaluation uses BCa intervals. The figures cover condition 1 only, so the power to reach Supported can be lower. Smaller true differences will likely be inconclusive.

[#11]: <https://github.com/ante-rg/ante-research/issues/11>
