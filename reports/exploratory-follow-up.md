# Follow-up checks of the exploratory hypothesis tests (descriptive)

**Registration:** [docs/exploratory-hypothesis-follow-up.md](../docs/exploratory-hypothesis-follow-up.md). **Qualifies:** [exploratory-tests.md](exploratory-tests.md). Descriptive only: no p-values and no outcomes, and nothing here changes an outcome of the exploratory tests or selects a feature. Intervals are uncorrected.

## Provenance

- Snapshot: `data/processed/snapshots_train_r7d.parquet`, sha256 `ab086f69df8d5cb57dade1e69a61c3fdd38c03c3077f5bc1edf7cf68a636e220`. Tenure from the Training Common sessions.
- Registration sha256 `c465d45d5528f5bc4cad33a7647dc0028f306690f2a2ffe1a48a73033dd402b7`. Design doc sha256 `63d2f125f09da17213027467d575836b5370effce6659ae653786aa39d7c1763`.
- Code: ante-research HEAD `5b27198037ce7d6ebca764d376c29b096cc51fe7`. `ante/hypotheses.py` sha256 `3603688385ae5b6125047c1bb5c723bbc6fe49f5a4ed7ebf44ce05d0649b7934`, `ante/reports/hypotheses.py` sha256 `4cf97b9e42f4baf29c507a90d6f4152f47860cc4da9ffe4910cc143a05b2d54b`, `ante/reports/hypotheses_follow_up.py` sha256 `1f272312e2e7ab321f0c28e40fa5fa35a7c8409e0f761e2fca91288ff45b3788`.
- Bootstrap: 2,000 account resamples, seed 2026, the same resamples as the exploratory tests. Interval: two-sided 95% BCa. Evaluability minimum: 30 accounts per side.
- Packages: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyarrow 26.0.1. Run finished 2026-12-14T16:55:47 UTC.
- Full results: `reports/exploratory-follow-up.json`.

## Population

| Group | Rows | Accounts |
| --- | ---: | ---: |
| Case | 439 | 257 |
| Control | 31,574 | 6,209 |
| Cohort | 786 | 167 |
| Excluded | 2,477 | 1,858 |

## 4.1 Tenure

Tenure is the days from the account's first recorded Common session start to the cutoff (protocol section 8.2). Rows of each group, with the share of the group.

| Group | P10 | P25 | P50 | P75 | P90 | Tenure under 30 | Tenure 30 to 179 | Tenure 180 or more |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Case | 2 | 5 | 22 | 166 | 425 | 241 (54.9%) | 94 (21.4%) | 104 (23.7%) |
| Control | 4 | 13 | 80 | 301 | 622 | 11,636 (36.9%) | 8,546 (27.1%) | 11,392 (36.1%) |
| Cohort | 3 | 10 | 62 | 201 | 491 | 302 (38.4%) | 271 (34.5%) | 213 (27.1%) |

Each primary with week strata (as in the report) and with week x tenure-band strata.

| H | AUC, week | AUC, banded | AUC_coh, week | AUC_coh, banded | D, week | D, banded |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | 0.683 [0.650, 0.715] | 0.682 [0.650, 0.714] | 0.613 [0.562, 0.666] | 0.618 [0.574, 0.670] | 0.069 [0.019, 0.125] | 0.064 [0.012, 0.115] |
| H2 | 0.791 [0.758, 0.820] | 0.785 [0.751, 0.818] | 0.662 [0.609, 0.709] | 0.646 [0.595, 0.698] | 0.129 [0.079, 0.190] | 0.140 [0.083, 0.199] |
| H3 | 0.594 [0.552, 0.634] | 0.604 [0.564, 0.643] | 0.513 [0.470, 0.555] | 0.520 [0.482, 0.559] | 0.081 [0.038, 0.125] | 0.084 [0.036, 0.135] |
| H5 | 0.654 [0.608, 0.692] | 0.645 [0.587, 0.695] | 0.538 [0.492, 0.580] | 0.511 [0.461, 0.565] | 0.116 [0.061, 0.173] | 0.134 [0.063, 0.204] |

Case against control rows within each tenure band (week strata). Accounts: case / control accounts with a pair.

| H | AUC, under 30 | Accounts, under 30 | AUC, 30 to 179 | Accounts, 30 to 179 | AUC, 180 or more | Accounts, 180 or more |
| --- | --- | ---: | --- | ---: | --- | ---: |
| H1 | 0.678 [0.639, 0.717] | 149 / 2,909 | 0.704 [0.633, 0.781] | 50 / 947 | 0.677 [0.608, 0.760] | 46 / 1,084 |
| H2 | 0.801 [0.762, 0.840] | 158 / 5,233 | 0.766 [0.701, 0.826] | 57 / 2,134 | 0.765 [0.688, 0.844] | 58 / 2,406 |
| H3 | 0.622 [0.570, 0.671] | suppressed / 2,829 | 0.561 [0.484, 0.641] | suppressed / 817 | 0.577 [0.488, 0.672] | 46 / 951 |
| H5 | 0.685 [0.630, 0.739] | 158 / 5,233 | 0.559 [0.457, 0.655] | 57 / 2,134 | 0.614 [0.470, 0.724] | 58 / 2,406 |

## 4.2 Within-account change

The within-account AUC: the stratum is the account, and an account's later rows are compared with its own earlier rows. SE: case rows against cohort rows. Reference: never-SE accounts whose last eligible cutoff is on or before 2026-09-28, with pseudo-activation 7 days after it; rows in the 30 days before it against rows more than 90 days before it. Accounts: accounts with a pair. `D_within` = SE AUC - reference AUC.

| H | SE accounts | SE AUC [95% CI] | Reference accounts | Reference AUC [95% CI] | D_within [95% CI] |
| --- | ---: | --- | ---: | --- | --- |
| H1 | 58 | 0.469 [0.379, 0.567] | 686 | 0.465 [0.430, 0.501] | 0.003 [-0.089, 0.108] |
| H2 | 80 | 0.495 [0.416, 0.588] | 2,353 | 0.406 [0.388, 0.432] | 0.090 [0.007, 0.182] |
| H3 | 58 | 0.370 [0.228, 0.485] | 593 | 0.413 [0.353, 0.467] | -0.043 [-0.189, 0.091] |
| H5 | 80 | 0.498 [0.392, 0.587] | 2,353 | 0.414 [0.382, 0.443] | 0.084 [-0.025, 0.178] |

## 4.3 Overlap among the primaries

Spearman correlations, pairwise complete, on each primary's compared rows. Point estimates without intervals: rows of one account are not independent.

| Pair | Control rows | Case rows |
| --- | ---: | ---: |
| H1 ~ H2 | +0.65 (14,027 rows) | +0.89 (378 rows) |
| H1 ~ H3 | +0.29 (12,945 rows) | +0.26 (373 rows) |
| H1 ~ H5 | +0.37 (14,027 rows) | +0.40 (378 rows) |
| H2 ~ H3 | +0.35 (12,951 rows) | - (suppressed rows) |
| H2 ~ H5 | +0.42 (31,574 rows) | +0.45 (439 rows) |
| H3 ~ H5 | +0.34 (12,951 rows) | - (suppressed rows) |

Participation: rows with `feat__f0__deposit_count__mean_7d` > 0 (deposit), with `feat__f1__REAL_loss_runs__mean_7d` > 0 (real-money losing run), and with both, within each group. AUC and AUC_coh are the within-week AUCs of the 0/1 indicator (case or cohort rows against control rows).

| Indicator | Case rows | Control rows | Cohort rows | AUC [95% CI] | AUC_coh [95% CI] |
| --- | ---: | ---: | ---: | --- | --- |
| Deposit | 341 (77.7%) | 9,065 (28.7%) | 476 (60.6%) | 0.764 [0.734, 0.791] | 0.641 [0.591, 0.685] |
| Real-money losing run | 378 (86.1%) | 14,027 (44.4%) | 570 (72.5%) | 0.734 [0.706, 0.755] | 0.627 [0.587, 0.666] |
| Both | suppressed | 9,030 (28.6%) | 476 (60.6%) | 0.764 [0.734, 0.791] | 0.642 [0.592, 0.686] |

## 4.4 Restricted and adjusted comparisons

Accounts: case (or cohort) / control accounts with a pair. 4.4.3 compares `REAL_loss_deposit_links` / `deposit_count` (7-day means over the same sessions). 4.4.4 quintile edges of `feat__f0__REAL_rounds__mean_7d` on control rows: 26, 99, 216, 469.

| Check | H | Rows or strata | Accounts | AUC [95% CI] | Cohort accounts | AUC_coh [95% CI] | D [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4.4.1 | H1 | deposit and real-money losing run | 215 / 2,974 | 0.651 [0.616, 0.685] | suppressed / 2,763 | 0.600 [0.544, 0.654] | 0.051 [-0.001, 0.109] |
| 4.4.1 | H2 | deposit and real-money losing run | 215 / 2,974 | 0.656 [0.619, 0.690] | suppressed / 2,763 | 0.635 [0.592, 0.679] | 0.021 [-0.029, 0.070] |
| 4.4.1 | H3 | deposit and real-money losing run | 215 / suppressed | 0.558 [0.511, 0.606] | suppressed / 2,763 | 0.457 [0.401, 0.513] | 0.100 [0.043, 0.158] |
| 4.4.1 | H5 | deposit and real-money losing run | 215 / 2,974 | 0.578 [0.525, 0.625] | suppressed / 2,763 | 0.464 [0.406, 0.513] | 0.114 [0.048, 0.174] |
| 4.4.2 | H2 | deposit | 215 / 2,981 | 0.656 [0.619, 0.690] | suppressed / 2,772 | 0.635 [0.592, 0.679] | 0.021 [-0.029, 0.070] |
| 4.4.3 | H1 | links per deposit; deposit and real-money losing run | 215 / 2,974 | 0.644 [0.609, 0.677] | suppressed / 2,763 | 0.593 [0.539, 0.644] | 0.051 [0.001, 0.106] |
| 4.4.4 | H3 | week x real-money rounds quintile | suppressed / 2,800 | 0.561 [0.510, 0.608] | 151 / 2,704 | 0.499 [0.437, 0.560] | 0.062 [0.003, 0.120] |
| 4.4.5 | H5 | week x sessions | suppressed / 5,964 | 0.525 [0.463, 0.581] | suppressed / 4,695 | 0.506 [0.449, 0.561] | 0.019 [-0.055, 0.098] |

## Readings (registration section 5, applied mechanically)

Descriptive. No reading changes an outcome of the exploratory tests.

- **4.1, H1.** The banded D interval lies above 0: tenure does not explain the cohort check.
- **4.1, H2.** The banded D interval lies above 0: tenure does not explain the cohort check.
- **4.1, H3.** The banded D interval lies above 0: tenure does not explain the cohort check.
- **4.1, H5.** The banded D interval lies above 0: tenure does not explain the cohort check.
- **4.2, H1.** No evidence of change within a player beyond what the reference shows (D_within interval contains 0).
- **4.2, H2.** The absence of the usual decline, not a rise (SE AUC interval contains 0.5, D_within interval above 0).
- **4.2, H3.** A fall before self-exclusion (SE AUC interval below 0.5). No evidence of change within a player beyond what the reference shows (D_within interval contains 0).
- **4.2, H5.** No evidence of change within a player beyond what the reference shows (D_within interval contains 0).
- **4.4.1, H1.** The Supported outcome is read as mainly a difference in whether a player deposits and plays with real money (D interval contains 0).
- **4.4.1, H2.** The Supported outcome is read as mainly a difference in whether a player deposits and plays with real money (D interval contains 0).
- **4.4.1, H3.** The difference is not only a matter of whether a player deposits and plays with real money (D interval above 0).
- **4.4.1, H5.** The difference is not only a matter of whether a player deposits and plays with real money (D interval above 0).
- **4.4.2, H2.** The Supported outcome is read as mainly a difference in whether a player deposits (D interval contains 0).
- **4.4.3, H1.** The difference is not only a matter of how many deposits a player makes (D interval above 0).
- **4.4.4, H3.** The difference is not only a matter of real-money rounds per session (D interval above 0).
- **4.4.5, H5.** The Supported outcome is read as mainly a difference in the number of sessions (D interval contains 0).

## Method notes

- Ties count one half, and every pair has equal weight, so accounts with more rows weigh more.
- Within-account comparisons publish no stratum count, because their strata are accounts.
- `<5` marks a cell of 1 to 4 accounts; `suppressed` a larger cell hidden so that a small one cannot be derived.
- No published cell covers fewer than 5 accounts, and neither does a complement or the difference between two nested published counts (checked before writing).
