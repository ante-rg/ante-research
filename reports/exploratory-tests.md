# Exploratory hypothesis tests on Training (H1, H2, H3, H5)

**Design:** [docs/exploratory-hypothesis-tests.md](../docs/exploratory-hypothesis-tests.md).

## Provenance

- Snapshot: `data/processed/snapshots_train_r7d.parquet`, sha256 `ab086f69df8d5cb57dade1e69a61c3fdd38c03c3077f5bc1edf7cf68a636e220`. Sidecar provenance is copied in full into the JSON results (snapshots.py sha256 `00ab30ddc3ee9b74eb220fd29b8b5b409dd23e2b1fc5b32cc65a2643b5ed028f`).
- Design doc sha256 `63d2f125f09da17213027467d575836b5370effce6659ae653786aa39d7c1763`. `docs/exploratory-hypothesis-tests-feature-sets.json` sha256 `109ef5d9a9b2266fc04e19ffd33c955226cf4d1ba3e2af1dc89c79eb6d0b8e5d`.
- Code: ante-research HEAD `847a606a62cebc6d0815ad1b15f173d0150280f6`. `ante/hypotheses.py` sha256 `3603688385ae5b6125047c1bb5c723bbc6fe49f5a4ed7ebf44ce05d0649b7934`, `ante/reports/hypotheses.py` sha256 `4cf97b9e42f4baf29c507a90d6f4152f47860cc4da9ffe4910cc143a05b2d54b`.
- Bootstrap: 2,000 account resamples, seed 2026; numpy.random.default_rng(seed); per resample Generator.integers(0, n_se, n_se) then Generator.integers(0, n_never, n_never), accounts sorted by player_id. Same resamples for every column and statistic.
- Stratum: cutoff week (pooled weekly queue, protocol section 5); net_id is null on every row. Interval: two-sided 95% BCa, numpy.quantile linear. Evaluability minimum: 30 accounts per group.
- Packages: python 3.12.3, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyarrow 26.0.1. Run finished 2026-12-14T16:48:14 UTC.
- Full results: `reports/exploratory-tests.json`.

## Population

| Group | Rows | Accounts |
| --- | ---: | ---: |
| Case | 439 | 257 |
| Control | 31,574 | 6,209 |
| Cohort | 786 | 167 |
| Excluded | 2,477 | 1,858 |

SE accounts: 360. Never-SE accounts: 6,276. Training rows: 35,276 in 249 cutoff weeks (114 weeks have a case row). Case and cohort rows are disjoint.

## Primary results

AUC is the within-week AUC of case rows against control rows; `AUC - 0.5` is the effect size. `p` and `p_opp` are one-sided BCa-inverted p-values for AUC > 0.5 and AUC < 0.5; Holm is over m = 4.

| H | Primary column | AUC [95% CI] | AUC - 0.5 [95% CI] | p | Holm p | p_opp | Holm p_opp |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| H1 | `feat__f1__REAL_loss_deposit_links__mean_7d` | 0.683 [0.650, 0.715] | 0.183 [0.150, 0.215] | 0.0005 | 0.0020 | 1.0000 | 1.0000 |
| H2 | `feat__f0__deposit_count__mean_7d` | 0.791 [0.758, 0.820] | 0.291 [0.258, 0.320] | 0.0006 | 0.0020 | 1.0000 | 1.0000 |
| H3 | `feat__f0__REAL_stake_cv__mean_7d` | 0.594 [0.552, 0.634] | 0.094 [0.052, 0.134] | 0.0007 | 0.0020 | 1.0000 | 1.0000 |
| H5 | `feat__act__n_rounds_7d` | 0.654 [0.608, 0.692] | 0.154 [0.108, 0.192] | 0.0010 | 0.0020 | 1.0000 | 1.0000 |

### Contributing weeks, pairs, and accounts

| H | Comparison | Weeks | Pairs | Case or cohort accounts | Control accounts | Evaluable |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| H1 | case vs control | 108 | 48,361 | 232 | 4,185 | yes |
| H1 | cohort vs control | 173 | 51,764 | 151 | 3,769 | yes |
| H2 | case vs control | 114 | 151,637 | 257 | 6,182 | yes |
| H2 | cohort vs control | 178 | 178,869 | 167 | 4,975 | yes |
| H3 | case vs control | 108 | 43,576 | suppressed | 3,990 | yes |
| H3 | cohort vs control | 173 | 46,012 | 151 | 3,668 | yes |
| H5 | case vs control | 114 | 151,637 | 257 | 6,182 | yes |
| H5 | cohort vs control | 178 | 178,869 | 167 | 4,975 | yes |

### Cohort check

`AUC_coh` compares cohort rows (SE accounts, more than 90 days before activation) with the same control rows. `D = AUC - AUC_coh`; `p_D` is one-sided for D > 0. Reading note (design section 4.4): cohort rows come from accounts with more than 90 days of history before activation, so they tend to have longer tenure than case rows, and D is partly confounded by tenure (protocol section 4, history length).

| H | AUC_coh [95% CI] | D [95% CI] | D one-sided 95% lower bound | p_D |
| --- | --- | --- | ---: | ---: |
| H1 | 0.613 [0.562, 0.666] | 0.069 [0.019, 0.125] | 0.026 | 0.0042 |
| H2 | 0.662 [0.609, 0.709] | 0.129 [0.079, 0.190] | 0.087 | 0.0002 |
| H3 | 0.513 [0.470, 0.555] | 0.081 [0.038, 0.125] | 0.045 | 0.0004 |
| H5 | 0.538 [0.492, 0.580] | 0.116 [0.061, 0.173] | 0.070 | 0.0004 |

### Defined shares and evaluability

Rows (accounts) on which the primary is defined, within each group, with the share of the group. Defined means non-null; for H1, also `feat__f1__REAL_loss_runs__mean_7d` > 0. The evaluability AUC is the within-week AUC of the 0/1 indicator 'defined' between all case rows and all control rows (0.5 + half the difference in defined share).

| H | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts | Evaluability AUC [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| H1 | 378 (86.1%) | 232 (90.3%) | 14,027 (44.4%) | 4,493 (72.4%) | 570 (72.5%) | 151 (90.4%) | 0.734 [0.706, 0.755] |
| H2 | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) | 0.500 [0.500, 0.500] |
| H3 | 374 (85.2%) | suppressed | 12,951 (41.0%) | 4,345 (70.0%) | 551 (70.1%) | 151 (90.4%) | 0.747 [0.718, 0.770] |
| H5 | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) | 0.500 [0.500, 0.500] |

### Outcomes (rule of design section 5, applied mechanically)

| H | Primary evaluable | Holm p <= 0.05 | Cohort check evaluable | p_D <= 0.05 | Holm p_opp <= 0.05 | Outcome | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | yes | yes | yes | yes | no | Supported (exploratory) | all four conditions hold |
| H2 | yes | yes | yes | yes | no | Supported (exploratory) | all four conditions hold |
| H3 (variability) | yes | yes | yes | yes | no | Supported (exploratory) | all four conditions hold |
| H5 | yes | yes | yes | yes | no | Supported (exploratory) | all four conditions hold |

H2's outcome refers to deposit count per session, and H3's to stake variability. An Inconclusive result whose interval contains 0.5 does not show that there is no effect.

### Reading the outcomes

The outcomes above follow the design's rule, and nothing in this section changes them. It states what the rule can and cannot establish.

- **Between players, not within a player.** A Supported outcome shows that case rows differ from control rows of the same week, and by more than cohort rows do. It does not show that a player's own behavior rises before self-exclusion, which is what the hypotheses state. `D` compares partly different accounts. Of the 257 case accounts, 80 also have cohort rows; the other 177 have no eligible row more than 90 days before their first activation and enter only the case side. A positive `D` can therefore come from players who self-exclude soon after they start being more intense from the start, as well as from a rise before self-exclusion.
- **One factor, four outcomes.** Deposits per session (H2), deposits during a losing run (H1), stake variability (H3), and rounds (H5) all grow with how much a player plays and deposits real money, so the four outcomes may largely reflect one difference in real-money engagement rather than four separate behaviors. Holm controls the family-wise error however the tests are correlated, but it does not make the four outcomes independent evidence.
- **Conditional primaries.** H1 and H3 are compared only among rows with real-money play (for H1, a real-money losing run): H1 (86% of case rows and 44% of control rows; evaluability AUC 0.734 [0.706, 0.755]); H3 (85% of case rows and 41% of control rows; evaluability AUC 0.747 [0.718, 0.770]). Their outcomes describe players who play with real money. Whether a row plays with real money at all is itself a large part of how case rows differ from control rows, and it is not part of either outcome.
- **Tenure and project.** Self-exclusion tends to come early in an account's life, and play and deposits fall with tenure among never-SE accounts (training cohort report, section 6), so case rows are compared with older control rows. `net_id` is null, so project is not controlled; the cohort check removes project effects only to the extent that case and cohort accounts share a project mix.

[docs/exploratory-hypothesis-follow-up.md](../docs/exploratory-hypothesis-follow-up.md) registers descriptive checks of each point: within-account change, tenure-banded strata, overlap between the primaries, and comparisons restricted to real-money players. Those checks have no outcomes and change nothing here.

## Secondary columns (exploratory, no p-values, no outcomes)

Uncorrected 95% BCa intervals. 'Expected' is the direction the hypothesis predicts in case rows; AUC above 0.5 means case rows tend to be higher. `D` and `AUC_coh` are shown when both comparisons are evaluable.

### H1

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__f1__REAL_loss_deposit_links__mean_7d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.704 [0.672, 0.738] | 0.602 [0.568, 0.645] | 0.102 [0.057, 0.146] | 0.500 [0.500, 0.500] |
| `feat__f1__REAL_loss_deposit_links__max_7d` | `feat__f1__REAL_loss_runs__mean_7d` > 0 | Higher | 108 | 48,361 | 232 | 4,185 | 0.688 [0.655, 0.721] | 0.614 [0.562, 0.670] | 0.074 [0.022, 0.132] | 0.734 [0.706, 0.755] |
| `feat__f1__REAL_loss_deposit_links__mean_30d` | `feat__f1__REAL_loss_runs__mean_30d` > 0 | Higher | 111 | 62,661 | suppressed | 4,238 | 0.733 [0.697, 0.771] | 0.649 [0.582, 0.705] | 0.084 [0.027, 0.153] | 0.725 [0.700, 0.743] |
| `feat__f1__BONUS_loss_deposit_links__mean_7d` | `feat__f1__BONUS_loss_runs__mean_7d` > 0 | Higher | 84 | 67,111 | 149 | 5,672 | 0.592 [0.564, 0.627] | 0.539 [0.515, 0.580] | 0.053 [0.007, 0.095] | 0.360 [0.326, 0.394] |
| `feat__f1__REAL_mean_loss_to_deposit_seconds__mean_7d` | non-null | Lower | 86 | 5,783 | 153 | 1,178 | 0.506 [0.448, 0.567] | 0.496 [0.434, 0.575] | 0.010 [-0.087, 0.096] | 0.703 [0.672, 0.736] |

Defined shares:

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__f1__REAL_loss_deposit_links__mean_7d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f1__REAL_loss_deposit_links__max_7d` | 378 (86.1%) | 232 (90.3%) | 14,027 (44.4%) | 4,493 (72.4%) | 570 (72.5%) | 151 (90.4%) |
| `feat__f1__REAL_loss_deposit_links__mean_30d` | 401 (91.3%) | suppressed | 16,779 (53.1%) | suppressed | 614 (78.1%) | 151 (90.4%) |
| `feat__f1__BONUS_loss_deposit_links__mean_7d` | 212 (48.3%) | 149 (58.0%) | 24,142 (76.5%) | 5,746 (92.5%) | 403 (51.3%) | 123 (73.7%) |
| `feat__f1__REAL_mean_loss_to_deposit_seconds__mean_7d` | 209 (47.6%) | 153 (59.5%) | 2,958 (9.4%) | 1,586 (25.5%) | 243 (30.9%) | 98 (58.7%) |

#### H1, history-conditioned

A `chg` value exists only on rows with enough earlier history (longer tenure). Not compared with the full-row results, and never read as support for a hypothesis (protocol section 4, history length).

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__f1__REAL_loss_deposit_links__chg_7d` | non-null | Higher | 73 | 29,407 | 96 | 2,587 | 0.629 [0.580, 0.682] | 0.550 [0.510, 0.632] | 0.079 [0.012, 0.137] | 0.563 [0.523, 0.608] |

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__f1__REAL_loss_deposit_links__chg_7d` | 200 (45.6%) | 96 (37.4%) | 14,793 (46.9%) | 2,643 (42.6%) | 369 (46.9%) | 65 (38.9%) |

### H2

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__act__deposit_eur_7d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.803 [0.771, 0.834] | 0.663 [0.610, 0.713] | 0.140 [0.089, 0.203] | 0.500 [0.500, 0.500] |
| `feat__f0__deposit_amount_eur__mean_7d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.795 [0.764, 0.825] | 0.664 [0.611, 0.710] | 0.131 [0.081, 0.192] | 0.500 [0.500, 0.500] |
| `feat__act__deposit_eur_30d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.846 [0.814, 0.875] | 0.694 [0.632, 0.750] | 0.152 [0.098, 0.220] | 0.500 [0.500, 0.500] |
| `feat__f0__deposit_count__max_7d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.793 [0.761, 0.822] | 0.658 [0.605, 0.704] | 0.135 [0.085, 0.196] | 0.500 [0.500, 0.500] |
| `feat__f0__deposit_count__mean_30d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.828 [0.795, 0.857] | 0.694 [0.632, 0.746] | 0.134 [0.084, 0.203] | 0.500 [0.500, 0.500] |
| `feat__f0__mean_deposit_gap_seconds__mean_7d` | non-null | Lower | 87 | 5,677 | 156 | 1,162 | 0.506 [0.442, 0.567] | 0.418 [0.358, 0.485] | 0.088 [0.001, 0.169] | 0.708 [0.675, 0.739] |

Defined shares:

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__act__deposit_eur_7d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f0__deposit_amount_eur__mean_7d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__act__deposit_eur_30d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f0__deposit_count__max_7d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f0__deposit_count__mean_30d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f0__mean_deposit_gap_seconds__mean_7d` | 213 (48.5%) | 156 (60.7%) | 2,904 (9.2%) | 1,592 (25.6%) | 243 (30.9%) | 98 (58.7%) |

#### H2, history-conditioned

A `chg` value exists only on rows with enough earlier history (longer tenure). Not compared with the full-row results, and never read as support for a hypothesis (protocol section 4, history length).

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__f0__deposit_count__chg_7d` | non-null | Higher | 73 | 29,407 | 96 | 2,587 | 0.570 [0.516, 0.625] | 0.510 [0.466, 0.581] | 0.059 [-0.012, 0.130] | 0.563 [0.523, 0.608] |

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__f0__deposit_count__chg_7d` | 200 (45.6%) | 96 (37.4%) | 14,793 (46.9%) | 2,643 (42.6%) | 369 (46.9%) | 65 (38.9%) |

### H3

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__f0__REAL_mean_stake_eur__mean_7d` | non-null | Higher | 108 | 49,040 | 232 | 4,198 | 0.710 [0.676, 0.742] | 0.707 [0.662, 0.756] | 0.003 [-0.043, 0.051] | 0.735 [0.707, 0.757] |
| `feat__f0__REAL_median_stake_eur__mean_7d` | non-null | Higher | 108 | 49,040 | 232 | 4,198 | 0.700 [0.665, 0.732] | 0.720 [0.674, 0.770] | -0.020 [-0.070, 0.027] | 0.735 [0.707, 0.757] |
| `feat__f0__REAL_max_stake_eur__max_7d` | non-null | Higher | 108 | 49,040 | 232 | 4,198 | 0.701 [0.665, 0.736] | 0.655 [0.615, 0.698] | 0.045 [0.006, 0.090] | 0.735 [0.707, 0.757] |
| `feat__f0__REAL_std_stake_sample_eur__mean_7d` | non-null | Higher | 108 | 43,576 | suppressed | 3,990 | 0.673 [0.632, 0.713] | 0.615 [0.565, 0.670] | 0.058 [0.008, 0.111] | 0.747 [0.718, 0.770] |
| `feat__f0__BONUS_stake_cv__mean_7d` | non-null | Higher | 84 | 64,232 | suppressed | 5,660 | 0.482 [0.437, 0.533] | 0.467 [0.416, 0.525] | 0.015 [-0.054, 0.082] | 0.356 [0.320, 0.389] |
| `feat__f1__REAL_game_adjacent_same_game_change_fraction__mean_7d` | non-null | Higher | 108 | 43,232 | suppressed | 3,983 | 0.607 [0.564, 0.652] | 0.576 [0.522, 0.656] | 0.031 [-0.038, 0.089] | 0.745 [0.717, 0.767] |

Defined shares:

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__f0__REAL_mean_stake_eur__mean_7d` | suppressed | 232 (90.3%) | 14,114 (44.7%) | 4,500 (72.5%) | suppressed | 151 (90.4%) |
| `feat__f0__REAL_median_stake_eur__mean_7d` | suppressed | 232 (90.3%) | 14,114 (44.7%) | 4,500 (72.5%) | suppressed | 151 (90.4%) |
| `feat__f0__REAL_max_stake_eur__max_7d` | suppressed | 232 (90.3%) | 14,114 (44.7%) | 4,500 (72.5%) | suppressed | 151 (90.4%) |
| `feat__f0__REAL_std_stake_sample_eur__mean_7d` | 374 (85.2%) | suppressed | 12,951 (41.0%) | 4,345 (70.0%) | 551 (70.1%) | 151 (90.4%) |
| `feat__f0__BONUS_stake_cv__mean_7d` | 208 (47.4%) | suppressed | 23,868 (75.6%) | 5,740 (92.4%) | suppressed | suppressed |
| `feat__f1__REAL_game_adjacent_same_game_change_fraction__mean_7d` | suppressed | suppressed | 12,904 (40.9%) | 4,339 (69.9%) | suppressed | 151 (90.4%) |

#### H3, history-conditioned

A `chg` value exists only on rows with enough earlier history (longer tenure). Not compared with the full-row results, and never read as support for a hypothesis (protocol section 4, history length).

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__f0__REAL_mean_stake_eur__chg_7d` | non-null | Higher | 61 | 6,021 | 68 | 934 | 0.527 [0.465, 0.585] | 0.531 [0.468, 0.609] | -0.004 [-0.096, 0.090] | 0.634 [0.595, 0.677] |
| `feat__f0__REAL_stake_cv__chg_7d` | non-null | Higher | 60 | 4,952 | suppressed | 809 | 0.453 [0.402, 0.507] | 0.542 [0.491, 0.595] | -0.089 [-0.156, -0.023] | 0.637 [0.598, 0.678] |

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__f0__REAL_mean_stake_eur__chg_7d` | 150 (34.2%) | 68 (26.5%) | 4,973 (15.8%) | 1,155 (18.6%) | 247 (31.4%) | 42 (25.1%) |
| `feat__f0__REAL_stake_cv__chg_7d` | 145 (33.0%) | suppressed | 4,330 (13.7%) | 1,017 (16.4%) | 230 (29.3%) | suppressed |

### H5

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__act__n_sessions_7d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.692 [0.661, 0.726] | 0.569 [0.533, 0.618] | 0.123 [0.072, 0.169] | 0.500 [0.500, 0.500] |
| `feat__act__n_rounds_30d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.725 [0.677, 0.763] | 0.575 [0.519, 0.630] | 0.151 [0.087, 0.214] | 0.500 [0.500, 0.500] |
| `feat__f0__REAL_rounds__mean_7d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.774 [0.744, 0.802] | 0.639 [0.598, 0.677] | 0.136 [0.091, 0.186] | 0.500 [0.500, 0.500] |
| `feat__f0__session_duration_seconds__mean_7d` | non-null | Higher | 114 | 151,637 | 257 | 6,182 | 0.671 [0.636, 0.701] | 0.559 [0.524, 0.593] | 0.111 [0.065, 0.159] | 0.500 [0.500, 0.500] |
| `feat__f0__REAL_rounds_per_minute__mean_7d` | non-null | Higher | 114 | 144,663 | suppressed | 6,176 | 0.744 [0.712, 0.768] | 0.628 [0.582, 0.678] | 0.116 [0.066, 0.167] | 0.499 [0.483, 0.506] |

Defined shares:

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__act__n_sessions_7d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__act__n_rounds_30d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f0__REAL_rounds__mean_7d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f0__session_duration_seconds__mean_7d` | 439 (100.0%) | 257 (100.0%) | 31,574 (100.0%) | 6,209 (100.0%) | 786 (100.0%) | 167 (100.0%) |
| `feat__f0__REAL_rounds_per_minute__mean_7d` | 432 (98.4%) | suppressed | 30,851 (97.7%) | suppressed | 771 (98.1%) | suppressed |

#### H5, history-conditioned

A `chg` value exists only on rows with enough earlier history (longer tenure). Not compared with the full-row results, and never read as support for a hypothesis (protocol section 4, history length).

| Column | Compared among | Expected | Weeks | Pairs | Case acc. | Control acc. | AUC [95% CI] | AUC_coh [95% CI] | D [95% CI] | Evaluability AUC [95% CI] |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `feat__f0__REAL_rounds__chg_7d` | non-null | Higher | 73 | 29,407 | 96 | 2,587 | 0.534 [0.466, 0.593] | 0.491 [0.428, 0.546] | 0.043 [-0.043, 0.120] | 0.563 [0.523, 0.608] |

| Column | case rows | case accounts | control rows | control accounts | cohort rows | cohort accounts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `feat__f0__REAL_rounds__chg_7d` | 200 (45.6%) | 96 (37.4%) | 14,793 (46.9%) | 2,643 (42.6%) | 369 (46.9%) | 65 (38.9%) |

## Method notes

- A primary that is not evaluable enters Holm with p = 1. Secondaries are not corrected.
- BCa: `z0` from the share of resamples below (half of those equal to) the estimate; acceleration from the exact leave-one-account-out jackknife over all 6,636 accounts (`(S - s_i) / (P - p_i)`; for D both terms are recomputed). If `z0` is not finite, the percentile interval and percentile p-values are used and flagged '(percentile)'.
- p-values: `q = (#{AUC* <= 0.5} + 1) / (B + 1)`, inverted through the BCa map (design appendix A). If every resample lies on the null side (`q = 1`), p = q = 1.
- `<5` marks a cell of 1 to 4 accounts; `suppressed` marks a larger cell hidden so that a small one cannot be derived from a published total or from a published count it is nested in or contains.
- No published cell covers fewer than 5 accounts, and neither does the complement of a cell within a published total or the difference between two nested published counts (checked before writing).

## Notes

Mechanical observations, listed without interpretation:

- H1 primary `feat__f1__REAL_loss_deposit_links__mean_7d`: evaluability differs; the within-week defined share is 46.8 points higher in case rows than in control rows (evaluability AUC 0.734, 95% CI 0.706 to 0.755).
- H3 primary `feat__f0__REAL_stake_cv__mean_7d`: evaluability differs; the within-week defined share is 49.4 points higher in case rows than in control rows (evaluability AUC 0.747, 95% CI 0.718 to 0.770).
- H1 secondary `feat__f1__REAL_loss_deposit_links__max_7d` (conditional): evaluability differs; the within-week defined share is 46.8 points higher in case rows than in control rows (evaluability AUC 0.734, 95% CI 0.706 to 0.755).
- H1 secondary `feat__f1__REAL_loss_deposit_links__mean_30d` (conditional): evaluability differs; the within-week defined share is 44.9 points higher in case rows than in control rows (evaluability AUC 0.725, 95% CI 0.700 to 0.743).
- H1 secondary `feat__f1__BONUS_loss_deposit_links__mean_7d` (conditional): evaluability differs; the within-week defined share is 27.9 points lower in case rows than in control rows (evaluability AUC 0.360, 95% CI 0.326 to 0.394).
- H1 secondary `feat__f1__REAL_mean_loss_to_deposit_seconds__mean_7d`: evaluability differs; the within-week defined share is 40.7 points higher in case rows than in control rows (evaluability AUC 0.703, 95% CI 0.672 to 0.736).
- H1 secondary `feat__f1__REAL_loss_deposit_links__chg_7d`: evaluability differs; the within-week defined share is 12.6 points higher in case rows than in control rows (evaluability AUC 0.563, 95% CI 0.523 to 0.608).
- H2 secondary `feat__f0__mean_deposit_gap_seconds__mean_7d`: evaluability differs; the within-week defined share is 41.5 points higher in case rows than in control rows (evaluability AUC 0.708, 95% CI 0.675 to 0.739).
- H2 secondary `feat__f0__deposit_count__chg_7d`: evaluability differs; the within-week defined share is 12.6 points higher in case rows than in control rows (evaluability AUC 0.563, 95% CI 0.523 to 0.608).
- H3 secondary `feat__f0__REAL_mean_stake_eur__mean_7d`: evaluability differs; the within-week defined share is 47.0 points higher in case rows than in control rows (evaluability AUC 0.735, 95% CI 0.707 to 0.757).
- H3 secondary `feat__f0__REAL_median_stake_eur__mean_7d`: evaluability differs; the within-week defined share is 47.0 points higher in case rows than in control rows (evaluability AUC 0.735, 95% CI 0.707 to 0.757).
- H3 secondary `feat__f0__REAL_max_stake_eur__max_7d`: evaluability differs; the within-week defined share is 47.0 points higher in case rows than in control rows (evaluability AUC 0.735, 95% CI 0.707 to 0.757).
- H3 secondary `feat__f0__REAL_std_stake_sample_eur__mean_7d`: evaluability differs; the within-week defined share is 49.4 points higher in case rows than in control rows (evaluability AUC 0.747, 95% CI 0.718 to 0.770).
- H3 secondary `feat__f0__BONUS_stake_cv__mean_7d`: evaluability differs; the within-week defined share is 28.9 points lower in case rows than in control rows (evaluability AUC 0.356, 95% CI 0.320 to 0.389).
- H3 secondary `feat__f1__REAL_game_adjacent_same_game_change_fraction__mean_7d`: evaluability differs; the within-week defined share is 48.9 points higher in case rows than in control rows (evaluability AUC 0.745, 95% CI 0.717 to 0.767).
- H3 secondary `feat__f0__REAL_mean_stake_eur__chg_7d`: evaluability differs; the within-week defined share is 26.8 points higher in case rows than in control rows (evaluability AUC 0.634, 95% CI 0.595 to 0.677).
- H3 secondary `feat__f0__REAL_stake_cv__chg_7d`: evaluability differs; the within-week defined share is 27.3 points higher in case rows than in control rows (evaluability AUC 0.637, 95% CI 0.598 to 0.678).
- H3 secondary `feat__f0__REAL_stake_cv__chg_7d`: the 95% interval of D (-0.156 to -0.023) lies entirely below 0 (AUC_coh 0.542 above AUC 0.453).
- H5 secondary `feat__f0__REAL_rounds__chg_7d`: evaluability differs; the within-week defined share is 12.6 points higher in case rows than in control rows (evaluability AUC 0.563, 95% CI 0.523 to 0.608).
