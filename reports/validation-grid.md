# Validation grid: logistic regression and LightGBM on F0+F1

**Status:** generated 2026-12-15 by `ante/modeling/train.py` (run `core-20261215T013113Z`). Validation selects only what the registration documents say it selects: the setting within each family. Section 4 is descriptive. Internal Test was scored label-free and is not evaluated here.

- **Registration:** [`docs/model-logistic-regression.md`](../docs/model-logistic-regression.md) (sha256 `39adcbf2...e940`), [`docs/model-lightgbm.md`](../docs/model-lightgbm.md) (sha256 `c2624a84...e019`).
- **Outputs:** `models/core-20261215T013113Z/` (models, kept columns, `config.json`, scores, and `manifest.json` with the SHA-256 of every file; mode 700 and 600), and `data/processed/validation_grid.json` (mode 600).
- **Snapshots (sha256):** train `ab086f69...e220`, validation `9b3c754c...c27c`, internal_test `4009a295...5745`.
- **Manifest sha256:** `faf98e93...b9f8`.
- **Queues:** one queue per project and week (project mapping `player_project_map.csv`, sha256 `e41562bc...4d34`), bootstrap resamples stratified by project and SE status. **Bootstrap:** 2,000 account resamples, seed 2026, 95% BCa.

## 1. Setup

- **Fit rows:** 33,068 Training rows with complete 30-day follow-up (439 positive), label `y_30`, unweighted.
- **Inputs:** the 3,592 registered `feat__` columns passed the column guard (the registered list and forbidden-name patterns, protocol section 4).
- **Column pruning, fit on the fit rows:** 167 all-null, 197 constant (null counted as a value), and 975 exact duplicates of an earlier column dropped; **2,253 kept** (list sha256 `37781000...a308`).
- **Early stopping (LightGBM):** log loss on the 6,963 Validation rows with a 30-day label, patience 100, up to 2,000 trees. Seeds 11, 22, 33, `deterministic=True`, `force_row_wise=True`, 8 threads, `feature_fraction` 0.5, other settings at the LightGBM default.
- **Logistic regression:** median imputation with missing-value indicators, then standardization, then L2 with solver `lbfgs`, `max_iter` 10,000, `tol` 0.0001. scikit-learn 1.10.0 deprecates `C`, so the pipeline sets `alpha = 1 / C`.
- **Matrices:** both models are fit on float32 copies of the kept columns. Pruning judges the columns on their float64 values.
- **Validation population:** 7,435 eligible rows from 1,424 accounts (all scored, rows without a label included), 60 catchable A cases and 38 B cases.

## 2. Grid (Validation point estimates)

A and B are early recall at 5% and 20% capacity. NC AUC is the negative-control AUC. LightGBM metrics use the mean of the seed probabilities. The LightGBM numbers are doubly optimistic on Validation: Validation chose both the stopping iteration and the setting.

### Logistic regression

| Setting | A 5% | B 5% | A 20% | B 20% | PR-AUC | ROC-AUC | NC AUC | Iterations | Converged | Fit s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C = 0.01 | 0.189 | 0.191 | 0.565 | 0.486 | 0.032 | 0.660 | 0.622 | 99 | yes | 12 |
| **C = 0.1 (chosen)** | 0.214 | 0.197 | 0.565 | 0.493 | 0.029 | 0.584 | 0.604 | 177 | yes | 15 |
| C = 1 | 0.190 | 0.171 | 0.522 | 0.477 | 0.028 | 0.543 | 0.553 | 346 | yes | 25 |
| C = 10 | 0.181 | 0.151 | 0.452 | 0.424 | 0.025 | 0.514 | 0.540 | 511 | yes | 34 |

### LightGBM

| Setting | A 5% | B 5% | A 20% | B 20% | PR-AUC | ROC-AUC | NC AUC | Best iterations (11/22/33) | Fit s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| leaves 15, lr 0.03, mcs 20 | 0.239 | 0.195 | 0.679 | 0.629 | 0.068 | 0.826 | 0.740 | 89/110/128 | 43 |
| **leaves 15, lr 0.03, mcs 100 (chosen)** | 0.252 | 0.242 | 0.712 | 0.656 | 0.065 | 0.821 | 0.738 | 119/110/94 | 40 |
| leaves 15, lr 0.1, mcs 20 | 0.261 | 0.251 | 0.705 | 0.618 | 0.053 | 0.818 | 0.715 | 22/22/29 | 26 |
| leaves 15, lr 0.1, mcs 100 | 0.267 | 0.254 | 0.655 | 0.593 | 0.050 | 0.822 | 0.732 | 41/17/37 | 27 |
| leaves 31, lr 0.03, mcs 20 | 0.252 | 0.226 | 0.708 | 0.649 | 0.072 | 0.825 | 0.725 | 81/72/65 | 47 |
| leaves 31, lr 0.03, mcs 100 | 0.256 | 0.222 | 0.662 | 0.629 | 0.055 | 0.809 | 0.713 | 57/52/50 | 43 |
| leaves 31, lr 0.1, mcs 20 | 0.222 | 0.203 | 0.618 | 0.534 | 0.053 | 0.814 | 0.718 | 11/23/12 | 32 |
| leaves 31, lr 0.1, mcs 100 | 0.255 | 0.220 | 0.682 | 0.614 | 0.050 | 0.814 | 0.710 | 25/28/10 | 32 |
| leaves 63, lr 0.03, mcs 20 | 0.286 | 0.240 | 0.685 | 0.623 | 0.065 | 0.817 | 0.734 | 36/45/41 | 60 |
| leaves 63, lr 0.03, mcs 100 | 0.270 | 0.256 | 0.665 | 0.639 | 0.054 | 0.809 | 0.704 | 36/38/48 | 56 |
| leaves 63, lr 0.1, mcs 20 | 0.262 | 0.219 | 0.572 | 0.465 | 0.047 | 0.797 | 0.716 | 11/1/11 | 47 |
| leaves 63, lr 0.1, mcs 100 | 0.257 | 0.248 | 0.651 | 0.665 | 0.046 | 0.802 | 0.719 | 15/9/7 | 47 |

## 3. Selection (registered rule)

Rule: highest Validation A at 20%, then A at 5%, then PR-AUC, then the simpler setting (exact ties only).

- **Logistic regression: lr_C0.1**
  - Validation A at 20%: best 0.565333, held by lr_C0.1
- **LightGBM: lgbm_nl15_lr0.03_mcs100**
  - Validation A at 20%: best 0.711867, held by lgbm_nl15_lr0.03_mcs100

## 4. Chosen models on Validation (descriptive)

### 5% capacity

| Metric | LightGBM | Logistic regression |
| --- | --- | --- |
| A | 0.252 [0.176, 0.347] | 0.214 [0.141, 0.312] |
| B | 0.242 [0.132, 0.378] | 0.197 [0.097, 0.320] |
| Recall, all first activations | 0.101 [0.067, 0.145] | 0.086 [0.054, 0.130] |
| Precision at capacity | 0.056 [0.035, 0.082] | 0.040 [0.024, 0.062] |
| Mean flag probability, positive rows | 0.197 [0.125, 0.285] | 0.139 [0.086, 0.209] |
| Recall at lead 7 days | 0.153 [0.083, 0.246] | 0.125 [0.062, 0.213] |
| Recall at lead 14 days | 0.122 [0.059, 0.217] | 0.111 [0.048, 0.198] |
| Median lead (days) | 12.0 [5.0, 23.0] | 14.0 [4.0, 26.0] |
| 2026-only A | 0.240 [0.131, 0.385] | 0.211 [0.105, 0.359] |
| 2026-only B | 0.248 [0.096, 0.429] | 0.192 [0.067, 0.376] |
| Tenure under 30 days, A | 0.264 [0.173, 0.397] | 0.245 [0.150, 0.395] |
| Tenure under 30 days, B | 0.268 [0.112, 0.522] | 0.239 [0.086, 0.487] |
| Tenure 30 to 179 days, A | 0.212 [0.059, 0.462] | 0.242 [0.092, 0.477] |
| Tenure 30 to 179 days, B | 0.164 [0.000, 0.467] | 0.200 [0.033, 0.478] |
| Tenure 180 days or more, A | 0.232 [0.090, 0.446] | 0.117 [0.008, 0.353] |
| Tenure 180 days or more, B | 0.243 [0.071, 0.496] | 0.130 [0.000, 0.403] |

### 20% capacity

| Metric | LightGBM | Logistic regression |
| --- | --- | --- |
| A | 0.712 [0.606, 0.806] | 0.565 [0.449, 0.671] |
| B | 0.656 [0.504, 0.791] | 0.493 [0.343, 0.636] |
| Recall, all first activations | 0.287 [0.224, 0.352] | 0.228 [0.166, 0.291] |
| Precision at capacity | 0.042 [0.032, 0.053] | 0.031 [0.023, 0.042] |
| Mean flag probability, positive rows | 0.580 [0.465, 0.686] | 0.430 [0.315, 0.546] |
| Recall at lead 7 days | 0.415 [0.298, 0.540] | 0.312 [0.209, 0.434] |
| Recall at lead 14 days | 0.252 [0.153, 0.365] | 0.215 [0.131, 0.332] |
| Median lead (days) | 9.0 [6.0, 14.0] | 8.0 [3.0, 13.0] |
| 2026-only A | 0.744 [0.588, 0.864] | 0.489 [0.334, 0.641] |
| 2026-only B | 0.680 [0.478, 0.844] | 0.424 [0.243, 0.618] |
| Tenure under 30 days, A | 0.733 [0.580, 0.853] | 0.617 [0.456, 0.765] |
| Tenure under 30 days, B | 0.823 [0.557, 0.950] | 0.537 [0.282, 0.773] |
| Tenure 30 to 179 days, A | 0.385 [0.125, 0.688] | 0.631 [0.350, 0.851] |
| Tenure 30 to 179 days, B | 0.182 [0.000, 0.500] | 0.564 [0.271, 0.820] |
| Tenure 180 days or more, A | 0.833 [0.620, 0.956] | 0.367 [0.153, 0.610] |
| Tenure 180 days or more, B | 0.760 [0.482, 0.929] | 0.333 [0.105, 0.611] |

### Capacity-free metrics

| Metric | LightGBM | Logistic regression |
| --- | --- | --- |
| PR-AUC | 0.065 [0.040, 0.127] | 0.029 [0.019, 0.042] |
| ROC-AUC | 0.821 [0.778, 0.856] | 0.584 [0.471, 0.672] |
| Negative-control AUC | 0.738 [0.629, 0.843] | 0.604 [0.490, 0.701] |

## 5. Reliance on the history-length inputs

`chg_few_ref` columns: 134 kept of 729. `chg` columns (excluding `chg_few_ref`): 555 kept of 729.

**LightGBM (lgbm_nl15_lr0.03_mcs100), share of total split gain** (at each seed's best iteration):

| Model | `chg_few_ref` | `chg` | Combined | Features used |
| --- | ---: | ---: | ---: | ---: |
| Seed 11 | 0.3% | 13.4% | 13.7% | 621 |
| Seed 22 | 0.5% | 13.4% | 13.9% | 601 |
| Seed 33 | 0.1% | 12.4% | 12.6% | 539 |
| Pooled (gain summed over seeds) | 0.3% | 13.1% | 13.4% | 906 |

**Logistic regression (lr_C0.1), share of summed absolute standardized coefficients:**

| Columns | `chg_few_ref` | `chg` | Combined | All of this kind |
| --- | ---: | ---: | ---: | ---: |
| Values | 5.8% | 17.9% | 23.7% | 78.9% |
| Missing indicators | 0.0% | 6.3% | 6.3% | 21.1% |
| Values and indicators |  |  | 30.0% | 100.0% |

**Top 20 inputs, LightGBM by pooled gain:**

1. `feat__act__deposit_eur_30d`
2. `feat__act__deposit_eur_14d`
3. `feat__f0__deposit_amount_eur__mean_30d`
4. `feat__f0__deposit_amount_eur__max_30d`
5. `feat__act__deposit_eur_7d`
6. `feat__f0__deposit_amount_eur__max_14d`
7. `feat__f0__REAL_median_stake_eur__max_30d`
8. `feat__f0__withdrawal_count__mean_30d`
9. `feat__f0__REAL_min_stake_eur__mean_14d`
10. `feat__act__hours_since_last_session`
11. `feat__f0__deposit_count__mean_30d`
12. `feat__f0__BONUS_min_stake_eur__mean_14d`
13. `feat__f1__BONUS_bonus_credit_after_loss_mean_credit_to_round_seconds__mean_30d`
14. `feat__f0__REAL_median_stake_eur__max_14d`
15. `feat__f1__REAL_win_mean_stake_change_truncated__mean_30d`
16. `feat__f0__BONUS_median_stake_eur__last`
17. `feat__f1__REAL_loss_mean_stake_change_truncated__mean_30d`
18. `feat__f1__REAL_win_mean_stake_change_truncated__max_30d`
19. `feat__f0__BONUS_min_stake_eur__mean_30d`
20. `feat__f0__REAL_mean_stake_eur__mean_14d`

**Top 20 inputs, logistic regression by absolute standardized coefficient:**

1. `feat__f1__REAL_game_win_matched_prepost_relative_mean__chg_7d`
2. `feat__f1__REAL_win_mean_prepost_intensity_change__chg_30d`
3. `feat__f1__REAL_win_mean_stake_change_truncated__chg_few_ref_30d`
4. `feat__f1__BONUS_max_observed_loss_run__max_30d`
5. `feat__f1__REAL_game_adjacent_cross_game_primary_increase_fraction__max_30d`
6. `feat__f1__BONUS_mean_observed_loss_run_length__last`
7. `missing indicator: feat__f1__REAL_game_win_strict_complete_relative_mean__last`
8. `feat__f0__BONUS_observed_games__max_30d`
9. `feat__f1__BONUS_loss_mean_prepost_stake_change__last`
10. `feat__f1__BONUS_mean_loss_to_bonus_credit_seconds__last`
11. `feat__f0__BONUS_net_gambling_result_eur__chg_30d`
12. `feat__f1__REAL_game_win_strict_complete_relative_mean__last`
13. `feat__f1__REAL_mean_loss_to_deposit_seconds__mean_30d`
14. `feat__f1__BONUS_max_observed_loss_run__mean_30d`
15. `feat__f1__BONUS_win_truncated_observed__mean_7d`
16. `feat__f0__MIXED_break_even_rounds__mean_14d`
17. `feat__f0__MIXED_winning_rounds__chg_30d`
18. `feat__f1__REAL_win_mean_stake_change_truncated__chg_few_ref_7d`
19. `feat__f0__BONUS_median_stake_eur__mean_30d`
20. `feat__f1__BONUS_win_zero_followup__max_30d`

## 6. Checks

- The saved models of both chosen settings reload to identical Validation predictions (the run stops otherwise).
- Refitting the chosen LightGBM's seed 33 on a fresh Dataset gives identical predictions: yes (same best iteration: yes).
- Logistic regression convergence: C = 0.01: 99 iterations, 0 convergence warnings; C = 0.1: 177 iterations, 0 convergence warnings; C = 1: 346 iterations, 0 convergence warnings; C = 10: 511 iterations, 0 convergence warnings.

## 7. Time and memory

- Pruning pass: 9 s. Logistic regression grid: 88 s. LightGBM grid: 502 s (grid total 9.8 min, including Validation scoring and evaluation of every grid point).
- Peak resident memory: 2.64 GB before the grid, 3.72 GB after it, 3.72 GB for the whole run (8 cores). Whole run: 10.5 min.

## 8. Provenance

- **Code:** `ante/modeling/models.py` (sha256 `86a84583...79b6`), `ante/modeling/train.py` (sha256 `9a7c66c5...74a4`), `ante/evaluation.py` (sha256 `da36e46c...a1b1`), `ante/reports/validation_grid.py` (sha256 `20fe4646...4cf3`). Git HEAD `28ea0ef`.
- Packages: python 3.12.3, lightgbm 4.7.0, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scipy 1.18.1, joblib 1.6.0, typer 0.29.3.
- Seeds: LightGBM 11, 22, 33; bootstrap 2026.
- Snapshot sidecars (sha256): train `921bc326...7592`, validation `3e9b988c...02b4`, internal_test `f01f663d...c903`.
