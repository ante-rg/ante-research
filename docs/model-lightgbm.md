# LightGBM

This document defines LightGBM on F0+F1 under the [prediction protocol](prediction-protocol.md). It produces one score per eligible account-week, the mean predicted probability of 3 seed models, which goes through the protocol's queue rules (protocol section 5). It is registered for the Internal Test evaluation.

## 1. Inputs

The model uses the 3,592 input columns of the weekly snapshot tables (`ante/snapshots.py`): 10 activity columns, 1,002 F0 columns, and 2,580 F1 columns, as described in the [Training cohort report](../reports/training-cohort.md). Each is computed from sessions available at the cutoff (protocol section 3.2), and none is a forbidden input (protocol section 4). Behavioral markers are inputs to the marker rule only, not to this model. Columns that are all-null, constant, or exact duplicates on the Training rows the model is fit on are dropped before fitting (column pruning, section 2).

**History length** (protocol section 4). For each F0 and F1 statistic and lookback `L`, `chg_few_ref_<L>d` is 1 when fewer than 5 non-null values of the feature come from sessions that ended at or before `c - L days`, and `chg_<L>d` is then null. For a feature defined in every session, that means fewer than 5 earlier sessions. Both carry the account's history length. They stay in the inputs, and their effect is tested by the tenure bands, the negative control, and a descriptive model without them. How much the chosen model relies on them is reported.

## 2. Fitting and selection

The model is fit on Training rows with complete 30-day follow-up, on the 30-day label, unweighted. Preprocessing is fit on Training only.

- **Settings.** Native missing values, `feature_fraction` 0.5, and up to 2,000 trees with early stopping on Validation log loss (100 rounds patience).
- **Grid.** `num_leaves` in {15, 31, 63}, `learning_rate` in {0.03, 0.1}, and `min_child_samples` in {20, 100}.
- **Column pruning.** Before fitting, the model drops the candidate columns that are all-null, constant (nulls counted as a value), or exact duplicates of an earlier column in the snapshot column order. These are judged on the fit rows only, the Training rows with complete 30-day follow-up, and the kept-column list is saved with the model.
- **Seeds.** LightGBM uses seeds 11, 22, and 33. Each grid point is scored by the mean of the three seed models.
- **Tuning.** The setting with the best Validation endpoint A at 20% capacity, within project-week (or the pooled queue), is chosen. Validation has only 60 catchable cases, so 20% gives a less noisy signal than 5%.
- **Selection ties.** Ties in the tuning metric are broken in this order: (1) higher Validation endpoint A at 5% capacity, (2) higher Validation PR-AUC, and (3) the simpler setting, which is the smaller `num_leaves`, then the larger `min_child_samples`, then the smaller `learning_rate`. A tie means exactly equal values, with no tolerance band.

## 3. Order

After the baseline definitions are published, LightGBM on F0+F1 is fit on Training and tuned on Validation before the freeze (protocol section 9.2).
