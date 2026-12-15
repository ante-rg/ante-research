# Descriptive Model Variants

This document defines four variants of the learned models under the [prediction protocol](prediction-protocol.md) (section 9.1). Each variant changes only the input columns of [logistic regression](model-logistic-regression.md) and [LightGBM](model-lightgbm.md), to show which inputs the models' results depend on.

The variants are **descriptive**. They make no claims and change nothing in the registered methods. They are to be frozen with the registered methods and evaluated in the same single Internal Test run, in a separate section (protocol section 9.2, steps 5 and 6).

## 1. Variants

Every set is a subset of the 3,592 registered input columns, in the same order.

| Variant           | Input columns                                                      | Count | Question                                                       |
| ----------------- | ------------------------------------------------------------------ | ----: | -------------------------------------------------------------- |
| No history length | All registered columns except every `chg` and `chg_few_ref` column | 2,134 | Do the results depend on the inputs that carry history length? |
| F0 only           | The activity and F0 columns                                        | 1,012 | How far do conventional session statistics go on their own?    |
| F1 only           | The F1 columns                                                     | 2,580 | How far do the hand-crafted behavior features go on their own? |
| Hypothesis only   | The columns mapped to H1, H2, H3, and H5                           | 1,165 | How far do the literature-based behaviors go on their own?     |

- **No history length.** `chg_few_ref` marks accounts with too little history for a personal baseline, and `chg` is null for the same rows, so both carry history length (protocol section 4). Removing them also removes all information on change against the account's own baseline, so a difference can come from either.
- **Hypothesis only.** The columns are fixed in [exploratory-hypothesis-tests-feature-sets.json](exploratory-hypothesis-tests-feature-sets.json). The four hypotheses are the ones Supported (exploratory) on Training (protocol section 9.1).

## 2. Fitting and selection

Each variant is fit as both models. Everything except the input columns follows the two models' documents: the fit rows, the label, the column pruning (repeated on the variant's own columns), the preprocessing, the grids, the seeds, the early stopping, and the selection rule with its tie-breaks. That gives eight chosen models, one per variant and model.

## 3. Reporting

All eight models are reported on Validation next to the registered logistic regression, the registered LightGBM, and the marker rule, with every metric of the protocol and on the same bootstrap resamples. Paired differences are reported for:

- each variant minus the registered model of the same kind;
- each variant minus the marker rule.

**Reading the results.** Validation chooses each variant's setting, and the stopping point of LightGBM, so the variants' results there are optimistic. Validation has only 60 catchable cases, and the differences are many and uncorrected. A variant that looks better than a registered model is therefore not evidence that it is better, and no variant replaces a registered model because of these results.
