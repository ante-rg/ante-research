# H6: LightGBM vs. the marker rule on Training

**Status:** generated 2026-12-15 by `ante/modeling/compare_h6.py` (run `h6-20261215T130811Z`). This is an exploratory test on Training, by cross-validation. It does not select the final model.

- **Definitions:** [`docs/h6-comparison.md`](../docs/h6-comparison.md) (sha256 `7a1aaf68...7a8a`), [`docs/cross-validation.md`](../docs/cross-validation.md) (sha256 `ab01001b...c54b`), [`docs/model-lightgbm.md`](../docs/model-lightgbm.md) (sha256 `c2624a84...e019`).
- **Outputs:** `models/h6-20261215T130811Z/` (manifest sha256 `c797904f...4897`) and `data/processed/h6_comparison.json`, both private.
- **Queues:** one queue per project and week (project mapping `player_project_map.csv`, sha256 `e41562bc...4d34`), bootstrap resamples stratified by project and SE status. **Bootstrap:** 2,000 account resamples, seed 2026, shared by both methods.

## 1. Result

**H6 is Inconclusive (exploratory).**

| Condition | Measure | LightGBM minus marker rule | Holds |
| --- | --- | --- | --- |
| 1. Better recall | A difference at 5%, interval above 0 | 0.032 [-0.037, 0.104] | no |
| 2. Same direction in 2026 | 2026-only A difference at 5%, above 0 | 0.00633 | yes |
| 3. No stronger cohort recognition | Negative-control AUC difference, at most 0.05 | 0.12732 | no |

The B difference at 5%, flags at least 7 days ahead, is 0.045 [-0.021, 0.107]. It doesn't affect the result.

## 2. All metrics

35,276 Training rows, with 257 catchable A cases and 151 B cases. LightGBM and the difference are means over the fold seeds, with intervals widened for the choice of folds. The marker rule learns nothing, so it has one value.

### 5% capacity

| Metric | LightGBM | Marker rule | Difference |
| --- | --- | --- | --- |
| A | 0.374 [0.302, 0.445] | 0.342 [0.297, 0.394] | 0.032 [-0.037, 0.104] |
| B | 0.353 [0.284, 0.423] | 0.307 [0.252, 0.372] | 0.045 [-0.021, 0.107] |
| Recall, all first activations | 0.138 [0.110, 0.168] | 0.126 [0.107, 0.149] | 0.012 [-0.014, 0.038] |
| Precision at capacity | 0.086 [0.070, 0.102] | 0.064 [0.054, 0.078] | 0.022 [0.009, 0.035] |
| Mean flag probability, positive rows | 0.323 [0.275, 0.375] | 0.241 [0.210, 0.284] | 0.082 [0.031, 0.131] |
| Recall at lead 7 days | 0.207 [0.163, 0.252] | 0.181 [0.146, 0.225] | 0.027 [-0.013, 0.063] |
| Recall at lead 14 days | 0.155 [0.109, 0.204] | 0.116 [0.088, 0.155] | 0.039 [-0.002, 0.082] |
| Median lead (days) | 8.7 [2.3, 14.6] | 8.0 [5.0, 10.0] | 0.7 [-5.5, 6.2] |
| 2026-only A | 0.414 [0.311, 0.519] | 0.407 [0.337, 0.486] | 0.006 [-0.100, 0.112] |
| 2026-only B | 0.375 [0.284, 0.471] | 0.334 [0.256, 0.431] | 0.040 [-0.064, 0.135] |
| Tenure under 30 days, A | 0.385 [0.314, 0.458] | 0.347 [0.290, 0.413] | 0.038 [-0.038, 0.108] |
| Tenure under 30 days, B | 0.333 [0.249, 0.434] | 0.302 [0.225, 0.391] | 0.031 [-0.065, 0.113] |
| Tenure 30 to 179 days, A | 0.340 [0.214, 0.472] | 0.234 [0.156, 0.347] | 0.106 [-0.015, 0.237] |
| Tenure 30 to 179 days, B | 0.370 [0.238, 0.526] | 0.255 [0.163, 0.387] | 0.115 [-0.010, 0.257] |
| Tenure 180 days or more, A | 0.354 [0.214, 0.500] | 0.344 [0.245, 0.460] | 0.009 [-0.119, 0.142] |
| Tenure 180 days or more, B | 0.378 [0.229, 0.536] | 0.311 [0.198, 0.450] | 0.067 [-0.077, 0.208] |

### 20% capacity

| Metric | LightGBM | Marker rule | Difference |
| --- | --- | --- | --- |
| A | 0.701 [0.641, 0.759] | 0.652 [0.597, 0.705] | 0.049 [-0.004, 0.105] |
| B | 0.644 [0.567, 0.719] | 0.625 [0.552, 0.696] | 0.019 [-0.044, 0.077] |
| Recall, all first activations | 0.259 [0.228, 0.293] | 0.241 [0.212, 0.270] | 0.018 [-0.001, 0.039] |
| Precision at capacity | 0.046 [0.040, 0.053] | 0.036 [0.031, 0.041] | 0.011 [0.007, 0.014] |
| Mean flag probability, positive rows | 0.700 [0.645, 0.749] | 0.540 [0.496, 0.584] | 0.160 [0.114, 0.208] |
| Recall at lead 7 days | 0.378 [0.323, 0.439] | 0.367 [0.314, 0.424] | 0.011 [-0.026, 0.045] |
| Recall at lead 14 days | 0.290 [0.239, 0.343] | 0.253 [0.207, 0.301] | 0.038 [0.009, 0.068] |
| Median lead (days) | 8.0 [5.3, 10.7] | 9.0 [7.0, 12.0] | -1.0 [-3.3, 0.0] |
| 2026-only A | 0.698 [0.610, 0.779] | 0.691 [0.618, 0.759] | 0.007 [-0.071, 0.080] |
| 2026-only B | 0.628 [0.522, 0.729] | 0.655 [0.558, 0.742] | -0.027 [-0.113, 0.058] |
| Tenure under 30 days, A | 0.738 [0.664, 0.809] | 0.651 [0.583, 0.719] | 0.087 [0.017, 0.158] |
| Tenure under 30 days, B | 0.663 [0.536, 0.783] | 0.612 [0.512, 0.711] | 0.051 [-0.065, 0.161] |
| Tenure 30 to 179 days, A | 0.636 [0.493, 0.765] | 0.573 [0.451, 0.694] | 0.063 [-0.053, 0.179] |
| Tenure 30 to 179 days, B | 0.672 [0.516, 0.793] | 0.640 [0.489, 0.774] | 0.032 [-0.075, 0.128] |
| Tenure 180 days or more, A | 0.641 [0.511, 0.762] | 0.618 [0.492, 0.739] | 0.023 [-0.077, 0.134] |
| Tenure 180 days or more, B | 0.595 [0.435, 0.742] | 0.593 [0.445, 0.740] | 0.002 [-0.093, 0.111] |

### Capacity-free metrics

| Metric | LightGBM | Marker rule | Difference |
| --- | --- | --- | --- |
| PR-AUC | 0.080 [0.063, 0.100] | 0.039 [0.032, 0.048] | 0.041 [0.028, 0.059] |
| ROC-AUC | 0.840 [0.806, 0.871] | 0.725 [0.699, 0.751] | 0.115 [0.083, 0.146] |
| Negative-control AUC | 0.757 [0.705, 0.809] | 0.629 [0.589, 0.674] | 0.127 [0.074, 0.165] |

## 3. Fold seeds

LightGBM's point estimates under each fold seed, and its range of tree counts.

| Fold seed | A 5% | B 5% | A 20% | B 20% | 2026-only A 5% | NC AUC | Trees |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2027 | 0.371 | 0.360 | 0.694 | 0.629 | 0.404 | 0.753 | 39 to 142 |
| 2028 | 0.356 | 0.350 | 0.716 | 0.648 | 0.389 | 0.768 | 54 to 121 |
| 2029 | 0.396 | 0.348 | 0.693 | 0.655 | 0.447 | 0.749 | 49 to 155 |
| Marker rule | 0.342 | 0.307 | 0.652 | 0.625 | 0.407 | 0.629 |  |

## 4. Provenance

- The marker rule's published Training metrics were reproduced exactly (the run stops otherwise).
- **Code:** `ante/cross_validation.py` (sha256 `0cf8a19b...d4c9`), `ante/modeling/compare_h6.py` (sha256 `ecff981b...6dff`), `ante/modeling/models.py` (sha256 `86a84583...79b6`), `ante/modeling/train.py` (sha256 `9a7c66c5...74a4`), `ante/evaluation.py` (sha256 `da36e46c...a1b1`), `ante/reports/evaluation_common.py` (sha256 `63236c5b...ccef`), `ante/reports/h6_comparison.py` (sha256 `42dc46e3...8090`), `ante/reports/validation_grid.py` (sha256 `a5fb5135...ab5f`). Git HEAD `a694e8b` plus uncommitted changes.
- Packages: python 3.12.3, lightgbm 4.7.0, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scipy 1.18.1, joblib 1.6.0, typer 0.29.3.
- Training snapshot (sha256): `ab086f69...e220`.
- LightGBM setting `lgbm_nl15_lr0.03_mcs100`, seeds 11, 22, 33.
- Whole run: 13.9 min.
