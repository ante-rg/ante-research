# Cross-Validation on Training

This document defines how methods are compared on the Training partition under the [prediction protocol](prediction-protocol.md). Training has 257 catchable cases, against 60 on Validation, so it shows smaller differences between methods.

Everything about the task and its evaluation follows the protocol: the rows, the label, the inputs, the queues, the metrics, and the diagnostics. This document adds only how a method gets a score for rows it was not fit on.

Cross-validation compares methods. It doesn't decide which one becomes the final model: that rule is defined separately, before the final evaluation.

## 1. Folds

- **Grouping.** Every account is in exactly one of 5 folds, with all its rows.
- **Stratification.** Accounts are dealt evenly across the folds within each combination of project and outcome: no first activation, a first activation that is not catchable, or a catchable one (protocol section 3.5).
- **Repeats.** The split is repeated with fold seeds 2027, 2028, and 2029, because one split alone can move the results by a few points.

## 2. Out-of-fold scores

For each fold, a method is fit on the other four folds and scores the held-out one. Together, the five folds give every Training row one score from a model that never saw its account.

- **Nested fitting.** Everything a method learns is learned on the four fitting folds only, including column pruning, imputation, scaling, tuning, and early stopping. A setting that was already selected on Validation may be reused. That favors the method slightly, because it was selected with models fit on all of Training, so its document has to say so.
- **Learned features.** The F4 features (and the F3 pattern vocabularies) were learned from all of Training, including the held-out accounts. A method that uses them must learn them again within the folds, or disclose that it doesn't.
- **Early stopping.** A method that needs a stopping set holds out 20% of the fitting accounts, stratified by whether they have a positive row. After stopping, it is refit on all four fitting folds with the number of trees found.
- **Fixed methods.** A rule that learns nothing keeps its scores. Its results are the same under every fold seed.

## 3. Evaluation

The out-of-fold scores of one fold seed are evaluated together, with the protocol's queues: one per project and week. A queue therefore ranks scores from five models of the same method against each other. Separate queues per fold would avoid this, but would leave about 9 accounts per queue, where a 5% capacity is less than one flag. Any mismatch between the five models is expected to lower a learned method's recall rather than raise it, although a single split can go either way.

**Pooling over fold seeds.** A metric, or a paired difference between two methods, is the mean over the three fold seeds. Its 95% interval starts from the protocol's BCa interval of that mean, which reflects the sampling of accounts. Each half-width `w` is then widened to `sqrt(w^2 + (4.30 * s / sqrt(3))^2)`, to reflect the choice of folds. Here, `s` is the standard deviation of the three values, and 4.30 is the 97.5% quantile of the t distribution with 2 degrees of freedom, because `s` comes from only three values.

## 4. Limits

- **Reuse.** Every method compared here sees the same cases, so the more methods are tried, the more likely it is that one looks better by chance.
- **Fixed training data.** The intervals reflect which accounts are evaluated and how they are split into folds, but not how a method would change if it were fit on other accounts.
- **Less data to fit on.** Each model is fit on about 80% of the Training accounts, so results may understate a model fit on all of them.
- **Earlier use of Training.** The exploratory hypothesis tests ran on Training, and the marker thresholds were set on Training accounts without labels.
