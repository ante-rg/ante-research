# Follow-Up Checks of the Exploratory Hypothesis Tests (Registration)

- **Status:** Approved
- **Last Updated:** 2026-12-14
- **Follows:** [exploratory-hypothesis-tests.md](exploratory-hypothesis-tests.md) (the design) and `reports/exploratory-tests.md` (its report)
- **Kind:** Descriptive, on Training only

## 1. Purpose

The exploratory tests found H1, H2, H3 (variability), and H5 Supported (exploratory). The report's section "Reading the outcomes" names four limits on what that shows:

1. **Between players, not within a player.** The cohort check compares case rows with the cohort rows of a partly different set of accounts, so a positive `D` does not show that a player's own behavior rises before self-exclusion.
2. **One factor, four outcomes.** The four primaries may largely reflect one difference in real-money engagement.
3. **Conditional primaries.** H1 and H3 are compared only among rows with real-money play, and whether a row has such play differs strongly between case and control rows.
4. **Tenure.** Case rows come from newer accounts than control rows.

This document fixes, before the checks are run as specified here, a descriptive check of each limit. The checks have no p-values and no outcomes. They change no outcome of the design, and they select nothing: the column sets that enter the descriptive H-feature models stay as fixed in [exploratory-hypothesis-tests-feature-sets.json](exploratory-hypothesis-tests-feature-sets.json).

## 2. What was already seen

This registration is not blind. During a review of the report on 2026-12-14, informal versions of most checks were run on Training as aggregates, mostly point estimates without intervals:

- tenure quantiles and tenure-band shares by group;
- primary AUC, `AUC_coh`, and `D` with week × tenure-band strata;
- the within-account AUC of case against cohort rows (with percentile intervals), and a never-SE reference defined differently from section 4.2;
- Spearman correlations among the primaries on control rows, and the share of rows with no deposit or no real-money losing run;
- H2 among rows with a deposit, H1 per deposit, H1 within deposit-count bins, H3 within bins of real-money rounds per session, and H5 within session counts.

The value of this document is that it fixes each check's exact form and commits to reporting every one of them, whatever it shows. Where a check differs from its informal version, section 4 says so and why.

## 3. Common settings

Unless a check says otherwise, everything follows the design:

- **Rows and groups:** case, control, and cohort rows as in design section 3, on the locked Training snapshot table.
- **Statistic:** the within-stratum AUC of design section 4.1, with ties counted one half and every pair weighted equally. The stratum is the cutoff week unless a check names a finer one.
- **Uncertainty:** the same 2,000 account resamples (seed 2026, resampling order of design appendix A) and two-sided 95% BCa intervals with the leave-one-account-out jackknife. Differences use the same resamples.
- **Evaluability:** a comparison is reported with an interval only if at least 30 accounts contribute a pair on each side; otherwise it is reported as "not evaluable", with counts only.
- **No p-values** and no multiplicity correction. Every interval is uncorrected.
- **Disclosure:** the same rules as the report. No cell covers 1 to 4 accounts, with complementary suppression.
- **Tenure:** the days from the account's first recorded session start in the Training Common sessions to `c` (protocol section 8.2). Bands: under 30, 30 to 179, and 180 or more days. Tenure is used to stratify and describe only, never as an input.

The four primaries are those of design section 2.1, each compared among the rows where it is defined and, for H1, where `feat__f1__REAL_loss_runs__mean_7d > 0`.

## 4. Checks

### 4.1 Tenure

1. **Tenure by group.** The 10th, 25th, 50th, 75th, and 90th percentiles of tenure, and the share of rows in each band, for case, control, and cohort rows.
2. **Tenure-banded strata.** For each primary: `AUC`, `AUC_coh`, and `D` with week × tenure-band strata, next to the week-only values from the report.
3. **Within each band.** For each primary and band: the case-against-control AUC, with week strata, on the rows of that band.

### 4.2 Within-account change

1. **SE accounts.** For each primary, the accounts with at least one case row and at least one cohort row on which the primary is defined. The statistic is the within-account AUC: the stratum is the account, case rows are the positive side, and the same account's cohort rows are the other side. A value above 0.5 means an account's case rows tend to be higher than its own rows more than 90 days before activation.
2. **Never-SE reference.** Play and deposits fall with tenure in every account, so a within-account change needs a reference. For a never-SE account, let `c_last` be its last eligible cutoff, and take only accounts with `c_last <= 2026-09-28` (the last cutoff with complete 30-day follow-up), so that each has stopped having eligible rows for at least three weeks. Its pseudo-activation is `a' = c_last + 7 days`. Pseudo-case rows are its control rows with `c` in `[a' - 30 days, a')`, and pseudo-cohort rows are its control rows with `c < a' - 90 days`. The statistic is the within-account AUC as in item 1.
3. **Difference.** `D_within = AUC_within(SE) - AUC_within(reference)`, with its interval.

The informal version used a reference of never-SE rows at tenure of 120 days or more against rows at tenure under 30 days. This check replaces it with item 2, because item 2 measures the same thing as item 1: the change from more than 90 days before an endpoint to the last 30 days before it.

### 4.3 Overlap among the primaries

1. **Correlation.** The Spearman correlations among the four primaries, on control rows and, separately, on case rows, pairwise complete, with the number of rows behind each. These are point estimates without intervals, because rows of one account are not independent.
2. **Participation.** For case, control, and cohort rows, the share of rows with `feat__f0__deposit_count__mean_7d > 0`, with `feat__f1__REAL_loss_runs__mean_7d > 0`, and with both. For each indicator, the within-week AUC of the 0/1 indicator between case and control rows (as the evaluability AUC of design section 2.4), and between cohort and control rows, with intervals.

### 4.4 Restricted and adjusted comparisons

Each check reports `AUC`, `AUC_coh`, and `D`, with intervals.

1. **Real-money engaged rows.** All four primaries, compared only among rows with `feat__f0__deposit_count__mean_7d > 0` and `feat__f1__REAL_loss_runs__mean_7d > 0`.
2. **H2 among depositing rows.** The H2 primary among rows with `feat__f0__deposit_count__mean_7d > 0`.
3. **H1 per deposit.** The ratio `feat__f1__REAL_loss_deposit_links__mean_7d / feat__f0__deposit_count__mean_7d`, among rows where both are defined, the denominator is above 0, and `feat__f1__REAL_loss_runs__mean_7d > 0`. Both means are taken over the same sessions of the window, so the ratio is the window's deposits made during a real-money losing run per deposit.
4. **H3 adjusted for real-money rounds.** The H3 primary with week × quintile strata of `feat__f0__REAL_rounds__mean_7d`. The quintile edges are the 20th, 40th, 60th, and 80th percentiles of that column on the control rows where the H3 primary is defined. They are computed once on the full sample and are not re-estimated in resamples.
5. **H5 adjusted for sessions.** The H5 primary with week × `feat__act__n_sessions_7d` strata (1, 2, 3, 4, and 5 or more sessions).

The informal version also stratified H1 by bins of deposit count. That check is dropped: every row in the zero-deposit bin has an H1 value of 0, so the bin adds only tied pairs that pull the AUC toward 0.5 by construction. Checks 2 and 3 address the same question without that artifact.

### 4.5 Not covered: project

`net_id` is null in the snapshot, so project cannot be checked here. When the mapping is attached, design section 3 already requires project-week strata for the tests themselves, and that rerun takes precedence over any check in this document.

## 5. How the results will be read

These readings are fixed now. Each is descriptive and changes no outcome.

- **Tenure (4.1).** If the banded `D` of a primary has an interval above 0, tenure does not explain that primary's cohort check. If the banded `D` falls clearly below the week-only `D`, the report's tenure caveat applies to that primary.
- **Within-account (4.2).** An SE within-account AUC whose interval lies above 0.5 is read as a rise before self-exclusion. An SE AUC near 0.5 together with a `D_within` interval above 0 is read as the absence of the usual decline, not as a rise. A `D_within` interval that contains 0 is read as no evidence of change within a player beyond what the reference shows. An SE AUC whose interval lies below 0.5 is read as a fall.
- **Overlap (4.3) and restrictions (4.4).** If `D` keeps an interval above 0 among real-money engaged rows (4.4.1), the primary's difference is not only a matter of whether a player deposits or plays with real money. If its interval contains 0 there, the primary's Supported outcome is read as mainly a difference in participation. Checks 4.4.2 to 4.4.5 are read the same way for their primary.

## 6. Reporting

The checks are run by a script in the `ante` package that writes `reports/exploratory-follow-up.md` and `reports/exploratory-follow-up.json`, with the same provenance as the report and this document's SHA-256. The script refuses to run on any other version of this document. Every check in section 4 is reported, each table is labeled descriptive, and the report links back to the outcomes it qualifies.
