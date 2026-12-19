# Extended study plan • Preeti Gorial • UTT
Fixed before inspecting new classifier scores. Original Adult results were known.
Source revision e10e9754b4f56fe3dc90df0d29af121ae724b9b1.

## Population and design
Adult income above $50K, bank-full.csv subscription (drop duration), credit default
next month (drop ID). Preserve original Adult membership. New datasets use seed 42
stratified 70/15/15 with rounding at the split boundaries. No new tuning.
Use the same real holdout per dataset for every condition. Validation is reserved.
Compare 25%, 50%, 100% of the train partition. For each of 42, 123, 2024, 3407,
777, stratify without replacement and use exactly the same real rows in all arms.
Fit generators to those rows only, including the categorical outcome. Keep every
real row, adding round(n/9) samples to give approximately 10% of the enlarged
set (the historical shared validation choice). No class balancing, replacement
or synthetic-only arm. SDV Gaussian copula with beta marginals, CTGAN and TVAE,
80 epochs each neural model, batch size 500 on CPU, otherwise locked defaults.
Use the original Adult classifier settings for all datasets. No tuning on test.
Run 135 generators and 540 classifiers. Reseed model training, sampling and
subset selection. These replications share a split and are not separate cohorts.

## Endpoints
Primary: ROC-AUC. Additional: trapezoidal area under the precision-recall curve,
positive-class F1 and balanced accuracy at 0.5. Record average precision (AP)
separately. For each condition show mean and sample SD. Compare each augmented
run with real-only at identical dataset, seed, budget and classifier. Report
mean paired change, sample SD and two-sided 95% Student intervals with 4 df.
Use intervals descriptively. Show Holm-adjusted paired t p-values across the 81
comparisons within each metric as a sensitivity check. Five seeds cannot
establish population-level effects. Record exact predictor overlap across
train/test and sensitivity on real test rows with no train predictor match.

## Quality
Compare each generated batch with its fitting subset: feature-wise numeric KS
and categorical total variation (TV), absolute numerical Spearman correlation
gaps over distinct pairs and target prevalence drift. Flag constant columns.
Explore whether smaller errors accompany larger ROC-AUC changes by pairing
the quality of each batch with the mean paired change across classifiers,
reporting results by dataset. This relationship is exploratory, with shared
data and generator-family confounding. Performance losses alone cannot prove
noise as the cause. Never select settings from the held-out results.
