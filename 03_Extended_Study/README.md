# When Does Synthetic Data Augmentation Help?

**Preeti Gorial**  
Université de Technologie de Troyes (UTT) · Projet Étudiant · 2026–2027

This folder contains the three-dataset extension of the Adult study. The conference-style paper is a draft for supervisor review. The study compares adding synthetic records with keeping the same real training rows alone. All test observations are real.

## Read the results

Start with the IEEE-format PDF. The supplement gives every condition's mean and sample SD, the paired effects and their 95% intervals, and the statistical quality measures. Pages 1–3 cover Adult, 4–6 cover Bank, and 7–9 cover Credit. No software is needed to read the PDFs or CSV files.

The unit of comparison is one **dataset × real training budget × classifier × generator**. Each of the 81 contrasts uses five matched seeds. The 540 scores comprise 135 real-only fits and 405 augmented fits. Each synthetic batch is shared across the three classifiers. A 10% synthetic share means adding round(n/9) rows while retaining all n real observations. At 100% real availability, rows are still added.

### Example of a lookup

To check TVAE on Credit with a quarter of the real training rows and random forest, use dataset=credit, budget=25, model=RF and method=tvae. Compare it with method=real at the same seed. In paired.csv, use metric=roc_auc to read the mean of the five differences and its limits. A difference of 0.001 in the CSV is 0.10 percentage points in the supplement.

### Files in results/

| File | What it contains |
| --- | --- |
| partitions.csv, sources.json | Split sizes, outcome counts and file checksums |
| audit.csv | Training and holdout row-set hashes, budget sizes and overlap checks |
| generation.csv | Training-file and sample hashes, fit times and epoch counts |
| runs.csv | Per-run scores, confusion counts, overlap sensitivity, seeds and provenance |
| summary.csv | Means, sample SD and intervals for each training condition |
| changes.csv, paired.csv | Seed-level changes and matched intervals, including adjusted p-values |
| quality.csv, quality_summary.csv | Batch errors and their summaries |
| feature_quality.csv, pair_quality.csv | Per-column distribution distances and per-pair correlations |
| quality_vs_gain.csv, associations.csv | One outcome per batch and exploratory rank correlations |
| target_associations.csv, target_vs_gain.csv | Additional feature–outcome diagnostic and matched utility |
| test_case_intervals.csv | ROC-AUC sensitivity to finite test cases, keeping fitted models fixed |
| environment.json, verification.json | Software versions and prediction-level verification record |
| original_adult_baselines.csv | Fifteen archived Adult reference scores from the original project |

Scores use proportions. PR-AUC is trapezoidal area. AP is average precision and is listed separately. The roc_unseen column excludes exact predictor matches to the full training split. Empty correlation entries are undefined for constant columns. Empty warning entries indicate no fit warning. The sample SD uses four degrees of freedom. Reported interval directions are descriptive. A zero-variance comparison has no t-test p-value.

## Audit without training

Use Python 3.12 and uv, from the folder containing this README. The study ran on Apple silicon with CPU workers. XGBoost on macOS may require the OpenMP runtime supplied by Homebrew's libomp package.

```bash
uv sync --frozen
uv run --frozen python review.py
uv run --frozen python -m pytest test_study.py
```

The review checks all row counts, matched identifiers, metric ranges, confusion counts, feature-error summaries, paired differences and reported intervals. The tests that require the raw partitions skip in the lightweight release until prepare.py has run. The full pipeline runs them after data preparation. The verification record comes from rescoring stored probabilities on the experiment machine. Row-level predictions, raw data, fitted models and synthetic tables are excluded from the shareable archive. Reproduction regenerates the data and predictions locally.

## Reproduce from source

```bash
uv run --frozen python reproduce.py --workers 4
```

This creates a fresh timestamped directory. The launcher downloads data, checks splits, runs tests, fits 135 generators and 540 classifiers, verifies predictions, rebuilds tables, and renders the figures and supplement. Internet access is required for the first download. Runtime varies by machine. Reducing the worker count saves memory. Numeric results may differ across hardware and library implementations. A repeat does not automatically rewrite the scientific discussion.

For an interrupted generation run, go to the new directory, activate the original environment and run the remaining commands in order. Only matching generator caches are reused. The scoring stage refits all classifiers.

```bash
python generate.py --workers 4
python evaluate.py --workers 4
python analyse.py
python verify.py
python diagnostics.py
python review.py
python figures.py
python supplement.py
```

To rebuild just the original figures and supplement from archived CSV files, run figures.py and supplement.py in the folder containing this README. Run python paper/tables.py to regenerate the manuscript tables. From the paper folder, compile main.tex with Tectonic or a standard IEEEtran LaTeX environment. The two figure PDFs are included. The paper text describes the saved run. Check the target venue's author and page-limit rules before submission.

## Data and scope

- [Adult](https://doi.org/10.24432/C5XW20), B. Becker and R. Kohavi. Pooled inputs and fixed split from the [original study](https://github.com/Preeti080204/synthetic-data-ml-research/tree/e10e9754b4f56fe3dc90df0d29af121ae724b9b1).
- [Bank Marketing](https://doi.org/10.24432/C5K306), S. Moro, P. Rita and P. Cortez. The 45,211-row bank-full.csv file is used. Call duration is excluded.
- [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), I. Yeh. The ID is excluded. Payment-status codes are categorical.

See protocol.md for design choices. The two new splits are stratified by outcome with seed 42. The original Adult test set had been examined previously. Five random seeds measure variability on each fixed split. They do not measure performance across five independent populations. Distributional similarity is neither a privacy assessment nor a guarantee that synthetic samples are safe to publish.
