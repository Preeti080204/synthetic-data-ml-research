# When does synthetic data augmentation help?
Preeti Gorial  
Université de Technologie de Troyes (UTT)

My starting question was whether synthetic records could help predict income when real training data was scarce. I began with Adult Census Income, then extended the comparison to bank subscriptions and credit default. The distinction I wanted to test was simple: once a classifier has used every available real example, does adding synthetic data help it predict outcomes for new people?

## Reading the project

1. **01_Report_and_Presentation** contains the four-page IEEE report, the PowerPoint overview and the statistical supplement. Begin with the report. The supplement gives the individual scores, standard deviations and paired confidence intervals.
2. **02_Original_Adult_Study** contains the original report under reports/final, together with the notebooks, source, tests, configuration, Adult data and archived results. Its README and REPRODUCIBILITY guide describe that experiment.
3. **03_Extended_Study** contains the three-dataset experiment. Start with protocol.md for the design and results/paired.csv for the matched comparisons. The editable IEEE manuscript and figures are in paper/.

## What changed

I added Bank Marketing, Default of Credit Card Clients and TVAE. Each generator saw only the available training subset. The classifiers used the same real rows in both conditions, with synthetic records accounting for about 10% of each augmented set. I tested three classifiers at 25%, 50% and 100% real-data availability across five seeds. The evaluation covers ROC-AUC, PR-AUC, F1, balanced accuracy and statistical fidelity.

Among 81 ROC-AUC comparisons, two improved across seeds, 35 declined and 44 were inconclusive. Neither improvement survived correction for multiple comparisons. Six declines remained, all for Gaussian Copula on Adult. All five seeds shared one split per dataset.

## Reproducing the results

From 03_Extended_Study, use Python 3.12 and uv:

```sh
uv sync --frozen
uv run --frozen python review.py
uv run --frozen python reproduce.py --workers 4
```

The review checks the archived results. The last command builds a fresh run and downloads its inputs. To keep the archive portable, fitted model binaries and generated row caches from the original study are available at the pinned [GitHub revision](https://github.com/Preeti080204/synthetic-data-ml-research/tree/e10e9754b4f56fe3dc90df0d29af121ae724b9b1). Each study keeps its original relative paths for code and results.
