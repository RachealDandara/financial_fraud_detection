# Credit card fraud | What should a review team flag?

**Racheal Dandara** · Personal data science portfolio project

[![View Live Dashboard](https://img.shields.io/badge/View%20Live%20Dashboard-087C74?style=for-the-badge&logo=streamlit&logoColor=white)](https://dandara-fraud-analytics.streamlit.app/)

**73 alerts identified 72 of 95 frauds** in a held-out sample of 56,746 transactions. Under a 10-unit false-alarm assumption, the chosen policy reduced estimated cost by **72.6%**. The remaining 23 frauds represent 4,029.38 units of exposure.

[Explore the analysis](notebooks/01_eda.ipynb) · [Compare models](reports/validation.csv) · [Review missed frauds](notebooks/04_insights.ipynb) · [Dashboard source](dashboard/app.py)

[![Streamlit executive overview showing test cost and review workload](reports/figures/dashboard.png)](https://dandara-fraud-analytics.streamlit.app/)

## The decision

A risk operations team has limited review capacity. Which transactions should it flag to minimise missed losses and unnecessary customer interventions?

I compared four classifiers at 199 score cutoffs each. The decision rule adds the value of missed fraud to 10 units for every legitimate transaction flagged. It assumes flagged fraud is fully prevented and correct alerts have no handling cost. The CSV provides no currency field. All amounts below use dataset units and savings are simulated.

| Held-out strategy | Alerts | Frauds caught | Estimated cost |
|---|---:|---:|---:|
| Pass everything | 0 | 0 / 95 | 14,766.31 |
| Weighted XGBoost at 0.895 | 73 | 72 / 95 | 4,039.38 |
| Flag everything | 56,746 | 95 / 95 | 566,510.00 |

The model flagged 10,736.93 in fraud value. Subtracting one 10-unit false alarm gives **10,726.93 in estimated net savings**. Precision was 98.6%, recall was 75.8%, average precision was 0.814 and ROC AUC was 0.968.

**Recommendation** — Pilot the rule in shadow mode so analysts can review its predictions without blocking transactions. Measure actual handling costs, prevented losses and customer friction before rollout. The four largest misses contributed 2,889.16 of missed value. Investigate those cases before proposing a separate high-value review policy.

## Why the model was selected

| Validation candidate | Average precision | Cutoff | Estimated cost |
|---|---:|---:|---:|
| Weighted XGBoost | 0.883 | 0.895 | 1,953.14 |
| XGBoost with SMOTE | 0.877 | 0.520 | 2,062.66 |
| Logistic regression with SMOTE | 0.789 | 0.995 | 2,245.87 |
| Balanced logistic regression | 0.787 | 0.995 | 2,265.87 |

Balanced logistic regression had the highest validation ROC AUC, yet its mistakes cost 312.73 more than weighted XGBoost's. A ranking metric treats fraud cases equally regardless of their value. Cost accounts for the size of each missed transaction.

The cutoff is the cheapest tested validation grid point for the winning model. Scores are uncalibrated. At a false-alarm cost of 1, the preferred cutoff falls to 0.030. The team would review 172 transactions instead of 83 to catch four additional validation frauds. [Inspect the sensitivity analysis](reports/sensitivity.csv).

![Validation precision and recall](reports/figures/03_pr_curves.png)

## Data and analysis

The [ULB credit card dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) covers two days. The local CSV had 284,807 rows, 492 fraud labels and no missing values.

1. [Explore exposure](notebooks/01_eda.ipynb). After cleaning, 34 frauds of at least 500 units contributed 52.4% of fraud value. Meanwhile, 238 frauds below 10 units totalled just 449.31.
2. [Prepare data](notebooks/02_cleaning.ipynb). Removing 1,081 exact repeats excluded 19 fraud labels. No transaction ID establishes whether these were recording errors. Add relative hour, log amount and a zero-amount flag. Exclude raw time and the label from model inputs.
3. [Compare policies](notebooks/03_modeling.ipynb). Stratify into 170,235 training, 56,745 validation and 56,746 test records. Fit scaling and SMOTE inside training pipelines. Select model and cutoff on validation, then evaluate the fixed policy on test.
4. [Explain predictions](notebooks/04_insights.ipynb). V4, V14 and V8 ranked highest by mean absolute SHAP contribution among all test frauds and 2,000 sampled legitimate cases. This sample overrepresents fraud. Anonymised features limit business interpretation.

![SHAP summary for the enriched sample](reports/figures/04_shap_summary.png)

## Repository guide

| Path | Contents |
|---|---|
| [src](src/) | Data preparation, features, model training and cost calculations |
| [notebooks](notebooks/) | Four executed notebooks with findings |
| [reports](reports/) | Aggregate validation results, sensitivity analysis and figures |
| [dashboard](dashboard/) | Streamlit app for exploring the trained policy |
| [tests](tests/) | Pipeline unit tests and a five-page dashboard regression test |

## Run the interactive portfolio

A fresh checkout uses precomputed summaries from the saved weighted XGBoost model. All five pages work without a Kaggle account, model download or training run. The public case explorer displays counts by amount band. The local version adds individual cases when all training outputs are available.

From the repository root in PowerShell, use Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dashboard/requirements.txt
.\.venv\Scripts\python.exe tests/dashboard_smoke.py
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

### Streamlit Community Cloud

In [Community Cloud](https://share.streamlit.io/), create an app from `RachealDandara/financial_fraud_detection`, branch `main`, entry point `dashboard/app.py`. Choose Python 3.13 in Advanced settings. The dashboard directory contains the deployment requirements. No secrets are needed. Check all five pages while signed out before sharing the public URL.

The [portfolio reports](reports/portfolio/) contain grouped exposure by elapsed window, hour and amount interval, a single fixed test policy, and counts and missed value at each of 199 validation cutoffs. Amount intervals distinguish exact whole units from the open interval above them to preserve inclusive slider filters. Exposure totals are stored in hundredths of a dataset unit. Some groups contain one observation. These summaries are intended for this public research dataset only.

## Reproduce the training pipeline

Python 3.13 on Windows was used for the analysis. From the project root with the existing environment and trained model, run the following command.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

For a fresh checkout, clone the repository, open PowerShell in the repository root and place the unzipped Kaggle CSV at `data/raw/creditcard.csv` and run the following commands. Raw data, processed splits and fitted models stay local. No Kaggle API credentials are needed for manual placement.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m src.data_prep
.\.venv\Scripts\python.exe -m src.model
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Once training completes, run `.\.venv\Scripts\python.exe tests/dashboard_smoke.py` in a second terminal from the repository root to check the dashboard interactions. Local row-level scoring needs the three files in `data/processed/` and both `models/best_model.joblib` and `models/best_model.json`. Rerun preparation and training together if the input changes.

To regenerate the analysis figures and comparison tables, open the notebooks in VS Code with the Jupyter extension, select the Python interpreter in `.venv` as the kernel and run all cells in order from 01 through 04. The dashboard screenshot is a separate browser capture. Notebooks 02 and 03 also recreate the splits and model. Only load locally trained, trusted joblib files.

The repository includes the four validation curves and notebook SHAP figures. To reproduce the curves after running notebook 03, run `.\.venv\Scripts\python.exe -m src.validation_curves`. This refits the four candidates using training data, checks the validation results against `reports/validation.csv` and writes `reports/validation_curves.json`. It leaves the saved model untouched. Run `python -m src.export_dashboard` with the full project environment to regenerate the public summaries after training. The exporter checks the published test operating point and validation costs before writing. Keep the report, curves, summaries and SHAP figures together with the same analysis run. The dashboard and regression tests describe this specific portfolio dataset and model.

## Dashboard guide

Use the sidebar to switch pages. On narrow screens, open it with the upper-left arrow. Hover over a KPI help icon for its definition.

- **Executive overview** shows a fixed test policy. The waterfall subtracts flagged fraud value from total exposure and adds false-alarm costs. The result is simulated. Expand the case table to inspect missed frauds, alerts and false alarms.
- **Exposure patterns** filters all cleaned transactions by amount and elapsed window. Hour 2 combines elapsed hours 2 and 26 when both windows are selected. Local clock time is unknown. Reset filters to restore all records.
- **Cost simulator** uses validation data only. Changing the cost selects the lowest-cost grid point, and the cutoff slider supports manual scenarios. Reset restores the published assumptions.
- **Model performance** compares validation candidates, interactive precision–recall curves and fixed-policy confusion matrices. Switch between three SHAP views from notebook 04.
- **Methodology** explains data provenance, cleaning, class imbalance, the cost assumptions and the limits of the two-day observation window.

## Limits and next steps

The stratified random split mixes both days. It cannot measure future drift, seasonality or repeat-customer effects. There are only 95 test frauds and a single observed false alarm. Estimate variability on later time windows before using these figures for staffing. Check partial prevention, handling costs for all alerts and review capacity with operations staff. Synthetic interpolation can also produce fractional binary flags. The winning weighted model used no synthetic records.
