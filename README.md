# Credit Risk Prediction System with a Focus on Interpretability

Credit scoring project that compares three levels of interpretability
(logistic regression on WOE, Explainable Boosting Machine, and XGBoost
explained with SHAP), including an algorithmic bias audit, a scoring API and
an interactive demo dashboard.

## Repo structure

```
credit-risk-interpretable/
├── config/
│   └── config.yaml              # Central configuration (paths, hyperparameters, columns)
├── data/
│   ├── raw/                     # Raw dataset (auto-generated synthetic if missing)
│   ├── processed/                # Clean dataset, with a train/val/test column
│   └── external/                 # External sources (credit bureau, etc.)
├── src/
│   ├── data/                     # Data loading, split and cleaning
│   ├── features/                 # WOE/IV binning
│   ├── models/                   # Training (Logistic, EBM, XGBoost) and evaluation
│   ├── interpretability/         # SHAP and native EBM explainability
│   ├── fairness/                 # Bias audit (disparate impact)
│   ├── rules/                    # Hard rules applied before the model
│   └── utils/                    # Metrics (AUC, KS, Gini, PSI) and DTI calculation
├── api/                          # Scoring API (FastAPI)
├── app/                          # Interactive demo (Streamlit)
├── models/                       # Trained models and preprocessor (.joblib)
├── reports/
│   ├── figures/                  # Generated SHAP plots
│   └── model_card.md             # Model risk document / model card
├── tests/                        # Unit tests (pytest)
├── pipeline.py                   # End-to-end orchestrator
├── requirements.txt
└── Makefile
```

## How to run it

```bash
# 1. Install dependencies (ideally in a virtualenv)
make install

# 2. Run the full pipeline: data -> features -> models -> SHAP -> fairness
make pipeline

# 3. Start the scoring API
make api          # http://localhost:8000/docs

# 4. Start the interactive demo for the presentation
make app          # opens in the browser

# 5. Run tests
make test
```

If no real dataset is placed in `data/raw/credit_data.csv`, the pipeline
automatically generates a synthetic dataset with the same column structure,
so the whole flow can be run and validated right away.

## What the pipeline compares

| Model                     | Interpretability approach               | When to use it                              |
| ------------------------- | --------------------------------------- | ------------------------------------------- |
| Logistic Regression + WOE | Native (FICO-style scorecard)           | Regulatory standard, maximum explainability |
| EBM (InterpretML)         | Native (additive functions per variable)| Performance/interpretability balance        |
| XGBoost + SHAP            | Post-hoc                                | Maximum performance, case-by-case explanation |

## Generated reports

| File in `reports/`              | Content                                                    |
| ------------------------------- | ---------------------------------------------------------- |
| `model_comparison.csv`          | AUC, Gini, KS, F1 and PSI of the three models              |
| `iv_table.csv`                  | Information Value of each variable and its interpretation  |
| `scorecard.csv`                 | Logistic regression as scorecard points                    |
| `ebm_importance.csv`            | Global importance of each EBM term                         |
| `ebm_shape_functions.csv`       | How much each range of values adds to the EBM score        |
| `fairness_disparate_impact.csv` | Approval rate and disparate impact by gender and age group |
| `figures/`                      | SHAP plots for XGBoost                                     |

## Design notes

- Protected variables (gender, age group) are **never** used as model input —
  they are only used afterwards, to audit bias.
- **No data leakage:** the data is split first. Medians, modes, outlier limits
  and WOE bins are learned from the training set only, then saved and reused by
  the API and the app to score each application.
- WOE/IV binning follows the standard banking industry process for scorecard
  variables.
- `PSI` (Population Stability Index) is implemented in `src/utils/metrics.py`
  for post-deployment drift monitoring. The pipeline reports it between the
  validation and test scores.
