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
│   ├── processed/                # Clean dataset
│   └── external/                 # External sources (credit bureau, etc.)
├── src/
│   ├── data/                     # Data loading and cleaning
│   ├── features/                 # WOE/IV binning
│   ├── models/                   # Training (Logistic, EBM, XGBoost) and evaluation
│   ├── interpretability/         # SHAP and native EBM explainability
│   ├── fairness/                 # Bias audit (disparate impact)
│   └── utils/                    # Metrics: AUC, KS, Gini, PSI
├── api/                          # Scoring API (FastAPI)
├── app/                          # Interactive demo (Streamlit)
├── models/                       # Trained models (.joblib)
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

The pipeline generates `reports/model_comparison.csv` with AUC, Gini and KS
for the three models.

## Design notes

- Protected variables (gender, age group) are **never** used as model input —
  they are only used afterwards, to audit bias.
- WOE/IV binning follows the standard banking industry process for scorecard
  variables.
- `PSI` (Population Stability Index) is implemented in `src/utils/metrics.py`
  for post-deployment drift monitoring.
