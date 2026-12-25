# Credit Risk Prediction System with a Focus on Interpretability

Credit scoring project that compares three levels of interpretability
(logistic regression on WOE, Explainable Boosting Machine, and XGBoost
explained with SHAP), including an algorithmic bias audit, plus a scoring API
and an interactive demo that decide with the logistic regression.

## Repo structure

```
credit-risk-interpretable/
├── credit_risk/                  # The Python package
│   ├── config.py                 # Loads a configuration file
│   ├── scoring.py                # Decision logic shared by the API and the app
│   ├── data/                     # Loading, synthetic data, split and cleaning
│   ├── features/                 # WOE/IV binning
│   ├── models/                   # Training, evaluation and metrics
│   ├── interpretability/         # SHAP and native EBM explainability
│   ├── fairness/                 # Bias audit (disparate impact)
│   └── policy/                   # Hard rules, DTI and policy report
├── api/                          # Scoring API (FastAPI)
├── app/                          # Interactive demo (Streamlit)
├── config/
│   ├── give_me_some_credit.yaml  # Real data (used by the API and the app)
│   └── synthetic.yaml            # Synthetic demo data
├── data/
│   ├── raw/                      # Original datasets
│   └── processed/                # Clean datasets, with a train/val/test column
├── models/                       # Trained models, one folder per configuration
├── reports/                      # Generated reports, one folder per configuration
├── docs/
│   └── model_card.md             # Model risk document / model card
├── tests/                        # Unit tests (pytest)
├── pipeline.py                   # End-to-end orchestrator
├── pyproject.toml                # Test settings
├── requirements.txt
└── Makefile
```

## How to run it

```bash
# 1. Install dependencies (ideally in a virtualenv)
make install

# 2. Run the full pipeline: data -> features -> models -> SHAP -> fairness
make pipeline

# 2b. Same pipeline on real data (see "Real data" below).
#     Required before starting the API or the app.
make train        # python pipeline.py --config config/give_me_some_credit.yaml

# 3. Start the scoring API
make api          # http://localhost:8000/docs

# 4. Start the interactive demo for the presentation
make app          # opens in the browser

# 5. Run tests
make test
```

Without `--config`, the pipeline uses `config/synthetic.yaml`: if
`data/raw/credit_data.csv` does not exist, it generates a synthetic dataset with the same column structure,
so the whole pipeline can be run and validated right away. The API and the app
need the real data.

## Real data

The three models can be trained on the Kaggle dataset
[Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit)
(150,000 borrowers). Download `cs-training.csv` with your Kaggle account into
`data/raw/` and run `make train`. The models and reports go to their own
`give_me_some_credit/` folders inside `models/` and `reports/`.

The loader (`credit_risk/data/give_me_some_credit.py`) corrects known problems of the
file, such as the debt ratio being an amount in dollars when income is missing.

## How the API and the app decide

1. **Hard rules:** age at least 18, and DTI (existing debt plus the payment of
   the requested loan) at most 80%.
2. **Model:** logistic regression on WOE. The application is rejected when the
   probability of default is **14% or more** (`decision.cutoff`).
3. **Manual review:** if the model accepts the risk but the DTI is above 50%,
   the answer is `REVIEW` instead of `APPROVE`.

The limits are in `config/give_me_some_credit.yaml`. The policy reports of the
pipeline measure these three steps together. Since the Kaggle data has no loan
amounts, they use the example loans set in `policy_report`.

The explanation is the model itself: each variable adds or subtracts
`coefficient * WOE` to the log-odds of default.

```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{
  "age": 35, "income_monthly": 6000, "other_monthly_debt": 500,
  "credit_utilization": 0.2, "num_late_30_59": 0, "num_late_60_89": 0,
  "num_late_90": 0, "num_open_credit_lines": 5, "num_real_estate_loans": 1,
  "num_dependents": 0, "loan_amount": 10000, "loan_term_months": 36
}'
```

Amounts are in the currency of the training data, which looks like US dollars.

## What the pipeline compares

| Model                     | Interpretability approach               | When to use it                              |
| ------------------------- | --------------------------------------- | ------------------------------------------- |
| Logistic Regression + WOE | Native (FICO-style scorecard)           | Regulatory standard, maximum explainability |
| EBM (InterpretML)         | Native (additive functions per variable)| Performance/interpretability balance        |
| XGBoost + SHAP            | Post-hoc                                | Maximum performance, case-by-case explanation |

## Generated reports

| File in `reports/<config>/`     | Content                                                    |
| ------------------------------- | ---------------------------------------------------------- |
| `model_comparison.csv`          | AUC, Gini, KS, F1 and PSI of the three models              |
| `cutoff_table.csv`              | Approval and default rate per cutoff, models alone         |
| `policy_outcomes.csv`           | Approved, review and rejected with DTI rules, per cutoff   |
| `policy_fairness.csv`           | Disparate impact of the full policy at the chosen cutoff   |
| `iv_table.csv`                  | Information Value of each variable and its interpretation  |
| `scorecard.csv`                 | Logistic regression as scorecard points                    |
| `ebm_importance.csv`            | Global importance of each EBM term                         |
| `ebm_shape_functions.csv`       | How much each range of values adds to the EBM score        |
| `fairness_disparate_impact.csv` | Disparate impact of the models alone, by protected group   |
| `figures/`                      | SHAP plots for XGBoost                                     |

## Design notes

- Protected variables are only used to audit bias. On real data neither age nor
  age group is a model input (the synthetic demo does use age).
- **No data leakage:** the data is split first. Medians, modes, outlier limits
  and WOE bins are learned from the training set only, then saved and reused by
  the API and the app to score each application.
- **Risk direction is fixed:** in the logistic regression and XGBoost, risk can
  only move as set in `monotone_constraints` (more utilization can never lower
  it). XGBoost also stops when validation stops improving. EBM has no such
  limit.
- WOE/IV binning follows the standard banking industry process for scorecard
  variables.
- `PSI` (Population Stability Index) is implemented in `credit_risk/models/metrics.py`
  for post-deployment drift monitoring. The pipeline reports it between the
  validation and test scores.
