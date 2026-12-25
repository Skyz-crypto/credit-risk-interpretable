# Model Card — Credit Risk Prediction System

> Template based on the industry standard (Model Risk Management,
> SR 11-7 / Basel).

## 1. General information

- **Model name:**
- **Version:**
- **Date:**
- **Author(s):**
- **Business purpose:** (e.g. estimate the 12-month probability of default
  for consumer credit origination decisions)

## 2. Data

- **Dataset source:**
- **Period covered:**
- **Number of observations (train/val/test):**
- **Observed default rate:**
- **Preprocessing:** median (numeric) and mode (categorical) imputation, and
  clipping at percentiles 0.5 - 99.5, all learned from the training set only
- **Variables excluded due to regulatory/fairness risk:**

## 3. Model variables

| Variable | Type | IV (Information Value) | Business justification |
| -------- | ---- | ---------------------- | ---------------------- |
|          |      |                        |                        |

## 4. Models evaluated

| Model                     | AUC | Gini | KS | Interpretability |
| ------------------------- | --- | ---- | -- | ---------------- |
| Logistic Regression (WOE) |     |      |    | High             |
| EBM                       |     |      |    | High             |
| XGBoost + SHAP            |     |      |    | Medium           |

**Selected model and justification:** logistic regression on WOE (Give Me Some
Credit data). Its test AUC is within 0.008 of the best model (0.858 vs. 0.865
for EBM), each decision is explained exactly, and risk moves only in the
expected direction.

## 5. Interpretability

- Method used:
- Most influential variables (global level):
- Example of an individual explanation:

## 6. Bias analysis (fair lending)

- Protected groups evaluated:
- Disparate impact ratio per group: the models alone in
  `reports/<config>/fairness_disparate_impact.csv`, the full policy (DTI rules, cutoff and
  manual review) in `reports/<config>/policy_fairness.csv`
- Findings and mitigations applied:

## 7. Model layers

- The application is automatically denied before running the model when age is under 18
- Likewise when the debt-to-income, including the requested loan, is > 0.8
- The model then rejects when the probability of default is 14% or more
  (breakeven for an assumed 10% margin and 60% loss given default)
- Applications the model accepts with a debt-to-income above 0.5 (up to 0.8)
  go to manual review

## 8. Production monitoring plan

- Drift metric: PSI (Population Stability Index)
- Revalidation frequency:
- Retraining threshold:

## 9. Approvals

- Risk:
- Compliance:
- Business:
