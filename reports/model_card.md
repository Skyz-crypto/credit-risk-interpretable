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

**Selected model and justification:**

## 5. Interpretability

- Method used:
- Most influential variables (global level):
- Example of an individual explanation:

## 6. Bias analysis (fair lending)

- Protected groups evaluated:
- Disparate impact ratio per group:
- Findings and mitigations applied:

## 7. Model layers

- The application is automatically denied before running the model when age is under 18
- Likewise when the debt-to-income is > 0.5

## 8. Production monitoring plan

- Drift metric: PSI (Population Stability Index)
- Revalidation frequency:
- Retraining threshold:

## 9. Approvals

- Risk:
- Compliance:
- Business:
