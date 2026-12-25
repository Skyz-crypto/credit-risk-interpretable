"""
Orchestrator of the full pipeline:
data -> features -> models -> evaluation -> interpretability -> fairness.

Synthetic demo data: python pipeline.py
Real data:           python pipeline.py --config config/give_me_some_credit.yaml
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd

from credit_risk.config import load_config
from credit_risk.data.load import load_raw_data
from credit_risk.data.preprocess import prepare_data
from credit_risk.features.woe import (
    fit_woe_binning,
    transform_to_woe,
    get_information_value_table,
)
from credit_risk.models.train_logistic import coefficients_to_scorecard, train_logistic_regression
from credit_risk.models.train_ebm import train_ebm
from credit_risk.models.train_xgboost import train_xgboost
from credit_risk.models.evaluate import evaluate_model, build_comparison_table, build_cutoff_table
from credit_risk.interpretability.ebm_explainer import get_global_importance, get_shape_functions
from credit_risk.interpretability.shap_explainer import (
    compute_shap_values,
    plot_global_summary,
    plot_local_waterfall,
)
from credit_risk.fairness.bias_check import audit_protected_attributes
from credit_risk.policy.report import build_policy_report


CUTOFFS = [0.03, 0.05, 0.08, 0.10, 0.14, 0.20, 0.30, 0.50]


def main(config_path: str = "config/synthetic.yaml"):
    config = load_config(config_path)
    models_dir = Path(config["paths"]["model_output_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    for directory in (models_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print("1/8 - Loading data...")
    df = load_raw_data(config)

    print("2/8 - Train/val/test split and cleaning...")
    data = prepare_data(df, config)
    X_train, X_val, X_test = data.X_train, data.X_val, data.X_test
    y_train, y_test = data.y_train, data.y_test
    print(f"Rows: train {len(X_train)}, val {len(X_val)}, test {len(X_test)}")
    print(f"Default rate: {y_train.mean():.2%}")
    processed_path = Path(config["data"]["processed_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_frame().to_parquet(processed_path)

    print("3/8 - WOE/IV binning...")
    binning_process = fit_woe_binning(X_train, y_train, config)
    iv_table = get_information_value_table(binning_process)
    print(iv_table.to_string(index=False))
    iv_table.to_csv(reports_dir / "iv_table.csv", index=False)
    X_train_woe = transform_to_woe(binning_process, X_train)
    X_val_woe = transform_to_woe(binning_process, X_val)
    X_test_woe = transform_to_woe(binning_process, X_test)

    print("4/8 - Training models...")
    logreg = train_logistic_regression(X_train_woe, y_train, config)

    # EBM and XGBoost work on the original variables with one-hot encoding.
    X_train_enc = pd.get_dummies(X_train)
    X_val_enc = pd.get_dummies(X_val).reindex(columns=X_train_enc.columns, fill_value=0)
    X_test_enc = pd.get_dummies(X_test).reindex(columns=X_train_enc.columns, fill_value=0)

    ebm = train_ebm(X_train_enc, y_train, config)
    xgb = train_xgboost(X_train_enc, y_train, X_val_enc, data.y_val, config)
    print(f"XGBoost stopped at {xgb.best_iteration + 1} trees")

    print("5/8 - Evaluating and comparing...")
    cutoff = config["decision"]["cutoff"]
    results = [
        evaluate_model(logreg, X_val_woe, X_test_woe, y_test, "Logistic Regression (WOE)", cutoff),
        evaluate_model(ebm, X_val_enc, X_test_enc, y_test, "EBM", cutoff),
        evaluate_model(xgb, X_val_enc, X_test_enc, y_test, "XGBoost", cutoff),
    ]
    comparison = build_comparison_table(results)
    print("\n=== Comparison table (for the presentation) ===")
    print(comparison.to_string(index=False))
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    probabilities = {
        "Logistic Regression (WOE)": logreg.predict_proba(X_test_woe)[:, 1],
        "EBM": ebm.predict_proba(X_test_enc)[:, 1],
        "XGBoost": xgb.predict_proba(X_test_enc)[:, 1],
    }
    cutoff_table = build_cutoff_table(probabilities, y_test, CUTOFFS)
    print("\n=== Cutoff table (models alone, without the DTI rules) ===")
    print(cutoff_table.to_string(index=False))
    cutoff_table.to_csv(reports_dir / "cutoff_table.csv", index=False)

    print("\n6/8 - Generating explainability (scorecard, EBM and SHAP)...")
    scorecard = coefficients_to_scorecard(logreg, list(X_train_woe.columns))
    scorecard.to_csv(reports_dir / "scorecard.csv", index=False)
    get_global_importance(ebm).to_csv(reports_dir / "ebm_importance.csv", index=False)
    get_shape_functions(ebm).to_csv(reports_dir / "ebm_shape_functions.csv", index=False)
    explainer, shap_values = compute_shap_values(xgb, X_test_enc)
    plot_global_summary(shap_values, X_test_enc, figures_dir / "shap_summary.png")
    plot_local_waterfall(
        shap_values, 0, figures_dir / "shap_waterfall_client0.png"
    )

    print("7/8 - Bias audit of the models alone, without the DTI rules...")
    audits = []
    for name, prob in probabilities.items():
        audit = audit_protected_attributes((prob >= cutoff).astype(int), data.protected_test)
        audit.insert(0, "model", name)
        audits.append(audit)
    di = pd.concat(audits, ignore_index=True)
    print(f"Cutoff: {cutoff}")
    print(di.to_string(index=False))
    di.to_csv(reports_dir / "fairness_disparate_impact.csv", index=False)

    print("\n8/8 - Policy report: DTI rules, cutoff and manual review together...")
    # For logistic regression, the model that the API and the app use.
    outcomes, policy_audit, without_dti = build_policy_report(
        data.raw_test,
        X_test,
        y_test,
        data.protected_test,
        data.preprocessor,
        lambda X: logreg.predict_proba(transform_to_woe(binning_process, X))[:, 1],
        config,
        CUTOFFS,
    )
    outcomes.to_csv(reports_dir / "policy_outcomes.csv", index=False)
    policy_audit.to_csv(reports_dir / "policy_fairness.csv", index=False)
    if without_dti:
        print(f"Left out: {without_dti} borrowers without income (no DTI)")
    print(f"Shares of applicants at cutoff {cutoff}:")
    print(outcomes[outcomes["cutoff"] == cutoff].to_string(index=False))
    alerts = policy_audit[policy_audit["alert"]]
    print("\nGroups below 80% of the best group's approval rate:")
    print(alerts.to_string(index=False) if len(alerts) else "none")

    print("\nSaving trained models and artifacts...")
    joblib.dump(logreg, models_dir / "logistic_model.joblib")
    joblib.dump(ebm, models_dir / "ebm_model.joblib")
    joblib.dump(xgb, models_dir / "xgboost_model.joblib")
    joblib.dump(data.preprocessor, models_dir / "preprocessor.joblib")
    joblib.dump(binning_process, models_dir / "binning_process.joblib")
    joblib.dump(
        list(X_train_enc.columns), models_dir / "encoded_columns.joblib"
    )

    print("\nPipeline complete. Check reports/ and models/ for the generated artifacts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare the three models.")
    parser.add_argument("--config", default="config/synthetic.yaml", help="configuration file")
    main(parser.parse_args().config)
