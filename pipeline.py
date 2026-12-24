"""
Orchestrator of the full pipeline:
data -> features -> models -> evaluation -> interpretability -> fairness.

Run: python pipeline.py
"""
from pathlib import Path
import joblib
import pandas as pd

from src.data.load_data import load_config, load_raw_data
from src.data.preprocess import prepare_data
from src.features.build_features import (
    fit_woe_binning,
    transform_to_woe,
    get_information_value_table,
)
from src.models.train_logistic import coefficients_to_scorecard, train_logistic_regression
from src.models.train_ebm import train_ebm
from src.models.train_xgboost import train_xgboost
from src.models.evaluate import evaluate_model, build_comparison_table
from src.interpretability.ebm_explainer import get_global_importance, get_shape_functions
from src.interpretability.shap_explainer import (
    compute_shap_values,
    plot_global_summary,
    plot_local_waterfall,
)
from src.fairness.bias_check import audit_protected_attributes


def main():
    config = load_config()
    models_dir = Path(config["paths"]["model_output_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    for directory in (models_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print("1/7 - Loading data...")
    df = load_raw_data(config)

    print("2/7 - Train/val/test split and cleaning...")
    data = prepare_data(df, config)
    X_train, X_val, X_test = data.X_train, data.X_val, data.X_test
    y_train, y_test = data.y_train, data.y_test
    processed_path = Path(config["data"]["processed_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_frame().to_parquet(processed_path)

    print("3/7 - WOE/IV binning...")
    binning_process = fit_woe_binning(X_train, y_train, config)
    iv_table = get_information_value_table(binning_process)
    print(iv_table.to_string(index=False))
    iv_table.to_csv(reports_dir / "iv_table.csv", index=False)
    X_train_woe = transform_to_woe(binning_process, X_train)
    X_val_woe = transform_to_woe(binning_process, X_val)
    X_test_woe = transform_to_woe(binning_process, X_test)

    print("4/7 - Training models...")
    logreg = train_logistic_regression(X_train_woe, y_train, config)

    # EBM and XGBoost work on the original variables with one-hot encoding.
    X_train_enc = pd.get_dummies(X_train)
    X_val_enc = pd.get_dummies(X_val).reindex(columns=X_train_enc.columns, fill_value=0)
    X_test_enc = pd.get_dummies(X_test).reindex(columns=X_train_enc.columns, fill_value=0)

    ebm = train_ebm(X_train_enc, y_train, config)
    xgb = train_xgboost(X_train_enc, y_train, config)

    print("5/7 - Evaluating and comparing...")
    results = [
        evaluate_model(logreg, X_val_woe, X_test_woe, y_test, "Logistic Regression (WOE)"),
        evaluate_model(ebm, X_val_enc, X_test_enc, y_test, "EBM"),
        evaluate_model(xgb, X_val_enc, X_test_enc, y_test, "XGBoost"),
    ]
    comparison = build_comparison_table(results)
    print("\n=== Comparison table (for the presentation) ===")
    print(comparison.to_string(index=False))
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    print("\n6/7 - Generating explainability (scorecard, EBM and SHAP)...")
    scorecard = coefficients_to_scorecard(logreg, list(X_train_woe.columns))
    scorecard.to_csv(reports_dir / "scorecard.csv", index=False)
    get_global_importance(ebm).to_csv(reports_dir / "ebm_importance.csv", index=False)
    get_shape_functions(ebm).to_csv(reports_dir / "ebm_shape_functions.csv", index=False)
    explainer, shap_values = compute_shap_values(xgb, X_test_enc)
    plot_global_summary(shap_values, X_test_enc, figures_dir / "shap_summary.png")
    plot_local_waterfall(
        shap_values, 0, figures_dir / "shap_waterfall_client0.png"
    )

    print("7/7 - Bias audit (fair lending)...")
    y_pred_xgb = xgb.predict(X_test_enc)
    di = audit_protected_attributes(y_pred_xgb, data.protected_test)
    print(di.to_string(index=False))
    di.to_csv(reports_dir / "fairness_disparate_impact.csv", index=False)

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
    main()
