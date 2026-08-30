"""
Orquestador del pipeline completo:
datos -> features -> modelos -> evaluacion -> interpretabilidad -> fairness.

Ejecutar: python pipeline.py
"""
from pathlib import Path
import joblib
import pandas as pd

from src.data.load_data import load_config, load_raw_data
from src.data.preprocess import clean_data, split_data
from src.features.build_features import (
    fit_woe_binning,
    transform_to_woe,
    get_information_value_table,
)
from src.models.train_logistic import train_logistic_regression
from src.models.train_ebm import train_ebm
from src.models.train_xgboost import train_xgboost
from src.models.evaluate import evaluate_model, build_comparison_table
from src.interpretability.shap_explainer import (
    compute_shap_values,
    plot_global_summary,
    plot_local_waterfall,
)
from src.fairness.bias_check import approval_rate_by_group, disparate_impact_ratio


def main():
    config = load_config()
    Path(config["paths"]["model_output_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["paths"]["figures_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["paths"]["reports_dir"]).mkdir(parents=True, exist_ok=True)

    print("1/7 - Cargando datos...")
    df = load_raw_data(config)
    df_clean = clean_data(df, config)

    print("2/7 - Split train/val/test...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_clean, config)

    print("3/7 - Binning WOE/IV...")
    binning_process = fit_woe_binning(X_train, y_train, config)
    iv_table = get_information_value_table(binning_process)
    print(iv_table[["name", "iv"]].head(10).to_string(index=False))
    X_train_woe = transform_to_woe(binning_process, X_train)
    X_test_woe = transform_to_woe(binning_process, X_test)

    print("4/7 - Entrenando modelos...")
    logreg = train_logistic_regression(X_train_woe, y_train, config)

    # EBM y XGBoost trabajan sobre variables originales con one-hot encoding.
    X_train_enc = pd.get_dummies(X_train)
    X_test_enc = pd.get_dummies(X_test).reindex(columns=X_train_enc.columns, fill_value=0)

    ebm = train_ebm(X_train_enc, y_train, config)
    xgb = train_xgboost(X_train_enc, y_train, config)

    print("5/7 - Evaluando y comparando...")
    results = [
        evaluate_model(logreg, X_test_woe, y_test, "Regresion Logistica (WOE)"),
        evaluate_model(ebm, X_test_enc, y_test, "EBM"),
        evaluate_model(xgb, X_test_enc, y_test, "XGBoost"),
    ]
    comparison = build_comparison_table(results)
    print("\n=== Tabla comparativa (para la presentacion) ===")
    print(comparison.to_string(index=False))
    comparison.to_csv(f"{config['paths']['reports_dir']}model_comparison.csv", index=False)

    print("\n6/7 - Generando explicabilidad SHAP para XGBoost...")
    explainer, shap_values = compute_shap_values(xgb, X_test_enc)
    plot_global_summary(shap_values, X_test_enc, f"{config['paths']['figures_dir']}shap_summary.png")
    plot_local_waterfall(
        shap_values, 0, f"{config['paths']['figures_dir']}shap_waterfall_client0.png"
    )

    print("7/7 - Auditoria de sesgo (fair lending)...")
    y_pred_xgb = xgb.predict(X_test_enc)
    protected_test = df_clean.loc[X_test.index, "gender"]
    rates = approval_rate_by_group(y_pred_xgb, protected_test)
    di = disparate_impact_ratio(rates, reference_group=rates.iloc[0]["group"])
    print(di.to_string(index=False))
    di.to_csv(f"{config['paths']['reports_dir']}fairness_disparate_impact.csv", index=False)

    print("\nGuardando modelos y artefactos entrenados...")
    joblib.dump(logreg, f"{config['paths']['model_output_dir']}logistic_model.joblib")
    joblib.dump(ebm, f"{config['paths']['model_output_dir']}ebm_model.joblib")
    joblib.dump(xgb, f"{config['paths']['model_output_dir']}xgboost_model.joblib")
    joblib.dump(binning_process, f"{config['paths']['model_output_dir']}binning_process.joblib")
    joblib.dump(
        list(X_train_enc.columns), f"{config['paths']['model_output_dir']}encoded_columns.joblib"
    )

    print("\nPipeline completo. Revisa reports/ y models/ para los artefactos generados.")


if __name__ == "__main__":
    main()
