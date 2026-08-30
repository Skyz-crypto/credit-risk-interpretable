"""
Reglas duras (policy cutoffs) de underwriting, evaluadas ANTES del
modelo de ML. Un banco real no deja que un modelo estadistico decida
sobre solicitudes que ya violan una politica de credito basica (DTI
insostenible, menor de edad, etc.): se rechazan de una, sin correr el
modelo ni gastar computo en una explicacion SHAP que no cambiaria la
decision.

Los umbrales viven en config.yaml (seccion hard_rules) para poder
ajustar politica sin tocar codigo.
"""
from typing import List


def evaluate_hard_rules(client: dict, config: dict) -> List[str]:
    """Devuelve la lista de motivos de rechazo por regla dura.
    Lista vacia significa que la solicitud pasa a evaluacion por modelo."""
    rules = config["hard_rules"]
    reasons = []

    if client["debt_to_income"] > rules["max_dti"]:
        reasons.append(
            f"DTI {client['debt_to_income']:.2f} supera el maximo permitido "
            f"({rules['max_dti']:.2f})"
        )

    if client["age"] < rules["min_age"]:
        reasons.append(
            f"Edad {client['age']} menor al minimo permitido ({rules['min_age']})"
        )

    return reasons
