# Model Card — Sistema de Prediccion de Riesgo de Credito

> Plantilla basada en el estandar de la industria (Model Risk Management,
> SR 11-7 / Basel).

## 1. Informacion general

- **Nombre del modelo:**
- **Version:**
- **Fecha:**
- **Autor(es):**
- **Proposito de negocio:** (p.ej. estimar probabilidad de default a 12 meses
  para decisiones de originacion de credito al consumo)

## 2. Datos

- **Fuente del dataset:**
- **Periodo cubierto:**
- **Numero de observaciones (train/val/test):**
- **Tasa de default observada:**
- **Variables excluidas por riesgo regulatorio/fairness:**

## 3. Variables del modelo

| Variable | Tipo | IV (Information Value) | Justificacion de negocio |
| -------- | ---- | ---------------------- | ------------------------ |
|          |      |                        |                          |

## 4. Modelos evaluados

| Modelo                    | AUC | Gini | KS | Interpretabilidad |
| ------------------------- | --- | ---- | -- | ----------------- |
| Regresion Logistica (WOE) |     |      |    | Alta              |
| EBM                       |     |      |    | Alta              |
| XGBoost + SHAP            |     |      |    | Media             |

**Modelo seleccionado y justificacion:**

## 5. Interpretabilidad

- Metodo usado:
- Variables mas influyentes (a nivel global):
- Ejemplo de explicacion individual:

## 6. Analisis de sesgo (fair lending)

- Grupos protegidos evaluados:
- Disparate impact ratio por grupo:
- Hallazgos y mitigaciones aplicadas:

## 7. Capas del modelo

- La solicitud se niega automaticamente antes de entrenar al modelo cuando la edad es menor a 18 años
- Igualmente cuando el debt-to-income es > 0.5

## 8. Plan de monitoreo en produccion

- Metrica de drift: PSI (Population Stability Index)
- Frecuencia de revalidacion:
- Umbral de re-entrenamiento:

## 9. Aprobaciones

- Riesgo:
- Cumplimiento:
- Negocio:
