# Sistema de Prediccion de Riesgo de Credito con Enfoque de Interpretabilidad

Proyecto de scoring crediticio que compara tres niveles de interpretabilidad
(regresion logistica sobre WOE, Explainable Boosting Machine, y XGBoost
explicado con SHAP), incluyendo auditoria de sesgo algoritmico, API de
scoring y un dashboard interactivo de demo.

## Estructura del repo

```
credit-risk-interpretable/
├── config/
│   └── config.yaml              # Configuracion central (rutas, hiperparametros, columnas)
├── data/
│   ├── raw/                     # Dataset crudo (se autogenera sintetico si no existe)
│   ├── processed/                # Dataset limpio
│   └── external/                 # Fuentes externas (buro de credito, etc.)
├── src/
│   ├── data/                     # Carga y limpieza de datos
│   ├── features/                 # Binning WOE/IV
│   ├── models/                   # Entrenamiento (Logistica, EBM, XGBoost) y evaluacion
│   ├── interpretability/         # SHAP y explicabilidad nativa de EBM
│   ├── fairness/                 # Auditoria de sesgo (disparate impact)
│   └── utils/                    # Metricas: AUC, KS, Gini, PSI
├── api/                          # API de scoring (FastAPI)
├── app/                          # Demo interactiva (Streamlit)
├── models/                       # Modelos entrenados (.joblib)
├── reports/
│   ├── figures/                  # Graficas SHAP generadas
│   └── model_card.md             # Documento de model risk / model card
├── tests/                        # Tests unitarios (pytest)
├── pipeline.py                   # Orquestador end-to-end
├── requirements.txt
└── Makefile
```

## Como correrlo

```bash
# 1. Instalar dependencias (idealmente en un virtualenv)
make install

# 2. Correr el pipeline completo: datos -> features -> modelos -> SHAP -> fairness
make pipeline

# 3. Levantar la API de scoring
make api          # http://localhost:8000/docs

# 4. Levantar la demo interactiva para la presentacion
make app          # se abre en el navegador

# 5. Correr tests
make test
```

Si no se coloca un dataset real en `data/raw/credit_data.csv`, el pipeline
genera automaticamente un dataset sintetico con la misma estructura de
columnas, para que se pueda correr y validar todo el flujo de inmediato.

## Que compara el pipeline

| Modelo                    | Enfoque de interpretabilidad             | Cuando usarlo                               |
| ------------------------- | ---------------------------------------- | ------------------------------------------- |
| Regresion Logistica + WOE | Nativa (scorecard tipo FICO)             | Estandar regulatorio, maxima explicabilidad |
| EBM (InterpretML)         | Nativa (funciones aditivas por variable) | Balance desempeno/interpretabilidad         |
| XGBoost + SHAP            | Post-hoc                                 | Maximo desempeno, explicacion caso por caso |

El pipeline genera `reports/model_comparison.csv` con AUC, Gini y KS de
los tres modelos.

## Notas de diseno

- Las variables protegidas (genero, grupo de edad) **nunca** se usan como
  input del modelo — solo se usan despues, para auditar sesgo.
- El binning WOE/IV corre el proceso estandar de la industria bancaria
  para variables de scorecard.
- `PSI` (Population Stability Index) esta implementado en `src/utils/metrics.py`
  para monitoreo de drift post-despliegue.
