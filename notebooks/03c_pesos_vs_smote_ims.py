# %% [markdown]
# # 03c · Pesos de clase contra SMOTE, y umbral de decisión (Sprint 2, A3)
#
# - Solo usa el set 1 con validación entre rodamientos (igual que A2). El set 2 NO se toca.
# - Modelo: XGBoost con las features de src/features.py.
# - Dos formas de compensar las pocas fallas:
#     (a) pesos de clase: scale_pos_weight
#     (b) SMOTE: sobremuestreo solo dentro del entrenamiento de cada pliegue
# - Además se barre el umbral de decisión para ver el trade-off recall / falsas alarmas.
#
# Advertencia: solo hay dos pliegues válidos (rodamientos 3 y 4). Los resultados son
# orientativos. Elegir un umbral con estos mismos pliegues es optimista; por eso el
# umbral final se valida después en el set 2 (A5), sin volver a ajustarlo.
#
# Ejecutar desde la raíz del repo: python notebooks/03c_pesos_vs_smote_ims.py

# %%
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, f1_score, recall_score
from xgboost import XGBClassifier

from ims import cargar

# %% [markdown]
# ## 1. Cargar el set 1

# %%
df = cargar("set1")
columnas_features = [c for c in df.columns if c not in {"tiempo", "rodamiento", "rms_total", "set", "y"}]
print("Filas:", len(df), "| fallas:", int(df["y"].sum()))

# %% [markdown]
# ## 2. Entrenar y predecir por pliegue

# %%
def modelo_xgb(scale_pos_weight=1.0):
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )

probs = {"pesos_clase": [], "smote": []}
verdades = []
rodamientos_val = []

for rodamiento in [3, 4]:
    es_val = df["rodamiento"] == rodamiento
    tr, va = df[~es_val], df[es_val]

    X_tr, y_tr = tr[columnas_features], tr["y"]
    X_va, y_va = va[columnas_features], va["y"]

    # (a) pesos de clase
    pesos = (y_tr == 0).sum() / (y_tr == 1).sum()
    m_pesos = modelo_xgb(scale_pos_weight=pesos).fit(X_tr, y_tr)
    probs["pesos_clase"].append(m_pesos.predict_proba(X_va)[:, 1])

    # (b) SMOTE solo sobre el entrenamiento del pliegue
    X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_tr, y_tr)
    m_smote = modelo_xgb().fit(X_sm, y_sm)
    probs["smote"].append(m_smote.predict_proba(X_va)[:, 1])

    verdades.append(y_va.to_numpy())
    rodamientos_val.append(rodamiento)

# %% [markdown]
# ## 3. Métricas por umbral y por método
#
# Se reporta el promedio de los dos pliegues.

# %%
def evaluar(prob_lista, verdad_lista, umbral):
    recalls, f1s, aps, falsas = [], [], [], []
    for prob, y in zip(prob_lista, verdad_lista):
        pred = (prob >= umbral).astype(int)
        recalls.append(recall_score(y, pred))
        f1s.append(f1_score(y, pred))
        aps.append(average_precision_score(y, prob))
        falsas.append(int(((pred == 1) & (y == 0)).sum()))
    return {
        "recall": np.mean(recalls),
        "f1": np.mean(f1s),
        "pr_auc": np.mean(aps),
        "falsas_alarmas": np.mean(falsas),
    }

filas = []
for metodo in probs:
    for umbral in [0.3, 0.5, 0.7]:
        r = evaluar(probs[metodo], verdades, umbral)
        filas.append({"metodo": metodo, "umbral": umbral, **r})

tabla = pd.DataFrame(filas)
print(tabla.round(3).to_string(index=False))

# %% [markdown]
# ## 4. Resultados de A3
#
# Promedio de los dos pliegues (rodamientos 3 y 4), set 1:

# | Método       | Umbral | Recall | F1    | PR-AUC | Falsas alarmas |
# |--------------|--------|--------|-------|--------|----------------|
# | pesos_clase  | 0.3    | 0.424  | 0.311 | 0.235  | 160.5          |
# | pesos_clase  | 0.5    | 0.420  | 0.309 | 0.235  | 158.0          |
# | pesos_clase  | 0.7    | 0.420  | 0.315 | 0.235  | 152.5          |
# | smote        | 0.3    | 0.288  | 0.269 | 0.258  | 134.5          |
# | smote        | 0.5    | 0.222  | 0.226 | 0.258  | 133.0          |
# | smote        | 0.7    | 0.205  | 0.214 | 0.258  | 130.5          |
#
# Lectura:
# - Pesos de clase conservan más recall. SMOTE baja falsas alarmas pero pierde
#   casi la mitad de las fallas detectadas.
# - Subir el umbral a 0.7 con pesos de clase baja las falsas alarmas de 158 a 152.5
#   sin perder recall en promedio. El efecto es pequeño.
# - Ninguna opción cumple recall >= 0.80 dentro del set 1. Es un hallazgo a discutir:
#   la meta de recall puede estar fuera de alcance con estas features.
#
# Decisión propuesta para A5: pesos de clase con umbral 0.5 (o 0.7 si el set 2 lo
# confirma). El umbral final no se reajusta con el set 2.
