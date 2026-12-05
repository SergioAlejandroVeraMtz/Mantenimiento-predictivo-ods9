# %% [markdown]
# # 03e · Evaluación final sobre el set 2 (Sprint 2, A5)
#
# - Entrenamiento: set 1 completo (rodamientos 3 y 4 tienen falla).
# - Evaluación: set 2. Es la única vez que se usa para medir el modelo final.
# - Modelo: XGBoost con pesos de clase y los parámetros de A4
#   (max_depth=6, learning_rate=0.10, n_estimators=100).
# - Umbral: 0.5, fijado antes de ver el set 2. No se reajusta con este resultado.
#
# Advertencia: el set 2 tiene una sola falla (un rodamiento, 144 mediciones consecutivas).
# Estas métricas son indicativas y no concluyentes.
#
# Ejecutar desde la raíz del repo: python notebooks/03e_evaluacion_final_ims.py

# %%
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from ims import cargar

UMBRAL = 0.5
PARAMETROS = {"max_depth": 6, "learning_rate": 0.10, "n_estimators": 100}

# %% [markdown]
# ## 1. Entrenar con el set 1 completo

# %%
set1 = cargar("set1")
set2 = cargar("set2")
columnas_features = [c for c in set1.columns if c not in {"tiempo", "rodamiento", "rms_total", "set", "y"}]

pesos = (set1["y"] == 0).sum() / (set1["y"] == 1).sum()
modelo = XGBClassifier(
    scale_pos_weight=pesos,
    eval_metric="logloss",
    random_state=42,
    **PARAMETROS,
)
modelo.fit(set1[columnas_features], set1["y"])

print("Entrenamiento (set 1):", len(set1), "filas | fallas:", int(set1["y"].sum()))
print("Validación final (set 2):", len(set2), "filas | fallas:", int(set2["y"].sum()))

# %% [markdown]
# ## 2. Métricas sobre el set 2 con el umbral fijado

# %%
prob = modelo.predict_proba(set2[columnas_features])[:, 1]
pred = (prob >= UMBRAL).astype(int)
y = set2["y"]

resultados = {
    "recall_falla": recall_score(y, pred),
    "precision_falla": precision_score(y, pred),
    "f1_falla": f1_score(y, pred),
    "pr_auc": average_precision_score(y, prob),
}
print(pd.Series(resultados).round(4))

# %%
matriz = confusion_matrix(y, pred)
print(matriz)
print("Falsas alarmas:", int(matriz[0, 1]))
print()
print(classification_report(y, pred, digits=3))

# %% [markdown]
# ## 3. Resultados de A5
#
# Resultados sobre el set 2 (XGBoost, umbral 0.5):
# - Recall de falla: 0.424 (61 de 144 detectadas, 83 perdidas).
# - Precisión de falla: 0.772. F1: 0.547. PR-AUC: 0.648.
# - Matriz de confusión: TN 3774, FP 18, FN 83, TP 61.
# - Falsas alarmas: 18.
#
# Frente a la línea base (regresión logística: recall 0.986, 303 falsas alarmas):
# - Reduce las falsas alarmas en más de 90% (303 -> 18).
# - Pierde recall: detecta 61 fallas de 144, contra 142 de la línea base.
#
# Frente a la meta del Sprint 2:
# - Falsas alarmas <= 150: cumple (18).
# - Recall >= 0.80: NO cumple (0.424).
#
# Advertencia: el set 2 tiene una sola falla. Este resultado es un solo evento, no una
# estimación confiable. No se reajustó el umbral con el set 2: cualquier cambio de umbral
# debe elegirse dentro del set 1 para no contaminar la evaluación.
