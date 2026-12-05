# %% [markdown]
# # 02 · Línea base con IMS Bearings (Sprint 1, A5 y A6 rehechos)
#
# - Entrenamiento: set 1. Validación: set 2 (partición temporal, sin mezclar sets).
# - Etiqueta: últimas 144 mediciones de cada rodamiento que falla (ver data/README.md).
# - Modelo: regresión logística, la misma línea base de la propuesta.
#
# Ejecutar desde la raíz del repo: python notebooks/02_baseline_ims.py

# %%
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ims import particion_temporal

# %% [markdown]
# ## 1. Cargar la partición temporal

# %%
X_train, y_train, X_val, y_val = particion_temporal()

print("Entrenamiento:", len(X_train), "filas | fallas:", int(y_train.sum()))
print("Validación:   ", len(X_val), "filas | fallas:", int(y_val.sum()))
print("Features:", list(X_train.columns))

# %% [markdown]
# ## 2. Modelo base
#
# `class_weight="balanced"` compensa que las fallas son pocas (alrededor de 3% de las filas).

# %%
modelo = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
)
modelo.fit(X_train, y_train)

# %% [markdown]
# ## 3. Métricas sobre el set 2
#
# Advertencia: el set 2 tiene una sola falla (un rodamiento). Estas métricas son
# indicativas, no concluyentes, y así deben presentarse en el reporte.

# %%
y_pred = modelo.predict(X_val)
y_prob = modelo.predict_proba(X_val)[:, 1]

resultados = {
    "recall_falla": recall_score(y_val, y_pred),
    "f1_falla": f1_score(y_val, y_pred),
    "pr_auc": average_precision_score(y_val, y_prob),
}
print(pd.Series(resultados).round(4))

# %%
print(confusion_matrix(y_val, y_pred))
print()
print(classification_report(y_val, y_pred, digits=3))

# %% [markdown]
# ## 4. Conclusión (A7)
#
# Resultados de la línea base (set 2 como validación):
# - Recall de falla: 0.986 (142 de 144 mediciones de falla).
# - Precisión de falla: 0.319. Genera 303 falsas alarmas sobre 3,792 mediciones sanas.
# - F1 de falla: 0.482. PR-AUC: 0.733, frente a un azar de 0.037.
#
# Advertencias para el reporte:
# - El set 2 tiene una sola falla. Las 144 mediciones positivas son de un mismo
#   rodamiento y son consecutivas, así que equivalen a un solo evento.
# - Las mediciones positivas no son independientes, por lo que el número de filas
#   no refleja el número de eventos.
#
# Propuesta para la meta del Sprint 2: mantener recall >= 0.80 y reducir las falsas
# alarmas. La meta en número se decide con el equipo.
