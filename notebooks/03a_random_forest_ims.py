# %% [markdown]
# # 03a · Random Forest con IMS Bearings (Sprint 2, A1)
#
# - Entrenamiento: set 1. Validación: set 2 (partición temporal, sin mezclar sets).
# - Etiqueta: últimas 144 mediciones de cada rodamiento que falla (ver data/README.md).
# - Modelo A1: Random Forest con las features de src/ims.py (vibración).
# - Hiperparámetros por defecto en esta primera corrida. El ajuste (A4) usará
#   validación cruzada temporal dentro del set 1, no el set 2.
#
# Ejecutar desde la raíz del repo: python notebooks/03a_random_forest_ims.py

# %%
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

from ims import particion_temporal

# %% [markdown]
# ## 1. Cargar la partición temporal

# %%
X_train, y_train, X_val, y_val = particion_temporal()

print("Entrenamiento:", len(X_train), "filas | fallas:", int(y_train.sum()))
print("Validación:   ", len(X_val), "filas | fallas:", int(y_val.sum()))
print("Features:", list(X_train.columns))

# %% [markdown]
# ## 2. Random Forest (A1)
#
# `class_weight="balanced"` compensa que las fallas son pocas, igual que en la línea base.

# %%
modelo = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
modelo.fit(X_train, y_train)

# %% [markdown]
# ## 3. Métricas sobre el set 2
#
# Advertencia: el set 2 tiene una sola falla (un rodamiento). Estas métricas son
# indicativas, no concluyentes.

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
matriz = confusion_matrix(y_val, y_pred)
print(matriz)
print("Falsas alarmas:", int(matriz[0, 1]))
print()
print(classification_report(y_val, y_pred, digits=3))

# %% [markdown]
# ## 4. Comparación con la línea base
#
# Línea base (regresión logística, Sprint 1): recall 0.986, precisión 0.319,
# F1 0.482, PR-AUC 0.733, 303 falsas alarmas.
# Meta de Sprint 2: recall >= 0.80 y falsas alarmas <= 150.
#
# Resultados de A1 (Random Forest, parámetros por defecto, set 2 como validación):
- Recall de falla: 0.312 (45 de 144 mediciones detectadas, 99 perdidas).
- Precisión de falla: 0.938. Falsas alarmas: 3 sobre 3,792 mediciones sanas.
- F1 de falla: 0.469. PR-AUC: 0.629, frente a 0.733 de la línea base.

Lectura: el modelo es muy conservador. Casi no genera falsas alarmas, pero no
cumple la meta de recall >= 0.80. El ajuste del umbral (A3) se hace solo con
validación temporal dentro del set 1, nunca mirando el set 2.
