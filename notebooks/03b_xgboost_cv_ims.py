# %% [markdown]
# # 03b · XGBoost con validación temporal dentro del set 1 (Sprint 2, A2)
#
# - Solo usa el set 1. El set 2 NO se toca aquí: se reserva para la evaluación final (A5).
# - Validación: TimeSeriesSplit ordenado por tiempo (cada pliegue entrena con el pasado
#   y valida con lo que sigue).
# - Etiqueta: últimas 144 mediciones de cada rodamiento que falla (ver data/README.md).
# - Features: las mismas de src/features.py que usa A1.
#
# Ejecutar desde la raíz del repo: python notebooks/03b_xgboost_cv_ims.py

# %%
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from ims import cargar

# %% [markdown]
# ## 1. Cargar el set 1 y ordenarlo por tiempo

# %%
df = cargar("set1").sort_values("tiempo").reset_index(drop=True)
columnas_features = [c for c in df.columns if c not in {"tiempo", "rodamiento", "rms_total", "set", "y"}]
X = df[columnas_features]
y = df["y"]

print("Filas:", len(df), "| fallas:", int(y.sum()))
print("Features:", columnas_features)

# %% [markdown]
# ## 2. Validación temporal interna (4 pliegues)
#
# `scale_pos_weight` se calcula con los datos de entrenamiento de cada pliegue,
# para compensar que las fallas son pocas.

# %%
tscv = TimeSeriesSplit(n_splits=4)
filas = []

for pliegue, (idx_train, idx_val) in enumerate(tscv.split(X), start=1):
    X_tr, y_tr = X.iloc[idx_train], y.iloc[idx_train]
    X_va, y_va = X.iloc[idx_val], y.iloc[idx_val]

    if y_tr.sum() == 0 or y_va.sum() == 0:
        filas.append({"pliegue": pliegue, "nota": "sin fallas en entrenamiento o validación"})
        continue

    pesos = (y_tr == 0).sum() / (y_tr == 1).sum()
    modelo = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=pesos,
        eval_metric="logloss",
        random_state=42,
    )
    modelo.fit(X_tr, y_tr)

    prob = modelo.predict_proba(X_va)[:, 1]
    pred = (prob >= 0.5).astype(int)
    falsas = int(((pred == 1) & (y_va == 0)).sum())

    filas.append({
        "pliegue": pliegue,
        "filas_val": len(X_va),
        "fallas_val": int(y_va.sum()),
        "recall": recall_score(y_va, pred),
        "f1": f1_score(y_va, pred),
        "pr_auc": average_precision_score(y_va, prob),
        "falsas_alarmas": falsas,
    })

resultados_cv = pd.DataFrame(filas)
print(resultados_cv.round(3).to_string(index=False))

# %% [markdown]
# ## 3. Promedio de los pliegues válidos
#
# Advertencia: con pocas fallas por pliegue, estos promedios son muy inestables.
# Sirven para comparar con A1 dentro del mismo set, no como cifra final.

# %%
validos = resultados_cv.dropna(subset=["recall"])
print(validos[["recall", "f1", "pr_auc", "falsas_alarmas"]].mean().round(3))

# %% [markdown]
# ## 4. Resultados de A2
#
# Completar después de ejecutar: promedio del recall, PR-AUC y falsas alarmas
# de la validación temporal interna, y comparación con A1.
