# %% [markdown]
# # 03b · XGBoost con validación entre rodamientos dentro del set 1 (Sprint 2, A2)
#
# - Solo usa el set 1. El set 2 NO se toca aquí: se reserva para la evaluación final (A5).
# - Validación: leave-one-bearing-out. Entrena con un rodamiento y valida con el otro,
#   y luego al revés. Así nunca hay filas del mismo rodamiento en ambos lados.
# - Motivo: las fallas están al final de cada serie. Con cortes solo temporales,
#   el entrenamiento nunca contiene una falla y el modelo no puede aprender.
# - Etiqueta: últimas 144 mediciones de cada rodamiento que falla (ver data/README.md).
# - Features: las mismas de src/features.py que usa A1.
#
# Ejecutar desde la raíz del repo: python notebooks/03b_xgboost_cv_ims.py

# %%
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, recall_score
from xgboost import XGBClassifier

from ims import cargar

# %% [markdown]
# ## 1. Cargar el set 1

# %%
df = cargar("set1")
columnas_features = [c for c in df.columns if c not in {"tiempo", "rodamiento", "rms_total", "set", "y"}]

print("Filas:", len(df), "| fallas:", int(df["y"].sum()))
print(df.groupby("rodamiento")["y"].agg(["count", "sum"]))
print("Features:", columnas_features)

# %% [markdown]
# ## 2. Validación entre rodamientos (2 pliegues)
#
# `scale_pos_weight` se calcula con los datos de entrenamiento de cada pliegue.

# %%
filas = []

for rodamiento in df["rodamiento"].unique():
    es_val = df["rodamiento"] == rodamiento
    tr, va = df[~es_val], df[es_val]

    # Solo se valida en rodamientos con falla: en el set 1, los rodamientos 1 y 2 no fallan.
    if va["y"].sum() == 0:
        continue

    pesos = (tr["y"] == 0).sum() / (tr["y"] == 1).sum()
    modelo = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=pesos,
        eval_metric="logloss",
        random_state=42,
    )
    modelo.fit(tr[columnas_features], tr["y"])

    prob = modelo.predict_proba(va[columnas_features])[:, 1]
    pred = (prob >= 0.5).astype(int)

    filas.append({
        "validado_en": rodamiento,
        "filas_val": len(va),
        "fallas_val": int(va["y"].sum()),
        "recall": recall_score(va["y"], pred),
        "f1": f1_score(va["y"], pred),
        "pr_auc": average_precision_score(va["y"], prob),
        "falsas_alarmas": int(((pred == 1) & (va["y"] == 0)).sum()),
    })

resultados_cv = pd.DataFrame(filas)
print(resultados_cv.round(3).to_string(index=False))

# %% [markdown]
# ## 3. Promedio de los pliegues
#
# Advertencia: cada pliegue tiene una sola falla. Estos promedios son muy inestables.
# Sirven para comparar con A1 dentro del set 1, no como cifra final.

# %%
print(resultados_cv[["recall", "f1", "pr_auc", "falsas_alarmas"]].mean().round(3))

# %% [markdown]
# ## 4. Resultados de A2
#
# Validación entre rodamientos dentro del set 1 (solo rodamientos 3 y 4 tienen falla):
# - Validado en rodamiento 3: recall 0.188, F1 0.249, PR-AUC 0.267, 46 falsas alarmas.
# - Validado en rodamiento 4: recall 0.653, F1 0.370, PR-AUC 0.202, 270 falsas alarmas.
# - Promedio: recall 0.420, F1 0.309, PR-AUC 0.235, 158 falsas alarmas.
#
# Comparación con A1 (Random Forest, evaluado en set 2): recall 0.312, 3 falsas alarmas.
# Los dos números no son comparables directamente: A1 se evaluó en el set 2 y A2 dentro
# del set 1. Lectura: XGBoost detecta más fallas que A1 en el set 1, pero genera muchas
# más falsas alarmas. El ajuste de umbral (A3) es el siguiente paso.
