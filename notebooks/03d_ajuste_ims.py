# %% [markdown]
# # 03d · Ajuste de hiperparámetros de XGBoost (Sprint 2, A4)
#
# - Solo usa el set 1 con validación entre rodamientos (rodamientos 3 y 4).
#   El set 2 NO se toca.
# - Modelo: XGBoost con pesos de clase (la opción elegida en A3).
# - Criterio de elección: PR-AUC promedio. No depende del umbral, así que el umbral
#   se decide aparte, en A3 y A5.
# - Rejilla chica a propósito: solo hay dos pliegues con falla, y una rejilla grande
#   sobreajustaría la validación.
#
# Advertencia: con dos pliegues, la elección es frágil. Sirve como punto de partida,
# no como garantía.
#
# Ejecutar desde la raíz del repo: python notebooks/03d_ajuste_ims.py

# %%
import sys
import itertools
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, recall_score
from xgboost import XGBClassifier

from ims import cargar

# %% [markdown]
# ## 1. Cargar el set 1

# %%
df = cargar("set1")
columnas_features = [c for c in df.columns if c not in {"tiempo", "rodamiento", "rms_total", "set", "y"}]

# %% [markdown]
# ## 2. Rejilla y validación entre rodamientos

# %%
rejilla = {
    "max_depth": [2, 4, 6],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 300],
}

def evaluar_params(params):
    filas = []
    for rodamiento in [3, 4]:
        es_val = df["rodamiento"] == rodamiento
        tr, va = df[~es_val], df[es_val]
        pesos = (tr["y"] == 0).sum() / (tr["y"] == 1).sum()
        modelo = XGBClassifier(
            scale_pos_weight=pesos,
            eval_metric="logloss",
            random_state=42,
            **params,
        )
        modelo.fit(tr[columnas_features], tr["y"])
        prob = modelo.predict_proba(va[columnas_features])[:, 1]
        pred = (prob >= 0.5).astype(int)
        filas.append({
            "recall": recall_score(va["y"], pred),
            "f1": f1_score(va["y"], pred),
            "pr_auc": average_precision_score(va["y"], prob),
            "falsas_alarmas": int(((pred == 1) & (va["y"] == 0)).sum()),
        })
    return pd.DataFrame(filas).mean().to_dict()

resultados = []
for valores in itertools.product(*rejilla.values()):
    params = dict(zip(rejilla.keys(), valores))
    resultados.append({**params, **evaluar_params(params)})

tabla = pd.DataFrame(resultados).sort_values("pr_auc", ascending=False).reset_index(drop=True)
print(tabla.round(3).to_string(index=False))

# %% [markdown]
# ## 3. Parámetros elegidos (A4)

# %%
mejor = tabla.iloc[0]
parametros_elegidos = {
    "max_depth": int(mejor["max_depth"]),
    "learning_rate": float(mejor["learning_rate"]),
    "n_estimators": int(mejor["n_estimators"]),
}
print("Mejores parámetros (por PR-AUC promedio):", parametros_elegidos)

# %% [markdown]
# ## 4. Resultados de A4
#
# Parámetros elegidos (mejor PR-AUC promedio, validación entre rodamientos 3 y 4):
# - max_depth = 6, learning_rate = 0.10, n_estimators = 100
# - Recall 0.413, F1 0.304, PR-AUC 0.364, falsas alarmas 156 (umbral 0.5)
#
# Comparación con A2 (max_depth 4, learning_rate 0.05, n_estimators 300):
# - PR-AUC 0.235 -> 0.364. Es la mejora más grande de A4.
# - Recall 0.420 -> 0.413, falsas alarmas 158 -> 156. Prácticamente igual.
#
# Lectura: la mejora está en PR-AUC, que mide la calidad del ranking de riesgo sin
# depender del umbral. Varias combinaciones quedan entre 0.31 y 0.36, así que la
# diferencia entre las mejores es pequeña. Con dos pliegues y una falla por pliegue,
# la elección es frágil; el set 2 (A5) es la prueba real.
