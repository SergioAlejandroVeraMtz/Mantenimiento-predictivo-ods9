# %% [markdown]
# # 02 · Línea base (Sprint 1, tareas A5 y A6)
#
# Objetivo: medir qué tan bien predice una regresión logística la falla de
# un equipo. Este resultado es el punto de comparación para los modelos del
# Sprint 2. Si un modelo más complejo no supera esta línea base, no aporta.
#
# Ejecutar desde la carpeta `notebooks/` o desde la raíz del repo.

# %%
import sys
from pathlib import Path

RAIZ = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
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

from data import cargar_datos, particionar

# %% [markdown]
# ## 1. Cargar y particionar
#
# La partición es estratificada (ver `src/data.py`). Esa misma partición se
# usará en todos los modelos del proyecto para que las métricas sean comparables.

# %%
df = cargar_datos()
X_train, X_test, y_train, y_test = particionar(df)

print("Filas de entrenamiento:", len(X_train))
print("Filas de prueba:", len(X_test))
print("Proporción de fallas (entrenamiento):", round(y_train.mean(), 4))
print("Proporción de fallas (prueba):", round(y_test.mean(), 4))

# %% [markdown]
# ## 2. Modelo base: regresión logística
#
# - `StandardScaler` pone todas las variables en la misma escala.
# - `class_weight="balanced"` le da más peso a la clase de falla, que es
#   minoritaria. Sin esto, el modelo puede acertar casi siempre "no falla"
#   y aun así tener buena accuracy.

# %%
modelo = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
)
modelo.fit(X_train, y_train)

# %% [markdown]
# ## 3. Métricas (A6)
#
# Métrica principal: **recall de la clase de falla**. Una falla no detectada
# cuesta más que una falsa alarma.

# %%
y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]

resultados = {
    "recall_falla": recall_score(y_test, y_pred),
    "f1_falla": f1_score(y_test, y_pred),
    "pr_auc": average_precision_score(y_test, y_prob),
}
print(pd.Series(resultados).round(4))

# %%
print(confusion_matrix(y_test, y_pred))
print()
print(classification_report(y_test, y_pred, digits=3))

# %% [markdown]
# ## 4. Conclusión y meta para el Sprint 2 (A7)
#
# **Línea base (regresión logística):**
# - Recall de falla: 0.838. Detecta 57 de las 68 fallas del conjunto de prueba.
# - Precision de falla: 0.141. Genera 347 falsas alarmas.
# - PR-AUC: 0.403, unas 12 veces mejor que el azar (la proporción de fallas es 0.034).
#
# **Meta propuesta para el Sprint 2:**
# - Recall de falla >= 0.80 (se mantiene).
# - Falsas alarmas <= 126 (equivale a precision >= 0.30 con recall 0.80), es decir,
#   reducirlas más de la mitad frente a la línea base.
#
# Conclusión: la línea base ya cumple la meta de recall, por lo que el Sprint 2
# se enfoca en reducir falsas alarmas sin perder detección.
