"""Predicción de falla para una ventana de vibración, con el modelo final guardado.

Usa models/modelo_final.joblib (creado por src/guardar_modelo.py).
Las variables clave son importancias globales del modelo. SHAP (C4) llegará después.

Ejecutar desde la raíz del repo, con una fila real del set 2 como demo:
    python src/predecir.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

from features import extraer_features  # noqa: E402
from ims import cargar  # noqa: E402

RUTA_MODELO = RAIZ / "models" / "modelo_final.joblib"


def cargar_modelo(ruta=RUTA_MODELO):
    """Carga el paquete con el modelo, la lista de features y el umbral."""
    return joblib.load(ruta)


def predecir_features(valores, paquete=None):
    """Predice a partir de las features ya calculadas (un dict con las mismas claves)."""
    paquete = paquete or cargar_modelo()
    columnas = paquete["features"]
    X = pd.DataFrame([{c: valores[c] for c in columnas}])
    prob = float(paquete["modelo"].predict_proba(X)[:, 1][0])
    importancias = pd.Series(paquete["modelo"].feature_importances_, index=columnas)
    return {
        "probabilidad_falla": round(prob, 4),
        "alerta": prob >= paquete["umbral"],
        "umbral": paquete["umbral"],
        "variables_mas_influyentes": list(importancias.sort_values(ascending=False).index[:3]),
    }


def predecir_ventana(senal, paquete=None):
    """Predice a partir de una señal cruda (un arreglo 1-D de vibración)."""
    return predecir_features(extraer_features(np.asarray(senal, dtype=float)), paquete)


if __name__ == "__main__":
    paquete = cargar_modelo()
    tabla = cargar("set2")  # trae la columna y (etiqueta), que el caché crudo no tiene
    for etiqueta in [1, 0]:
        fila = tabla[tabla["y"] == etiqueta].iloc[0]
        resultado = predecir_features(fila.to_dict(), paquete)
        print(f"Fila real con y={etiqueta}:", resultado)
