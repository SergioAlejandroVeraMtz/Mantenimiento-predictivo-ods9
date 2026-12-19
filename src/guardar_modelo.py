"""Entrena el modelo final con el set 1 y lo guarda en models/modelo_final.joblib.

Parámetros y umbral de la evaluación final (notebooks/03_modelos_ims.py, A5).
Solo usa el set 1. No se usa el set 2 para entrenar.

Ejecutar desde la raíz del repo:
    python src/guardar_modelo.py
"""
from pathlib import Path

import joblib
from xgboost import XGBClassifier

from ims import cargar

RAIZ = Path(__file__).resolve().parent.parent
RUTA_MODELO = RAIZ / "models" / "modelo_final.joblib"

PARAMETROS = {"max_depth": 6, "learning_rate": 0.10, "n_estimators": 100}
UMBRAL = 0.5
NO_FEATURES = {"tiempo", "rodamiento", "rms_total", "set", "y"}


def entrenar_y_guardar():
    set1 = cargar("set1")
    features = [c for c in set1.columns if c not in NO_FEATURES]

    pesos = (set1["y"] == 0).sum() / (set1["y"] == 1).sum()
    modelo = XGBClassifier(scale_pos_weight=pesos, eval_metric="logloss", random_state=42, **PARAMETROS)
    modelo.fit(set1[features], set1["y"])

    paquete = {
        "modelo": modelo,
        "features": features,
        "umbral": UMBRAL,
        "parametros": PARAMETROS,
        "entrenado_con": "IMS set 1",
    }
    RUTA_MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, RUTA_MODELO)
    print(f"Modelo guardado en {RUTA_MODELO}")
    print("Features:", features)
    print("Umbral:", UMBRAL, "| parámetros:", PARAMETROS)


if __name__ == "__main__":
    entrenar_y_guardar()
