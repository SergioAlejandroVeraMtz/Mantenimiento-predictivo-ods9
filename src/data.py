"""Carga y particion del dataset AI4I 2020 Predictive Maintenance.

Tareas del Sprint 1 (A4): funcion de particion estratificada reutilizable.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RUTA_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "raw" / "ai4i2020.csv"

# Columnas que describen la operacion del equipo (features del modelo)
FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Columnas que NO deben entrar al modelo:
# - "UDI" y "Product ID" son identificadores (fuga de informacion sin valor predictivo)
# - Las columnas de tipos de falla (TWF, HDF, PWF, OSF, RNF) revelan la falla
#   que se quiere predecir, asi que se excluyen de los features.
TARGET = "Machine failure"


def cargar_datos(ruta=RUTA_DEFAULT):
    """Lee el CSV y valida que existan las columnas necesarias."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No encuentro {ruta}. Descarga AI4I 2020 y colocalo en data/raw/ "
            "(ver data/README.md)."
        )
    df = pd.read_csv(ruta)
    faltantes = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en el CSV: {faltantes}")
    return df


def particionar(df, test_size=0.2, random_state=42):
    """Particion estratificada de entrenamiento y prueba.

    Estratificar mantiene la misma proporcion de fallas en ambos conjuntos,
    lo cual es importante porque la clase de falla es minoritaria (~3%).
    """
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
