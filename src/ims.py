"""Carga del dataset IMS Bearings (NASA) para mantenimiento predictivo.

Uso del proyecto (ver data/README.md):
- Set 1: entrenamiento.
- Set 2: validación.
- Set 3: excluido (la fecha de falla del README no coincide con la tendencia de RMS).

Cada archivo es una captura de 1 segundo (20,480 puntos a 20 kHz). La unidad de
análisis es (archivo, rodamiento): las features de los canales de un mismo rodamiento
se promedian en una sola fila.

Etiqueta: 1 en las últimas MEDICIONES_ETIQUETA mediciones (equivalen a 24 horas de
grabación continua) de cada rodamiento que falla; 0 en cualquier otro caso. Se usa
número de mediciones y no horas de reloj, porque el set 1 tiene pausas entre días.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from features import extraer_features

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw" / "IMS"
PROCESSED = RAIZ / "data" / "processed"

MEDICIONES_ETIQUETA = 144  # 24 horas a una medición cada 10 minutos
# Archivos con RMS por debajo de esta fracción de la mediana del set se descartan
# (son artefactos de grabación, por ejemplo el último punto de cada set con RMS≈0).
FRACCION_ARTEFACTO = 0.01

CONFIG = {
    "set1": {
        "carpeta": RAW / "1st_test",
        # rodamiento -> índices de columna (base 0) de sus canales
        "canales": {1: [0, 1], 2: [2, 3], 3: [4, 5], 4: [6, 7]},
        "fallas": [3, 4],  # rodamientos que fallan al final del experimento
    },
    "set2": {
        "carpeta": RAW / "2nd_test",
        "canales": {1: [0], 2: [1], 3: [2], 4: [3]},
        "fallas": [1],
    },
}


def leer_senal(ruta):
    """Lee un archivo de medición: 20,480 filas, columnas separadas por tabuladores."""
    return pd.read_csv(ruta, sep="\t", header=None).to_numpy(dtype=float)


def filas_archivo(ruta, canales):
    """Features de un archivo, una fila por rodamiento (promedio de sus canales)."""
    senal = leer_senal(ruta)
    filas = []
    for rod, idx in canales.items():
        por_canal = [extraer_features(senal[:, i]) for i in idx]
        promedio = {k: float(np.mean([f[k] for f in por_canal])) for k in por_canal[0]}
        promedio["rodamiento"] = rod
        promedio["rms_total"] = float(np.mean([f["rms"] for f in por_canal]))
        filas.append(promedio)
    return filas


def construir_tabla(nombre_set):
    """Tabla de features para un set, sin etiquetar todavía."""
    cfg = CONFIG[nombre_set]
    registros = []
    for archivo in sorted(cfg["carpeta"].iterdir()):
        if not archivo.is_file():
            continue
        tiempo = datetime.strptime(archivo.name, "%Y.%m.%d.%H.%M.%S")
        for fila in filas_archivo(archivo, cfg["canales"]):
            fila["tiempo"] = tiempo
            registros.append(fila)
    df = pd.DataFrame(registros)
    df["set"] = nombre_set
    return df


def quitar_artefactos(df):
    """Descarta las filas con RMS casi cero frente a la mediana del set."""
    umbral = FRACCION_ARTEFACTO * df["rms_total"].median()
    return df[df["rms_total"] >= umbral].reset_index(drop=True)


def etiquetar(df, fallas):
    """Pone y=1 en las últimas MEDICIONES_ETIQUETA mediciones de cada rodamiento que falla."""
    df = df.copy()
    df["y"] = 0
    for rod in fallas:
        indices = df[df["rodamiento"] == rod].sort_values("tiempo").index[-MEDICIONES_ETIQUETA:]
        df.loc[indices, "y"] = 1
    return df


def cargar(nombre_set, usar_cache=True):
    """Devuelve la tabla etiquetada de un set. Usa caché en data/processed/ si existe."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ruta_cache = PROCESSED / f"{nombre_set}_features.csv"
    if usar_cache and ruta_cache.exists():
        df = pd.read_csv(ruta_cache, parse_dates=["tiempo"])
    else:
        df = construir_tabla(nombre_set)
        df = quitar_artefactos(df)
        df.to_csv(ruta_cache, index=False)
    return etiquetar(df, CONFIG[nombre_set]["fallas"])


def particion_temporal():
    """Entrenamiento con el set 1 y validación con el set 2. Sin mezclar sets."""
    entrenamiento = cargar("set1")
    validacion = cargar("set2")
    columnas_features = [c for c in entrenamiento.columns if c not in {"tiempo", "rodamiento", "rms_total", "set", "y"}]
    return (
        entrenamiento[columnas_features], entrenamiento["y"],
        validacion[columnas_features], validacion["y"],
    )


if __name__ == "__main__":
    for nombre in CONFIG:
        df = cargar(nombre)
        print(f"\n{nombre}: {len(df)} filas (archivo x rodamiento)")
        print(df.groupby("rodamiento")["y"].agg(["count", "sum"]).rename(columns={"count": "filas", "sum": "positivos"}))
