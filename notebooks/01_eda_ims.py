# %% [markdown]
# # 01 · Análisis exploratorio de IMS Bearings (Sprint 1, I3 a I6 rehechos)
#
# Set 1 (entrenamiento) y set 2 (validación). El set 3 está excluido (ver data/README.md).
# Ejecutar desde la raíz del repo: python notebooks/01_eda_ims.py
# Las figuras se guardan en data/processed/figuras/ (no se suben a git).

# %%
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))
FIGURAS = RAIZ / "data" / "processed" / "figuras"
FIGURAS.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ims import CONFIG, cargar, leer_senal

# %% [markdown]
# ## 1. Estructura y calidad de los datos (I3)

# %%
sets = {nombre: cargar(nombre) for nombre in CONFIG}
for nombre, df in sets.items():
    print(f"\n{nombre}")
    print("  filas:", len(df), "| rodamientos:", sorted(df["rodamiento"].unique()))
    print("  rango de tiempo:", df["tiempo"].min(), "->", df["tiempo"].max())
    print("  nulos por columna:", int(df.isna().sum().sum()))
    print("  duplicados (tiempo, rodamiento):", int(df.duplicated(["tiempo", "rodamiento"]).sum()))

# %% [markdown]
# ## 2. Intervalos entre mediciones
#
# El README dice que cada 10 minutos, con pausas entre días. Aquí se comprueba.

# %%
for nombre, df in sets.items():
    t = df[df["rodamiento"] == 1]["tiempo"].sort_values().drop_duplicates()
    minutos = (t.diff().dt.total_seconds() / 60).round()
    print(f"\n{nombre}: separación más común (minutos)")
    print(minutos.value_counts().head(6))

# %% [markdown]
# ## 3. Desbalance de clases (I5)

# %%
for nombre, df in sets.items():
    resumen = df.groupby("rodamiento")["y"].agg(["count", "sum"])
    resumen["proporción"] = (resumen["sum"] / resumen["count"]).round(4)
    print(f"\n{nombre}")
    print(resumen.rename(columns={"count": "filas", "sum": "positivos"}))

# %% [markdown]
# ## 4. Tendencia de RMS por rodamiento (I4)
#
# La zona sombreada es la etiqueta de falla (últimas 144 mediciones de cada rodamiento que falla).
# El pico al inicio del rodamiento 4 del set 1 es un transitorio, y hay que decidir qué hacer con él.

# %%
for nombre, df in sets.items():
    fig, ejes = plt.subplots(df["rodamiento"].nunique(), 1, figsize=(12, 2.6 * df["rodamiento"].nunique()), sharex=True)
    ejes = np.atleast_1d(ejes)
    for ax, (rod, sub) in zip(ejes, df.groupby("rodamiento")):
        sub = sub.sort_values("tiempo")
        ax.plot(sub["tiempo"], sub["rms_total"], lw=0.7)
        positivos = sub[sub["y"] == 1]
        if len(positivos):
            ax.axvspan(positivos["tiempo"].min(), positivos["tiempo"].max(), color="red", alpha=0.15)
        ax.set_title(f"{nombre} - rodamiento {rod}")
        ax.set_ylabel("RMS")
    fig.tight_layout()
    fig.savefig(FIGURAS / f"tendencia_{nombre}.png", dpi=120)
    print("guardada:", FIGURAS / f"tendencia_{nombre}.png")

# %% [markdown]
# ## 5. Señales crudas de ejemplo (I4)
#
# Primeros 2,000 puntos de una medición al inicio y otra al final, del rodamiento 3 del set 1 (canal 5).

# %%
carpeta = CONFIG["set1"]["carpeta"]
archivos = sorted(f for f in carpeta.iterdir() if f.is_file())
inicio, final = archivos[0], archivos[-1]

fig, ejes = plt.subplots(2, 1, figsize=(12, 5), sharey=True)
for ax, archivo, etiqueta in [(ejes[0], inicio, "inicio"), (ejes[1], final, "final")]:
    senal = leer_senal(archivo)[:2000, 4]
    ax.plot(senal, lw=0.6)
    ax.set_title(f"Set 1, rodamiento 3, canal 5, {etiqueta}: {archivo.name}")
fig.tight_layout()
fig.savefig(FIGURAS / "senales_set1_rod3.png", dpi=120)

# %% [markdown]
# ## 6. Relación entre features (I6)

# %%
features = ["rms", "desviacion", "valor_pico", "factor_cresta", "curtosis"]
df1 = sets["set1"]
print("\nCorrelación entre features (set 1):")
print(df1[features].corr().round(3))
print("\nCorrelación de cada feature con la etiqueta (set 1):")
print(df1[features + ["y"]].corr()["y"].drop("y").round(3))

# %% [markdown]
# ## 7. Distribución de features por etiqueta

# %%
fig, ejes = plt.subplots(1, len(features), figsize=(3 * len(features), 3.5))
for ax, f in zip(ejes, features):
    datos = [df1.loc[df1["y"] == 0, f], df1.loc[df1["y"] == 1, f]]
    ax.boxplot(datos, tick_labels=["sana", "falla"], showfliers=False)
    ax.set_title(f)
fig.tight_layout()
fig.savefig(FIGURAS / "features_por_etiqueta_set1.png", dpi=120)
print("\nListo. Figuras en:", FIGURAS)
