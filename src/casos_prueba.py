"""Selección de casos de prueba del set 2 de IMS Bearings (Sprint 2, tarea C1).

La selección NO usa ningún modelo: solo la etiqueta real, el orden en el tiempo y la
comparación de cada rodamiento contra su propia línea base. Todos los casos son
mediciones reales del set 2 (nada sintético).

Criterios (se documentan también en data/casos_prueba/README.md):
- Línea base: mediana de las primeras N_LINEA_BASE mediciones de cada rodamiento
  (24 horas de operación; el rodamiento aún no muestra deterioro).
- Inicio de degradación del rodamiento que falla: primer punto desde el cual la mediana
  móvil (VENTANA_SUAVIZADO mediciones) del RMS, relativa a su línea base, se queda por
  encima de UMBRAL_DEGRADACION hasta el final. El umbral es el máximo que alcanza esa
  mediana móvil en los tramos de referencia de los 4 rodamientos, redondeado hacia arriba.
- Se excluyen como candidatas las mediciones con RMS menor a la mitad de su línea base:
  son artefactos de grabación al final de la prueba, no degradación.

Advertencia: el set 2 tiene una sola falla (rodamiento 1). Los casos de nivel medio y
alto salen todos del mismo evento.

Ejecutar desde la raíz del repo: python src/casos_prueba.py
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES_VENTANA
from ims import MEDICIONES_ETIQUETA, RAIZ, cargar

COLUMNAS = list(FEATURES_VENTANA)
SALIDA = RAIZ / "data" / "casos_prueba"
ARCHIVO_CASOS = SALIDA / "casos_set2.json"

N_LINEA_BASE = 144          # mediciones (24 h de operación) para la línea base
VENTANA_SUAVIZADO = 36      # mediciones (6 h) de la mediana móvil del RMS
REFERENCIA = slice(144, 451)  # mediciones 145 a 451 (contando desde 1): tramo sano de referencia
FRACCION_ARTEFACTO = 0.5    # RMS < 50 % de la línea base = artefacto de grabación
MINUTOS_POR_MEDICION = 10


def preparar(df):
    """Ordena cada rodamiento en el tiempo y calcula sus razones contra la línea base.

    Devuelve {rodamiento: {"tabla": DataFrame, "base": Series, "falla": bool}}.
    La tabla trae las features, la razón valor/línea base de cada una (columnas
    "razon_<feature>"), el RMS suavizado y la marca de artefacto.
    """
    series = {}
    for rod, g in df.groupby("rodamiento"):
        g = g.sort_values("tiempo").reset_index(drop=True)
        base = g.loc[: N_LINEA_BASE - 1, COLUMNAS].median()
        tabla = g[["tiempo", "y"] + COLUMNAS].copy()
        for c in COLUMNAS:
            tabla["razon_" + c] = g[c] / base[c]
        tabla["artefacto"] = tabla["razon_rms"] < FRACCION_ARTEFACTO
        rms_limpio = tabla["razon_rms"].where(~tabla["artefacto"])
        tabla["rms_suavizado"] = rms_limpio.rolling(
            VENTANA_SUAVIZADO, min_periods=VENTANA_SUAVIZADO // 2
        ).median()
        series[rod] = {"tabla": tabla, "base": base, "falla": bool(tabla["y"].any())}
    return series


def umbral_degradacion(series):
    """Máximo del RMS suavizado en el tramo de referencia de los 4 rodamientos (hacia arriba, 2 decimales)."""
    maximo = max(s["tabla"]["rms_suavizado"].iloc[REFERENCIA].max() for s in series.values())
    return math.ceil(maximo * 100) / 100


def inicio_degradacion(tabla, umbral):
    """Índice (0 = primera medición) desde el cual el RMS suavizado se mantiene sobre el umbral."""
    valido = tabla[tabla["rms_suavizado"].notna()]
    debajo = valido.index[valido["rms_suavizado"] <= umbral]
    return int(debajo.max()) + 1


def contexto(series):
    """Datos comunes de la regla: rodamiento que falla, umbral, inicio de degradación y ventana de falla."""
    con_falla = [r for r, s in series.items() if s["falla"]]
    assert len(con_falla) == 1, f"Se esperaba un solo rodamiento con falla, hay {con_falla}"
    rod = con_falla[0]
    tabla = series[rod]["tabla"]
    umbral = umbral_degradacion(series)
    return {
        "rodamiento_falla": rod,
        "umbral_degradacion": umbral,
        "inicio_degradacion": inicio_degradacion(tabla, umbral),
        "inicio_ventana_falla": len(tabla) - MEDICIONES_ETIQUETA,
        "n_mediciones": len(tabla),
    }


def sensibilidad_inicio(series, ctx, umbrales=(1.01, 1.02, 1.05, 1.10)):
    """Mediciones restantes hasta la falla en el inicio de degradación según el umbral elegido."""
    tabla = series[ctx["rodamiento_falla"]]["tabla"]
    return {str(u): int(ctx["n_mediciones"] - 1 - inicio_degradacion(tabla, u)) for u in umbrales}


def centros(indices, k):
    """k índices repartidos de forma pareja en el interior de la lista (sin los extremos)."""
    indices = list(indices)
    return [indices[int(round((j + 0.5) / k * (len(indices) - 1)))] for j in range(k)]


def repartidos(indices, k):
    """k índices repartidos de forma pareja incluyendo el primero y el último."""
    indices = list(indices)
    return [indices[int(round(p))] for p in np.linspace(0, len(indices) - 1, k)]


def mas_cercano(serie, objetivo, tolerancia=1e-9):
    """Índice del valor más cercano al objetivo. Si hay empate (por ejemplo, la mediana de un
    número par de valores deja a dos equidistantes), gana la medición más antigua.

    Sin este desempate explícito, el resultado dependería de errores de redondeo de la máquina.
    """
    distancia = (serie - objetivo).abs()
    return distancia.index[distancia <= distancia.min() + tolerancia].min()


def seleccionar(series, ctx):
    """Elige los casos con criterios objetivos. Devuelve una lista de diccionarios sin id."""
    rod_f = ctx["rodamiento_falla"]
    tabla_f = series[rod_f]["tabla"]
    ini_deg, ini_ven, n = ctx["inicio_degradacion"], ctx["inicio_ventana_falla"], ctx["n_mediciones"]
    util = ~tabla_f["artefacto"]
    sanos = [r for r in sorted(series) if r != rod_f]

    casos, usados = [], set()

    def agregar(rod, i, estrato, tramo, criterio, dificil=False):
        # Si la medición ya fue elegida por otro criterio, se pasa a la siguiente candidata
        tabla = series[rod]["tabla"]
        while (rod, i) in usados or tabla.loc[i, "artefacto"]:
            i += 1
        usados.add((rod, i))
        casos.append({"rod": rod, "i": i, "estrato": estrato, "tramo": tramo,
                      "criterio": criterio, "dificil": dificil})

    tramo_sano = tabla_f.index[(tabla_f.index >= N_LINEA_BASE) & (tabla_f.index < ini_deg) & util]
    tramo_deg = tabla_f.index[(tabla_f.index >= ini_deg) & (tabla_f.index < ini_ven) & util]
    tramo_ven = tabla_f.index[(tabla_f.index >= ini_ven) & util]

    # --- Nivel bajo ---
    for i in centros(tramo_sano, 3):
        agregar(rod_f, i, "bajo", "sano",
                "Tramo sano del rodamiento que falla, repartido de forma pareja entre la línea base y el inicio de la degradación")
    for rod in sanos:
        i = (REFERENCIA.start + REFERENCIA.stop - 1) // 2
        agregar(rod, i, "bajo", "sano_sin_falla",
                "Rodamiento que no falla en el set 2, en el punto medio del tramo de referencia")
    for rod in sanos:
        t = series[rod]["tabla"]
        ultimas = t.index[(t.index >= n - MEDICIONES_ETIQUETA) & ~t["artefacto"]]
        mediana = t.loc[ultimas, "razon_rms"].median()
        i = mas_cercano(t.loc[ultimas, "razon_rms"], mediana)
        agregar(rod, int(i), "bajo", "sano_sin_falla",
                f"Difícil: rodamiento que no falla, con el RMS en la mediana de sus últimas {MEDICIONES_ETIQUETA} "
                f"mediciones ({mediana:.2f} veces su línea base)", dificil=True)
    i = tabla_f.loc[tramo_sano, "razon_factor_cresta"].idxmax()
    agregar(rod_f, int(i), "bajo", "sano",
            "Difícil: pico aislado en el tramo sano del rodamiento que falla (mayor factor de cresta relativo a su línea base)",
            dificil=True)

    # --- Nivel medio ---
    for i in centros(tramo_deg, 4):
        agregar(rod_f, i, "medio", "degradacion",
                "Etapa de degradación previa a la ventana de falla, repartida de forma pareja")
    agregar(rod_f, int(tramo_deg.max()), "medio", "degradacion",
            "Difícil: última medición antes de las últimas 144 (frontera con el nivel alto)", dificil=True)
    segunda_mitad = tramo_deg[len(tramo_deg) // 2:]
    i = tabla_f.loc[segunda_mitad, "razon_rms"].idxmin()
    agregar(rod_f, int(i), "medio", "degradacion",
            "Difícil: medición de la segunda mitad de la etapa de degradación con el menor RMS relativo (parece poco deteriorada)",
            dificil=True)

    # --- Nivel alto ---
    for i in repartidos(tramo_ven, 7):
        agregar(rod_f, i, "alto", "ventana_falla",
                f"Ventana de las últimas {MEDICIONES_ETIQUETA} mediciones, repartida de forma pareja (incluye ambos extremos)")
    i = tabla_f.loc[tramo_ven, "razon_rms"].idxmin()
    agregar(rod_f, int(i), "alto", "ventana_falla",
            "Difícil: medición de la ventana de falla con el menor RMS relativo (parece poco deteriorada)", dificil=True)
    return casos


def armar_caso(numero, caso, series, ctx):
    """Convierte una selección en el registro final del caso de prueba."""
    rod, i = caso["rod"], caso["i"]
    fila = series[rod]["tabla"].loc[i]
    restantes = int(ctx["n_mediciones"] - 1 - i) if rod == ctx["rodamiento_falla"] else None
    return {
        "id": f"caso_{numero:02d}",
        "rodamiento": int(rod),
        "tiempo": fila["tiempo"].strftime("%Y-%m-%d %H:%M:%S"),
        "indice_medicion": int(i),
        "features": {c: round(float(fila[c]), 6) for c in COLUMNAS},
        "y": int(fila["y"]),
        "mediciones_restantes_hasta_falla": restantes,
        "horas_operacion_restantes": None if restantes is None else round(restantes * MINUTOS_POR_MEDICION / 60, 1),
        "tramo": caso["tramo"],
        "estrato": caso["estrato"],
        "dificil": caso["dificil"],
        "criterio_seleccion": caso["criterio"],
    }


def construir():
    """Arma el contenido completo de casos_set2.json a partir del set 2 real."""
    df = cargar("set2")
    series = preparar(df)
    ctx = contexto(series)
    casos = [armar_caso(k + 1, c, series, ctx) for k, c in enumerate(seleccionar(series, ctx))]

    t = series[ctx["rodamiento_falla"]]["tabla"]
    excluidas = [
        {"rodamiento": int(r), "tiempo": row["tiempo"].strftime("%Y-%m-%d %H:%M:%S"),
         "razon_rms": round(float(row["razon_rms"]), 3)}
        for r, s in series.items() for _, row in s["tabla"][s["tabla"]["artefacto"]].iterrows()
    ]
    return {
        "descripcion": "Casos de prueba del asistente: mediciones reales del set 2 de IMS Bearings (Sprint 2, C1).",
        "advertencia": "El set 2 tiene una sola falla (rodamiento 1). Todos los casos de nivel medio y alto salen de ese único evento.",
        "seleccion_independiente_de_modelos": True,
        "parametros": {
            "n_linea_base": N_LINEA_BASE,
            "ventana_suavizado": VENTANA_SUAVIZADO,
            "referencia_mediciones": [REFERENCIA.start + 1, REFERENCIA.stop],
            "mediciones_ventana_etiqueta": MEDICIONES_ETIQUETA,
            "minutos_por_medicion": MINUTOS_POR_MEDICION,
            "umbral_degradacion": ctx["umbral_degradacion"],
            "sensibilidad_inicio_degradacion": sensibilidad_inicio(series, ctx),
            "rodamiento_falla": ctx["rodamiento_falla"],
            "inicio_degradacion": {
                "indice_medicion": ctx["inicio_degradacion"],
                "tiempo": t.loc[ctx["inicio_degradacion"], "tiempo"].strftime("%Y-%m-%d %H:%M:%S"),
                "mediciones_restantes_hasta_falla": ctx["n_mediciones"] - 1 - ctx["inicio_degradacion"],
            },
            "inicio_ventana_falla": {
                "indice_medicion": ctx["inicio_ventana_falla"],
                "tiempo": t.loc[ctx["inicio_ventana_falla"], "tiempo"].strftime("%Y-%m-%d %H:%M:%S"),
            },
        },
        "mediciones_excluidas_por_artefacto": excluidas,
        "casos": casos,
    }


def guardar(contenido, ruta=ARCHIVO_CASOS):
    """Guarda el JSON con acentos legibles."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(contenido, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ruta


if __name__ == "__main__":
    contenido = construir()
    ruta = guardar(contenido)
    casos = pd.DataFrame(contenido["casos"])
    print(f"{len(casos)} casos guardados en {ruta.relative_to(RAIZ)}")
    print(f"Umbral de degradación: {contenido['parametros']['umbral_degradacion']}")
    print(f"Inicio de degradación: {contenido['parametros']['inicio_degradacion']}")
    print(casos.groupby(["estrato", "dificil"]).size().unstack(fill_value=0))
    print(casos[["id", "rodamiento", "tiempo", "y", "mediciones_restantes_hasta_falla", "estrato", "dificil"]].to_string(index=False))
