"""Respuestas esperadas de los casos de prueba del set 2 (Sprint 2, tarea C2).

Regla reproducible, basada solo en los datos reales y sin usar ningún modelo.
Todos los umbrales salen de los datos y quedan guardados en el JSON de salida para que
cualquiera pueda revisarlos o cambiarlos (sección "decisiones_tomadas").

Nivel de riesgo esperado:
- alto:  rodamiento que falla, dentro de las últimas MEDICIONES_ETIQUETA mediciones.
- medio: rodamiento que falla, ya en degradación (desde el inicio de degradación definido
         en src/casos_prueba.py) pero fuera de las últimas MEDICIONES_ETIQUETA.
- bajo:  todo lo demás (rodamientos que no fallan y tramo sano del que falla).

Variables clave esperadas: features cuya razón contra la línea base de su propio
rodamiento supera el umbral de esa variable (percentil 99 de las razones en el tramo
sano de referencia de los 4 rodamientos). Se ordenan por razón/umbral, de mayor a menor,
y se conservan como máximo MAX_VARIABLES señales distintas. rms y desviacion son casi
idénticas (la señal tiene media cercana a cero), así que cuentan como una sola señal y se
listan las dos. Si ninguna supera su umbral, la lista queda vacía.

Advertencia: el set 2 tiene una sola falla (rodamiento 1). Estas respuestas esperadas son la
versión 1, definida por Luis Angel Arteaga Castillo; los criterios están documentados y
pueden ajustarse si el equipo lo pide.

Ejecutar desde la raíz del repo (después de src/casos_prueba.py):
    python src/respuestas_esperadas.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from casos_prueba import (
    ARCHIVO_CASOS, COLUMNAS, MEDICIONES_ETIQUETA, REFERENCIA, SALIDA,
    contexto, preparar,
)
from ims import RAIZ, cargar

ARCHIVO_RESPUESTAS = SALIDA / "respuestas_esperadas_set2.json"
PERCENTIL_UMBRAL = 0.99   # percentil de las razones en el tramo sano de referencia
MAX_VARIABLES = 3         # máximo de señales distintas entre las variables clave esperadas
GRUPOS_EQUIVALENTES = [("rms", "desviacion")]  # variables casi idénticas: cuentan como una sola señal


def umbrales_variables(series):
    """Umbral de razón por variable: percentil 99 en el tramo de referencia de los 4 rodamientos."""
    razones = pd.concat(
        [s["tabla"].iloc[REFERENCIA][["razon_" + c for c in COLUMNAS]] for s in series.values()]
    )
    return {c: round(float(razones["razon_" + c].quantile(PERCENTIL_UMBRAL)), 3) for c in COLUMNAS}


def nivel_esperado(rod, indice, ctx):
    """Nivel de riesgo según el estado del rodamiento y la cercanía a la falla."""
    if rod != ctx["rodamiento_falla"]:
        return "bajo"
    if indice >= ctx["inicio_ventana_falla"]:
        return "alto"
    if indice >= ctx["inicio_degradacion"]:
        return "medio"
    return "bajo"


def grupo_de(variable):
    """Variables equivalentes (por ejemplo rms y desviacion) comparten grupo."""
    for grupo in GRUPOS_EQUIVALENTES:
        if variable in grupo:
            return grupo
    return (variable,)


def variables_esperadas(razones, umbrales):
    """Variables que superan su umbral, ordenadas por razón/umbral (a 2 decimales) y recortadas a MAX_VARIABLES señales."""
    exceso = {c: razones[c] / umbrales[c] for c in COLUMNAS if razones[c] > umbrales[c]}
    por_grupo = {}
    for c, e in exceso.items():
        por_grupo.setdefault(grupo_de(c), []).append(c)
    puntaje = {g: round(max(exceso[c] for c in miembros), 2) for g, miembros in por_grupo.items()}
    orden = sorted(por_grupo, key=lambda g: (-puntaje[g], COLUMNAS.index(g[0])))[:MAX_VARIABLES]
    return [c for g in orden for c in COLUMNAS if c in por_grupo[g]]


def justificar(caso, nivel, razones, variables, ctx):
    """Justificación de una línea para el caso."""
    rod = caso["rodamiento"]
    rms = f"RMS {razones['rms']:.2f} veces su línea base"
    if rod != ctx["rodamiento_falla"]:
        estado = f"Rodamiento {rod} no falla en el set 2"
    else:
        faltan = caso["mediciones_restantes_hasta_falla"]
        estado = {
            "alto": f"Rodamiento {rod} dentro de las últimas {MEDICIONES_ETIQUETA} mediciones (faltan {faltan})",
            "medio": f"Rodamiento {rod} en degradación previa a la ventana de falla (faltan {faltan})",
            "bajo": f"Rodamiento {rod} en tramo sano, antes del inicio de degradación (faltan {faltan})",
        }[nivel]
    if variables:
        detalle = "; sobre su umbral: " + ", ".join(f"{v} ({razones[v]:.2f}×)" for v in variables)
    else:
        detalle = "; ninguna variable supera su umbral"
    return f"{estado}; {rms}{detalle}."


def decisiones(umbrales, ctx, sensibilidad):
    """Decisiones de criterio que se tomaron en esta versión, para que el equipo las conozca."""
    return [
        "Umbrales por variable: percentil 99 de la razón contra la línea base en el tramo sano de referencia "
        "(mediciones 145 a 451 de los 4 rodamientos). Valores: "
        + ", ".join(f"{c} {u}" for c, u in umbrales.items()) + ".",
        f"Umbral de degradación del RMS suavizado: {ctx['umbral_degradacion']} (1 % sobre la línea base). De él depende "
        f"dónde empieza el nivel medio. Mediciones restantes hasta la falla en el inicio de degradación según el umbral: "
        f"{sensibilidad}.",
        "Rodamientos 2, 3 y 4: se califican 'bajo' porque no fallan en el set 2, aunque en sus últimas 144 mediciones "
        "su RMS está entre 1.16 y 1.28 veces su línea base (casos difíciles de nivel bajo).",
        "rms y desviacion son prácticamente idénticas (la señal tiene media casi cero). Cuentan como una sola "
        "señal dentro del máximo de 3 y se listan las dos. Con el modelo, SHAP puede repartir la importancia "
        "entre ambas de forma arbitraria.",
        "El nivel alto se define por la etiqueta (últimas 144 mediciones). Los casos de la frontera con el nivel "
        "medio tienen features casi iguales a los de la ventana de falla: el nivel cambia por cercanía a la falla, "
        "no porque cambie la señal.",
        "Todo viene de una sola falla (rodamiento 1 del set 2). Los casos medio y alto no son eventos independientes.",
        "Las 'variables clave esperadas' describen qué se desvía más de la línea base en la medición. "
        "No son la causa de la falla ni lo que el modelo usa para decidir; se comparan contra SHAP en C4.",
    ]


def construir():
    """Arma el contenido de respuestas_esperadas_set2.json a partir de los casos de C1."""
    casos = json.loads(ARCHIVO_CASOS.read_text(encoding="utf-8"))["casos"]
    series = preparar(cargar("set2"))
    ctx = contexto(series)
    umbrales = umbrales_variables(series)
    sensibilidad = json.loads(ARCHIVO_CASOS.read_text(encoding="utf-8"))["parametros"]["sensibilidad_inicio_degradacion"]

    respuestas = []
    for caso in casos:
        rod, i = caso["rodamiento"], caso["indice_medicion"]
        fila = series[rod]["tabla"].loc[i]
        assert fila["tiempo"].strftime("%Y-%m-%d %H:%M:%S") == caso["tiempo"], caso["id"]
        razones = {c: float(fila["razon_" + c]) for c in COLUMNAS}
        nivel = nivel_esperado(rod, i, ctx)
        assert nivel == caso["estrato"], f"{caso['id']}: nivel {nivel} distinto del estrato {caso['estrato']}"
        variables = variables_esperadas(razones, umbrales)
        respuestas.append({
            "id": caso["id"],
            "nivel_riesgo_esperado": nivel,
            "variables_clave_esperadas": variables,
            "razones_vs_linea_base": {c: round(v, 3) for c, v in razones.items()},
            "justificacion": justificar(caso, nivel, razones, variables, ctx),
        })

    return {
        "descripcion": "Respuestas esperadas de los casos de casos_set2.json (Sprint 2, C2).",
        "estado": "versión 1, definida por Luis Angel Arteaga Castillo",
        "advertencia": "El set 2 tiene una sola falla (rodamiento 1). Las respuestas salen de reglas basadas en los datos, y los criterios están en 'decisiones_tomadas' por si el equipo quiere ajustarlos.",
        "regla": {
            "linea_base": "mediana de las primeras 144 mediciones de cada rodamiento",
            "razon": "valor de la feature / línea base de su rodamiento",
            "nivel_alto": f"rodamiento que falla, dentro de las últimas {MEDICIONES_ETIQUETA} mediciones",
            "nivel_medio": f"rodamiento que falla, desde el inicio de degradación (índice {ctx['inicio_degradacion']}) hasta antes de las últimas {MEDICIONES_ETIQUETA}",
            "nivel_bajo": "rodamientos que no fallan y tramo sano del que falla",
            "variables_clave": f"features con razón sobre su umbral, ordenadas por razón/umbral, máximo {MAX_VARIABLES} señales distintas",
            "grupos_equivalentes": [list(g) for g in GRUPOS_EQUIVALENTES],
            "percentil_umbral_variables": PERCENTIL_UMBRAL,
            "umbrales_variables": umbrales,
            "umbral_degradacion": ctx["umbral_degradacion"],
            "sensibilidad_inicio_degradacion": sensibilidad,
            "linea_base_por_rodamiento": {
                str(r): {c: round(float(s["base"][c]), 6) for c in COLUMNAS} for r, s in sorted(series.items())
            },
        },
        "decisiones_tomadas": decisiones(umbrales, ctx, sensibilidad),
        "respuestas": respuestas,
    }


if __name__ == "__main__":
    contenido = construir()
    ARCHIVO_RESPUESTAS.write_text(json.dumps(contenido, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(contenido['respuestas'])} respuestas guardadas en {ARCHIVO_RESPUESTAS.relative_to(RAIZ)}")
    print("Umbrales por variable:", contenido["regla"]["umbrales_variables"])
    for r in contenido["respuestas"]:
        print(r["id"], r["nivel_riesgo_esperado"], r["variables_clave_esperadas"])
