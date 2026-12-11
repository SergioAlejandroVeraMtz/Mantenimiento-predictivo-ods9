"""Validación del formato de salida del asistente (Sprint 2, tarea C3).

El prompt (src/prompts/asistente_v1.txt) exige responder solo con un JSON con estos campos:
nivel_riesgo ("bajo" | "medio" | "alto"), diagnostico (texto), variables_clave (lista de
textos), revisiones_sugeridas (lista de textos) y limitaciones (texto).

Una respuesta es válida si:
- Se puede leer como JSON. Se tolera que venga envuelta en cercas de código markdown
  (```json ... ```), pero cualquier texto extra se reporta como error.
- La raíz es un objeto con los 5 campos requeridos (los campos adicionales se ignoran).
- nivel_riesgo es exactamente "bajo", "medio" o "alto".
- variables_clave y revisiones_sugeridas son listas de textos (pueden estar vacías).
- diagnostico y limitaciones son textos no vacíos.

Criterio del Sprint 3: al menos 95 % de las respuestas del lote con formato válido.
Aquí "válido" incluye el esquema completo, no solo que el JSON se pueda leer; el
porcentaje de JSON legible se reporta aparte.

Uso desde la raíz del repo (un archivo = una respuesta; una carpeta = una respuesta por archivo):
    python src/validar_salida.py ruta/a/respuestas
    python src/validar_salida.py ruta/a/respuesta.json --criterio 95
El código de salida es 0 si el lote cumple el criterio y 1 si no.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

CAMPOS_REQUERIDOS = ("nivel_riesgo", "diagnostico", "variables_clave", "revisiones_sugeridas", "limitaciones")
NIVELES = ("bajo", "medio", "alto")
CAMPOS_TEXTO = ("diagnostico", "limitaciones")
CAMPOS_LISTA = ("variables_clave", "revisiones_sugeridas")
CRITERIO_SPRINT3 = 95.0  # porcentaje mínimo de respuestas válidas
EXTENSIONES = {".json", ".txt", ".md"}

CERCAS = re.compile(r"```[ \t]*[A-Za-z0-9_-]*[ \t]*\n?(.*?)```", re.DOTALL)


def extraer_json(texto):
    """Lee el JSON de una respuesta. Devuelve (objeto, errores); objeto es None si no se pudo leer."""
    if not isinstance(texto, str) or not texto.strip():
        return None, ["la respuesta está vacía"]
    errores = []
    cuerpo = texto.strip()

    bloques = list(CERCAS.finditer(cuerpo))
    if bloques:
        primero = bloques[0]
        fuera = (cuerpo[: primero.start()] + cuerpo[primero.end():]).strip()
        if len(bloques) > 1:
            errores.append("hay más de un bloque de código")
        elif fuera:
            errores.append("hay texto extra fuera de las cercas de código")
        cuerpo = primero.group(1).strip()

    try:
        return json.loads(cuerpo), errores
    except json.JSONDecodeError as exc:
        fallo = f"no es JSON legible ({exc.msg}, línea {exc.lineno}, columna {exc.colno})"

    # JSON rodeado de texto sin cercas: se lee, pero se reporta el texto sobrante
    inicio = cuerpo.find("{")
    if inicio != -1:
        try:
            objeto, largo = json.JSONDecoder().raw_decode(cuerpo[inicio:])
        except json.JSONDecodeError:
            objeto = None
        if objeto is not None:
            sobrante = (cuerpo[:inicio] + cuerpo[inicio + largo:]).strip()
            if sobrante:
                errores.append("hay texto extra o cercas de código incompletas alrededor del JSON")
            return objeto, errores
    return None, errores + [fallo]


def validar_esquema(objeto):
    """Revisa los campos del objeto ya leído. Devuelve la lista de errores (vacía si todo está bien)."""
    if not isinstance(objeto, dict):
        return [f"la raíz debe ser un objeto JSON, no {type(objeto).__name__}"]
    errores = []
    for campo in CAMPOS_REQUERIDOS:
        if campo not in objeto:
            errores.append(f"falta el campo '{campo}'")

    if "nivel_riesgo" in objeto and objeto["nivel_riesgo"] not in NIVELES:
        errores.append(f"nivel_riesgo {objeto['nivel_riesgo']!r} fuera de {{{', '.join(NIVELES)}}}")
    for campo in CAMPOS_TEXTO:
        if campo in objeto and not (isinstance(objeto[campo], str) and objeto[campo].strip()):
            errores.append(f"'{campo}' debe ser un texto no vacío")
    for campo in CAMPOS_LISTA:
        if campo not in objeto:
            continue
        valor = objeto[campo]
        if not isinstance(valor, list):
            errores.append(f"'{campo}' debe ser una lista de textos, no {type(valor).__name__}")
        elif not all(isinstance(x, str) for x in valor):
            errores.append(f"'{campo}' debe contener solo textos")
    return errores


def analizar(texto):
    """Devuelve (objeto o None, errores). El objeto se entrega aunque tenga errores de esquema."""
    objeto, errores = extraer_json(texto)
    if objeto is not None:
        errores = errores + validar_esquema(objeto)
    return objeto, errores


def validar_salida(texto):
    """Valida una respuesta del asistente. Devuelve (es_valido, errores)."""
    _, errores = analizar(texto)
    return len(errores) == 0, errores


def evaluar_lote(salidas, criterio=CRITERIO_SPRINT3):
    """Evalúa un lote de respuestas.

    salidas: diccionario {nombre: texto} o lista de textos. Devuelve un diccionario con el total,
    cuántas son válidas, el porcentaje de válidas, el porcentaje de JSON legible, si cumple el
    criterio, el detalle por respuesta y los errores más frecuentes.
    """
    if not isinstance(salidas, dict):
        salidas = {f"salida_{k + 1}": t for k, t in enumerate(salidas)}
    detalle, legibles, frecuentes = [], 0, Counter()
    for nombre, texto in salidas.items():
        objeto, errores = analizar(texto)
        legibles += objeto is not None
        frecuentes.update(errores)
        detalle.append({"nombre": nombre, "es_valido": not errores, "errores": errores})
    total = len(detalle)
    validos = sum(d["es_valido"] for d in detalle)
    porcentaje = 100.0 * validos / total if total else 0.0
    return {
        "total": total,
        "validos": validos,
        "porcentaje_valido": porcentaje,
        "porcentaje_json_legible": 100.0 * legibles / total if total else 0.0,
        "criterio": criterio,
        "cumple_criterio": total > 0 and porcentaje >= criterio,
        "errores_frecuentes": frecuentes.most_common(),
        "detalle": detalle,
    }


def leer_respuestas(ruta):
    """Lee un archivo (una respuesta) o una carpeta (una respuesta por archivo .json, .txt o .md)."""
    ruta = Path(ruta)
    if ruta.is_dir():
        archivos = sorted(p for p in ruta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES)
    elif ruta.is_file():
        archivos = [ruta]
    else:
        raise FileNotFoundError(f"No existe: {ruta}")
    return {p.name: p.read_text(encoding="utf-8") for p in archivos}


def resumen(resultado):
    """Texto con el resumen del lote para mostrar en consola."""
    lineas = [
        f"Respuestas evaluadas: {resultado['total']}",
        f"Con formato válido: {resultado['validos']} ({resultado['porcentaje_valido']:.1f} %)",
        f"Con JSON legible: {resultado['porcentaje_json_legible']:.1f} %",
        f"Criterio del Sprint 3 (>= {resultado['criterio']:.0f} %): "
        + ("CUMPLE" if resultado["cumple_criterio"] else "NO CUMPLE"),
    ]
    invalidas = [d for d in resultado["detalle"] if not d["es_valido"]]
    if invalidas:
        lineas.append("\nRespuestas con errores:")
        for d in invalidas:
            lineas.append(f"- {d['nombre']}")
            lineas.extend(f"    * {e}" for e in d["errores"])
    return "\n".join(lineas)


def principal(argumentos=None):
    """Interfaz de línea de comandos. Devuelve el código de salida."""
    parser = argparse.ArgumentParser(description="Valida el formato JSON de las respuestas del asistente.")
    parser.add_argument("ruta", help="archivo con una respuesta o carpeta con una respuesta por archivo")
    parser.add_argument("--criterio", type=float, default=CRITERIO_SPRINT3,
                        help="porcentaje mínimo de respuestas válidas (por defecto 95)")
    args = parser.parse_args(argumentos)
    try:
        salidas = leer_respuestas(args.ruta)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    if not salidas:
        print("No se encontraron respuestas (.json, .txt o .md).", file=sys.stderr)
        return 2
    resultado = evaluar_lote(salidas, args.criterio)
    print(resumen(resultado))
    return 0 if resultado["cumple_criterio"] else 1


if __name__ == "__main__":
    sys.exit(principal())
