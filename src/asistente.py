"""Asistente LLM: convierte una predicción del modelo en un diagnóstico en JSON.

Usa el prompt versionado src/prompts/asistente_v1.txt y la API de Anthropic.
El proveedor se configura en .env (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL). Por defecto
usa el plan gratuito de Google Gemini, con el formato compatible con OpenAI.

Ejecutar desde la raíz del repo, con una fila real del set 2:
    python src/asistente.py
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

from openai import OpenAI  # noqa: E402

from ims import cargar  # noqa: E402
from predecir import cargar_modelo, predecir_features  # noqa: E402

load_dotenv(RAIZ / ".env")

RUTA_PROMPT = RAIZ / "src" / "prompts" / "asistente_v1.txt"
MODELO_LLM = os.getenv("LLM_MODEL", "gemini-2.5-flash")
URL_LLM = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
CLAVE_LLM = os.getenv("LLM_API_KEY", "")


def armar_prompt(prediccion, id_equipo, lecturas):
    """Rellena la plantilla. Se usa replace y no format, porque la plantilla tiene llaves JSON."""
    plantilla = RUTA_PROMPT.read_text(encoding="utf-8")
    valores = {
        "{id_equipo}": id_equipo,
        "{probabilidad}": str(prediccion["probabilidad_falla"]),
        "{umbral}": str(prediccion["umbral"]),
        "{variables_shap}": ", ".join(prediccion["variables_mas_influyentes"]),
        "{lecturas}": json.dumps(lecturas, ensure_ascii=False),
    }
    for marca, valor in valores.items():
        plantilla = plantilla.replace(marca, valor)
    return plantilla


def consultar_asistente(prediccion, id_equipo, lecturas):
    """Llama al LLM y devuelve el JSON como diccionario. Lanza error si la salida no es JSON válido."""
    cliente = OpenAI(base_url=URL_LLM, api_key=CLAVE_LLM)
    respuesta = cliente.chat.completions.create(
        model=MODELO_LLM,
        max_tokens=800,
        messages=[{"role": "user", "content": armar_prompt(prediccion, id_equipo, lecturas)}],
    )
    texto = respuesta.choices[0].message.content.strip()
    if texto.startswith("```"):
        texto = texto.strip("`").removeprefix("json").strip()
    return json.loads(texto)


if __name__ == "__main__":
    paquete = cargar_modelo()
    tabla = cargar("set2")
    for etiqueta in [1, 0]:
        fila = tabla[tabla["y"] == etiqueta].iloc[0]
        prediccion = predecir_features(fila.to_dict(), paquete)
        lecturas = {c: round(float(fila[c]), 4) for c in paquete["features"]}
        salida = consultar_asistente(prediccion, f"rodamiento-set2-y{etiqueta}", lecturas)
        print(f"\nFila real con y={etiqueta}:")
        print(json.dumps(salida, ensure_ascii=False, indent=2))
