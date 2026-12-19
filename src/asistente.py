"""Asistente LLM: convierte una predicción del modelo en un diagnóstico en JSON.

Usa el prompt versionado src/prompts/asistente_v1.txt y la API de Anthropic.
Usa el plan gratuito de Google Gemini (SDK google-genai). La clave va en .env como
LLM_API_KEY y el modelo en LLM_MODEL.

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

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from ims import cargar  # noqa: E402
from predecir import cargar_modelo, predecir_features  # noqa: E402

load_dotenv(RAIZ / ".env")

RUTA_PROMPT = RAIZ / "src" / "prompts" / "asistente_v1.txt"
MODELO_LLM = os.getenv("LLM_MODEL", "gemini-2.5-flash").removeprefix("models/")
CLAVE_LLM = os.getenv("LLM_API_KEY", "")


def armar_prompt(prediccion, id_equipo, lecturas, razones=None, ruta=RUTA_PROMPT):
    """Rellena la plantilla. Se usa replace y no format, porque la plantilla tiene llaves JSON."""
    plantilla = Path(ruta).read_text(encoding="utf-8")
    valores = {
        "{id_equipo}": id_equipo,
        "{probabilidad}": str(prediccion["probabilidad_falla"]),
        "{umbral}": str(prediccion["umbral"]),
        "{variables_shap}": ", ".join(prediccion["variables_mas_influyentes"]),
        "{lecturas}": json.dumps(lecturas, ensure_ascii=False),
        "{razones}": json.dumps(razones or {}, ensure_ascii=False),
    }
    for marca, valor in valores.items():
        plantilla = plantilla.replace(marca, valor)
    return plantilla


def llamar_llm(prompt):
    """Envía el prompt al modelo y devuelve el texto crudo de la respuesta."""
    cliente = genai.Client(api_key=CLAVE_LLM)
    respuesta = cliente.models.generate_content(
        model=MODELO_LLM,
        contents=prompt,
        config=types.GenerateContentConfig(max_output_tokens=800),
    )
    return respuesta.text.strip()


def consultar_asistente(prediccion, id_equipo, lecturas):
    """Llama al LLM y devuelve el JSON como diccionario. Lanza error si la salida no es JSON válido."""
    texto = llamar_llm(armar_prompt(prediccion, id_equipo, lecturas))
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
