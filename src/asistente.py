"""Asistente LLM: convierte una predicción del modelo en un diagnóstico en JSON.

Usa el prompt versionado src/prompts/asistente_v1.txt y la API de Anthropic.
La clave va en .env como ANTHROPIC_API_KEY (nunca en el código).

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

import anthropic  # noqa: E402

from ims import cargar  # noqa: E402
from predecir import cargar_modelo, predecir_features  # noqa: E402

load_dotenv(RAIZ / ".env")

RUTA_PROMPT = RAIZ / "src" / "prompts" / "asistente_v1.txt"
MODELO_LLM = os.getenv("LLM_MODEL", "claude-haiku-5-5")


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
    cliente = anthropic.Anthropic()  # lee ANTHROPIC_API_KEY del entorno
    respuesta = cliente.messages.create(
        model=MODELO_LLM,
        max_tokens=800,
        messages=[{"role": "user", "content": armar_prompt(prediccion, id_equipo, lecturas)}],
    )
    texto = respuesta.content[0].text.strip()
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
