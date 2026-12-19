"""Corre los 24 casos de prueba de Luis contra el asistente (Sprint 3, A4).

Para cada caso: predice con el modelo final, arma el prompt, llama al LLM, guarda la
respuesta cruda y la valida con src/validar_salida.py. También compara el nivel de
riesgo con el esperado de respuestas_esperadas_set2.json.

Ejecutar desde la raíz del repo:
    python src/evaluar_casos.py
"""
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

from asistente import armar_prompt, llamar_llm  # noqa: E402
from predecir import cargar_modelo, predecir_features  # noqa: E402
from validar_salida import evaluar_lote, resumen  # noqa: E402

CASOS = RAIZ / "data" / "casos_prueba" / "casos_set2.json"
ESPERADAS = RAIZ / "data" / "casos_prueba" / "respuestas_esperadas_set2.json"
SALIDA = RAIZ / "data" / "casos_prueba" / "resultados_asistente_v1"
PAUSA_SEG = 6          # pausa entre llamadas, para no exceder el límite por minuto del plan gratuito
CRITERIO_PCT = 90      # criterio del Sprint 3: al menos 90 % de respuestas con JSON válido


def main():
    paquete = cargar_modelo()
    casos = json.load(open(CASOS, encoding="utf-8"))["casos"]
    esperadas = {r["id"]: r for r in json.load(open(ESPERADAS, encoding="utf-8"))["respuestas"]}
    SALIDA.mkdir(parents=True, exist_ok=True)

    textos, aciertos_nivel, detalle_nivel = {}, 0, []
    for i, caso in enumerate(casos):
        prediccion = predecir_features(caso["features"], paquete)
        prompt = armar_prompt(prediccion, caso["id"], caso["features"])
        try:
            texto = llamar_llm(prompt)
        except Exception as error:  # se registra y se sigue con el siguiente caso
            texto = f"ERROR_LLAMADA: {error}"
        textos[caso["id"]] = texto
        (SALIDA / f"{caso['id']}.txt").write_text(texto, encoding="utf-8")

        nivel_real = None
        try:
            nivel_real = json.loads(texto.strip().strip("`").removeprefix("json").strip())["nivel_riesgo"]
        except Exception:
            pass
        esperado = esperadas[caso["id"]]["nivel_riesgo_esperado"]
        acierto = nivel_real == esperado
        aciertos_nivel += acierto
        detalle_nivel.append((caso["id"], esperado, nivel_real, acierto))
        print(f"{i + 1:2d}/{len(casos)} {caso['id']}: esperado={esperado} obtenido={nivel_real}")
        if i < len(casos) - 1:
            time.sleep(PAUSA_SEG)

    resultado = evaluar_lote(textos, CRITERIO_PCT)
    print("\n" + resumen(resultado))
    print(f"\nNivel de riesgo correcto: {aciertos_nivel} de {len(casos)}")
    print("Casos con nivel incorrecto:")
    for id_caso, esperado, obtenido, acierto in detalle_nivel:
        if not acierto:
            print(f"  {id_caso}: esperado={esperado}, obtenido={obtenido}")


if __name__ == "__main__":
    main()
