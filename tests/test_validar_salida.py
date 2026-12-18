"""Pruebas ligeras de src/validar_salida.py (Sprint 2, tarea C3).

Casos válidos: los dos ejemplos few-shot de src/prompts/asistente_v1.txt.
Casos inválidos: versiones mínimamente rotas de esos mismos JSON. No se inventa ninguna
lectura de sensores.

Ejecutar desde la raíz del repo, con o sin pytest:
    python -m pytest tests/test_validar_salida.py -q
    python tests/test_validar_salida.py
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

from validar_salida import evaluar_lote, extraer_json, validar_salida  # noqa: E402


def ejemplos_few_shot():
    """Lee los JSON de la sección de ejemplos del prompt, sin modificarlo."""
    prompt = (RAIZ / "src" / "prompts" / "asistente_v1.txt").read_text(encoding="utf-8")
    ejemplos = prompt.split("## Ejemplos", 1)[1]
    return [m.strip() for m in re.findall(r"```json\s*(.*?)```", ejemplos, re.DOTALL)]


VALIDOS = ejemplos_few_shot()


def con_cambio(texto, cambio):
    """Aplica un cambio mínimo al JSON del ejemplo y lo devuelve como texto."""
    objeto = json.loads(texto)
    cambio(objeto)
    return json.dumps(objeto, ensure_ascii=False, indent=2)


def test_hay_dos_ejemplos():
    assert len(VALIDOS) == 2


def test_ejemplos_few_shot_son_validos():
    for texto in VALIDOS:
        es_valido, errores = validar_salida(texto)
        assert es_valido, errores
        assert errores == []


def test_tolera_cercas_de_codigo():
    for texto in VALIDOS:
        for envuelto in (f"```json\n{texto}\n```", f"```\n{texto}\n```", f"  \n```json\n{texto}\n```\n  "):
            es_valido, errores = validar_salida(envuelto)
            assert es_valido, errores


def test_falta_un_campo():
    for campo in ("nivel_riesgo", "diagnostico", "variables_clave", "revisiones_sugeridas", "limitaciones"):
        roto = con_cambio(VALIDOS[0], lambda o: o.pop(campo))
        es_valido, errores = validar_salida(roto)
        assert not es_valido
        assert any(campo in e for e in errores), errores


def test_nivel_fuera_de_rango():
    for nivel in ("critico", "Alto", "", None, 3):
        roto = con_cambio(VALIDOS[0], lambda o: o.update(nivel_riesgo=nivel))
        es_valido, errores = validar_salida(roto)
        assert not es_valido
        assert any("nivel_riesgo" in e for e in errores), errores


def test_texto_extra():
    texto = VALIDOS[1]
    for roto in (
        f"Claro, este es el diagnóstico:\n{texto}",
        f"{texto}\nEspero que sirva.",
        f"Aquí va:\n```json\n{texto}\n```",
        f"```json\n{texto}\n```\nGracias.",
    ):
        es_valido, errores = validar_salida(roto)
        assert not es_valido
        assert any("texto extra" in e for e in errores), errores


def test_texto_extra_se_reporta_pero_el_json_se_lee():
    objeto, errores = extraer_json(f"Resultado:\n{VALIDOS[0]}")
    assert objeto is not None and "nivel_riesgo" in objeto
    assert errores


def test_json_roto_o_vacio():
    texto = VALIDOS[0]
    for roto in (texto.rstrip().rstrip("}"), texto.replace('",\n', '",,\n', 1), "", "   ", "no hay json aquí"):
        es_valido, errores = validar_salida(roto)
        assert not es_valido
        assert errores


def test_raiz_que_no_es_objeto():
    es_valido, errores = validar_salida("[1, 2, 3]")
    assert not es_valido
    assert any("raíz" in e for e in errores)


def test_tipos_incorrectos():
    casos = [
        ("variables_clave", "torque"),
        ("variables_clave", ["rms", 3]),
        ("revisiones_sugeridas", "Revisar"),
        ("revisiones_sugeridas", [["anidada"]]),
        ("diagnostico", ""),
        ("diagnostico", "   "),
        ("diagnostico", ["texto"]),
        ("limitaciones", ""),
        ("limitaciones", None),
    ]
    for campo, valor in casos:
        roto = con_cambio(VALIDOS[0], lambda o: o.update({campo: valor}))
        es_valido, errores = validar_salida(roto)
        assert not es_valido, (campo, valor)
        assert any(campo in e for e in errores), errores


def test_listas_vacias_son_validas():
    texto = con_cambio(VALIDOS[1], lambda o: o.update(variables_clave=[], revisiones_sugeridas=[]))
    assert validar_salida(texto)[0]


def test_lote_porcentaje_y_criterio():
    roto = con_cambio(VALIDOS[0], lambda o: o.pop("limitaciones"))
    lote = [VALIDOS[0], VALIDOS[1], roto]
    resultado = evaluar_lote(lote)
    assert resultado["total"] == 3 and resultado["validos"] == 2
    assert abs(resultado["porcentaje_valido"] - 100 * 2 / 3) < 1e-9
    assert resultado["porcentaje_json_legible"] == 100.0
    assert not resultado["cumple_criterio"]
    assert resultado["errores_frecuentes"][0][0].startswith("falta el campo")

    # 19 de 20 = 95 %, justo en el criterio; 18 de 20 = 90 %, no cumple
    assert evaluar_lote([VALIDOS[0]] * 19 + [roto])["cumple_criterio"]
    assert not evaluar_lote([VALIDOS[0]] * 18 + [roto] * 2)["cumple_criterio"]


def test_lote_vacio_no_cumple():
    resultado = evaluar_lote([])
    assert resultado["total"] == 0 and not resultado["cumple_criterio"]


def test_lote_con_nombres():
    resultado = evaluar_lote({"a.json": VALIDOS[0], "b.json": "no es json"})
    assert [d["nombre"] for d in resultado["detalle"]] == ["a.json", "b.json"]
    assert resultado["porcentaje_json_legible"] == 50.0


def correr_cli(*argumentos):
    return subprocess.run(
        [sys.executable, str(RAIZ / "src" / "validar_salida.py"), *argumentos],
        capture_output=True, text=True, cwd=RAIZ,
    )


def test_cli_carpeta_y_archivo():
    with tempfile.TemporaryDirectory() as carpeta:
        carpeta = Path(carpeta)
        (carpeta / "r1.json").write_text(VALIDOS[0], encoding="utf-8")
        (carpeta / "r2.txt").write_text(f"```json\n{VALIDOS[1]}\n```", encoding="utf-8")
        ok = correr_cli(str(carpeta))
        assert ok.returncode == 0, ok.stdout + ok.stderr
        assert "100.0 %" in ok.stdout and "CUMPLE" in ok.stdout

        (carpeta / "r3.json").write_text("Hola " + VALIDOS[0], encoding="utf-8")
        mal = correr_cli(str(carpeta))
        assert mal.returncode == 1
        assert "r3.json" in mal.stdout and "NO CUMPLE" in mal.stdout

        assert correr_cli(str(carpeta / "r1.json")).returncode == 0
    assert correr_cli("no_existe_esta_ruta").returncode == 2


if __name__ == "__main__":
    pruebas = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    fallos = 0
    for nombre, funcion in pruebas:
        try:
            funcion()
            print(f"ok    {nombre}")
        except AssertionError as exc:
            fallos += 1
            print(f"FALLA {nombre}: {exc}")
    print(f"\n{len(pruebas) - fallos} de {len(pruebas)} pruebas pasaron")
    sys.exit(1 if fallos else 0)
