"""Prueba de reproducibilidad de los casos de prueba (Sprint 2, tarea C1).

Regenera la selección de casos con los datos reales de data/processed/ y comprueba que sale
la misma que está versionada en data/casos_prueba/casos_set2.json. Sirve para detectar que
el resultado dependa de la máquina (versión de pandas, sistema operativo, redondeos).
Si falta la caché de data/processed/, la prueba se omite.

Ejecutar desde la raíz del repo, con o sin pytest:
    python -m pytest tests/test_casos_prueba.py -q
    python tests/test_casos_prueba.py
"""

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.append(str(RAIZ / "src"))

import casos_prueba as cp  # noqa: E402

HAY_DATOS = (RAIZ / "data" / "processed" / "set2_features.csv").exists()
CLAVES = ("id", "rodamiento", "tiempo", "indice_medicion", "y", "estrato", "dificil")


def test_seleccion_reproducible():
    if not HAY_DATOS:
        try:
            import pytest
            pytest.skip("Falta la caché de data/processed/ (python src/ims.py)")
        except ImportError:
            return
    nuevos = cp.construir()["casos"]
    versionados = json.loads(cp.ARCHIVO_CASOS.read_text(encoding="utf-8"))["casos"]
    assert len(nuevos) == len(versionados) == 24
    for nuevo, viejo in zip(nuevos, versionados):
        for clave in CLAVES:
            assert nuevo[clave] == viejo[clave], f"{viejo['id']}: {clave} {nuevo[clave]!r} != {viejo[clave]!r}"
        for variable, valor in viejo["features"].items():
            assert abs(nuevo["features"][variable] - valor) < 1e-6, f"{viejo['id']}: {variable}"


if __name__ == "__main__":
    test_seleccion_reproducible()
    print("ok    test_seleccion_reproducible")
