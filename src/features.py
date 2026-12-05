"""Features estadisticas de senales de vibracion.

Cada funcion recibe una ventana (un arreglo 1D de mediciones de vibracion)
y devuelve un numero. Son independientes del formato del archivo: el
cargador de datos (src/data.py) se encarga de leer los archivos y de
partirlos en ventanas.

Tarea del Sprint 2 (I1 a I3 y A1 a A2): estas features son la entrada de
los modelos de ML.
"""

import numpy as np


def rms(senal):
    """Valor cuadratico medio. Sube cuando la energia de la vibracion aumenta."""
    x = np.asarray(senal, dtype=float)
    return float(np.sqrt(np.mean(x ** 2)))


def desviacion(senal):
    """Desviacion estandar de la ventana."""
    return float(np.std(np.asarray(senal, dtype=float)))


def valor_pico(senal):
    """Valor absoluto maximo de la ventana."""
    return float(np.max(np.abs(np.asarray(senal, dtype=float))))


def factor_cresta(senal):
    """Pico dividido entre RMS. Detecta impactos aislados, tipicos en fallas incipientes."""
    r = rms(senal)
    if r == 0:
        return 0.0
    return valor_pico(senal) / r


def curtosis(senal):
    """Curtosis (no en exceso). Un valor cercano a 3 es normal; sube con impactos."""
    x = np.asarray(senal, dtype=float)
    s = np.std(x)
    if s == 0:
        return 0.0
    return float(np.mean(((x - np.mean(x)) / s) ** 4))


FEATURES_VENTANA = {
    "rms": rms,
    "desviacion": desviacion,
    "valor_pico": valor_pico,
    "factor_cresta": factor_cresta,
    "curtosis": curtosis,
}


def extraer_features(senal):
    """Devuelve un diccionario con todas las features de una ventana."""
    return {nombre: f(senal) for nombre, f in FEATURES_VENTANA.items()}


def ventanas(senal, tamano):
    """Parte una senal 1D en ventanas consecutivas de igual tamano.

    Descarta el sobrante final que no alcanza para una ventana completa.
    """
    x = np.asarray(senal)
    n = len(x) // tamano
    return x[: n * tamano].reshape(n, tamano)
