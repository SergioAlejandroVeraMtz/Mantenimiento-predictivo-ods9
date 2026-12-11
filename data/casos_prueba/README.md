# Casos de prueba del asistente (set 2 de IMS Bearings)

Mediciones **reales** del set 2 para probar el asistente LLM en el Sprint 3. No hay datos sintéticos ni simulados.

> ⚠️ El set 2 tiene **una sola falla** (rodamiento 1). Todos los casos de nivel medio y alto salen de ese único evento, así que cualquier resultado sobre ellos es indicativo y no concluyente.

## Archivos

| Archivo | Contenido |
|---|---|
| `casos_set2.json` | 24 casos: id, rodamiento, tiempo, las 5 features, etiqueta real `y` y metadatos de contexto |
| `README.md` | Este documento |

Se regenera desde la raíz del repo, con la caché `data/processed/set2_features.csv` ya creada (`python src/ims.py`):

```bash
python src/casos_prueba.py
```

## Campos de cada caso

- `id`, `rodamiento`, `tiempo`, `indice_medicion` (0 = primera medición del rodamiento en el set 2).
- `features`: `rms`, `desviacion`, `valor_pico`, `factor_cresta`, `curtosis` (las mismas de `src/features.py`).
- `y`: etiqueta real (1 en las últimas 144 mediciones del rodamiento 1).
- `mediciones_restantes_hasta_falla` y `horas_operacion_restantes` (solo rodamiento 1; `null` en los demás, que no fallan). Una medición equivale a 10 minutos de operación.
- `tramo`: `sano`, `degradacion`, `ventana_falla` (rodamiento 1) o `sano_sin_falla` (rodamientos 2, 3 y 4).
- `estrato`: nivel de riesgo con el que se muestreó el caso (`bajo`, `medio`, `alto`). **No es la respuesta esperada**, que está en la tarea C2.
- `dificil` y `criterio_seleccion`: por qué se eligió.

## Cómo se eligieron (sin usar ningún modelo)

La selección usa solo la etiqueta real, el orden en el tiempo y la comparación de cada rodamiento contra su **propia línea base**.

1. **Línea base:** mediana de las primeras 144 mediciones de cada rodamiento (24 h de operación).
2. **Inicio de degradación del rodamiento 1:** primer punto desde el cual la mediana móvil de 36 mediciones (6 h) del RMS, dividida entre su línea base, se queda por encima de un umbral hasta el final. El umbral se tomó de los datos: es el máximo que alcanza esa mediana móvil en las mediciones 145 a 451 de los cuatro rodamientos (tramo estable), redondeado hacia arriba. Resultó **1.01** (el RMS suavizado sube 1 % sobre lo que ya fluctuaba en periodos sanos). Con ese umbral, la degradación empieza **448 mediciones antes de la falla** (2004-02-16 03:42:39).
3. **Tramos del rodamiento 1:** sano (después de la línea base y antes del inicio de degradación), degradación (hasta antes de las últimas 144) y ventana de falla (últimas 144, donde `y = 1`).
4. **Artefactos excluidos:** se descartan como candidatas las mediciones con RMS menor a la mitad de su línea base. Son las **2 últimas mediciones de cada rodamiento** (8 en total, 2004-02-19 06:12:39 y 06:22:39): el RMS cae casi a cero, lo que es una falla de grabación, no degradación.

Sensibilidad del inicio de degradación al umbral (mediciones restantes hasta la falla): 1.01 → 448, 1.02 → 441, 1.05 → 433, 1.10 → 421. La conclusión no cambia: la degradación empieza unas 420 a 450 mediciones antes de la falla.

## Composición (24 casos)

| Estrato | Casos | Cómo se eligieron |
|---|---|---|
| **bajo** (10) | 3 del rodamiento 1 | Tramo sano, repartidos de forma pareja entre la línea base y el inicio de degradación |
| | 3 de los rodamientos 2, 3 y 4 | Punto medio del tramo de referencia |
| | 3 difíciles de los rodamientos 2, 3 y 4 | Rodamiento que no falla, con el RMS en la mediana de sus últimas 144 mediciones (entre 1.16 y 1.28 veces su línea base) |
| | 1 difícil del rodamiento 1 | Pico aislado: mayor factor de cresta relativo en el tramo sano |
| **medio** (6) | 4 | Etapa de degradación, repartidos de forma pareja |
| | 1 difícil | Última medición antes de las últimas 144 (frontera con el nivel alto) |
| | 1 difícil | Menor RMS relativo en la segunda mitad de la degradación (parece poco deteriorada) |
| **alto** (8) | 7 | Últimas 144 mediciones, repartidos de forma pareja e incluyendo ambos extremos (hasta 2 mediciones antes de la falla, porque las últimas 2 son artefactos) |
| | 1 difícil | Menor RMS relativo dentro de la ventana de falla |

## Hallazgos que el equipo debe conocer

- **Artefactos al final del set 2.** Las 2 últimas mediciones de cada rodamiento tienen RMS casi cero (entre 1 % y 4 % de la línea base). `src/ims.py` solo descarta filas con RMS menor al 1 % de la mediana del set (unos 0.0009), así que **no las quita** y quedan en la tabla. En el rodamiento 1 esas 2 filas cuentan como positivos. Este trabajo no modifica `ims.py`; queda como observación.
- **Los rodamientos sanos también suben al final.** En sus últimas 144 mediciones, los rodamientos 2, 3 y 4 tienen un RMS mediano entre 1.16 y 1.28 veces su línea base, aunque `y = 0`. Son los casos difíciles de nivel bajo.
