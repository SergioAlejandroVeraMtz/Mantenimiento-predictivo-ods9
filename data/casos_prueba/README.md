# Casos de prueba del asistente (set 2 de IMS Bearings)

Mediciones **reales** del set 2 para probar el asistente LLM en el Sprint 3. No hay datos sintéticos ni simulados.

> ⚠️ El set 2 tiene **una sola falla** (rodamiento 1). Todos los casos de nivel medio y alto salen de ese único evento, así que cualquier resultado sobre ellos es indicativo y no concluyente.

## Archivos

| Archivo | Contenido |
|---|---|
| `casos_set2.json` | 24 casos: id, rodamiento, tiempo, las 5 features, etiqueta real `y` y metadatos de contexto |
| `respuestas_esperadas_set2.json` | Respuesta esperada de cada caso (C2): nivel, variables clave, razones y justificación |
| `README.md` | Este documento |

Se regeneran desde la raíz del repo, con la caché `data/processed/set2_features.csv` ya creada (`python src/ims.py`):

```bash
python src/casos_prueba.py          # C1: casos_set2.json
python src/respuestas_esperadas.py  # C2: respuestas_esperadas_set2.json (necesita el archivo anterior)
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

## Respuestas esperadas (C2)

> **Estado: versión 1, definida por Luis Angel Arteaga Castillo.** Las respuestas salen de una regla sobre los datos, no de un modelo, y todo proviene de una sola falla. Los criterios están documentados abajo por si el equipo quiere ajustarlos.

Cada caso trae `nivel_riesgo_esperado`, `variables_clave_esperadas`, `razones_vs_linea_base` (valor de cada feature dividido entre la línea base de su rodamiento) y `justificacion` de una línea. La regla completa y los umbrales quedan guardados en la sección `regla` del JSON.

**Nivel de riesgo**
- **alto:** rodamiento que falla, dentro de las últimas 144 mediciones.
- **medio:** rodamiento que falla, desde el inicio de degradación (umbral 1.01 del RMS suavizado) hasta antes de las últimas 144.
- **bajo:** rodamientos que no fallan y tramo sano del que falla.

**Variables clave esperadas:** las features cuya razón contra la línea base supera el umbral de esa variable, ordenadas por razón/umbral y con un máximo de 3 señales. Si ninguna lo supera, la lista queda vacía. Cada umbral es el percentil 99 de las razones de esa variable en las mediciones 145 a 451 de los cuatro rodamientos (tramo sano de referencia):

| Variable | rms | desviacion | valor_pico | factor_cresta | curtosis |
|---|---|---|---|---|---|
| Umbral (veces la línea base) | 1.021 | 1.021 | 1.350 | 1.379 | 1.224 |

`rms` y `desviacion` son casi idénticas (la señal tiene media cercana a cero), así que cuentan como una sola señal y se listan las dos.

**Resultado de la regla:** los 6 casos bajos fáciles no tienen variables clave; en los difíciles bajos aparecen `rms` y `desviacion` (rodamientos 2, 3 y 4) o `valor_pico` (pico aislado del rodamiento 1); en medio y alto casi siempre `rms`, `desviacion` y `valor_pico`, y a veces `curtosis`. `factor_cresta` nunca supera su umbral en estos casos.

### Decisiones tomadas

1. **Umbrales por variable:** percentil 99 de las razones en el tramo sano de referencia (mediciones 145 a 451 de los cuatro rodamientos).
2. **Umbral de degradación (1.01):** de él depende dónde empieza el nivel medio. Sensibilidad: 1.01 → 448, 1.02 → 441, 1.05 → 433, 1.10 → 421 mediciones antes de la falla.
3. **Rodamientos 2, 3 y 4:** se califican `bajo` porque no fallan en el set 2, aunque su RMS llega a 1.16 a 1.28 veces la línea base al final (casos difíciles de nivel bajo).
4. **rms y desviacion como una sola señal:** cuentan como una dentro del máximo de 3 y se listan las dos. Con SHAP la importancia puede repartirse entre ambas de forma arbitraria.
5. **Frontera medio/alto:** se define por la etiqueta (últimas 144 mediciones). Los casos `caso_15` y `caso_17` tienen features casi iguales; el nivel cambia por cercanía a la falla, no porque cambie la señal.
6. **Un solo evento:** los casos medio y alto no son independientes entre sí.
7. **Alcance de las variables clave:** describen qué se desvía más de la línea base en la medición. No son la causa de la falla ni lo que el modelo usa para decidir (eso se compara con SHAP en C4).

Para cambiar cualquiera de estos criterios, se edita la constante o la función correspondiente en `src/respuestas_esperadas.py` (o `src/casos_prueba.py` para el umbral de degradación) y se vuelve a ejecutar.
