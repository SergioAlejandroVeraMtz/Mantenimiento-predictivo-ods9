# 📊 Datos

Los datos crudos no se versionan. Descárgalos y colócalos en `data/raw/`.

## Dataset principal: IMS Bearings (NASA)

- **Fuente:** NASA Prognostics Data Repository (PCoE), con datos del Center for Intelligent Maintenance Systems (IMS), University of Cincinnati. Página: https://catalog.data.gov/dataset/ims-bearings
- **Origen:** mediciones **reales** de experimentos de laboratorio. Cuatro rodamientos corren hasta la falla, y se registra su vibración durante todo el proceso.
- **Licencia:** obras del gobierno de EE. UU. (dominio público, según el catálogo de datos.gov).
- **Contenido:** archivos de vibración tomados cada 10 minutos, con nombre según la fecha y hora de la medición. Cada archivo es una muestra de la señal de vibración de los rodamientos.
- **Ubicación esperada:** `data/raw/IMS/`

> ⚠️ Los datos de este proyecto son reales. No se permiten datos sintéticos ni simulados en ninguna parte del repo: ni en pruebas, ni en el entrenamiento, ni en las demostraciones.

## Cómo descargar

1. Descarga `IMS.zip` desde la página del catálogo anterior.
2. Descomprímelo dentro de `data/raw/`:

```bash
mkdir -p data/raw
unzip ~/Downloads/IMS.zip -d data/raw/
ls data/raw/IMS
```

## Estructura verificada (README oficial del zip)

- **Montaje:** cuatro rodamientos en un eje a 2000 RPM, con carga radial de 6000 lb. Rodamientos Rexnord ZA-2115.
- **Muestreo:** cada archivo es una captura de 1 segundo con **20,480 puntos a 20 kHz**, en formato ASCII. El nombre del archivo es la fecha y hora de la medición.
- **Intervalo:** cada 10 minutos. En el set 1, los primeros 43 archivos son cada 5 minutos.

| Set | Periodo | Archivos | Canales | Falla al final de la prueba |
|---|---|---|---|---|
| **1** (principal) | 22 oct a 25 nov 2003 | 2,156 | 8 (2 por rodamiento: ejes x e y) | Rodamiento 3 (defecto de pista interna) y rodamiento 4 (defecto de elemento rodante) |
| **2** (validación) | 12 a 19 feb 2004 | 984 | 4 (1 por rodamiento) | Rodamiento 1 (defecto de pista externa) |
| **3** (validación) | 4 mar a 4 abr 2004 | 4,448 | 4 (1 por rodamiento) | Rodamiento 3 (defecto de pista externa) |

Canales del set 1: rodamiento 1 = canales 1 y 2, rodamiento 2 = 3 y 4, rodamiento 3 = 5 y 6, rodamiento 4 = 7 y 8.

> ⚠️ **Limitación importante:** el dataset tiene solo **4 fallas en total** (2 en el set 1, 1 en el set 2 y 1 en el set 3). Con tan pocos eventos, las métricas de validación son muy inestables. El reporte final debe presentar esta limitación y, de preferencia, evaluar por rodamiento completo, no solo por ventana.

**Referencia:** Hai Qiu, Jay Lee, Jing Lin. "Wavelet Filter-based Weak Signature Detection Method and its Application on Roller Bearing Prognostics." *Journal of Sound and Vibration* 289 (2006) 1066-1090.

## Datasets evaluados

| Dataset | Tipo de dato | Decisión | Motivo |
|---|---|---|---|
| **IMS Bearings** (NASA) | Real: vibración de rodamientos hasta la falla | ✅ **Usado** | Mediciones de laboratorio, dominio público, caso clásico de mantenimiento predictivo. |
| AI4I 2020 Predictive Maintenance | **Sintético** (generado por simulación) | ❌ Descartado | Viola la regla de no usar datos sintéticos en ninguna parte del proyecto. |
| NASA C-MAPSS | Simulado (modelo de degradación de turbofan) | ❌ Descartado | Es simulado, no medido. |
| Predictive maintenance dataset (Mendeley, 2026) | **Sintético** (declarado por su autor) | ❌ Descartado | Es una copia sintética de AI4I. |
| CWRU Bearing Data Center | Real: vibración de rodamientos con fallas inducidas en laboratorio | 🔎 Respaldo, sin verificar | Alternativa real si IMS no funciona. Falta confirmar licencia y condiciones de uso en la fuente oficial. |

> Esta tabla se actualiza si el equipo cambia de dataset. Cualquier dato nuevo debe pasar la revisión de origen real antes de entrar al repo.

## Regla de etiqueta (decisión confirmada)

- **Etiqueta:** las últimas **144 mediciones** de cada rodamiento que falla son 1; el resto son 0.
- **Motivo:** el set 1 tiene pausas entre días (2,156 archivos en 34 días de calendario). Con 24 horas de reloj, el último día solo aporta 39 mediciones (unas 6.5 horas de grabación). Contar mediciones evita que las pausas nocturnas recorten la etapa de degradación.
- **Equivalencia:** 144 mediciones a una cada 10 minutos = 24 horas de grabación. En el set 2 ambas reglas coinciden.
- **Reporte:** "24 horas" se refiere a 24 horas de operación registrada, no de reloj.

## Conteo verificado y exclusión del set 3

| Set | Archivos en la carpeta | Archivos usados | Notas |
|---|---|---|---|
| 1 | 2,156 | 2,156 | Coincide con el README. |
| 2 | 984 | 984 | Coincide con el README. |
| 3 | 6,324 (carpeta `4th_test/txt`) | **4,448** (hasta 2004.04.04 19:01:57) | La carpeta incluye 1,876 archivos posteriores (del 4 al 18 de abril de 2004) que el README no describe. Se excluyen. |

**Motivo del corte:** el README dice que la falla del rodamiento 3 del set 3 ocurre al final del experimento, que termina el 4 de abril a las 19:01:57. Incluir los archivos posteriores movería esa falla y la etiqueta de 24 horas quedaría mal.

**Momento de falla por rodamiento (último archivo del experimento):**

- Set 1, rodamiento 3: último archivo del set 1 (falla en pista interna).
- Set 1, rodamiento 4: último archivo del set 1 (falla en elemento rodante).
- Set 2, rodamiento 1: 2004.02.19 06:22:39 (falla en pista externa).
- Set 3, rodamiento 3: 2004.04.04 19:01:57 (falla en pista externa).

Los rodamientos que no fallan no tienen evento de falla en el set, así que se tratan como sanos durante toda la prueba.

## Decisión sobre el set 3 (excluido)

- **Decisión:** el set 3 queda fuera de entrenamiento y validación por ahora. Entrenamiento: set 1. Validación: set 2.
- **Motivo:** la tendencia de RMS del rodamiento 3 (canal 3) se mantiene plana hasta mediados de abril de 2004 y sube de forma clara a partir del 15 de abril, no alrededor del 4 de abril que indica el README. Con el corte del README, la etiqueta de 24 horas quedaría asignada a días sanos. Con el final de los archivos, quedaría en un punto que el README no documenta. Ninguna de las dos fechas es defendible sin más información.
- **Dato adicional:** el último archivo del set 3 (2004.04.18 02:42:55) tiene un RMS cercano a cero, por lo que no es confiable como medición.
- **Condición para reincorporarlo:** justificar la fecha de falla con la fuente oficial del dataset antes de usarlo.
- **Pendiente general:** revisar la tendencia de RMS de los sets 1 y 2 con el mismo método, antes de entrenar. Así confirmamos que las fechas del README coinciden con la señal.

## Resultados del chequeo de tendencia (sets 1 y 2)

Canal del chequeo: set 1 rodamiento 3 = canal 5; set 1 rodamiento 4 = canal 7; set 2 rodamiento 1 = canal 1.

| Set y rodamiento | Archivos | RMS promedio, primer 10% | RMS promedio, últimas 24 h | Pico de RMS (fecha) | Lectura |
|---|---|---|---|---|---|
| Set 1, rodamiento 3 | 2,156 | 0.1389 | 0.2760 | 0.5936 (2003-11-25 23:39:56) | Coincide con el fin del experimento. |
| Set 1, rodamiento 4 | 2,156 | 0.1183 | 0.1998 | 0.2373 (2003-10-22 14:04:13) | La degradación sube al final, pero el pico máximo es un transitorio al inicio. |
| Set 2, rodamiento 1 | 984 | 0.0777 | 0.1996 | 0.7250 (2004-02-19 05:42:39) | Coincide con el fin del experimento. |

**Conclusiones:**

- Las fechas de falla del README coinciden con la tendencia en los rodamientos 3 del set 1 y 1 del set 2.
- En el set 1, rodamiento 4, el pico de RMS está al inicio, en un transitorio que el filtro de artefactos (cerca de cero) no detecta. Iván debe revisarlo en el EDA y decidir si se deja, se recorta o se documenta.
- Con esto, el set 3 sigue excluido, y los sets 1 y 2 quedan validados para la etiqueta de 24 horas.

## Análisis Exploratorio de Datos (EDA) — IMS Bearings

Se ejecutó `notebooks/01_eda_ims.py` sobre los datos reales de vibración de IMS Bearings (NASA), utilizando **Set 1** para entrenamiento y **Set 2** para validación temporal (Set 3 excluido).

### Calidad y estructura de los datos

* **Set 1 (entrenamiento):** 8,624 registros (`2,156` mediciones por cada uno de los 4 rodamientos), del `2003-10-22 12:06:24` al `2003-11-25 23:39:56`. **0 nulos** y **0 duplicados** en `(tiempo, rodamiento)`.
* **Set 2 (validación):** 3,936 registros (`984` mediciones por cada uno de los 4 rodamientos), del `2004-02-12 10:32:39` al `2004-02-19 06:22:39`. **0 nulos** y **0 duplicados**.

### Intervalos de muestreo

* En el **Set 2**, la separación entre mediciones es completamente regular (**10 minutos** en las 983 diferencias).
* En el **Set 1**, predominan intervalos de **10 minutos** (1,962), pero existen 148 intervalos de **5 minutos** y algunas pausas menores, lo que confirma la decisión del equipo de etiquetar las fallas por **número de mediciones** (últimas 144) y no por horas de reloj.

### Desbalance de clases

* **Set 1:** Fallan los rodamientos **3 y 4** (`144` positivos c/u = `6.68%` por rodamiento). En total: **288 positivos de 8,624 (3.34%)**.
* **Set 2:** Falla únicamente el rodamiento **1** (`144` positivos = `14.63%` del rodamiento). En total: **144 positivos de 3,936 (3.66%)**.
  > **Advertencia metodológica:** El Set 2 contiene una sola falla real, por lo que las métricas reportadas deben interpretarse con cautela.

### Correlación entre features y etiqueta (Set 1)

* **Alta colinealidad:**
  * `rms` y `desviacion` tienen correlación de **0.956** (la media de la señal de vibración es cercana a 0, por lo que aportan prácticamente la misma información).
  * `valor_pico` y `factor_cresta` tienen correlación de **0.953** (y `factor_cresta` vs. `curtosis`: **0.854**).
* **Correlación con la etiqueta de falla (`y`):**
  * `desviacion`: **0.484**
  * `rms`: **0.460**
  * `valor_pico`: **0.402**
  * `factor_cresta`: **0.312**
  * `curtosis`: **0.207**

  ### Decisión sobre el transitorio inicial (Set 1, rodamiento 4 — I2)

- **Decisión:** Se **conserva y documenta** (no se recorta).
- **Justificación:** El pico de RMS registrado al inicio (`0.2373` el `2003-10-22 14:04:13`) corresponde a un transitorio de arranque/asentamiento. En planta real también pueden ocurrir transitorios similares; conservarlo evita sesgar el entrenamiento y permite mitigar falsas alarmas mediante **variables de tendencia y suavizado** (como `rms_roll_mean` y `rms_slope`).