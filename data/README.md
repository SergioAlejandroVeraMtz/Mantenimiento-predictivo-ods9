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

## Verificar antes de usarlo

Revisa el README que viene dentro del zip y confirma:
- La frecuencia de muestreo y la cantidad de puntos por archivo.
- Cuántos canales tiene cada conjunto de prueba (los sets no tienen la misma cantidad de sensores).
- Cuándo ocurre la falla de cada rodamiento. **Esta información no viene en los archivos**, así que hay que documentarla en el reporte a partir de la fuente oficial.

## Reglas de uso

- Documentar la licencia y las limitaciones del dataset en el reporte final.
- Partir los datos por **tiempo** (entrenamiento con lo más antiguo, prueba con lo más reciente), nunca al azar, para no mezclar el pasado con el futuro.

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
