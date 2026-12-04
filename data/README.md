# 📊 Datos

Los datos crudos no se versionan. Descárgalos y colócalos en `data/raw/`.

## Dataset principal: AI4I 2020 Predictive Maintenance

- **Fuente:** UCI Machine Learning Repository (ID: 601), también disponible en Kaggle.
- **Autor y origen:** Conjunto de datos sintético creado por Stephan Matzka (HTW Berlin, 2020) que modela el comportamiento operativo y los modos de falla de una fresadora industrial (10,000 instancias y 14 columnas).
- **Licencia:** Creative Commons Attribution 4.0 International (**CC BY 4.0**), que permite compartir y adaptar el material citando la fuente original.
- **Contenido:** Variables de operación de equipos industriales (temperatura del aire y del proceso, velocidad de rotación, torque, desgaste de herramienta) y la variable objetivo de falla junto con sus modos específicos.
- **Ubicación esperada:** `data/raw/ai4i2020.csv`

### Diccionario de variables

| Variable | Tipo de dato | Descripción y unidad |
| :--- | :--- | :--- |
| `UDI` | Entero (`int64`) | Identificador único secuencial del registro (1 a 10,000). |
| `Product ID` | Texto (`object`) | Código del producto formado por la letra de calidad (`L`, `M` o `H`) y un número de serie. |
| `Type` | Categórico (`object`) | Variante de calidad del producto: `L` (baja, ~50%), `M` (media, ~30%) y `H` (alta, ~20%). |
| `Air temperature [K]` | Decimal (`float64`) | Temperatura del aire ambiente medida en Kelvin (generada alrededor de 300 K). |
| `Process temperature [K]` | Decimal (`float64`) | Temperatura del proceso medida en Kelvin (generada a partir de la temperatura del aire + 10 K). |
| `Rotational speed [rpm]` | Entero (`int64`) | Velocidad de rotación del husillo en revoluciones por minuto (calculada a partir de una potencia de 2860 W). |
| `Torque [Nm]` | Decimal (`float64`) | Par motor (torque) medido en Newton-metro (distribuido normalmente alrededor de 40 Nm). |
| `Tool wear [min]` | Entero (`int64`) | Desgaste acumulado de la herramienta en minutos (incrementa +2, +3 o +5 min según la calidad `L`, `M` o `H`). |
| `Machine failure` | Binario (`int64`) | **Variable objetivo principal** (`0` = sin falla, `1` = falla de máquina). Indica si ocurrió al menos uno de los 5 modos de falla. |
| `TWF` | Binario (`int64`) | *Tool Wear Failure*: falla por desgaste excesivo de la herramienta (`0` o `1`). |
| `HDF` | Binario (`int64`) | *Heat Dissipation Failure*: falla por disipación de calor insuficiente (`0` o `1`). |
| `PWF` | Binario (`int64`) | *Power Failure*: falla por potencia fuera de rango (`0` o `1`). |
| `OSF` | Binario (`int64`) | *Overstrain Failure*: falla por sobreesfuerzo mecánico (`0` o `1`). |
| `RNF` | Binario (`int64`) | *Random Failures*: fallas aleatorias independientes de los parámetros operativos (`0` o `1`). |

> **Nota metodológica:** Las columnas `TWF`, `HDF`, `PWF`, `OSF` y `RNF` representan los modos específicos que componen a `Machine failure`. No deben incluirse como variables predictoras al entrenar el modelo para evitar fuga de datos (*data leakage*).

## Dataset opcional: NASA C-MAPSS

- **Fuente:** NASA Prognostics Data Repository.
- **Uso:** validación de pronóstico de vida útil restante.
- **Ubicación esperada:** `data/raw/CMAPSS/`

## Reglas de uso

- Solo datos públicos o anonimizados.
- No subir datos de empresas ni de personas.
- Documentar licencia y limitaciones de cada dataset en el reporte final.
