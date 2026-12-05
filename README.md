# 🏭 Mantenimiento predictivo inteligente

**Predice fallas antes de que paren la línea.** Un modelo de Machine Learning detecta equipos en riesgo y un asistente basado en LLM explica el diagnóstico y recomienda qué revisar.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![ML](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-F7931E)
![LLM](https://img.shields.io/badge/LLM-Prompt%20Engineering-8A2BE2)
![Status](https://img.shields.io/badge/estado-en%20desarrollo-yellow)
![ODS 9](https://img.shields.io/badge/ODS-9%20Industria%2C%20innovación%20e%20infraestructura-FD6925)

---

## 📌 Problema

Las fallas no planeadas en equipos industriales generan paros de producción, costos de reparación altos y riesgos de seguridad. Muchas plantas, sobre todo pequeñas y medianas, todavía reparan **cuando algo ya falló**.

Este proyecto se alinea con las metas del **ODS 9** de la ONU:

| Meta | Descripción | Cómo aporta el proyecto |
|------|-------------|--------------------------|
| **9.1** | Infraestructura fiable, sostenible y resiliente | Anticipar fallas para reducir paros |
| **9.2** | Industrialización sostenible | Aumentar la productividad de la planta |
| **9.4** | Industrias más eficientes y sostenibles | Mantenimiento basado en condición |

---

## ❓ Pregunta de investigación

> ¿Qué tan bien puede un modelo de Machine Learning anticipar fallas en equipos industriales a partir de sus variables de operación, y cuánto puede reducir las falsas alarmas frente a una regresión logística como línea base?

**Meta del ODS 9 que atiende:** principalmente la **meta 9.1** (infraestructura fiable y resiliente), con apoyo en la **meta 9.4** (industrias más eficientes), al reducir paros no planeados y el uso innecesario de recursos en revisiones.

---

## 💡 Solución

El sistema tiene dos capas:

1. **Modelo predictivo (ML):** clasifica el estado de un equipo (falla / no falla) a partir de sus variables de operación.
2. **Asistente LLM (prompt engineering):** convierte la predicción y las variables más influyentes en un diagnóstico en lenguaje natural y una lista de revisiones sugeridas.

```mermaid
flowchart LR
    A[Datos de operación<br/>temperatura, torque, desgaste...] --> B[Modelo ML<br/>XGBoost / Random Forest]
    B --> C{¿Riesgo de falla?}
    C -->|Sí| D[SHAP: variables clave]
    D --> E[Asistente LLM<br/>prompt estructurado]
    E --> F[Diagnóstico + recomendaciones<br/>para el técnico]
    C -->|No| G[Monitoreo continuo]
```

> ⚠️ Las recomendaciones son **apoyo a la decisión humana**, nunca una orden automática.

---

## 📊 Datos

| Dataset | Fuente | Uso |
|---------|--------|-----|
| AI4I 2020 Predictive Maintenance | UCI / Kaggle | Dataset principal de clasificación |
| NASA C-MAPSS | NASA Prognostics Data Repository | Validación y pronóstico de vida útil (opcional) |

Los datos crudos no se suben al repositorio. Ver [`data/README.md`](data/README.md) para descargarlos y ubicarlos.

---

## 🧠 Metodología

Trabajo en **4 sprints semanales**:

| Sprint | Enfoque | Entregable |
|--------|---------|------------|
| 1 | Problema y datos | EDA reproducible y línea base |
| 2 | Modelo predictivo | Modelo entrenado, métricas y SHAP |
| 3 | Asistente LLM | Prompts versionados y casos de prueba |
| 4 | Integración y entrega | Demo, reporte y presentación |

La propuesta completa está en [`docs/propuesta.pdf`](docs/propuesta.pdf).

---

## 🎯 Métricas

- **Modelo:** recall en la clase de falla (meta inicial ≥ 0.80), F1, PR-AUC y tasa de falsas alarmas.
- **Asistente:** porcentaje de respuestas con formato JSON válido y revisión manual de casos de prueba.

Los resultados se publicarán aquí al final de cada sprint. *(Pendiente)*

---

## 🗂️ Estructura del repositorio

```
mantenimiento-predictivo-ods9/
├── data/                  # Instrucciones y datos locales (no versionados)
├── docs/                  # Propuesta del proyecto (PDF y fuente LaTeX)
├── notebooks/             # EDA y experimentos de modelado
├── src/
│   └── prompts/           # Plantillas de prompts versionadas
├── .env.example           # Variables de entorno necesarias
├── requirements.txt       # Dependencias de Python
└── README.md
```

---

## ⚙️ Instalación

```bash
# 1. Clonar el repositorio
git clone https://github.com/<usuario>/mantenimiento-predictivo-ods9.git
cd mantenimiento-predictivo-ods9

# 2. Crear entorno virtual
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env           # y agrega tu API key del proveedor de LLM
```

---

## 🚀 Uso

*(Se completará en el Sprint 4 con la demo de Streamlit.)*

```bash
# Próximamente
streamlit run src/app.py
```

---

## 🔐 Seguridad y ética

- Solo se usan datos públicos o anonimizados.
- Las claves de API viven en `.env`, que está excluido del control de versiones.
- Las entradas al asistente se validan para reducir el riesgo de inyección de prompts.
- El modelo y el dataset tienen limitaciones documentadas en el reporte final.

---

## 👥 Equipo

| Integrante | Rol |
|------------|-----|
| Sergio Alejandro Vera Martínez ([@SergioAlejandroVeraMtz](https://github.com/SergioAlejandroVeraMtz)) | Líder de proyecto, ML y LLM |
| Iván Cortés ([@IvanCortes27](https://github.com/IvanCortes27)) | Ciencia de datos e ingeniería de variables |
| Luis Angel Arteaga Castillo | Explicabilidad y evaluación del asistente |

Proyecto desarrollado en el marco del **Samsung Innovation Campus**.

---

## 📚 Referencias

- Naciones Unidas. [Objetivo 9: Industria, innovación e infraestructura](https://sdgs.un.org/goals/goal9)
- Matzka, S. *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository.
- Saxena, A., y Goebel, K. *C-MAPSS Turbofan Engine Degradation Simulation Data Set*. NASA.

---

<p align="center">Hecho con ☕ y muchas métricas de recall.</p>
