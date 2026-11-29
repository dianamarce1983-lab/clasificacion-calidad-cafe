# Clasificación de la calidad del café arábica mediante variables no sensoriales

Código, datos y resultados del trabajo de grado *Clasificación de la calidad del café arábica mediante variables no
sensoriales utilizando modelos de aprendizaje automático supervisado*.

**Autores:** David A. Cediel Páez · Diana M. Ferrucho Sánchez · Angie M. Pabón Céspedes
**Programa:** Maestría en Analítica de Datos, Facultad de Ingeniería y Ciencias Básicas, Universidad Central · 2026

El estudio compara tres clasificadores (regresión logística multinomial, Random Forest y XGBoost) para predecir la categoría
de calidad de 1.310 lotes de café arábica (No especialidad, Especialidad estándar y Especialidad alta) a partir de ocho
variables no sensoriales: país de origen, altitud, variedad, método de procesamiento, humedad, defectos de categoría 1 y 2 y
color.

## Estructura

```
clasificacion-calidad-cafe/
├── datos/                          Base final, fuente original, folds y bases imputadas
├── 01_imputacion_R/                Partición 80/20 estratificada e imputación múltiple con MICE (R)
├── 02_regresion_logistica/         Notebooks 01–07 y resultados finales
├── 03_random_forest/               Scripts 01–09, 90–91 y resultados finales
├── 04_xgboost/                     Notebooks 01–11 y resultados finales
└── 05_analisis_complementarios/    Análisis de la sección 8.5 y del Anexo D
```

## Flujo de trabajo

| Paso | Carpeta | Qué hace | Entorno |
|---|---|---|---|
| 1 | `01_imputacion_R/` | `01_…Rmd`: partición 80/20 estratificada por categoría (`rsample`, `pool = 0`) e imputación con MICE ajustada solo con entrenamiento (m = 5, 20 iteraciones). `02_…Rmd`: imputa la prueba a partir del objeto `mids` de entrenamiento. | R |
| 2 | `02_regresion_logistica/` | Bloques 1–7: folds maestros, modelo base, búsqueda de hiperparámetros, cierre y evaluación externa. | Google Colab |
| 3 | `03_random_forest/` | Scripts 01–09: folds, pipeline, búsqueda inicial y refinada, entrenamiento final y evaluación en prueba; 90–91: figuras. | Python local |
| 4 | `04_xgboost/` | Bloques 1–11: folds, modelo base, búsqueda secuencial de hiperparámetros, cierre y evaluación externa. | Google Colab |
| 5 | `05_analisis_complementarios/` | Relevancia de los predictores, bootstrap y McNemar, sensibilidad a la imputación, validación agrupada por propietario y diagnóstico de los cortes. | Python local + R |

Los tres modelos usan las mismas bases imputadas y los mismos 15 folds (3 repeticiones × 5 folds, semillas 2026, 2027 y
2028), guardados en `datos/particion/asignacion_folds.csv`. La selección de hiperparámetros se basó en el F1-macro, y la
evaluación final promedia las probabilidades de los cinco modelos ajustados sobre las cinco bases imputadas.

## Cómo reproducir

**R (paso 1).** Abrir los R Markdown en RStudio con `datos/base_final_cafe.xlsx` en el directorio de trabajo y ejecutar
primero `01_…Rmd` y luego `02_…Rmd`. Requiere `mice`, `rsample`, `readxl`, `dplyr`, `tidyr`, `purrr`, `ggplot2`, `VIM` y
`openxlsx`. Las bases resultantes son las de `datos/imputadas/`.

**Regresión logística y XGBoost (pasos 2 y 4).** Los notebooks se ejecutaron en Google Colab y buscan sus insumos en
`/content`. Para reproducirlos, subir a la sesión los archivos de `datos/imputadas/` y ejecutar los bloques en orden dentro de
la misma sesión: cada bloque lee lo que generó el anterior. El bloque 1 de la regresión logística usa como folds maestros los
que genera el bloque 1 de XGBoost (`04_xgboost/resultados/bloque_1_preparacion/asignacion_folds_xgboost_80_20.csv`), de modo
que ese archivo también debe estar en la sesión. Las salidas quedaron guardadas en cada notebook.

**Random Forest (paso 3).** La carpeta es un proyecto autocontenido. Desde `03_random_forest/` ejecutar los scripts en orden
numérico (`python 01_RF_Folds.py`, …). Las rutas son relativas a esa carpeta y los insumos están en `insumos entrenamiento/`
e `insumos prueba/`.

**Análisis complementarios (paso 5).** Ver `05_analisis_complementarios/README.md`.

## Resultados principales

| Modelo | F1-macro validación cruzada | F1-macro prueba | Exactitud balanceada prueba |
|---|---|---|---|
| Regresión logística multinomial | 0,4588 | 0,4704 | 0,5829 |
| Random Forest | 0,5586 | 0,4540 | 0,4644 |
| XGBoost | 0,5306 | 0,4626 | 0,4779 |

En el conjunto de prueba, las diferencias de F1-macro entre los tres modelos no son estadísticamente significativas. La
regresión logística multinomial tiene una exactitud balanceada significativamente mayor que los dos ensambles, y es el modelo
recomendado en la tesis. Los análisis de la carpeta `05_analisis_complementarios` muestran que la altitud es el predictor más
relevante en los tres modelos.

## Versiones

Los modelos finales de la regresión logística se guardaron con scikit-learn 1.6.1 (Colab); los de Random Forest y XGBoost,
con scikit-learn 1.9 y xgboost 3.4.1. Para los análisis complementarios, ver `requirements.txt`.

## Datos

`datos/fuente/arabica_data_cleaned.csv` proviene de LeDoux (2018), *Coffee Quality Database*
(https://github.com/jldbc/coffee-quality-database), con licencia MIT. El diccionario de la base final está en
`datos/DICCIONARIO_DATOS.md`.
