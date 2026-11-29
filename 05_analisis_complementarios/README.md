# 05 · Análisis complementarios (sección 8.5 y Anexo D)

Análisis realizados para responder a las observaciones de los jurados. Todos usan las configuraciones finales de los tres
modelos, sin modificar sus hiperparámetros. Cada análisis está en su propio notebook y se ejecuta desde la carpeta
`notebooks/`, en orden.

| Notebook | Qué responde | Dónde aparece en la tesis |
|---|---|---|
| `00_verificacion_insumos` | Verifica que los archivos de los tres modelos son consistentes con el documento y arma `insumos/` | — |
| `01_importancia_variables_OE1` | Relevancia de los predictores (importancia por permutación, odds ratios) | 8.5.1 · Figura 8 · Tablas 52–53 |
| `02_bootstrap_mcnemar_prueba` | Incertidumbre de la comparación en prueba (bootstrap, McNemar, aleatorización) | 8.5.2 · Figura 9 · Tablas 54–55 |
| `03_sensibilidad_imputacion_por_pliegue` | Efecto de imputar antes de la validación cruzada | 8.5.3 · Figura 10 · Tabla 56 |
| `04_validacion_agrupada_propietario` | Dependencia entre lotes de un mismo propietario | 8.5.3 · Figura 11 · Tabla 56 |
| `05_diagnostico_datos` | Perfiles idénticos y cercanía de los puntajes a los cortes 80 y 85 | 8.5.4 · Figura 12 · Tabla 57 |

## Cómo ejecutar

- **01, 02, 04 y 05** leen solo de `insumos/` (incluida) y escriben en `resultados/`.
- **03** requiere antes ejecutar `scripts_R/03_imputacion_por_pliegue.R` desde la **raíz del repositorio**. El script genera
  las 15 bases imputadas por fold en `resultados/03_sensibilidad_imputacion/imputaciones_por_pliegue/`, que no se incluyen en
  el repositorio por su tamaño.
- **00** documenta la verificación de los archivos originales de cada modelo. Para volver a ejecutarlo hay que colocar esos
  archivos en una carpeta `originales/`; sus salidas quedan guardadas en el notebook.

Todos los notebooks se entregan ejecutados, con sus salidas visibles.

## Entorno

Python 3.13 · scikit-learn ≥ 1.8 · xgboost 3.4.1 · pandas · scipy · matplotlib · openpyxl (ver `requirements.txt` en la raíz).
R ≥ 4.2 con `mice` ≥ 3.12, `readxl` y `dplyr` para el script de R.

Los modelos de regresión logística se guardaron con scikit-learn 1.6.1 y no abren en versiones recientes. Como su ajuste es
determinista, se reentrenan con la configuración congelada; el notebook 00 muestra que las probabilidades resultantes son
idénticas a las originales (diferencia ≈ 2×10⁻¹⁶).

## Tiempos aproximados

00: 1 min · 01: 5 min · 02: 2 min · script R: ~6 min · 03: 2 min · 04: 3 min · 05: < 1 min.
