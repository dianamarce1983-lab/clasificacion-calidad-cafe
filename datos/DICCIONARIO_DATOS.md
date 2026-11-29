# Diccionario de datos

Archivo: `base_final_cafe.xlsx` · 1.310 registros · 12 variables

La base contiene 1.310 lotes de café arábica de 36 países, registrados por el Coffee Quality Institute (CQI). Ocho variables
no sensoriales (geográficas, productivas y físicas) son los predictores, y la categoría de calidad, derivada del puntaje
total de taza, es la variable respuesta.

| Variable | Tipo | Faltantes | Descripción y valores |
|---|---|---|---|
| `id_registro` | Entero | 0 (0,0 %) | Identificador único de cada lote. No es predictor. Corresponde a la primera columna de `fuente/arabica_data_cleaned.csv`. Rango 1–1.310. |
| `pais_origen` | Categórica | 1 (0,1 %) | País de origen del lote. 36 categorías. |
| `altitud_metros` | Numérica | 229 (17,5 %) | Altitud media del cultivo en metros. Rango 50–2.560; mediana 1.311. |
| `variedad` | Categórica | 201 (15,3 %) | Variedad botánica. 29 categorías (Bourbon, Caturra, Catimor, SL14, Typica, Other…). |
| `metodo_procesamiento` | Categórica | 151 (11,5 %) | Método de beneficio: Washed / Wet, Natural / Dry, Pulped natural / honey, Semi-washed / Semi-pulped, Other. |
| `humedad` | Numérica | 252 (19,2 %) | Contenido de humedad del grano en fracción (0–1). Rango 0,01–0,28; mediana 0,11. |
| `defectos_categoria_1` | Entero | 0 (0,0 %) | Defectos primarios del grano verde. Rango 0–31; mediana 0. |
| `defectos_categoria_2` | Entero | 0 (0,0 %) | Defectos secundarios del grano verde. Rango 0–55; mediana 2. |
| `color` | Categórica | 267 (20,4 %) | Color del grano verde: Green, Bluish-Green, Blue-Green. |
| `puntaje_total` | Numérica | 0 (0,0 %) | Puntaje total de taza (Total.Cup.Points). Rango 59,83–90,58. De origen sensorial: solo se usa para construir la categoría, nunca como predictor. |
| `categoria_calidad` | Entero (0/1/2) | 0 (0,0 %) | 0 = No especialidad (< 80), 1 = Especialidad estándar (80 a < 85), 2 = Especialidad alta (≥ 85). |
| `categoria_calidad_nombre` | Categórica | 0 (0,0 %) | Nombre de la categoría. |

**Distribución de la respuesta:** No especialidad 180 (13,7 %), Especialidad estándar 1.024 (78,2 %), Especialidad alta 106 (8,1 %).

## Otros archivos de `datos/`

| Carpeta | Contenido |
|---|---|
| `fuente/` | Base original de LeDoux (2018), de la que se derivó `base_final_cafe.xlsx`. Ver `fuente/FUENTE.md`. |
| `particion/asignacion_folds.csv` | Asignación de los 15 folds (3 repeticiones × 5 folds) del conjunto de entrenamiento, común a los tres modelos. |
| `imputadas/` | Cinco bases de entrenamiento (1.047 registros) y cinco de prueba (263 registros) imputadas con MICE. Las generan los dos R Markdown de `01_imputacion_R/`. |
