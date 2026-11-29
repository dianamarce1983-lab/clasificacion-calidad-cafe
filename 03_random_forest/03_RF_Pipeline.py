# ============================================================
# SCRIPT 03. CREACIÓN DEL PIPELINE DE RANDOM FOREST
# ============================================================

from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# BLOQUE 1. DEFINICIÓN DE LAS VARIABLES
# ============================================================

variables_categoricas = [
    "pais_origen",
    "variedad",
    "metodo_procesamiento",
    "color"
]

variables_numericas = [
    "altitud_metros",
    "humedad",
    "defectos_categoria_1",
    "defectos_categoria_2"
]


# ============================================================
# BLOQUE 2. PREPROCESAMIENTO
# ============================================================

preprocesador = ColumnTransformer(
    transformers=[
        (
            "categoricas",
            OneHotEncoder(
                handle_unknown="ignore",
                drop=None,
                sparse_output=False
            ),
            variables_categoricas
        ),
        (
            "numericas",
            "passthrough",
            variables_numericas
        )
    ],

    # Elimina cualquier columna que no esté incluida arriba.
    remainder="drop"
)


# ============================================================
# BLOQUE 3. MODELO VACÍO
# ============================================================

modelo_rf = RandomForestClassifier()


# ============================================================
# BLOQUE 4. CONSTRUCCIÓN DEL PIPELINE
# ============================================================

pipeline_rf = Pipeline(
    steps=[
        (
            "preprocesamiento",
            preprocesador
        ),
        (
            "modelo",
            modelo_rf
        )
    ]
)


# ============================================================
# BLOQUE 5. GUARDADO DEL PIPELINE SIN ENTRENAR
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent

RUTA_PIPELINE = (
    RUTA_PROYECTO
    / "pipeline"
)

RUTA_PIPELINE.mkdir(
    parents=True,
    exist_ok=True
)

RUTA_ARCHIVO_PIPELINE = (
    RUTA_PIPELINE
    / "pipeline_rf_sin_entrenar.joblib"
)

joblib.dump(
    pipeline_rf,
    RUTA_ARCHIVO_PIPELINE
)

print(
    "[OK] Pipeline de Random Forest "
    "creado y guardado sin entrenar."
)

print(RUTA_ARCHIVO_PIPELINE)