# ============================================================
# SCRIPT 04. BÚSQUEDA INICIAL DE HIPERPARÁMETROS
# ============================================================

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import ParameterGrid

import time

from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score
)

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind"
)

plt.rcParams[
    "figure.figsize"
] = (10, 6)

plt.rcParams[
    "figure.dpi"
] = 120

plt.rcParams[
    "axes.titleweight"
] = "bold"


# ============================================================
# BLOQUE 1. SELECCIÓN MANUAL DEL GRID
# ============================================================

# Escribir una de estas tres opciones:
# "pequena"
# "intermedia"
# "ampliada"

GRID_SELECCIONADO = "pequena"


ARCHIVOS_GRIDS = {
    "pequena": "grid_pequena.json",
    "intermedia": "grid_intermedia.json",
    "ampliada": "grid_ampliada.json"
}


if GRID_SELECCIONADO not in ARCHIVOS_GRIDS:

    raise ValueError(
        "GRID_SELECCIONADO debe ser "
        "'pequena', 'intermedia' o 'ampliada'."
    )


# ============================================================
# BLOQUE 2. DEFINICIÓN DE RUTAS
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent

RUTA_ENTRENAMIENTO = (
    RUTA_PROYECTO
    / "insumos entrenamiento"
)

RUTA_FOLDS = (
    RUTA_PROYECTO
    / "folds"
    / "asignacion_folds.csv"
)

RUTA_PIPELINE = (
    RUTA_PROYECTO
    / "pipeline"
    / "pipeline_rf_sin_entrenar.joblib"
)

RUTA_GRID = (
    RUTA_PROYECTO
    / "configuraciones_rf"
    / ARCHIVOS_GRIDS[GRID_SELECCIONADO]
)


# ============================================================
# BLOQUE 3. CARGA DEL GRID SELECCIONADO
# ============================================================

with open(
    RUTA_GRID,
    "r",
    encoding="utf-8"
) as archivo:

    configuracion_busqueda = json.load(
        archivo
    )


nombre_busqueda = configuracion_busqueda[
    "nombre_busqueda"
]

semilla_modelo = configuracion_busqueda[
    "semilla_modelo"
]

grid_hiperparametros = configuracion_busqueda[
    "grid"
]

configuraciones_candidatas = list(
    ParameterGrid(
        grid_hiperparametros
    )
)


print(
    f"[OK] Grid seleccionado: "
    f"{nombre_busqueda}"
)

print(
    f"[OK] Configuraciones candidatas: "
    f"{len(configuraciones_candidatas)}"
)

print(
    f"[OK] Semilla del modelo: "
    f"{semilla_modelo}"
)


# ============================================================
# BLOQUE 4. CARGA DEL PIPELINE SIN ENTRENAR
# ============================================================

pipeline_base = joblib.load(
    RUTA_PIPELINE
)

print(
    "[OK] Pipeline sin entrenar cargado."
)


# ============================================================
# BLOQUE 5. CARGA DE LOS FOLDS
# ============================================================

asignacion_folds = pd.read_csv(
    RUTA_FOLDS
)

numero_splits = (
    asignacion_folds[
        ["repeticion", "fold_validacion"]
    ]
    .drop_duplicates()
    .shape[0]
)

if numero_splits != 15:

    raise ValueError(
        f"Se esperaban 15 splits, "
        f"pero se encontraron {numero_splits}."
    )

print(
    f"[OK] Folds cargados: "
    f"{numero_splits} splits."
)


# ============================================================
# BLOQUE 6. CARGA DE LAS CINCO BASES DE ENTRENAMIENTO
# ============================================================

N_IMPUTACIONES = 5
VARIABLE_OBJETIVO = "categoria_calidad"

bases_entrenamiento = {}

for numero_imputacion in range(
    1,
    N_IMPUTACIONES + 1
):

    ruta_base = (
        RUTA_ENTRENAMIENTO
        / (
            f"entrenamiento_imp_"
            f"{numero_imputacion}.xlsx"
        )
    )

    bases_entrenamiento[
        numero_imputacion
    ] = pd.read_excel(
        ruta_base
    )


print(
    "[OK] Las cinco bases de entrenamiento "
    "fueron cargadas."
)


# ============================================================
# BLOQUE 7. SEPARACIÓN DE PREDICTORES Y OBJETIVO
# ============================================================

X_entrenamiento = {}
y_entrenamiento = {}

for numero_imputacion, base in (
    bases_entrenamiento.items()
):

    # El pipeline conservará únicamente las ocho variables
    # definidas en su ColumnTransformer y descartará las demás.
    X_entrenamiento[
        numero_imputacion
    ] = base.drop(
        columns=[VARIABLE_OBJETIVO]
    )

    y_entrenamiento[
        numero_imputacion
    ] = base[
        VARIABLE_OBJETIVO
    ].copy()


print(
    "[OK] Predictores y objetivo preparados "
    "para las cinco imputaciones."
)


# ============================================================
# BLOQUE 8. RESUMEN DE LOS AJUSTES PREVISTOS
# ============================================================

ajustes_por_configuracion = (
    N_IMPUTACIONES
    * numero_splits
)

total_ajustes = (
    len(configuraciones_candidatas)
    * ajustes_por_configuracion
)

print(
    f"\nAjustes por configuración: "
    f"{ajustes_por_configuracion}"
)

print(
    f"Total de ajustes previstos: "
    f"{total_ajustes}"
)

print(
    "\n[OK] Todos los insumos están preparados."
)

# ============================================================
# BLOQUE 9. APLICACIÓN DE LOS FOLDS GUARDADOS
# ============================================================

splits_cv = []

for repeticion in sorted(
    asignacion_folds["repeticion"].unique()
):

    asignacion_repeticion = (
        asignacion_folds[
            asignacion_folds["repeticion"]
            == repeticion
        ]
    )

    for fold in sorted(
        asignacion_repeticion[
            "fold_validacion"
        ].unique()
    ):

        indices_validacion = (
            asignacion_repeticion.loc[
                asignacion_repeticion[
                    "fold_validacion"
                ] == fold,
                "indice_python"
            ]
            .to_numpy(dtype=int)
        )

        indices_entrenamiento = (
            asignacion_repeticion.loc[
                asignacion_repeticion[
                    "fold_validacion"
                ] != fold,
                "indice_python"
            ]
            .to_numpy(dtype=int)
        )

        splits_cv.append({
            "repeticion": repeticion,
            "fold": fold,
            "train_idx": indices_entrenamiento,
            "valid_idx": indices_validacion
        })


if len(splits_cv) != 15:

    raise ValueError(
        f"Se esperaban 15 splits, "
        f"pero se obtuvieron {len(splits_cv)}."
    )


print(
    "[OK] Los 15 folds guardados fueron "
    "aplicados correctamente."
)

# ============================================================
# BLOQUE 10. FUNCIÓN DE EVALUACIÓN DE UN AJUSTE
# ============================================================

def convertir_valor_para_csv(valor):

    # Evita que los valores None queden como espacios vacíos
    # dentro del archivo CSV.
    if valor is None:

        return "None"

    return valor


def evaluar_ajuste(
    nombre_busqueda,
    config_id,
    parametros,
    numero_imputacion,
    split,
    X,
    y,
    pipeline_original
):

    # Seleccionar los registros correspondientes al fold.
    X_train = X.iloc[
        split["train_idx"]
    ]

    X_valid = X.iloc[
        split["valid_idx"]
    ]

    y_train = y.iloc[
        split["train_idx"]
    ]

    y_valid = y.iloc[
        split["valid_idx"]
    ]

    # Crear una copia independiente del pipeline.
    pipeline_ajuste = clone(
        pipeline_original
    )

    # Adaptar los nombres de los hiperparámetros
    # al paso "modelo" del pipeline.
    parametros_pipeline = {
        f"modelo__{nombre}": valor
        for nombre, valor
        in parametros.items()
    }

    # Cada ajuste utiliza un núcleo.
    # Los diferentes ajustes se ejecutarán en paralelo.
    parametros_pipeline[
        "modelo__n_jobs"
    ] = 1

    pipeline_ajuste.set_params(
        **parametros_pipeline
    )

    inicio_ajuste = time.perf_counter()

    # El one-hot se aprende únicamente con X_train.
    pipeline_ajuste.fit(
        X_train,
        y_train
    )

    predicciones = pipeline_ajuste.predict(
        X_valid
    )

    duracion_segundos = (
        time.perf_counter()
        - inicio_ajuste
    )

    recall_clases = recall_score(
        y_valid,
        predicciones,
        labels=[0, 1, 2],
        average=None,
        zero_division=0
    )

    # Información que identifica el ajuste.
    resultado = {
        "nombre_busqueda": nombre_busqueda,
        "config_id": config_id,
        "imputacion": numero_imputacion,
        "repeticion": split["repeticion"],
        "fold": split["fold"]
    }

    # Incorporar todos los hiperparámetros utilizados.
    for nombre, valor in parametros.items():

        resultado[nombre] = (
            convertir_valor_para_csv(
                valor
            )
        )

    # Incorporar las métricas obtenidas.
    resultado.update({
        "accuracy": accuracy_score(
            y_valid,
            predicciones
        ),
        "balanced_accuracy": (
            balanced_accuracy_score(
                y_valid,
                predicciones
            )
        ),
        "f1_macro": f1_score(
            y_valid,
            predicciones,
            average="macro",
            zero_division=0
        ),
        "recall_clase_0": recall_clases[0],
        "recall_clase_1": recall_clases[1],
        "recall_clase_2": recall_clases[2],
        "duracion_segundos": duracion_segundos
    })

    return resultado


print(
    "[OK] Función evaluar_ajuste definida."
)


# ============================================================
# BLOQUE 11. BUCLE GENERAL DE ENTRENAMIENTO
# ============================================================

NOMBRES_CSV_RESULTADOS = {
    "pequena": "resultados_grid_pequena.csv",
    "intermedia": "resultados_grid_intermedia.csv",
    "ampliada": "resultados_grid_ampliada.csv"
}

RUTA_RESULTADOS = (
    RUTA_PROYECTO
    / "resultados_busqueda"
)

RUTA_RESULTADOS.mkdir(
    parents=True,
    exist_ok=True
)

RUTA_CSV_RESULTADOS = (
    RUTA_RESULTADOS
    / NOMBRES_CSV_RESULTADOS[
        GRID_SELECCIONADO
    ]
)

TOTAL_CONFIGURACIONES = len(
    configuraciones_candidatas
)

TOTAL_AJUSTES_ESPERADOS = (
    TOTAL_CONFIGURACIONES
    * ajustes_por_configuracion
)

COLUMNAS_CLAVE = [
    "config_id",
    "imputacion",
    "repeticion",
    "fold"
]


# ------------------------------------------------------------
# REVISIÓN DEL CHECKPOINT EXISTENTE
# ------------------------------------------------------------

configuraciones_completadas = set()

if (
    RUTA_CSV_RESULTADOS.exists()
    and RUTA_CSV_RESULTADOS.stat().st_size > 0
):

    try:

        resultados_anteriores = pd.read_csv(
            RUTA_CSV_RESULTADOS,
            keep_default_na=False
        )

        columnas_faltantes = (
            set(COLUMNAS_CLAVE)
            - set(resultados_anteriores.columns)
        )

        if columnas_faltantes:

            raise ValueError(
                "El CSV existente no contiene las "
                "columnas necesarias: "
                f"{columnas_faltantes}"
            )

        resultados_anteriores[
            "config_id"
        ] = pd.to_numeric(
            resultados_anteriores[
                "config_id"
            ],
            errors="raise"
        ).astype(int)

        # Conservar solamente configuraciones pertenecientes
        # al grid seleccionado actualmente.
        resultados_anteriores = (
            resultados_anteriores[
                resultados_anteriores[
                    "config_id"
                ].between(
                    1,
                    TOTAL_CONFIGURACIONES
                )
            ]
        )

        # Eliminar posibles filas repetidas.
        resultados_anteriores = (
            resultados_anteriores
            .drop_duplicates(
                subset=COLUMNAS_CLAVE,
                keep="last"
            )
        )

        conteo_por_configuracion = (
            resultados_anteriores
            .groupby("config_id")
            .size()
        )

        configuraciones_completadas = set(
            conteo_por_configuracion[
                conteo_por_configuracion
                == ajustes_por_configuracion
            ]
            .index
            .astype(int)
        )

        # Eliminar del checkpoint cualquier configuración
        # incompleta para volver a ejecutarla completa.
        resultados_validos = (
            resultados_anteriores[
                resultados_anteriores[
                    "config_id"
                ].isin(
                    configuraciones_completadas
                )
            ]
        )

        resultados_validos.to_csv(
            RUTA_CSV_RESULTADOS,
            index=False,
            encoding="utf-8-sig"
        )

    except pd.errors.EmptyDataError:

        configuraciones_completadas = set()


configuraciones_pendientes = (
    TOTAL_CONFIGURACIONES
    - len(configuraciones_completadas)
)

print(
    f"\nCSV seleccionado: "
    f"{RUTA_CSV_RESULTADOS.name}"
)

print(
    f"Configuraciones completas: "
    f"{len(configuraciones_completadas)}"
)

print(
    f"Configuraciones pendientes: "
    f"{configuraciones_pendientes}"
)


# ------------------------------------------------------------
# EJECUCIÓN DE LAS CONFIGURACIONES PENDIENTES
# ------------------------------------------------------------

if configuraciones_pendientes == 0:

    print(
        "\n[OK] El CSV ya está completo."
    )

    print(
        "[OK] No se repetirá ningún entrenamiento."
    )

else:

    inicio_busqueda = time.perf_counter()

    FRECUENCIA_REPORTE = 5

    with joblib.Parallel(
        n_jobs=-1,
        prefer="threads"
    ) as procesamiento_paralelo:

        for config_id, parametros in enumerate(
            configuraciones_candidatas,
            start=1
        ):

            # Saltar las configuraciones ya terminadas.
            if config_id in configuraciones_completadas:

                continue

            # Ejecutar 5 imputaciones × 15 folds.
            resultados_configuracion = (
                procesamiento_paralelo(

                    joblib.delayed(
                        evaluar_ajuste
                    )(
                        nombre_busqueda=nombre_busqueda,
                        config_id=config_id,
                        parametros=parametros,
                        numero_imputacion=numero_imputacion,
                        split=split,
                        X=X_entrenamiento[
                            numero_imputacion
                        ],
                        y=y_entrenamiento[
                            numero_imputacion
                        ],
                        pipeline_original=pipeline_base
                    )

                    for numero_imputacion in range(
                        1,
                        N_IMPUTACIONES + 1
                    )

                    for split in splits_cv
                )
            )

            tabla_resultados = pd.DataFrame(
                resultados_configuracion
            )

            escribir_encabezado = (
                not RUTA_CSV_RESULTADOS.exists()
                or RUTA_CSV_RESULTADOS.stat().st_size == 0
            )

            # Guardar el checkpoint de la configuración.
            tabla_resultados.to_csv(
                RUTA_CSV_RESULTADOS,
                mode="a",
                header=escribir_encabezado,
                index=False,
                encoding="utf-8-sig"
            )

            configuraciones_completadas.add(
                config_id
            )

            cantidad_completada = len(
                configuraciones_completadas
            )

            if (
                cantidad_completada
                % FRECUENCIA_REPORTE == 0
                or cantidad_completada
                == TOTAL_CONFIGURACIONES
            ):

                porcentaje = (
                    100
                    * cantidad_completada
                    / TOTAL_CONFIGURACIONES
                )

                print(
                    f"[CHECKPOINT] "
                    f"{cantidad_completada}/"
                    f"{TOTAL_CONFIGURACIONES} "
                    f"configuraciones "
                    f"({porcentaje:.1f} %)"
                )

    duracion_minutos = (
        time.perf_counter()
        - inicio_busqueda
    ) / 60

    print(
        f"\nDuración de esta sesión: "
        f"{duracion_minutos:.2f} minutos."
    )


# ============================================================
# BLOQUE 12. COMPROBACIÓN FINAL DEL CSV
# ============================================================

if not RUTA_CSV_RESULTADOS.exists():

    raise FileNotFoundError(
        "No se creó el archivo CSV de resultados."
    )


resultados_finales = pd.read_csv(
    RUTA_CSV_RESULTADOS,
    keep_default_na=False
)

resultados_finales = (
    resultados_finales
    .drop_duplicates(
        subset=COLUMNAS_CLAVE
    )
)

conteo_final = (
    resultados_finales
    .groupby("config_id")
    .size()
)

configuraciones_finales_completas = (
    conteo_final
    == ajustes_por_configuracion
).sum()


if (
    len(resultados_finales)
    != TOTAL_AJUSTES_ESPERADOS
    or configuraciones_finales_completas
    != TOTAL_CONFIGURACIONES
):

    raise RuntimeError(
        "El CSV existe, pero la búsqueda todavía "
        "no está completamente terminada."
    )


print(
    "\n[OK] CSV comprobado correctamente."
)

print(
    f"[OK] Configuraciones completas: "
    f"{TOTAL_CONFIGURACIONES}"
)

print(
    f"[OK] Ajustes almacenados: "
    f"{len(resultados_finales)}"
)

print(
    f"[OK] Archivo guardado en:\n"
    f"{RUTA_CSV_RESULTADOS}"
)

