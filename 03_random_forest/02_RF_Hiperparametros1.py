# ============================================================
# SCRIPT 02. CONFIGURACIÓN HIPERPARAMETROS 1
# ============================================================

from pathlib import Path
import json

# ============================================================
# CONFIGURACIÓN DE HIPERPARÁMETROS DE RANDOM FOREST
# ============================================================

# n_estimators:
# Cantidad de árboles que construirá el bosque.

# max_features:
# Cantidad de características que cada árbol puede considerar
# como candidatas al buscar una división.
# "sqrt" utiliza la raíz cuadrada del total.
# 0.5 utiliza el 50 %.
# None utiliza todas las características.

# max_depth:
# Profundidad máxima permitida para cada árbol.
# None permite que el árbol crezca sin un límite establecido.

# min_samples_split:
# Cantidad mínima de observaciones necesarias para dividir
# un nodo en nuevas ramas.

# min_samples_leaf:
# Cantidad mínima de observaciones que debe conservar
# cada hoja final del árbol.

# class_weight:
# Determina si las clases reciben el mismo peso o si se
# compensa el desbalance entre ellas.
# None no aplica balanceo.
# "balanced" calcula pesos generales para las clases.
# "balanced_subsample" recalcula los pesos en cada árbol.

# criterion:
# Fórmula utilizada para decidir cuál división es mejor.
# Se compararán Gini y entropía.

# bootstrap:
# Indica si cada árbol se construye utilizando una muestra
# aleatoria con reemplazo. Se mantendrá siempre en True.

# max_samples:
# Proporción de observaciones utilizada por cada árbol.
# 0.5 utiliza una muestra equivalente al 50 %.
# None utiliza una muestra del mismo tamaño del fold de
# entrenamiento, seleccionada con reemplazo.

# ccp_alpha:
# Controla la poda de los árboles.
# 0.0 significa que no se aplica poda posterior adicional.

# random_state:
# Semilla que permite reproducir la construcción aleatoria
# de los árboles. No forma parte de la búsqueda.


# ============================================================
# SEMILLA FIJA DEL MODELO
# ============================================================

SEMILLA_MODELO = 2026


# ============================================================
# OPCIÓN 1. BÚSQUEDA PEQUEÑA
# 96 configuraciones
# 96 × 75 evaluaciones = 7.200 ajustes
# ============================================================

grid_pequena = {
    "n_estimators": [
        100,
        500,
    ],
    "max_features": [
        "sqrt",
        None
    ],
    "max_depth": [
        5,
        None
    ],
    "min_samples_split": [
        2,
        20
    ],
    "min_samples_leaf": [
        1,
        10
    ],
    "class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ],
    "criterion": [
        "gini"
    ],
    "bootstrap": [
        True
    ],
    "max_samples": [
        None
    ],
    "ccp_alpha": [
        0.0
    ],
    "random_state": [
        SEMILLA_MODELO
    ]
}


# ============================================================
# OPCIÓN 2. BÚSQUEDA INTERMEDIA
# 324 configuraciones
# 324 × 75 evaluaciones = 24.300 ajustes
# ============================================================

grid_intermedia = {
    "n_estimators": [
        100,
        500,
        1000
    ],
    "max_features": [
        "sqrt",
        0.5,
        None
    ],
    "max_depth": [
        5,
        15,
        None
    ],
    "min_samples_split": [
        2,
        20
    ],
    "min_samples_leaf": [
        1,
        10
    ],
    "class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ],
    "criterion": [
        "gini"
    ],
    "bootstrap": [
        True
    ],
    "max_samples": [
        None
    ],
    "ccp_alpha": [
        0.0
    ],
    "random_state": [
        SEMILLA_MODELO
    ]
}


# ============================================================
# OPCIÓN 3. BÚSQUEDA AMPLIADA
# 1.296 configuraciones
# 1.296 × 75 evaluaciones = 97.200 ajustes
# ============================================================

grid_ampliada = {
    "n_estimators": [
        100,
        500,
        1000
    ],
    "max_features": [
        "sqrt",
        0.5,
        None
    ],
    "max_depth": [
        5,
        15,
        None
    ],
    "min_samples_split": [
        2,
        20
    ],
    "min_samples_leaf": [
        1,
        10
    ],
    "class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ],
    "criterion": [
        "gini",
        "entropy"
    ],
    "bootstrap": [
        True
    ],
    "max_samples": [
        0.5,
        None
    ],
    "ccp_alpha": [
        0.0
    ],
    "random_state": [
        SEMILLA_MODELO
    ]
}

# ============================================================
# GUARDADO DE LAS CONFIGURACIONES
# ============================================================

# Carpeta donde está guardado este script
RUTA_PROYECTO = Path(__file__).resolve().parent

# Carpeta donde se guardarán los tres grids
RUTA_CONFIGURACIONES = (
    RUTA_PROYECTO
    / "configuraciones_rf"
)

RUTA_CONFIGURACIONES.mkdir(
    parents=True,
    exist_ok=True
)


def guardar_grid(
    nombre_archivo,
    nombre_busqueda,
    grid
):

    contenido = {
        "nombre_busqueda": nombre_busqueda,
        "semilla_modelo": SEMILLA_MODELO,
        "grid": grid
    }

    ruta_archivo = (
        RUTA_CONFIGURACIONES
        / nombre_archivo
    )

    with open(
        ruta_archivo,
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            contenido,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    print(
        f"[OK] Configuración guardada: "
        f"{ruta_archivo}"
    )


guardar_grid(
    nombre_archivo="grid_pequena.json",
    nombre_busqueda="pequena_7200",
    grid=grid_pequena
)

guardar_grid(
    nombre_archivo="grid_intermedia.json",
    nombre_busqueda="intermedia_24300",
    grid=grid_intermedia
)

guardar_grid(
    nombre_archivo="grid_ampliada.json",
    nombre_busqueda="ampliada_97200",
    grid=grid_ampliada
)

print(
    "\n[OK] Los tres grids y la semilla "
    "fueron guardados correctamente."
)