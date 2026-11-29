# ============================================================
# SCRIPT 01. GENERACIÓN DE FOLDS
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent

RUTA_ENTRENAMIENTO = (
    RUTA_PROYECTO
    / "insumos entrenamiento"
)

RUTA_SALIDA = (
    RUTA_PROYECTO
    / "folds"
)

RUTA_ARCHIVO = (
    RUTA_SALIDA
    / "asignacion_folds.csv"
)

SEMILLAS = [2026, 2027, 2028]
N_FOLDS = 5
N_IMPUTACIONES = 5
N_REGISTROS = 1047


# ============================================================
# 2. CARGA Y COMPROBACIÓN DE LAS CINCO IMPUTACIONES
# ============================================================

bases = [
    pd.read_excel(
        RUTA_ENTRENAMIENTO
        / f"entrenamiento_imp_{i}.xlsx",
        usecols=[
            "id_registro",
            "categoria_calidad"
        ]
    ).reset_index(drop=True)
    for i in range(1, N_IMPUTACIONES + 1)
]

referencia = bases[0]

assert all(
    len(base) == N_REGISTROS
    for base in bases
), "Alguna imputación no tiene 1.047 registros."

assert all(
    base["id_registro"].equals(
        referencia["id_registro"]
    )
    for base in bases
), "Los identificadores o su orden no coinciden."

assert all(
    base["categoria_calidad"].equals(
        referencia["categoria_calidad"]
    )
    for base in bases
), "La variable objetivo no coincide entre imputaciones."


# ============================================================
# 3. GENERACIÓN DE 5 FOLDS × 3 REPETICIONES
# ============================================================

y = referencia["categoria_calidad"]
X_auxiliar = np.zeros(len(y))
asignaciones = []

for repeticion, semilla in enumerate(
    SEMILLAS,
    start=1
):

    skf = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=semilla
    )

    for fold, (_, valid_idx) in enumerate(
        skf.split(X_auxiliar, y),
        start=1
    ):

        asignaciones.append(
            pd.DataFrame({
                "id_registro": referencia.loc[
                    valid_idx,
                    "id_registro"
                ].to_numpy(),
                "indice_python": valid_idx,
                "repeticion": repeticion,
                "fold_validacion": fold,
                "split": f"R{repeticion}-F{fold}",
                "semilla_repeticion": semilla
            })
        )


asignacion_folds = (
    pd.concat(
        asignaciones,
        ignore_index=True
    )
    .sort_values([
        "repeticion",
        "fold_validacion",
        "indice_python"
    ])
    .reset_index(drop=True)
)

assert len(asignacion_folds) == (
    N_REGISTROS * len(SEMILLAS)
)


# ============================================================
# 4. GUARDADO
# ============================================================

RUTA_SALIDA.mkdir(
    parents=True,
    exist_ok=True
)

asignacion_folds.to_csv(
    RUTA_ARCHIVO,
    index=False,
    encoding="utf-8-sig"
)

print(
    f"[OK] 15 splits guardados en: "
    f"{RUTA_ARCHIVO}"
)