# ============================================================
# SCRIPT 05. ANÁLISIS GRÁFICO DE LA BÚSQUEDA INICIAL
# ============================================================

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# BLOQUE 1. SELECCIÓN DEL GRID QUE SE VA A ANALIZAR
# ============================================================

# Opciones:
# "pequena"
# "intermedia"
# "ampliada"

GRID_ANALIZADO = "pequena"


ARCHIVOS_RESULTADOS = {
    "pequena": "resultados_grid_pequena.csv",
    "intermedia": "resultados_grid_intermedia.csv",
    "ampliada": "resultados_grid_ampliada.csv"
}

VALORES_ESPERADOS = {
    "pequena": {
        "configuraciones": 96,
        "ajustes": 7200
    },
    "intermedia": {
        "configuraciones": 324,
        "ajustes": 24300
    },
    "ampliada": {
        "configuraciones": 1296,
        "ajustes": 97200
    }
}


if GRID_ANALIZADO not in ARCHIVOS_RESULTADOS:

    raise ValueError(
        "GRID_ANALIZADO debe ser "
        "'pequena', 'intermedia' o 'ampliada'."
    )


# ============================================================
# BLOQUE 2. DEFINICIÓN DE RUTAS
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent

RUTA_CSV = (
    RUTA_PROYECTO
    / "resultados_busqueda"
    / ARCHIVOS_RESULTADOS[GRID_ANALIZADO]
)

RUTA_ANALISIS = (
    RUTA_PROYECTO
    / "analisis_busqueda"
    / f"grid_{GRID_ANALIZADO}"
)

RUTA_GRAFICOS = (
    RUTA_ANALISIS
    / "graficos"
)

RUTA_ANALISIS.mkdir(
    parents=True,
    exist_ok=True
)

RUTA_GRAFICOS.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# BLOQUE 3. CONFIGURACIÓN VISUAL
# ============================================================

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind"
)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["axes.titlesize"] = 13


# ============================================================
# BLOQUE 4. CARGA Y COMPROBACIÓN DEL CSV
# ============================================================

if not RUTA_CSV.exists():

    raise FileNotFoundError(
        f"No se encontró el CSV:\n{RUTA_CSV}"
    )


resultados = pd.read_csv(
    RUTA_CSV,
    keep_default_na=False
)


columnas_clave = [
    "config_id",
    "imputacion",
    "repeticion",
    "fold"
]

hiperparametros = [
    "n_estimators",
    "max_features",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "class_weight",
    "criterion",
    "bootstrap",
    "max_samples",
    "ccp_alpha",
    "random_state"
]

metricas = [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "recall_clase_0",
    "recall_clase_1",
    "recall_clase_2",
    "duracion_segundos"
]

columnas_necesarias = (
    columnas_clave
    + hiperparametros
    + metricas
)

columnas_faltantes = (
    set(columnas_necesarias)
    - set(resultados.columns)
)

if columnas_faltantes:

    raise ValueError(
        "El CSV no contiene estas columnas: "
        f"{sorted(columnas_faltantes)}"
    )


resultados["config_id"] = pd.to_numeric(
    resultados["config_id"],
    errors="raise"
).astype(int)

resultados["imputacion"] = pd.to_numeric(
    resultados["imputacion"],
    errors="raise"
).astype(int)

for metrica in metricas:

    resultados[metrica] = pd.to_numeric(
        resultados[metrica],
        errors="raise"
    )


duplicados = resultados.duplicated(
    subset=columnas_clave
).sum()

if duplicados > 0:

    raise ValueError(
        f"El CSV contiene {duplicados} "
        "evaluaciones duplicadas."
    )


configuraciones_esperadas = (
    VALORES_ESPERADOS[
        GRID_ANALIZADO
    ]["configuraciones"]
)

ajustes_esperados = (
    VALORES_ESPERADOS[
        GRID_ANALIZADO
    ]["ajustes"]
)


conteo_por_configuracion = (
    resultados
    .groupby("config_id")
    .size()
)

if len(resultados) != ajustes_esperados:

    raise ValueError(
        f"Se esperaban {ajustes_esperados} filas, "
        f"pero se encontraron {len(resultados)}."
    )

if resultados["config_id"].nunique() != (
    configuraciones_esperadas
):

    raise ValueError(
        "El número de configuraciones "
        "no coincide con el esperado."
    )

if not (
    conteo_por_configuracion == 75
).all():

    raise ValueError(
        "No todas las configuraciones tienen "
        "exactamente 75 evaluaciones."
    )


print(
    f"[OK] CSV comprobado: "
    f"{len(resultados)} evaluaciones."
)

print(
    f"[OK] Configuraciones completas: "
    f"{configuraciones_esperadas}."
)


# ============================================================
# BLOQUE 5. RESUMEN DE CADA CONFIGURACIÓN
# ============================================================

parametros_por_configuracion = (
    resultados
    .groupby(
        "config_id",
        as_index=False
    )[hiperparametros]
    .first()
)


resumen_metricas = (
    resultados
    .groupby(
        "config_id",
        as_index=False
    )
    .agg(
        evaluaciones=(
            "f1_macro",
            "size"
        ),
        f1_macro_media=(
            "f1_macro",
            "mean"
        ),
        f1_macro_desviacion=(
            "f1_macro",
            "std"
        ),
        balanced_accuracy_media=(
            "balanced_accuracy",
            "mean"
        ),
        accuracy_media=(
            "accuracy",
            "mean"
        ),
        recall_clase_0_media=(
            "recall_clase_0",
            "mean"
        ),
        recall_clase_1_media=(
            "recall_clase_1",
            "mean"
        ),
        recall_clase_2_media=(
            "recall_clase_2",
            "mean"
        ),
        duracion_media_segundos=(
            "duracion_segundos",
            "mean"
        ),
        duracion_total_segundos=(
            "duracion_segundos",
            "sum"
        )
    )
)


# Promedio del F1 macro dentro de cada imputación.
f1_por_imputacion = (
    resultados
    .groupby(
        [
            "config_id",
            "imputacion"
        ],
        as_index=False
    )
    .agg(
        f1_macro_imputacion=(
            "f1_macro",
            "mean"
        )
    )
)


estabilidad_imputaciones = (
    f1_por_imputacion
    .groupby(
        "config_id",
        as_index=False
    )
    .agg(
        f1_macro_de_imputaciones=(
            "f1_macro_imputacion",
            "std"
        ),
        f1_macro_min_imputacion=(
            "f1_macro_imputacion",
            "min"
        ),
        f1_macro_max_imputacion=(
            "f1_macro_imputacion",
            "max"
        )
    )
)


resumen = (
    parametros_por_configuracion
    .merge(
        resumen_metricas,
        on="config_id"
    )
    .merge(
        estabilidad_imputaciones,
        on="config_id"
    )
)


resumen["peor_recall"] = (
    resumen[
        [
            "recall_clase_0_media",
            "recall_clase_1_media",
            "recall_clase_2_media"
        ]
    ]
    .min(axis=1)
)


# El F1 macro promedio es el criterio principal.
# Los demás criterios funcionan como desempate.
ranking = (
    resumen
    .sort_values(
        by=[
            "f1_macro_media",
            "f1_macro_de_imputaciones",
            "balanced_accuracy_media",
            "peor_recall",
            "duracion_media_segundos"
        ],
        ascending=[
            False,
            True,
            False,
            False,
            True
        ]
    )
    .reset_index(drop=True)
)


ranking.insert(
    0,
    "ranking",
    np.arange(
        1,
        len(ranking) + 1
    )
)


RUTA_RANKING = (
    RUTA_ANALISIS
    / "ranking_configuraciones.csv"
)

ranking.to_csv(
    RUTA_RANKING,
    index=False,
    encoding="utf-8-sig",
    float_format="%.6f"
)


print(
    "[OK] Ranking de configuraciones creado."
)


# ============================================================
# BLOQUE 6. MEJOR CONFIGURACIÓN OBSERVADA
# ============================================================

def restaurar_hiperparametro(
    nombre,
    valor
):

    if str(valor) == "None":

        return None

    if nombre in {
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "random_state"
    }:

        return int(float(valor))

    if nombre in {
        "ccp_alpha",
        "max_samples"
    }:

        return float(valor)

    if nombre == "max_features":

        if str(valor) == "sqrt":

            return "sqrt"

        return float(valor)

    if nombre == "bootstrap":

        return str(valor).lower() == "true"

    return valor


mejor_fila = ranking.iloc[0]

mejores_hiperparametros = {
    nombre: restaurar_hiperparametro(
        nombre,
        mejor_fila[nombre]
    )
    for nombre in hiperparametros
}


mejor_configuracion = {
    "grid_analizado": GRID_ANALIZADO,
    "config_id": int(
        mejor_fila["config_id"]
    ),
    "hiperparametros": (
        mejores_hiperparametros
    ),
    "metricas_validacion_cruzada": {
        "f1_macro_media": float(
            mejor_fila[
                "f1_macro_media"
            ]
        ),
        "f1_macro_desviacion": float(
            mejor_fila[
                "f1_macro_desviacion"
            ]
        ),
        "balanced_accuracy_media": float(
            mejor_fila[
                "balanced_accuracy_media"
            ]
        ),
        "peor_recall": float(
            mejor_fila[
                "peor_recall"
            ]
        ),
        "f1_macro_de_imputaciones": float(
            mejor_fila[
                "f1_macro_de_imputaciones"
            ]
        )
    }
}


RUTA_MEJOR_CONFIGURACION = (
    RUTA_ANALISIS
    / "mejor_configuracion_observada.json"
)

with open(
    RUTA_MEJOR_CONFIGURACION,
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        mejor_configuracion,
        archivo,
        ensure_ascii=False,
        indent=4
    )


print(
    f"[OK] Mejor configuración observada: "
    f"config_id {mejor_configuracion['config_id']}."
)


# ============================================================
# FUNCIÓN AUXILIAR PARA GUARDAR GRÁFICOS
# ============================================================

def guardar_grafico(
    figura,
    nombre_archivo
):

    figura.tight_layout()

    figura.savefig(
        RUTA_GRAFICOS / nombre_archivo,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figura)


# ============================================================
# GRÁFICO 1. RANKING DE CONFIGURACIONES
# ============================================================

top_15 = (
    ranking
    .head(15)
    .sort_values(
        "f1_macro_media",
        ascending=True
    )
    .copy()
)

top_15["configuracion"] = (
    "C"
    + top_15["config_id"].astype(str)
)


figura, eje = plt.subplots(
    figsize=(11, 7)
)

eje.barh(
    top_15["configuracion"],
    top_15["f1_macro_media"],
    xerr=top_15["f1_macro_desviacion"],
    capsize=3,
    color="#4472C4",
    alpha=0.85
)

eje.set_title(
    "Quince mejores configuraciones de Random Forest"
)

eje.set_xlabel(
    "F1 macro promedio"
)

eje.set_ylabel(
    "Configuración"
)

eje.set_xlim(0, 1)

guardar_grafico(
    figura,
    "01_ranking_configuraciones.png"
)


# ============================================================
# GRÁFICO 2. DISTRIBUCIÓN DEL F1 MACRO
# ============================================================

top_10_ids = (
    ranking
    .head(10)["config_id"]
    .tolist()
)

orden_top_10 = [
    f"C{config_id}"
    for config_id in top_10_ids
]

datos_top_10 = (
    resultados[
        resultados["config_id"].isin(
            top_10_ids
        )
    ]
    .copy()
)

datos_top_10["configuracion"] = (
    "C"
    + datos_top_10[
        "config_id"
    ].astype(str)
)


figura, eje = plt.subplots(
    figsize=(12, 6)
)

sns.boxplot(
    data=datos_top_10,
    x="configuracion",
    y="f1_macro",
    order=orden_top_10,
    color="#5B9BD5",
    showfliers=False,
    ax=eje
)

sns.stripplot(
    data=datos_top_10,
    x="configuracion",
    y="f1_macro",
    order=orden_top_10,
    color="black",
    alpha=0.20,
    size=2,
    jitter=0.20,
    ax=eje
)

eje.set_title(
    "Distribución del F1 macro en las diez mejores configuraciones"
)

eje.set_xlabel(
    "Configuración"
)

eje.set_ylabel(
    "F1 macro"
)

eje.set_ylim(0, 1)

guardar_grafico(
    figura,
    "02_distribucion_f1_macro.png"
)


# ============================================================
# GRÁFICO 3. EFECTO DE CADA HIPERPARÁMETRO
# ============================================================

hiperparametros_variables = [
    nombre
    for nombre in hiperparametros
    if resumen[nombre].astype(str).nunique() > 1
]

numero_columnas = 3

numero_filas = math.ceil(
    len(hiperparametros_variables)
    / numero_columnas
)

figura, ejes = plt.subplots(
    numero_filas,
    numero_columnas,
    figsize=(
        16,
        4.8 * numero_filas
    )
)

ejes = np.array(
    ejes
).reshape(-1)


limite_inferior = max(
    0,
    resumen["f1_macro_media"].min()
    - 0.02
)

limite_superior = min(
    1,
    resumen["f1_macro_media"].max()
    + 0.02
)


for eje, hiperparametro in zip(
    ejes,
    hiperparametros_variables
):

    datos_grafico = resumen.copy()

    datos_grafico[
        "valor_hiperparametro"
    ] = (
        datos_grafico[
            hiperparametro
        ]
        .astype(str)
    )

    sns.boxplot(
        data=datos_grafico,
        x="valor_hiperparametro",
        y="f1_macro_media",
        color="#70AD47",
        showfliers=False,
        ax=eje
    )

    sns.stripplot(
        data=datos_grafico,
        x="valor_hiperparametro",
        y="f1_macro_media",
        color="black",
        alpha=0.30,
        size=3,
        jitter=0.15,
        ax=eje
    )

    eje.set_title(
        hiperparametro
    )

    eje.set_xlabel(
        "Valor evaluado"
    )

    eje.set_ylabel(
        "F1 macro promedio"
    )

    eje.set_ylim(
        limite_inferior,
        limite_superior
    )

    eje.tick_params(
        axis="x",
        rotation=25
    )


for eje in ejes[
    len(hiperparametros_variables):
]:

    eje.remove()


figura.suptitle(
    "Comportamiento del F1 macro según cada hiperparámetro",
    fontsize=16,
    fontweight="bold"
)

figura.subplots_adjust(
    top=0.90
)

guardar_grafico(
    figura,
    "03_efecto_hiperparametros.png"
)


# ============================================================
# GRÁFICO 4. MAPAS DE CALOR ENTRE HIPERPARÁMETROS
# ============================================================

resumen_heatmap = resumen.copy()

for columna in [
    "max_depth",
    "max_features",
    "min_samples_split",
    "min_samples_leaf"
]:

    resumen_heatmap[columna] = (
        resumen_heatmap[columna]
        .astype(str)
    )


mapa_profundidad_variables = (
    resumen_heatmap
    .pivot_table(
        index="max_depth",
        columns="max_features",
        values="f1_macro_media",
        aggfunc="mean"
    )
)


mapa_divisiones_hojas = (
    resumen_heatmap
    .pivot_table(
        index="min_samples_split",
        columns="min_samples_leaf",
        values="f1_macro_media",
        aggfunc="mean"
    )
)


figura, ejes = plt.subplots(
    1,
    2,
    figsize=(14, 6)
)

sns.heatmap(
    mapa_profundidad_variables,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    ax=ejes[0]
)

ejes[0].set_title(
    "Profundidad y características candidatas"
)

ejes[0].set_xlabel(
    "max_features"
)

ejes[0].set_ylabel(
    "max_depth"
)


sns.heatmap(
    mapa_divisiones_hojas,
    annot=True,
    fmt=".3f",
    cmap="YlOrRd",
    ax=ejes[1]
)

ejes[1].set_title(
    "División mínima y tamaño de las hojas"
)

ejes[1].set_xlabel(
    "min_samples_leaf"
)

ejes[1].set_ylabel(
    "min_samples_split"
)

guardar_grafico(
    figura,
    "04_mapas_calor_hiperparametros.png"
)


# ============================================================
# GRÁFICO 5. RECALL DE LAS TRES CLASES
# ============================================================

recall_top_10 = (
    ranking
    .head(10)
    .copy()
)

recall_top_10[
    "configuracion"
] = (
    "C"
    + recall_top_10[
        "config_id"
    ].astype(str)
)


recall_largo = recall_top_10.melt(
    id_vars=[
        "configuracion"
    ],
    value_vars=[
        "recall_clase_0_media",
        "recall_clase_1_media",
        "recall_clase_2_media"
    ],
    var_name="clase",
    value_name="recall"
)

recall_largo["clase"] = (
    recall_largo["clase"]
    .replace({
        "recall_clase_0_media": (
            "Clase 0: no especialidad"
        ),
        "recall_clase_1_media": (
            "Clase 1: especialidad estándar"
        ),
        "recall_clase_2_media": (
            "Clase 2: especialidad alta"
        )
    })
)


figura, eje = plt.subplots(
    figsize=(14, 7)
)

sns.barplot(
    data=recall_largo,
    x="configuracion",
    y="recall",
    hue="clase",
    ax=eje
)

eje.set_title(
    "Recall por clase de las diez mejores configuraciones"
)

eje.set_xlabel(
    "Configuración"
)

eje.set_ylabel(
    "Recall promedio"
)

eje.set_ylim(0, 1)

eje.legend(
    title="Clase",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

guardar_grafico(
    figura,
    "05_recall_tres_clases.png"
)


# ============================================================
# GRÁFICO 6. ESTABILIDAD ENTRE IMPUTACIONES
# ============================================================

estabilidad_top_10 = (
    f1_por_imputacion[
        f1_por_imputacion[
            "config_id"
        ].isin(top_10_ids)
    ]
    .copy()
)

estabilidad_top_10[
    "configuracion"
] = (
    "C"
    + estabilidad_top_10[
        "config_id"
    ].astype(str)
)


matriz_imputaciones = (
    estabilidad_top_10
    .pivot(
        index="configuracion",
        columns="imputacion",
        values="f1_macro_imputacion"
    )
    .reindex(
        orden_top_10
    )
)


figura, eje = plt.subplots(
    figsize=(10, 7)
)

sns.heatmap(
    matriz_imputaciones,
    annot=True,
    fmt=".3f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    ax=eje
)

eje.set_title(
    "Estabilidad del F1 macro entre las cinco imputaciones"
)

eje.set_xlabel(
    "Imputación"
)

eje.set_ylabel(
    "Configuración"
)

guardar_grafico(
    figura,
    "06_estabilidad_imputaciones.png"
)


# ============================================================
# GRÁFICO 7. RENDIMIENTO FRENTE AL TIEMPO
# ============================================================

datos_tiempo = ranking.copy()

datos_tiempo[
    "n_estimators_grafico"
] = (
    datos_tiempo[
        "n_estimators"
    ].astype(str)
)

datos_tiempo[
    "class_weight_grafico"
] = (
    datos_tiempo[
        "class_weight"
    ].astype(str)
)


figura, eje = plt.subplots(
    figsize=(12, 7)
)

sns.scatterplot(
    data=datos_tiempo,
    x="duracion_media_segundos",
    y="f1_macro_media",
    hue="n_estimators_grafico",
    style="class_weight_grafico",
    s=90,
    alpha=0.80,
    ax=eje
)


for _, fila in ranking.head(5).iterrows():

    eje.annotate(
        f"C{int(fila['config_id'])}",
        (
            fila["duracion_media_segundos"],
            fila["f1_macro_media"]
        ),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=9
    )


eje.set_title(
    "Rendimiento predictivo frente al tiempo de entrenamiento"
)

eje.set_xlabel(
    "Duración promedio por ajuste (segundos)"
)

eje.set_ylabel(
    "F1 macro promedio"
)

eje.legend(
    title="Configuración",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

guardar_grafico(
    figura,
    "07_rendimiento_frente_tiempo.png"
)


# ============================================================
# BLOQUE FINAL. RESUMEN
# ============================================================

print(
    "\n[OK] Se generaron los siete gráficos."
)

print(
    f"[OK] Gráficos guardados en:\n"
    f"{RUTA_GRAFICOS}"
)

print(
    f"\n[OK] Ranking guardado en:\n"
    f"{RUTA_RANKING}"
)

print(
    f"\n[OK] Mejor configuración guardada en:\n"
    f"{RUTA_MEJOR_CONFIGURACION}"
)

print(
    "\nMejor configuración observada:"
)

print(
    pd.DataFrame(
        [mejor_configuracion[
            "hiperparametros"
        ]]
    ).to_string(
        index=False
    )
)

print(
    "\nMétricas principales:"
)

print(
    pd.DataFrame(
        [mejor_configuracion[
            "metricas_validacion_cruzada"
        ]]
    ).to_string(
        index=False
    )
)