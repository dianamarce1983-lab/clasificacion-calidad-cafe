# ============================================================
# SCRIPT 05. GRÁFICAS PARA JUSTIFICAR LA BÚSQUEDA REFINADA
# ============================================================

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# BLOQUE 1. RUTAS Y CONFIGURACIÓN GENERAL
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent

RUTA_RESULTADOS = (
    RUTA_PROYECTO
    / "resultados_busqueda"
    / "resultados_grid_pequena.csv"
)

RUTA_GRAFICAS = (
    RUTA_PROYECTO
    / "Graficas_documento"
    / "grid_pequena"
)

RUTA_GRAFICAS.mkdir(
    parents=True,
    exist_ok=True
)


# La paleta viridis conserva la gama visual utilizada en el documento:
# morado, azul, turquesa, verde y amarillo.
COLOR_MORADO = "#440154"
COLOR_AZUL = "#3B528B"
COLOR_TURQUESA = "#21918C"
COLOR_VERDE = "#5EC962"
COLOR_AMARILLO = "#FDE725"
COLOR_GRIS = "#666666"


sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="viridis"
)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9
})


# ============================================================
# BLOQUE 2. CARGA Y COMPROBACIÓN DE LOS RESULTADOS
# ============================================================

if not RUTA_RESULTADOS.exists():

    raise FileNotFoundError(
        "No se encontró el archivo de resultados:\n"
        f"{RUTA_RESULTADOS}"
    )


resultados = pd.read_csv(
    RUTA_RESULTADOS,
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
    "class_weight"
]

metricas = [
    "f1_macro",
    "duracion_segundos"
]

columnas_necesarias = (
    columnas_clave
    + hiperparametros
    + metricas
)

columnas_faltantes = sorted(
    set(columnas_necesarias)
    - set(resultados.columns)
)

if columnas_faltantes:

    raise ValueError(
        "El CSV no contiene las siguientes columnas: "
        f"{columnas_faltantes}"
    )


for columna in [
    "config_id",
    "imputacion",
    "repeticion",
    "fold",
    "n_estimators",
    "min_samples_split",
    "min_samples_leaf"
]:

    resultados[columna] = pd.to_numeric(
        resultados[columna],
        errors="raise"
    ).astype(int)


for columna in metricas:

    resultados[columna] = pd.to_numeric(
        resultados[columna],
        errors="raise"
    )


duplicados = resultados.duplicated(
    subset=columnas_clave
).sum()

if duplicados:

    raise ValueError(
        f"Se encontraron {duplicados} evaluaciones duplicadas."
    )


conteo_por_configuracion = (
    resultados
    .groupby("config_id")
    .size()
)

if len(resultados) != 7200:

    raise ValueError(
        "El grid pequeño debe contener 7.200 evaluaciones, "
        f"pero se encontraron {len(resultados)}."
    )


if resultados["config_id"].nunique() != 96:

    raise ValueError(
        "El grid pequeño debe contener 96 configuraciones."
    )


if not (conteo_por_configuracion == 75).all():

    raise ValueError(
        "Cada configuración debe contener exactamente "
        "75 evaluaciones."
    )


print(
    "[OK] Resultados comprobados: "
    "96 configuraciones y 7.200 evaluaciones."
)


# ============================================================
# BLOQUE 3. RESUMEN POR CONFIGURACIÓN
# ============================================================

parametros_por_configuracion = (
    resultados
    .groupby(
        "config_id",
        as_index=False
    )[hiperparametros]
    .first()
)


metricas_por_configuracion = (
    resultados
    .groupby(
        "config_id",
        as_index=False
    )
    .agg(
        f1_macro_media=(
            "f1_macro",
            "mean"
        ),
        f1_macro_desviacion=(
            "f1_macro",
            "std"
        ),
        duracion_media_segundos=(
            "duracion_segundos",
            "mean"
        )
    )
)


resumen = parametros_por_configuracion.merge(
    metricas_por_configuracion,
    on="config_id",
    validate="one_to_one"
)


# ============================================================
# BLOQUE 4. FUNCIONES AUXILIARES
# ============================================================

def guardar_grafico(
    figura,
    nombre_archivo
):

    ruta_salida = (
        RUTA_GRAFICAS
        / nombre_archivo
    )

    figura.savefig(
        ruta_salida,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(figura)

    print(
        f"[OK] Gráfico guardado: {ruta_salida}"
    )


def convertir_a_texto(
    serie
):

    return (
        serie
        .astype(str)
        .replace({
            "nan": "None",
            "": "None"
        })
    )


# ============================================================
# GRÁFICO 1. EFECTO DE LOS HIPERPARÁMETROS ESTRUCTURALES
# ============================================================

# La ponderación de clases no se vuelve a representar porque su efecto
# ya fue analizado por separado. En esta figura se resumen los cinco
# hiperparámetros utilizados para delimitar la búsqueda refinada.

configuracion_paneles = [
    {
        "variable": "n_estimators",
        "titulo": "Número de árboles",
        "orden": ["100", "500"],
        "referencia": "100"
    },
    {
        "variable": "max_features",
        "titulo": "Características candidatas",
        "orden": ["sqrt", "None"],
        "referencia": "None"
    },
    {
        "variable": "max_depth",
        "titulo": "Profundidad máxima",
        "orden": ["5", "None"],
        "referencia": "None"
    },
    {
        "variable": "min_samples_split",
        "titulo": "Observaciones para dividir un nodo",
        "orden": ["2", "20"],
        "referencia": "20"
    },
    {
        "variable": "min_samples_leaf",
        "titulo": "Observaciones mínimas por hoja",
        "orden": ["1", "10"],
        "referencia": "1"
    }
]


limite_inferior = max(
    0,
    resumen["f1_macro_media"].min() - 0.015
)

limite_superior = min(
    1,
    resumen["f1_macro_media"].max() + 0.025
)


figura, ejes = plt.subplots(
    2,
    3,
    figsize=(14, 8),
    sharey=True
)

ejes = ejes.flatten()


for eje, panel in zip(
    ejes,
    configuracion_paneles
):

    variable = panel["variable"]
    orden = panel["orden"]
    referencia = panel["referencia"]

    datos_panel = resumen[
        [variable, "f1_macro_media"]
    ].copy()

    datos_panel["valor"] = convertir_a_texto(
        datos_panel[variable]
    )

    paleta_panel = {
        valor: (
            COLOR_AMARILLO
            if valor == referencia
            else COLOR_MORADO
        )
        for valor in orden
    }

    sns.boxplot(
        data=datos_panel,
        x="valor",
        y="f1_macro_media",
        order=orden,
        hue="valor",
        hue_order=orden,
        palette=paleta_panel,
        dodge=False,
        showfliers=False,
        width=0.60,
        linewidth=1.1,
        legend=False,
        ax=eje
    )

    sns.stripplot(
        data=datos_panel,
        x="valor",
        y="f1_macro_media",
        order=orden,
        color=COLOR_GRIS,
        alpha=0.35,
        size=3,
        jitter=0.12,
        ax=eje
    )

    promedios = (
        datos_panel
        .groupby("valor")["f1_macro_media"]
        .mean()
    )

    for posicion, valor in enumerate(orden):

        promedio = promedios.loc[valor]

        eje.scatter(
            posicion,
            promedio,
            marker="D",
            s=38,
            color=COLOR_TURQUESA,
            edgecolor="black",
            linewidth=0.6,
            zorder=5
        )

        eje.text(
            posicion,
            promedio + 0.006,
            f"{promedio:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="black"
        )

    eje.set_title(
        panel["titulo"]
    )

    eje.set_xlabel(
        "Valor evaluado"
    )

    eje.set_ylabel(
        "F1-macro promedio"
    )

    eje.set_ylim(
        limite_inferior,
        limite_superior
    )


ejes[-1].axis("off")


leyenda = [
    Patch(
        facecolor=COLOR_AMARILLO,
        edgecolor="black",
        label="Valor de referencia para el refinamiento"
    ),
    Patch(
        facecolor=COLOR_MORADO,
        edgecolor="black",
        label="Valor alternativo del diseño inicial"
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="none",
        markerfacecolor=COLOR_TURQUESA,
        markeredgecolor="black",
        markersize=7,
        label="Promedio marginal"
    )
]


ejes[-1].legend(
    handles=leyenda,
    loc="center",
    frameon=False
)


figura.suptitle(
    "Efecto de los hiperparámetros estructurales en la búsqueda inicial",
    fontsize=16,
    fontweight="bold",
    y=0.99
)

figura.text(
    0.5,
    0.945,
    "Distribución del F1-macro promedio sobre las demás "
    "combinaciones del diseño factorial",
    ha="center",
    fontsize=10,
    color=COLOR_GRIS
)

figura.tight_layout(
    rect=(0, 0, 1, 0.92)
)

guardar_grafico(
    figura,
    "01_efecto_hiperparametros_refinamiento.png"
)


# ============================================================
# GRÁFICO 2. DESEMPEÑO FRENTE AL TIEMPO SEGÚN NÚMERO DE ÁRBOLES
# ============================================================

# Para esta comparación se conserva únicamente balanced_subsample,
# porque esa ponderación ya había sido seleccionada antes de delimitar
# la búsqueda refinada.

datos_tiempo = resumen[
    resumen["class_weight"].astype(str)
    == "balanced_subsample"
].copy()

if datos_tiempo.empty:

    raise ValueError(
        "No se encontraron configuraciones con "
        "class_weight='balanced_subsample'."
    )


datos_tiempo["numero_arboles"] = (
    datos_tiempo["n_estimators"]
    .astype(int)
    .astype(str)
)


paleta_arboles = {
    "100": COLOR_MORADO,
    "500": COLOR_TURQUESA
}


figura, eje = plt.subplots(
    figsize=(10, 6)
)


sns.scatterplot(
    data=datos_tiempo,
    x="duracion_media_segundos",
    y="f1_macro_media",
    hue="numero_arboles",
    hue_order=["100", "500"],
    palette=paleta_arboles,
    s=75,
    alpha=0.75,
    edgecolor="white",
    linewidth=0.6,
    ax=eje
)


promedios_arboles = (
    datos_tiempo
    .groupby(
        "numero_arboles",
        as_index=False
    )
    .agg(
        f1_macro_promedio=(
            "f1_macro_media",
            "mean"
        ),
        tiempo_promedio=(
            "duracion_media_segundos",
            "mean"
        )
    )
)


for _, fila in promedios_arboles.iterrows():

    numero_arboles = fila["numero_arboles"]
    tiempo_promedio = fila["tiempo_promedio"]
    f1_promedio = fila["f1_macro_promedio"]

    eje.scatter(
        tiempo_promedio,
        f1_promedio,
        marker="*",
        s=260,
        color=COLOR_AMARILLO,
        edgecolor="black",
        linewidth=0.9,
        zorder=6
    )

    desplazamiento = (
        (10, 10)
        if numero_arboles == "100"
        else (-120, 10)
    )

    eje.annotate(
        (
            f"{numero_arboles} árboles: "
            f"F1={f1_promedio:.3f}; "
            f"tiempo={tiempo_promedio:.2f} s"
        ),
        (
            tiempo_promedio,
            f1_promedio
        ),
        xytext=desplazamiento,
        textcoords="offset points",
        fontsize=9,
        color="black"
    )


eje.set_title(
    "F1-macro y tiempo de entrenamiento según el número de árboles"
)

eje.set_xlabel(
    "Duración promedio por ajuste (segundos)"
)

eje.set_ylabel(
    "F1-macro promedio"
)


margen_x = max(
    0.5,
    (
        datos_tiempo["duracion_media_segundos"].max()
        - datos_tiempo["duracion_media_segundos"].min()
    ) * 0.07
)

margen_y = 0.008

eje.set_xlim(
    datos_tiempo["duracion_media_segundos"].min() - margen_x,
    datos_tiempo["duracion_media_segundos"].max() + margen_x
)

eje.set_ylim(
    max(
        0,
        datos_tiempo["f1_macro_media"].min() - margen_y
    ),
    min(
        1,
        datos_tiempo["f1_macro_media"].max() + margen_y
    )
)


leyenda_actual = eje.get_legend()

if leyenda_actual is not None:

    leyenda_actual.set_title(
        "Número de árboles"
    )


leyenda_promedio = Line2D(
    [0],
    [0],
    marker="*",
    color="none",
    markerfacecolor=COLOR_AMARILLO,
    markeredgecolor="black",
    markersize=13,
    label="Promedio"
)

handles, labels = eje.get_legend_handles_labels()

eje.legend(
    handles=handles + [leyenda_promedio],
    labels=labels + ["Promedio"],
    title="Número de árboles",
    loc="best",
    frameon=True
)


figura.tight_layout()

guardar_grafico(
    figura,
    "02_f1_tiempo_numero_arboles.png"
)


# ============================================================
# BLOQUE FINAL. RESUMEN DE LA EJECUCIÓN
# ============================================================

print(
    "\n[OK] Se generaron únicamente las dos figuras "
    "seleccionadas para el documento."
)

print(
    "[OK] Carpeta de salida:\n"
    f"{RUTA_GRAFICAS}"
)

print(
    "\nResumen de la comparación entre 100 y 500 árboles "
    "con balanced_subsample:"
)

print(
    promedios_arboles
    .sort_values("numero_arboles")
    .to_string(
        index=False,
        formatters={
            "f1_macro_promedio": "{:.6f}".format,
            "tiempo_promedio": "{:.3f}".format
        }
    )
)
