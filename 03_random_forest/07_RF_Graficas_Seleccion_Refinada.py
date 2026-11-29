"""Gráficas para seleccionar hiperparámetros de la búsqueda refinada."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ============================================================
# BLOQUE 1. DEFINICIÓN DE RUTAS
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent

RUTA_CSV = (
    RUTA_PROYECTO
    / "resultados_busqueda"
    / "resultados_grid_refinada.csv"
)

RUTA_ANALISIS = (
    RUTA_PROYECTO
    / "analisis_busqueda"
    / "grid_refinada"
)

RUTA_GRAFICOS = RUTA_ANALISIS / "graficos"

RUTA_ANALISIS.mkdir(parents=True, exist_ok=True)
RUTA_GRAFICOS.mkdir(parents=True, exist_ok=True)


# ============================================================
# BLOQUE 2. CONFIGURACIÓN VISUAL
# ============================================================

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind"
)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.titlesize": 13
})


# ============================================================
# BLOQUE 3. CARGA Y COMPROBACIÓN DEL CSV REFINADO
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

columnas_faltantes = (
    set(columnas_clave + hiperparametros + metricas)
    - set(resultados.columns)
)

if columnas_faltantes:
    raise ValueError(
        "El CSV no contiene estas columnas: "
        f"{sorted(columnas_faltantes)}"
    )

for columna in columnas_clave:
    resultados[columna] = pd.to_numeric(
        resultados[columna],
        errors="raise"
    ).astype(int)

for metrica in metricas:
    resultados[metrica] = pd.to_numeric(
        resultados[metrica],
        errors="raise"
    )

for columna in [
    "min_samples_split",
    "min_samples_leaf",
    "n_estimators",
    "random_state"
]:
    resultados[columna] = pd.to_numeric(
        resultados[columna],
        errors="raise"
    ).astype(int)

duplicados = resultados.duplicated(
    subset=columnas_clave
).sum()

conteo_por_configuracion = (
    resultados.groupby("config_id").size()
)

if duplicados > 0:
    raise ValueError(
        f"El CSV contiene {duplicados} evaluaciones duplicadas."
    )

if len(resultados) != 6000:
    raise ValueError(
        "Se esperaban 6.000 evaluaciones, "
        f"pero se encontraron {len(resultados)}."
    )

if resultados["config_id"].nunique() != 80:
    raise ValueError(
        "Se esperaban 80 configuraciones completas."
    )

if not (conteo_por_configuracion == 75).all():
    raise ValueError(
        "Cada configuración debe contener 75 evaluaciones."
    )

print(
    "[OK] CSV refinado comprobado: "
    "80 configuraciones y 6.000 evaluaciones."
)


# ============================================================
# BLOQUE 4. RESUMEN Y RANKING DE CONFIGURACIONES
# ============================================================

parametros_por_configuracion = (
    resultados
    .groupby("config_id", as_index=False)[hiperparametros]
    .first()
)

resumen_metricas = (
    resultados
    .groupby("config_id", as_index=False)
    .agg(
        evaluaciones=("f1_macro", "size"),
        f1_macro_media=("f1_macro", "mean"),
        f1_macro_desviacion=("f1_macro", "std"),
        balanced_accuracy_media=(
            "balanced_accuracy",
            "mean"
        ),
        accuracy_media=("accuracy", "mean"),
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
        )
    )
)

f1_por_imputacion = (
    resultados
    .groupby(
        ["config_id", "imputacion"],
        as_index=False
    )
    .agg(
        f1_macro_imputacion=("f1_macro", "mean")
    )
)

estabilidad = (
    f1_por_imputacion
    .groupby("config_id", as_index=False)
    .agg(
        f1_de_imputaciones=(
            "f1_macro_imputacion",
            "std"
        ),
        f1_min_imputacion=(
            "f1_macro_imputacion",
            "min"
        ),
        f1_max_imputacion=(
            "f1_macro_imputacion",
            "max"
        )
    )
)

resumen = (
    parametros_por_configuracion
    .merge(resumen_metricas, on="config_id")
    .merge(estabilidad, on="config_id")
)

resumen["peor_recall"] = resumen[[
    "recall_clase_0_media",
    "recall_clase_1_media",
    "recall_clase_2_media"
]].min(axis=1)

ranking = (
    resumen
    .sort_values(
        [
            "f1_macro_media",
            "f1_de_imputaciones",
            "balanced_accuracy_media",
            "peor_recall"
        ],
        ascending=[False, True, False, False]
    )
    .reset_index(drop=True)
)

ranking.insert(
    0,
    "ranking",
    np.arange(1, len(ranking) + 1)
)

ranking["configuracion"] = (
    "C" + ranking["config_id"].astype(str)
)

ranking.to_csv(
    RUTA_ANALISIS / "ranking_configuraciones_refinada.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.6f"
)


# ============================================================
# BLOQUE 5. IDENTIFICACIÓN DE CANDIDATAS PARA COMPARACIÓN
# ============================================================

top_f1 = set(
    ranking.nlargest(5, "f1_macro_media")["config_id"]
)

top_balance = set(
    ranking.nlargest(
        3,
        "balanced_accuracy_media"
    )["config_id"]
)

top_peor_recall = set(
    ranking.nlargest(3, "peor_recall")["config_id"]
)

ids_candidatas = (
    top_f1
    | top_balance
    | top_peor_recall
)

candidatas = (
    ranking[ranking["config_id"].isin(ids_candidatas)]
    .copy()
    .sort_values("f1_macro_media", ascending=False)
)


def motivos_configuracion(config_id):
    motivos = []

    if config_id in top_f1:
        motivos.append("Top 5 F1 macro")
    if config_id in top_balance:
        motivos.append("Top 3 balanced accuracy")
    if config_id in top_peor_recall:
        motivos.append("Top 3 peor recall")

    return " | ".join(motivos)


candidatas["motivo_seleccion"] = candidatas[
    "config_id"
].map(motivos_configuracion)

candidatas.to_csv(
    RUTA_ANALISIS / "configuraciones_candidatas.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.6f"
)


# ============================================================
# BLOQUE 6. MEJOR CONFIGURACIÓN SEGÚN F1 MACRO
# ============================================================

def restaurar_valor(nombre, valor):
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

    if nombre in {"ccp_alpha", "max_samples"}:
        return float(valor)

    if nombre == "max_features":
        if str(valor) in {"sqrt", "log2"}:
            return str(valor)
        return float(valor)

    if nombre == "bootstrap":
        return str(valor).lower() == "true"

    return valor


mejor_fila = ranking.iloc[0]

mejor_configuracion = {
    "criterio_seleccion": "mayor F1 macro promedio",
    "config_id": int(mejor_fila["config_id"]),
    "hiperparametros": {
        nombre: restaurar_valor(
            nombre,
            mejor_fila[nombre]
        )
        for nombre in hiperparametros
    },
    "metricas_validacion_cruzada": {
        "f1_macro_media": float(
            mejor_fila["f1_macro_media"]
        ),
        "f1_macro_desviacion": float(
            mejor_fila["f1_macro_desviacion"]
        ),
        "balanced_accuracy_media": float(
            mejor_fila["balanced_accuracy_media"]
        ),
        "recall_clase_0_media": float(
            mejor_fila["recall_clase_0_media"]
        ),
        "recall_clase_1_media": float(
            mejor_fila["recall_clase_1_media"]
        ),
        "recall_clase_2_media": float(
            mejor_fila["recall_clase_2_media"]
        ),
        "peor_recall": float(
            mejor_fila["peor_recall"]
        ),
        "f1_de_imputaciones": float(
            mejor_fila["f1_de_imputaciones"]
        )
    }
}

with open(
    RUTA_ANALISIS / "mejor_configuracion_por_f1.json",
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(
        mejor_configuracion,
        archivo,
        ensure_ascii=False,
        indent=4
    )


# ============================================================
# FUNCIONES PARA GUARDAR GRÁFICOS Y CALCULAR PARETO
# ============================================================

def guardar_grafico(figura, nombre_archivo):
    figura.tight_layout()
    figura.savefig(
        RUTA_GRAFICOS / nombre_archivo,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(figura)


def identificar_pareto(tabla, columna_x, columna_y):
    valores = tabla[[columna_x, columna_y]].to_numpy()
    es_pareto = np.ones(len(tabla), dtype=bool)

    for indice, punto in enumerate(valores):
        domina = (
            (valores[:, 0] >= punto[0])
            & (valores[:, 1] >= punto[1])
            & (
                (valores[:, 0] > punto[0])
                | (valores[:, 1] > punto[1])
            )
        )
        es_pareto[indice] = not domina.any()

    return es_pareto


def crear_mapas_interaccion(
    columna_metrica,
    titulo_general,
    etiqueta_color,
    nombre_archivo,
    mapa_color
):
    criterios = ["gini", "entropy"]
    valores_max_samples = ["0.5", "None"]

    minimo = resumen[columna_metrica].min()
    maximo = resumen[columna_metrica].max()

    figura, ejes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    for fila, criterio in enumerate(criterios):
        for columna, valor_max_samples in enumerate(
            valores_max_samples
        ):
            eje = ejes[fila, columna]

            subconjunto = resumen[
                (resumen["criterion"] == criterio)
                & (
                    resumen["max_samples"].astype(str)
                    == valor_max_samples
                )
            ]

            matriz = subconjunto.pivot(
                index="min_samples_leaf",
                columns="min_samples_split",
                values=columna_metrica
            )

            sns.heatmap(
                matriz,
                annot=True,
                fmt=".3f",
                cmap=mapa_color,
                vmin=minimo,
                vmax=maximo,
                cbar=(fila == 0 and columna == 1),
                cbar_kws={"label": etiqueta_color},
                ax=eje
            )

            eje.set_title(
                f"criterion={criterio}, "
                f"max_samples={valor_max_samples}"
            )
            eje.set_xlabel("min_samples_split")
            eje.set_ylabel("min_samples_leaf")

    figura.suptitle(
        titulo_general,
        fontsize=17,
        fontweight="bold"
    )

    figura.tight_layout(rect=(0, 0, 1, 0.96))
    figura.savefig(
        RUTA_GRAFICOS / nombre_archivo,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(figura)


# ============================================================
# GRÁFICO 1. MAPA COMPLETO DEL F1 MACRO
# ============================================================

crear_mapas_interaccion(
    columna_metrica="f1_macro_media",
    titulo_general=(
        "F1 macro de las 80 combinaciones refinadas"
    ),
    etiqueta_color="F1 macro promedio",
    nombre_archivo="01_mapa_f1_combinaciones.png",
    mapa_color="YlGnBu"
)


# ============================================================
# GRÁFICO 2. MAPA COMPLETO DE BALANCED ACCURACY
# ============================================================

crear_mapas_interaccion(
    columna_metrica="balanced_accuracy_media",
    titulo_general=(
        "Balanced accuracy de las 80 combinaciones refinadas"
    ),
    etiqueta_color="Balanced accuracy promedio",
    nombre_archivo="02_mapa_balanced_accuracy.png",
    mapa_color="PuBuGn"
)


# ============================================================
# GRÁFICO 3. MAPA COMPLETO DEL RECALL DE LA CLASE 2
# ============================================================

crear_mapas_interaccion(
    columna_metrica="recall_clase_2_media",
    titulo_general=(
        "Recall de especialidad alta en las 80 combinaciones"
    ),
    etiqueta_color="Recall promedio de la clase 2",
    nombre_archivo="03_mapa_recall_clase_2.png",
    mapa_color="YlOrRd"
)


# ============================================================
# GRÁFICO 4. F1 MACRO FRENTE A BALANCED ACCURACY
# ============================================================

resumen["pareto_f1_balance"] = identificar_pareto(
    resumen,
    "balanced_accuracy_media",
    "f1_macro_media"
)

frontera_balance = (
    resumen[resumen["pareto_f1_balance"]]
    .sort_values("balanced_accuracy_media")
)

figura, eje = plt.subplots(figsize=(12, 8))

puntos = eje.scatter(
    resumen["balanced_accuracy_media"],
    resumen["f1_macro_media"],
    c=resumen["recall_clase_2_media"],
    cmap="viridis",
    s=75,
    alpha=0.75
)

eje.plot(
    frontera_balance["balanced_accuracy_media"],
    frontera_balance["f1_macro_media"],
    color="#C44E52",
    marker="o",
    linewidth=1.8,
    label="Frontera de mejores compromisos"
)

for _, fila in frontera_balance.iterrows():
    eje.annotate(
        f"C{int(fila['config_id'])}",
        (
            fila["balanced_accuracy_media"],
            fila["f1_macro_media"]
        ),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=9
    )

barra_color = figura.colorbar(puntos, ax=eje)
barra_color.set_label("Recall promedio de la clase 2")

eje.set_title(
    "Compromiso entre F1 macro y balanced accuracy"
)
eje.set_xlabel("Balanced accuracy promedio")
eje.set_ylabel("F1 macro promedio")
eje.legend()

guardar_grafico(
    figura,
    "04_frontera_f1_balanced_accuracy.png"
)


# ============================================================
# GRÁFICO 5. F1 MACRO FRENTE AL PEOR RECALL
# ============================================================

resumen["pareto_f1_recall"] = identificar_pareto(
    resumen,
    "peor_recall",
    "f1_macro_media"
)

frontera_recall = (
    resumen[resumen["pareto_f1_recall"]]
    .sort_values("peor_recall")
)

figura, eje = plt.subplots(figsize=(12, 8))

eje.scatter(
    resumen["peor_recall"],
    resumen["f1_macro_media"],
    color="#9AA0A6",
    alpha=0.6,
    s=60,
    label="Configuraciones evaluadas"
)

eje.plot(
    frontera_recall["peor_recall"],
    frontera_recall["f1_macro_media"],
    color="#C44E52",
    marker="o",
    linewidth=1.8,
    label="Frontera de mejores compromisos"
)

for _, fila in frontera_recall.iterrows():
    eje.annotate(
        f"C{int(fila['config_id'])}",
        (
            fila["peor_recall"],
            fila["f1_macro_media"]
        ),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=9
    )

eje.set_title(
    "F1 macro frente al desempeño de la clase más difícil"
)
eje.set_xlabel("Menor recall entre las tres clases")
eje.set_ylabel("F1 macro promedio")
eje.legend()

guardar_grafico(
    figura,
    "05_frontera_f1_peor_recall.png"
)


# ============================================================
# GRÁFICO 6. PERFIL DE LAS CONFIGURACIONES CANDIDATAS
# ============================================================

columnas_perfil = [
    "f1_macro_media",
    "balanced_accuracy_media",
    "recall_clase_0_media",
    "recall_clase_1_media",
    "recall_clase_2_media"
]

etiquetas_perfil = {
    "f1_macro_media": "F1 macro",
    "balanced_accuracy_media": "Balanced accuracy",
    "recall_clase_0_media": "Recall clase 0",
    "recall_clase_1_media": "Recall clase 1",
    "recall_clase_2_media": "Recall clase 2"
}

perfil_largo = candidatas.melt(
    id_vars=["configuracion"],
    value_vars=columnas_perfil,
    var_name="metrica",
    value_name="valor"
)

perfil_largo["metrica"] = perfil_largo["metrica"].map(
    etiquetas_perfil
)

orden_candidatas = candidatas["configuracion"].tolist()

figura, eje = plt.subplots(figsize=(15, 8))

sns.barplot(
    data=perfil_largo,
    x="configuracion",
    y="valor",
    hue="metrica",
    order=orden_candidatas,
    ax=eje
)

eje.set_title(
    "Perfil predictivo de las configuraciones candidatas"
)
eje.set_xlabel("Configuración")
eje.set_ylabel("Valor promedio")
eje.set_ylim(0, 1)
eje.legend(
    title="Métrica",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

guardar_grafico(
    figura,
    "06_perfil_configuraciones_candidatas.png"
)


# ============================================================
# GRÁFICO 7. ESTABILIDAD ENTRE IMPUTACIONES
# ============================================================

matriz_imputaciones = (
    f1_por_imputacion[
        f1_por_imputacion["config_id"].isin(ids_candidatas)
    ]
    .pivot(
        index="config_id",
        columns="imputacion",
        values="f1_macro_imputacion"
    )
    .reindex(candidatas["config_id"])
)

matriz_imputaciones.index = (
    "C" + matriz_imputaciones.index.astype(str)
)

figura, eje = plt.subplots(figsize=(11, 8))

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
    "Estabilidad de las candidatas entre las cinco imputaciones"
)
eje.set_xlabel("Imputación")
eje.set_ylabel("Configuración")

guardar_grafico(
    figura,
    "07_estabilidad_candidatas_imputaciones.png"
)


# ============================================================
# GRÁFICO 8. RANKING DE LAS QUINCE MEJORES
# ============================================================

top_15 = (
    ranking.head(15)
    .sort_values("f1_macro_media", ascending=True)
)

figura, eje = plt.subplots(figsize=(11, 8))

eje.barh(
    top_15["configuracion"],
    top_15["f1_macro_media"],
    xerr=top_15["f1_macro_desviacion"],
    capsize=3,
    color="#4472C4",
    alpha=0.85
)

eje.set_title(
    "Quince mejores configuraciones de la búsqueda refinada"
)
eje.set_xlabel("F1 macro promedio")
eje.set_ylabel("Configuración")
eje.set_xlim(0, 1)

guardar_grafico(
    figura,
    "08_ranking_configuraciones_refinada.png"
)


# ============================================================
# GRÁFICO 9. F1 MACRO FRENTE AL TIEMPO
# ============================================================

figura, eje = plt.subplots(figsize=(12, 8))

sns.scatterplot(
    data=resumen,
    x="duracion_media_segundos",
    y="f1_macro_media",
    hue="criterion",
    style="max_samples",
    s=90,
    alpha=0.8,
    ax=eje
)

for _, fila in candidatas.iterrows():
    eje.annotate(
        fila["configuracion"],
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
eje.set_xlabel("Duración promedio por ajuste (segundos)")
eje.set_ylabel("F1 macro promedio")
eje.legend(
    title="Configuración",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

guardar_grafico(
    figura,
    "09_f1_frente_tiempo.png"
)


# ============================================================
# BLOQUE FINAL. RESUMEN EN CONSOLA
# ============================================================

columnas_resumen = [
    "ranking",
    "config_id",
    "criterion",
    "max_samples",
    "min_samples_leaf",
    "min_samples_split",
    "f1_macro_media",
    "balanced_accuracy_media",
    "recall_clase_0_media",
    "recall_clase_1_media",
    "recall_clase_2_media",
    "f1_de_imputaciones"
]

print("\nDiez mejores configuraciones por F1 macro:")
print(
    ranking.head(10)[columnas_resumen]
    .to_string(index=False)
)

print(
    "\n[OK] El script no selecciona automáticamente "
    "el modelo final."
)

print(
    "[OK] Ranking, candidatas y nueve gráficas guardados en:"
)
print(RUTA_ANALISIS)
