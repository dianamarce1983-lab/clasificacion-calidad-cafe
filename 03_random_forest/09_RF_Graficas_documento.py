
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent

RUTA_RESULTADOS_BUSQUEDA = (
    RUTA_PROYECTO
    / "resultados_busqueda"
)

RUTA_PEQUENA_PREDETERMINADA = (
    RUTA_RESULTADOS_BUSQUEDA
    / "resultados_grid_pequena.csv"
)

RUTA_REFINADA_PREDETERMINADA = (
    RUTA_RESULTADOS_BUSQUEDA
    / "resultados_grid_refinada.csv"
)

RUTA_SALIDA_PREDETERMINADA = (
    RUTA_PROYECTO
    / "Gráficas documento"
)

CONFIGURACION_FINAL = 53

PARAMETROS = [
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
    "random_state",
]

METRICAS = [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "recall_clase_0",
    "recall_clase_1",
    "recall_clase_2",
    "duracion_segundos",
]

COLUMNAS_OBLIGATORIAS = {
    "config_id",
    "imputacion",
    "repeticion",
    "fold",
    *PARAMETROS,
    *METRICAS,
}

ETIQUETAS_METRICAS = {
    "f1_macro": "F1-macro",
    "balanced_accuracy": "Exactitud balanceada",
    "recall_clase_0": "Recall no especialidad",
    "recall_clase_1": "Recall estándar",
    "recall_clase_2": "Recall especialidad alta",
}

COLOR_PRINCIPAL = "#4C72B0"
COLOR_SECUNDARIO = "#DD8452"
COLOR_FINAL = "#C44E52"
COLOR_FRONTERA = "#8172B2"

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind",
)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.titlesize": 16,
})


# ============================================================
# FUNCIONES DE PREPARACIÓN
# ============================================================

def leer_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Genera las gráficas de la búsqueda inicial y refinada "
            "de Random Forest."
        )
    )

    parser.add_argument(
        "--pequena",
        type=Path,
        default=RUTA_PEQUENA_PREDETERMINADA,
        help="Ruta del CSV de la búsqueda inicial.",
    )

    parser.add_argument(
        "--refinada",
        type=Path,
        default=RUTA_REFINADA_PREDETERMINADA,
        help="Ruta del CSV de la búsqueda refinada.",
    )

    parser.add_argument(
        "--salida",
        type=Path,
        default=RUTA_SALIDA_PREDETERMINADA,
        help="Carpeta principal donde se guardarán las gráficas.",
    )

    return parser.parse_args()


def cargar_resultados(ruta: Path, nombre: str) -> pd.DataFrame:
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el CSV de {nombre}: {ruta}"
        )

    resultados = pd.read_csv(ruta)
    faltantes = sorted(
        COLUMNAS_OBLIGATORIAS.difference(resultados.columns)
    )

    if faltantes:
        raise ValueError(
            f"El CSV de {nombre} no contiene las columnas: "
            f"{', '.join(faltantes)}"
        )

    if resultados[list(METRICAS)].isna().any().any():
        raise ValueError(
            f"El CSV de {nombre} contiene métricas faltantes."
        )

    evaluaciones = resultados.groupby("config_id").size()

    if evaluaciones.nunique() != 1:
        raise ValueError(
            f"Las configuraciones de {nombre} no tienen el mismo "
            "número de evaluaciones."
        )

    print(
        f"[OK] {nombre}: {resultados['config_id'].nunique()} "
        f"configuraciones y {evaluaciones.iloc[0]} evaluaciones "
        "por configuración."
    )

    return resultados


def resumir_configuraciones(
    resultados: pd.DataFrame,
) -> pd.DataFrame:
    parametros = (
        resultados
        .groupby("config_id", as_index=False, dropna=False)[PARAMETROS]
        .first()
    )

    metricas = (
        resultados
        .groupby("config_id", as_index=False)
        .agg(
            f1_macro_media=("f1_macro", "mean"),
            f1_macro_desviacion=("f1_macro", "std"),
            balanced_accuracy_media=("balanced_accuracy", "mean"),
            accuracy_media=("accuracy", "mean"),
            recall_clase_0_media=("recall_clase_0", "mean"),
            recall_clase_1_media=("recall_clase_1", "mean"),
            recall_clase_2_media=("recall_clase_2", "mean"),
            duracion_media_segundos=("duracion_segundos", "mean"),
        )
    )

    medias_por_imputacion = (
        resultados
        .groupby(["config_id", "imputacion"], as_index=False)["f1_macro"]
        .mean()
    )

    estabilidad_imputaciones = (
        medias_por_imputacion
        .groupby("config_id", as_index=False)
        .agg(
            f1_desviacion_entre_imputaciones=("f1_macro", "std"),
        )
    )

    resumen = parametros.merge(
        metricas,
        on="config_id",
        how="inner",
        validate="one_to_one",
    )

    resumen = resumen.merge(
        estabilidad_imputaciones,
        on="config_id",
        how="inner",
        validate="one_to_one",
    )

    resumen["configuracion"] = (
        "C" + resumen["config_id"].astype(str)
    )

    resumen["peor_recall"] = resumen[[
        "recall_clase_0_media",
        "recall_clase_1_media",
        "recall_clase_2_media",
    ]].min(axis=1)

    return resumen


def guardar_figura(figura: plt.Figure, ruta: Path) -> None:
    buffer = BytesIO()

    figura.savefig(
        buffer,
        format="png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    ruta.write_bytes(buffer.getvalue())
    buffer.close()
    plt.close(figura)
    print(f"[OK] Gráfica guardada: {ruta}")


def etiqueta_valor(valor: object) -> str:
    if pd.isna(valor):
        return "None"

    if isinstance(valor, (float, np.floating)):
        if float(valor).is_integer():
            return str(int(valor))
        return f"{float(valor):g}"

    return str(valor)


def mascara_pareto(
    datos: pd.DataFrame,
    columna_x: str,
    columna_y: str,
) -> pd.Series:
    valores = datos[[columna_x, columna_y]].to_numpy()
    es_pareto = np.ones(len(datos), dtype=bool)

    for i, punto in enumerate(valores):
        domina = (
            (valores[:, 0] >= punto[0])
            & (valores[:, 1] >= punto[1])
            & (
                (valores[:, 0] > punto[0])
                | (valores[:, 1] > punto[1])
            )
        )
        es_pareto[i] = not domina.any()

    return pd.Series(es_pareto, index=datos.index)


# ============================================================
# GRÁFICAS DEL GRID PEQUEÑO
# ============================================================

def grafica_ponderacion_clases(
    resultados: pd.DataFrame,
    carpeta: Path,
) -> None:
    datos = resultados.copy()
    datos["class_weight"] = datos["class_weight"].fillna("None")

    columnas = list(ETIQUETAS_METRICAS)
    resumen = (
        datos
        .groupby("class_weight")[columnas]
        .mean()
        .reindex(["None", "balanced", "balanced_subsample"])
    )

    resumen.to_csv(
        carpeta / "tabla_efecto_ponderacion.csv",
        encoding="utf-8-sig",
    )

    posiciones = np.arange(len(resumen.index))
    ancho = 0.16
    colores = sns.color_palette("colorblind", len(columnas))

    figura, eje = plt.subplots(figsize=(12, 6.5))

    for numero, columna in enumerate(columnas):
        desplazamiento = (numero - 2) * ancho
        eje.bar(
            posiciones + desplazamiento,
            resumen[columna],
            width=ancho,
            label=ETIQUETAS_METRICAS[columna],
            color=colores[numero],
        )

    eje.set_title(
        "Efecto medio de la ponderación de clases\n"
        "en la búsqueda inicial"
    )
    eje.set_xlabel("Ponderación de clases")
    eje.set_ylabel("Valor promedio")
    eje.set_xticks(posiciones)
    eje.set_xticklabels(resumen.index)
    eje.set_ylim(0, 1)
    eje.legend(
        title="Métrica",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=True,
    )

    guardar_figura(
        figura,
        carpeta / "01_efecto_ponderacion_clases.png",
    )


def grafica_efecto_hiperparametros(
    resumen: pd.DataFrame,
    carpeta: Path,
) -> None:
    factores = [
        ("n_estimators", "Número de árboles"),
        ("max_features", "Características candidatas"),
        ("max_depth", "Profundidad máxima"),
        ("min_samples_split", "Mínimo para dividir un nodo"),
        ("min_samples_leaf", "Mínimo por hoja terminal"),
        ("class_weight", "Ponderación de clases"),
    ]

    figura, ejes = plt.subplots(
        2,
        3,
        figsize=(17, 10),
    )

    for eje, (columna, titulo) in zip(ejes.flat, factores):
        datos = resumen[[columna, "f1_macro_media"]].copy()
        datos["nivel"] = datos[columna].map(etiqueta_valor)

        sns.boxplot(
            data=datos,
            x="nivel",
            y="f1_macro_media",
            color="#86B35D",
            width=0.65,
            ax=eje,
        )

        sns.stripplot(
            data=datos,
            x="nivel",
            y="f1_macro_media",
            color="#2F4F2F",
            alpha=0.50,
            size=4,
            jitter=0.16,
            ax=eje,
        )

        eje.set_title(titulo)
        eje.set_xlabel("Nivel evaluado")
        eje.set_ylabel("F1-macro promedio")
        eje.tick_params(axis="x", rotation=20)

    figura.suptitle(
        "Comportamiento del F1-macro según los hiperparámetros\n"
        "de la búsqueda inicial",
        y=0.995,
    )

    figura.tight_layout(rect=(0, 0, 1, 0.92))

    guardar_figura(
        figura,
        carpeta / "02_efecto_hiperparametros_inicial.png",
    )


def grafica_ranking(
    resumen: pd.DataFrame,
    carpeta: Path,
    nombre_archivo: str,
    titulo: str,
    cantidad: int = 15,
) -> None:
    mejores = (
        resumen
        .nlargest(cantidad, "f1_macro_media")
        .sort_values("f1_macro_media", ascending=True)
    )

    figura, eje = plt.subplots(figsize=(11, 8))
    eje.barh(
        mejores["configuracion"],
        mejores["f1_macro_media"],
        xerr=mejores["f1_macro_desviacion"],
        color=COLOR_PRINCIPAL,
        alpha=0.88,
        ecolor="#333333",
        capsize=3,
    )

    eje.set_title(titulo)
    eje.set_xlabel("F1-macro promedio")
    eje.set_ylabel("Configuración")
    eje.set_xlim(0, min(1, mejores["f1_macro_media"].max() + 0.10))

    guardar_figura(figura, carpeta / nombre_archivo)


# ============================================================
# GRÁFICAS DEL GRID REFINADO
# ============================================================

def grafica_mapa_refinamiento(
    resumen: pd.DataFrame,
    carpeta: Path,
) -> None:
    datos = resumen.copy()
    datos["max_samples_panel"] = datos["max_samples"].map(
        etiqueta_valor
    )

    paneles = [
        ("gini", "0.5"),
        ("gini", "None"),
        ("entropy", "0.5"),
        ("entropy", "None"),
    ]

    minimo = datos["f1_macro_media"].min()
    maximo = datos["f1_macro_media"].max()

    figura, ejes = plt.subplots(
        2,
        2,
        figsize=(16, 11),
        constrained_layout=True,
    )

    for eje, (criterio, muestra) in zip(ejes.flat, paneles):
        seleccion = datos[
            (datos["criterion"] == criterio)
            & (datos["max_samples_panel"] == muestra)
        ]

        matriz = seleccion.pivot(
            index="min_samples_leaf",
            columns="min_samples_split",
            values="f1_macro_media",
        )

        sns.heatmap(
            matriz,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=minimo,
            vmax=maximo,
            cbar=False,
            linewidths=0.5,
            linecolor="white",
            ax=eje,
        )

        eje.set_title(
            f"criterion={criterio}, max_samples={muestra}"
        )
        eje.set_xlabel("min_samples_split")
        eje.set_ylabel("min_samples_leaf")

    figura.suptitle(
        "F1-macro de las combinaciones de la búsqueda refinada",
        y=1.03,
    )

    guardar_figura(
        figura,
        carpeta / "01_mapa_f1_busqueda_refinada.png",
    )


def grafica_fronteras_seleccion(
    resumen: pd.DataFrame,
    carpeta: Path,
) -> None:
    if CONFIGURACION_FINAL not in resumen["config_id"].values:
        raise ValueError(
            f"La configuración final C{CONFIGURACION_FINAL} no aparece "
            "en los resultados refinados."
        )

    mejor_f1_id = int(
        resumen.loc[resumen["f1_macro_media"].idxmax(), "config_id"]
    )

    ids_destacados = {mejor_f1_id, CONFIGURACION_FINAL}

    figura, ejes = plt.subplots(
        1,
        2,
        figsize=(16, 6.5),
        constrained_layout=True,
    )

    comparaciones = [
        (
            "balanced_accuracy_media",
            "Exactitud balanceada promedio",
            "F1-macro frente a exactitud balanceada",
        ),
        (
            "peor_recall",
            "Menor recall entre las tres categorías",
            "F1-macro frente al desempeño de la clase más difícil",
        ),
    ]

    for eje, (columna_x, etiqueta_x, titulo) in zip(
        ejes,
        comparaciones,
    ):
        eje.scatter(
            resumen[columna_x],
            resumen["f1_macro_media"],
            s=60,
            color="#AEB6BF",
            alpha=0.65,
            label="Configuraciones evaluadas",
        )

        es_pareto = mascara_pareto(
            resumen,
            columna_x,
            "f1_macro_media",
        )

        frontera = resumen.loc[es_pareto].sort_values(columna_x)
        eje.plot(
            frontera[columna_x],
            frontera["f1_macro_media"],
            color=COLOR_FRONTERA,
            marker="o",
            linewidth=2,
            label="Frontera de mejores compromisos",
        )

        for _, fila in resumen[
            resumen["config_id"].isin(ids_destacados)
        ].iterrows():
            es_final = int(fila["config_id"]) == CONFIGURACION_FINAL
            color = COLOR_FINAL if es_final else COLOR_SECUNDARIO
            etiqueta = (
                f"C{int(fila['config_id'])} seleccionada"
                if es_final
                else f"C{int(fila['config_id'])} mayor F1"
            )

            eje.scatter(
                fila[columna_x],
                fila["f1_macro_media"],
                s=150,
                color=color,
                edgecolor="white",
                linewidth=1.5,
                zorder=5,
                label=etiqueta,
            )

            eje.annotate(
                f"C{int(fila['config_id'])}",
                (fila[columna_x], fila["f1_macro_media"]),
                xytext=(7, 7),
                textcoords="offset points",
                fontweight="bold",
            )

        eje.set_title(titulo)
        eje.set_xlabel(etiqueta_x)
        eje.set_ylabel("F1-macro promedio")

    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    unicos = dict(zip(etiquetas, manejadores))
    figura.legend(
        unicos.values(),
        unicos.keys(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=4,
        frameon=True,
    )

    figura.suptitle(
        "Compromisos considerados para seleccionar la configuración final",
        y=1.04,
    )

    guardar_figura(
        figura,
        carpeta / "02_fronteras_seleccion_final.png",
    )


def grafica_estabilidad_imputaciones(
    resultados: pd.DataFrame,
    resumen: pd.DataFrame,
    carpeta: Path,
    cantidad: int = 8,
) -> None:
    ids = resumen.nlargest(cantidad, "f1_macro_media")[
        "config_id"
    ].tolist()

    if CONFIGURACION_FINAL not in ids:
        ids[-1] = CONFIGURACION_FINAL

    estabilidad = (
        resultados[resultados["config_id"].isin(ids)]
        .groupby(["config_id", "imputacion"], as_index=False)[
            "f1_macro"
        ]
        .mean()
    )

    estabilidad["configuracion"] = (
        "C" + estabilidad["config_id"].astype(str)
    )

    orden = (
        resumen[resumen["config_id"].isin(ids)]
        .sort_values("f1_macro_media", ascending=False)["configuracion"]
        .tolist()
    )

    matriz = estabilidad.pivot(
        index="configuracion",
        columns="imputacion",
        values="f1_macro",
    ).reindex(orden)

    figura, eje = plt.subplots(figsize=(11, 7))
    sns.heatmap(
        matriz,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=matriz.to_numpy().min() - 0.01,
        vmax=matriz.to_numpy().max() + 0.01,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "F1-macro promedio"},
        ax=eje,
    )

    eje.set_title(
        "Estabilidad de las configuraciones candidatas\n"
        "entre las cinco imputaciones"
    )
    eje.set_xlabel("Imputación")
    eje.set_ylabel("Configuración")

    guardar_figura(
        figura,
        carpeta / "04_estabilidad_candidatas_imputaciones.png",
    )


def guardar_tabla_comparacion_final(
    resumen: pd.DataFrame,
    carpeta: Path,
) -> None:
    mejor_f1_id = int(
        resumen.loc[resumen["f1_macro_media"].idxmax(), "config_id"]
    )

    comparacion = resumen[
        resumen["config_id"].isin(
            [mejor_f1_id, CONFIGURACION_FINAL]
        )
    ][[
        "configuracion",
        "f1_macro_media",
        "balanced_accuracy_media",
        "recall_clase_0_media",
        "recall_clase_1_media",
        "recall_clase_2_media",
        "f1_desviacion_entre_imputaciones",
        "duracion_media_segundos",
    ]].copy()

    comparacion.to_csv(
        carpeta / "tabla_comparacion_configuraciones_finales.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# EJECUCIÓN GENERAL
# ============================================================

def main() -> None:
    argumentos = leer_argumentos()

    resultados_pequena = cargar_resultados(
        argumentos.pequena,
        "grid pequeño",
    )

    resultados_refinada = cargar_resultados(
        argumentos.refinada,
        "grid refinado",
    )

    carpeta_pequena = argumentos.salida / "Grid pequeño"
    carpeta_refinada = argumentos.salida / "Grid refinado"

    carpeta_pequena.mkdir(parents=True, exist_ok=True)
    carpeta_refinada.mkdir(parents=True, exist_ok=True)

    resumen_pequena = resumir_configuraciones(
        resultados_pequena
    )

    resumen_refinada = resumir_configuraciones(
        resultados_refinada
    )

    grafica_ponderacion_clases(
        resultados_pequena,
        carpeta_pequena,
    )

    grafica_efecto_hiperparametros(
        resumen_pequena,
        carpeta_pequena,
    )

    grafica_ranking(
        resumen_pequena,
        carpeta_pequena,
        "03_ranking_busqueda_inicial.png",
        "Quince mejores configuraciones de la búsqueda inicial",
    )

    grafica_mapa_refinamiento(
        resumen_refinada,
        carpeta_refinada,
    )

    grafica_fronteras_seleccion(
        resumen_refinada,
        carpeta_refinada,
    )

    grafica_ranking(
        resumen_refinada,
        carpeta_refinada,
        "03_ranking_busqueda_refinada.png",
        "Quince mejores configuraciones de la búsqueda refinada",
    )

    grafica_estabilidad_imputaciones(
        resultados_refinada,
        resumen_refinada,
        carpeta_refinada,
    )

    guardar_tabla_comparacion_final(
        resumen_refinada,
        carpeta_refinada,
    )

    print("\n[OK] Todas las gráficas fueron generadas en:")
    print(argumentos.salida.resolve())


if __name__ == "__main__":
    main()
