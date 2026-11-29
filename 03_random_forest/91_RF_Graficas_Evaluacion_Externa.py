"""Genera las figuras para la evaluación externa del Random Forest C53.

El script compara el desempeño medio de las 75 evaluaciones de validación
cruzada con el desempeño del conjunto de prueba y construye la matriz de
confusión normalizada de prueba.

Ejecución habitual desde la carpeta del proyecto

    python 07_RF_Graficas_Evaluacion_Externa.py

También se pueden indicar rutas distintas

    python 07_RF_Graficas_Evaluacion_Externa.py \
        --resultados resultados_finales \
        --salida Graficas_documento/evaluacion_externa
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


# Paleta consistente con las figuras anteriores
MORADO = "#440154"
TURQUESA = "#21918C"
AMARILLO = "#FDE725"
GRIS = "#A8ADB3"
GRIS_CLARO = "#E5E7EB"
NEGRO = "#202124"

CLASES = ["No especialidad", "Especialidad estándar", "Especialidad alta"]

METRICAS = [
    ("F1-macro", "f1_macro"),
    ("Exactitud balanceada", "balanced_accuracy"),
    ("Exactitud global", "accuracy"),
    ("Recall No especialidad", "recall_clase_0"),
    ("Recall Especialidad estándar", "recall_clase_1"),
    ("Recall Especialidad alta", "recall_clase_2"),
]


def leer_csv(ruta: Path) -> pd.DataFrame:
    """Lee un CSV admitiendo separadores y codificaciones habituales."""
    errores = []
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(ruta, sep=None, engine="python", encoding=encoding)
        except Exception as exc:  # pragma: no cover - solo informa fallos locales
            errores.append(f"{encoding}: {exc}")
    raise RuntimeError(f"No fue posible leer {ruta}\n" + "\n".join(errores))


def primera_existente(rutas: Iterable[Path], descripcion: str) -> Path:
    for ruta in rutas:
        if ruta.exists():
            return ruta
    lista = "\n  - ".join(str(r) for r in rutas)
    raise FileNotFoundError(
        f"No se encontró {descripcion}. Se revisaron estas rutas:\n  - {lista}"
    )


def columna_numerica(df: pd.DataFrame, nombres: Iterable[str]) -> float | None:
    for nombre in nombres:
        if nombre in df.columns:
            valores = pd.to_numeric(df[nombre], errors="coerce").dropna()
            if not valores.empty:
                return float(valores.mean())
    return None


def metricas_validacion(carpeta: Path) -> dict[str, float]:
    """Obtiene promedios de validación cruzada sin usar métricas de entrenamiento."""
    ruta_folds = carpeta / "entrenamiento" / "metricas_75_folds.csv"
    resultado: dict[str, float] = {}
    raiz_proyecto = carpeta.parent

    if ruta_folds.exists():
        folds = leer_csv(ruta_folds)
        for _, clave in METRICAS:
            valor = columna_numerica(folds, [clave])
            if valor is not None:
                resultado[clave] = valor

    # El resumen se usa para completar métricas generales si hiciera falta.
    ruta_resumen = carpeta / "entrenamiento" / "resumen_75_folds.csv"
    if ruta_resumen.exists():
        resumen = leer_csv(ruta_resumen)
        equivalencias = {
            "f1_macro": ["f1_macro_media_75_folds", "f1_macro_media"],
            "balanced_accuracy": [
                "balanced_accuracy_media_75_folds",
                "balanced_accuracy_media",
            ],
            "accuracy": ["accuracy_media_75_folds", "accuracy_media"],
        }
        for clave, candidatos in equivalencias.items():
            if clave not in resultado:
                valor = columna_numerica(resumen, candidatos)
                if valor is not None:
                    resultado[clave] = valor

    # Fuente principal cuando la evaluación final solo entrenó cinco modelos.
    # Se recupera la fila histórica de C53 sin volver a ejecutar los 75 ajustes.
    rutas_ranking = [
        raiz_proyecto
        / "analisis_busqueda_refinada"
        / "ranking_configuraciones_refinada.csv",
        raiz_proyecto
        / "analisis_busqueda"
        / "grid_refinada"
        / "ranking_configuraciones_refinada.csv",
        raiz_proyecto
        / "resultados_grid_refinada"
        / "ranking_configuraciones_refinada.csv",
        raiz_proyecto / "ranking_configuraciones_refinada.csv",
    ]
    alias_ranking = {
        "f1_macro": ["f1_macro_media", "f1_macro_promedio"],
        "balanced_accuracy": [
            "balanced_accuracy_media",
            "balanced_accuracy_promedio",
        ],
        "accuracy": ["accuracy_media", "accuracy_promedio"],
        "recall_clase_0": [
            "recall_clase_0_media",
            "recall_clase_0_promedio",
        ],
        "recall_clase_1": [
            "recall_clase_1_media",
            "recall_clase_1_promedio",
        ],
        "recall_clase_2": [
            "recall_clase_2_media",
            "recall_clase_2_promedio",
        ],
    }
    for ruta_ranking in rutas_ranking:
        if not ruta_ranking.exists():
            continue
        ranking = leer_csv(ruta_ranking)
        if "configuracion" in ranking.columns:
            fila_c53 = ranking.loc[
                ranking["configuracion"].astype(str).str.upper() == "C53"
            ]
        elif "config_id" in ranking.columns:
            fila_c53 = ranking.loc[
                pd.to_numeric(ranking["config_id"], errors="coerce") == 53
            ]
        else:
            continue
        if fila_c53.empty:
            continue
        for clave, candidatos in alias_ranking.items():
            if clave not in resultado:
                valor = columna_numerica(fila_c53, candidatos)
                if valor is not None:
                    resultado[clave] = valor
        break

    # Último respaldo para proyectos que solo conservaron el JSON de C53.
    rutas_json = [
        carpeta / "configuracion_final_rf_c53.json",
        raiz_proyecto
        / "configuraciones_rf"
        / "configuracion_final_rf_c53.json",
        raiz_proyecto / "configuracion_final_rf_c53.json",
    ]
    ruta_json = next((ruta for ruta in rutas_json if ruta.exists()), None)
    if ruta_json is not None:
        with ruta_json.open("r", encoding="utf-8") as archivo:
            contenido = json.load(archivo)
        bloque = contenido.get("validacion_cruzada", contenido)
        alias_json = {
            "f1_macro": ["f1_macro_media", "f1_macro"],
            "balanced_accuracy": ["balanced_accuracy_media", "balanced_accuracy"],
            "accuracy": ["accuracy_media", "accuracy"],
            "recall_clase_0": ["recall_clase_0_media", "recall_clase_0"],
            "recall_clase_1": ["recall_clase_1_media", "recall_clase_1"],
            "recall_clase_2": ["recall_clase_2_media", "recall_clase_2"],
        }
        for clave, candidatos in alias_json.items():
            if clave in resultado:
                continue
            for candidato in candidatos:
                if candidato in bloque:
                    resultado[clave] = float(bloque[candidato])
                    break

    faltantes = [clave for _, clave in METRICAS if clave not in resultado]
    if faltantes:
        raise ValueError(
            "No se pudieron obtener estas métricas de validación cruzada: "
            + ", ".join(faltantes)
        )
    return resultado


def metricas_prueba(carpeta: Path) -> dict[str, float]:
    ruta = primera_existente(
        [
            carpeta / "prueba" / "metricas_finales.csv",
            carpeta / "metricas_finales.csv",
        ],
        "el archivo de métricas finales de prueba",
    )
    df = leer_csv(ruta)
    resultado = {}
    for _, clave in METRICAS:
        valor = columna_numerica(df, [clave])
        if valor is None:
            raise ValueError(f"La columna {clave!r} no aparece en {ruta}")
        resultado[clave] = valor
    return resultado


def matriz_confusion_prueba(carpeta: Path) -> np.ndarray:
    rutas_matriz = [
        carpeta / "prueba" / "matriz_confusion.csv",
        carpeta / "matriz_confusion_prueba.csv",
    ]
    for ruta in rutas_matriz:
        if not ruta.exists():
            continue
        df = leer_csv(ruta)
        columnas_predichas = [c for c in df.columns if str(c).lower().startswith("predicha")]
        if len(columnas_predichas) >= 3:
            matriz = df[columnas_predichas[:3]].apply(pd.to_numeric, errors="coerce").to_numpy()
        else:
            numericas = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
            matriz = numericas.to_numpy()
        if matriz.shape == (3, 3):
            return matriz.astype(float)

    ruta_pred = primera_existente(
        [
            carpeta / "prueba" / "predicciones_finales.csv",
            carpeta / "predicciones_finales.csv",
        ],
        "la matriz de confusión o las predicciones finales de prueba",
    )
    pred = leer_csv(ruta_pred)
    reales = next(
        (c for c in ["categoria_real", "y_real", "y_true", "clase_real"] if c in pred.columns),
        None,
    )
    estimadas = next(
        (c for c in ["categoria_predicha", "y_pred", "prediccion", "clase_predicha"] if c in pred.columns),
        None,
    )
    if reales is None or estimadas is None:
        raise ValueError(
            f"No se identificaron las columnas real y predicha en {ruta_pred}. "
            f"Columnas disponibles: {list(pred.columns)}"
        )
    tabla = pd.crosstab(pred[reales], pred[estimadas]).reindex(
        index=[0, 1, 2], columns=[0, 1, 2], fill_value=0
    )
    return tabla.to_numpy(dtype=float)


def normalizar_filas(matriz: np.ndarray) -> np.ndarray:
    totales = matriz.sum(axis=1, keepdims=True)
    return np.divide(matriz, totales, out=np.zeros_like(matriz, dtype=float), where=totales != 0)


def estilo_global() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def dibujar_comparacion(
    ax: plt.Axes,
    validacion: dict[str, float],
    prueba: dict[str, float],
) -> None:
    etiquetas = [etiqueta for etiqueta, _ in METRICAS]
    claves = [clave for _, clave in METRICAS]
    valores_vc = np.array([validacion[c] for c in claves])
    valores_prueba = np.array([prueba[c] for c in claves])
    posiciones = np.arange(len(etiquetas))

    for y, vc, test in zip(posiciones, valores_vc, valores_prueba):
        ax.plot([vc, test], [y, y], color=GRIS, linewidth=2.2, zorder=1)
    ax.scatter(
        valores_vc, posiciones, s=95, color=AMARILLO, edgecolor=NEGRO,
        linewidth=0.8, label="Validación cruzada", zorder=3,
    )
    ax.scatter(
        valores_prueba, posiciones, s=95, color=MORADO, edgecolor=NEGRO,
        linewidth=0.8, label="Prueba externa", zorder=3,
    )

    for y, (vc, test) in enumerate(zip(valores_vc, valores_prueba)):
        ax.text(vc, y - 0.22, f"{vc:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(test, y + 0.22, f"{test:.3f}", ha="center", va="top", fontsize=8.5)

    ax.set_yticks(posiciones, etiquetas)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Valor de la métrica")
    ax.set_title("Validación cruzada y prueba externa", pad=12)
    ax.grid(axis="x", color=GRIS_CLARO, linewidth=0.9)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True)
    for borde in ("top", "right", "left"):
        ax.spines[borde].set_visible(False)


def dibujar_matriz(ax: plt.Axes, matriz: np.ndarray, agregar_barra: bool = True) -> None:
    normalizada = normalizar_filas(matriz)
    cmap = LinearSegmentedColormap.from_list(
        "morado_turquesa_amarillo", [MORADO, TURQUESA, AMARILLO]
    )
    imagen = ax.imshow(normalizada, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(3), CLASES, rotation=28, ha="right")
    ax.set_yticks(range(3), CLASES)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title("Matriz de confusión normalizada en prueba", pad=12)
    ax.grid(False)

    for i in range(3):
        for j in range(3):
            valor = normalizada[i, j]
            color = "white" if valor < 0.38 else NEGRO
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center", color=color,
                    fontsize=12, fontweight="bold")

    if agregar_barra:
        barra = ax.figure.colorbar(imagen, ax=ax, fraction=0.046, pad=0.04)
        barra.set_label("Proporción por clase real")


def guardar_figuras(
    salida: Path,
    validacion: dict[str, float],
    prueba: dict[str, float],
    matriz: np.ndarray,
) -> None:
    salida.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    dibujar_comparacion(ax, validacion, prueba)
    fig.suptitle("Desempeño de la configuración final C53", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(salida / "01_comparacion_validacion_prueba.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    dibujar_matriz(ax, matriz)
    fig.suptitle("Evaluación externa de la configuración C53", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(salida / "02_matriz_confusion_prueba_normalizada.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ejes = plt.subplots(
        1, 2, figsize=(17, 7.3), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    dibujar_comparacion(ejes[0], validacion, prueba)
    dibujar_matriz(ejes[1], matriz)
    fig.suptitle(
        "Desempeño de la configuración final C53 en validación y prueba",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(salida / "03_evaluacion_externa_compuesta.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    filas = []
    for etiqueta, clave in METRICAS:
        filas.append(
            {
                "metrica": etiqueta,
                "validacion_cruzada": validacion[clave],
                "prueba_externa": prueba[clave],
                "diferencia_prueba_menos_validacion": prueba[clave] - validacion[clave],
            }
        )
    pd.DataFrame(filas).to_csv(
        salida / "resumen_comparacion_validacion_prueba.csv",
        index=False,
        encoding="utf-8-sig",
    )


def argumentos() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Genera las figuras de evaluación externa del Random Forest C53."
    )
    parser.add_argument(
        "--resultados",
        type=Path,
        default=base / "resultados_finales",
        help="Carpeta que contiene entrenamiento y prueba.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=base / "Graficas_documento" / "evaluacion_externa",
        help="Carpeta en la que se guardarán las figuras.",
    )
    return parser.parse_args()


def main() -> None:
    args = argumentos()
    carpeta_resultados = args.resultados.expanduser().resolve()
    carpeta_salida = args.salida.expanduser().resolve()

    if not carpeta_resultados.exists():
        raise FileNotFoundError(
            f"No existe la carpeta de resultados: {carpeta_resultados}\n"
            "Ejecute el script desde la carpeta del proyecto o use --resultados."
        )

    estilo_global()
    validacion = metricas_validacion(carpeta_resultados)
    prueba = metricas_prueba(carpeta_resultados)
    matriz = matriz_confusion_prueba(carpeta_resultados)
    guardar_figuras(carpeta_salida, validacion, prueba, matriz)

    print("Figuras generadas correctamente en:")
    print(carpeta_salida)
    print("  01_comparacion_validacion_prueba.png")
    print("  02_matriz_confusion_prueba_normalizada.png")
    print("  03_evaluacion_externa_compuesta.png")
    print("  resumen_comparacion_validacion_prueba.csv")


if __name__ == "__main__":
    main()
