"""Entrena cinco Random Forest finales con C53 y evalúa en prueba.

C53 ya fue seleccionada y confirmada. Este script no ejecuta folds ni
validación cruzada. Cada bosque se ajusta con una imputación completa,
predice la prueba correspondiente y la salida final promedia las cinco
matrices de probabilidades.
"""

from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


# ============================================================
# BLOQUE 1. RUTAS Y CONFIGURACIÓN
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent
RUTA_ENTRENAMIENTO = RUTA_PROYECTO / "insumos entrenamiento"
RUTA_PRUEBA = RUTA_PROYECTO / "insumos prueba"
RUTA_PIPELINE = RUTA_PROYECTO / "pipeline" / "pipeline_rf_sin_entrenar.joblib"
RUTA_CONFIGURACION = (
    RUTA_PROYECTO / "configuraciones_rf" / "configuracion_final_rf_c53.json"
)
RUTA_RESULTADOS = RUTA_PROYECTO / "resultados_finales"
RUTA_RESULTADOS_PRUEBA = RUTA_RESULTADOS / "prueba"
RUTA_MODELOS = RUTA_RESULTADOS / "modelos"

RUTA_RESULTADOS_PRUEBA.mkdir(parents=True, exist_ok=True)
RUTA_MODELOS.mkdir(parents=True, exist_ok=True)

N_IMPUTACIONES = 5
VARIABLE_OBJETIVO = "categoria_calidad"
VARIABLE_ID = "id_registro"
CLASES = [0, 1, 2]

VARIABLES_CATEGORICAS = [
    "pais_origen",
    "variedad",
    "metodo_procesamiento",
    "color",
]
VARIABLES_NUMERICAS = [
    "altitud_metros",
    "humedad",
    "defectos_categoria_1",
    "defectos_categoria_2",
]
VARIABLES_PREDICTORAS = VARIABLES_CATEGORICAS + VARIABLES_NUMERICAS


# ============================================================
# BLOQUE 2. CARGA DE C53 YA CONGELADA
# ============================================================

if not RUTA_CONFIGURACION.exists():
    raise FileNotFoundError(f"No se encontró C53:\n{RUTA_CONFIGURACION}")

with RUTA_CONFIGURACION.open("r", encoding="utf-8") as archivo:
    CONFIGURACION_FINAL = json.load(archivo)

if CONFIGURACION_FINAL.get("nombre_configuracion") != "C53":
    raise ValueError("El JSON cargado no corresponde a C53.")

HIPERPARAMETROS = CONFIGURACION_FINAL.get("hiperparametros")
if not isinstance(HIPERPARAMETROS, dict):
    raise ValueError("El JSON no contiene el objeto 'hiperparametros'.")

if not RUTA_PIPELINE.exists():
    raise FileNotFoundError(f"No se encontró el pipeline:\n{RUTA_PIPELINE}")

pipeline_base = joblib.load(RUTA_PIPELINE)
print("[OK] Configuración C53 cargada y congelada.")


# ============================================================
# BLOQUE 3. CARGA Y COMPROBACIÓN DE LAS DIEZ BASES
# ============================================================

def comprobar_columnas(base, nombre):
    necesarias = set(VARIABLES_PREDICTORAS + [VARIABLE_OBJETIVO])
    faltantes = necesarias - set(base.columns)
    if faltantes:
        raise ValueError(f"En {nombre} faltan: {sorted(faltantes)}")


def comprobar_alineacion(bases, conjunto):
    referencia = bases[1]
    for imputacion in range(2, N_IMPUTACIONES + 1):
        actual = bases[imputacion]
        if len(actual) != len(referencia):
            raise ValueError(
                f"Las imputaciones de {conjunto} tienen tamaños diferentes."
            )
        if not np.array_equal(
            actual[VARIABLE_OBJETIVO].to_numpy(),
            referencia[VARIABLE_OBJETIVO].to_numpy(),
        ):
            raise ValueError(
                f"La variable objetivo cambia entre imputaciones de {conjunto}."
            )
        if (
            VARIABLE_ID in referencia.columns
            and VARIABLE_ID in actual.columns
            and not np.array_equal(
                actual[VARIABLE_ID].to_numpy(),
                referencia[VARIABLE_ID].to_numpy(),
            )
        ):
            raise ValueError(
                f"El orden de id_registro cambia entre imputaciones de {conjunto}."
            )


bases_entrenamiento = {}
bases_prueba = {}

for imputacion in range(1, N_IMPUTACIONES + 1):
    ruta_train = RUTA_ENTRENAMIENTO / f"entrenamiento_imp_{imputacion}.xlsx"
    ruta_test = RUTA_PRUEBA / f"prueba_imp_{imputacion}.xlsx"
    if not ruta_train.exists():
        raise FileNotFoundError(f"No se encontró: {ruta_train}")
    if not ruta_test.exists():
        raise FileNotFoundError(f"No se encontró: {ruta_test}")

    train = pd.read_excel(ruta_train).reset_index(drop=True)
    test = pd.read_excel(ruta_test).reset_index(drop=True)
    comprobar_columnas(train, ruta_train.name)
    comprobar_columnas(test, ruta_test.name)
    bases_entrenamiento[imputacion] = train
    bases_prueba[imputacion] = test

comprobar_alineacion(bases_entrenamiento, "entrenamiento")
comprobar_alineacion(bases_prueba, "prueba")
n_train = len(bases_entrenamiento[1])
n_test = len(bases_prueba[1])

print(
    f"[OK] Cinco bases de entrenamiento con {n_train} registros cada una "
    f"y cinco bases de prueba con {n_test} registros cada una."
)


# ============================================================
# BLOQUE 4. FUNCIONES AUXILIARES
# ============================================================

def probabilidades_ordenadas(pipeline, X):
    probabilidades = pipeline.predict_proba(X)
    clases_modelo = list(pipeline.named_steps["modelo"].classes_)
    if set(clases_modelo) != set(CLASES):
        raise ValueError(
            f"Clases esperadas: {CLASES}. Clases encontradas: {clases_modelo}."
        )
    posiciones = [clases_modelo.index(clase) for clase in CLASES]
    return probabilidades[:, posiciones]


def clases_desde_probabilidades(probabilidades):
    return np.asarray(CLASES)[probabilidades.argmax(axis=1)]


def calcular_metricas(y_real, y_predicha):
    precision, recall, f1_clase, soporte = precision_recall_fscore_support(
        y_real,
        y_predicha,
        labels=CLASES,
        zero_division=0,
    )
    resultado = {
        "n_registros": len(y_real),
        "accuracy": accuracy_score(y_real, y_predicha),
        "balanced_accuracy": balanced_accuracy_score(y_real, y_predicha),
        "f1_macro": f1_score(
            y_real, y_predicha, average="macro", zero_division=0
        ),
    }
    for posicion, clase in enumerate(CLASES):
        resultado[f"precision_clase_{clase}"] = precision[posicion]
        resultado[f"recall_clase_{clase}"] = recall[posicion]
        resultado[f"f1_clase_{clase}"] = f1_clase[posicion]
        resultado[f"soporte_clase_{clase}"] = int(soporte[posicion])
    return resultado


# ============================================================
# BLOQUE 5. CINCO ENTRENAMIENTOS FINALES Y CINCO PREDICCIONES
# ============================================================

resultados_modelos = []
inicio_total = perf_counter()

print("[INICIO] Se entrenarán únicamente cinco Random Forest finales.")

for imputacion in range(1, N_IMPUTACIONES + 1):
    train = bases_entrenamiento[imputacion]
    test = bases_prueba[imputacion]
    X_train = train[VARIABLES_PREDICTORAS]
    y_train = train[VARIABLE_OBJETIVO]
    X_test = test[VARIABLES_PREDICTORAS]
    y_test = test[VARIABLE_OBJETIVO]

    pipeline = clone(pipeline_base)
    parametros = dict(HIPERPARAMETROS)
    parametros["n_jobs"] = -1
    pipeline.set_params(**{
        f"modelo__{nombre}": valor for nombre, valor in parametros.items()
    })

    inicio_modelo = perf_counter()
    pipeline.fit(X_train, y_train)
    duracion = perf_counter() - inicio_modelo

    probabilidades = probabilidades_ordenadas(pipeline, X_test)
    prediccion = clases_desde_probabilidades(probabilidades)
    metricas = calcular_metricas(y_test, prediccion)
    metricas.update({
        "conjunto": "prueba",
        "imputacion": imputacion,
        "duracion_entrenamiento_segundos": duracion,
    })

    joblib.dump(
        pipeline,
        RUTA_MODELOS / f"pipeline_rf_c53_imputacion_{imputacion}.joblib",
    )
    resultados_modelos.append({
        "imputacion": imputacion,
        "probabilidades": probabilidades,
        "prediccion": prediccion,
        "metricas": metricas,
    })
    print(
        f"[OK] RF{imputacion}: entrenamiento_imp_{imputacion} -> "
        f"prueba_imp_{imputacion}."
    )

if len(resultados_modelos) != 5:
    raise RuntimeError("No se obtuvieron exactamente cinco modelos finales.")

print(
    f"[OK] Cinco modelos entrenados en "
    f"{(perf_counter() - inicio_total) / 60:.2f} minutos."
)


# ============================================================
# BLOQUE 6. PROMEDIO DE LAS CINCO MATRICES DE PROBABILIDADES
# ============================================================

matrices = [resultado["probabilidades"] for resultado in resultados_modelos]
if any(matriz.shape != matrices[0].shape for matriz in matrices):
    raise RuntimeError("Las cinco matrices no tienen la misma dimensión.")

probabilidades_finales = np.mean(np.stack(matrices, axis=0), axis=0)
prediccion_final = clases_desde_probabilidades(probabilidades_finales)

test_referencia = bases_prueba[1]
y_test = test_referencia[VARIABLE_OBJETIVO]
ids_test = (
    test_referencia[VARIABLE_ID].to_numpy()
    if VARIABLE_ID in test_referencia.columns
    else np.arange(n_test)
)

metricas_finales = calcular_metricas(y_test, prediccion_final)
metricas_finales["conjunto"] = "prueba"
metricas_finales = pd.DataFrame([metricas_finales])

predicciones_finales = pd.DataFrame({
    "indice_python": np.arange(n_test),
    "id_registro": ids_test,
    "categoria_real": y_test.to_numpy(),
    "categoria_predicha": prediccion_final,
    "prob_clase_0": probabilidades_finales[:, 0],
    "prob_clase_1": probabilidades_finales[:, 1],
    "prob_clase_2": probabilidades_finales[:, 2],
})


# ============================================================
# BLOQUE 7. RESULTADOS INDIVIDUALES Y RESULTADO FINAL
# ============================================================

metricas_por_imputacion = pd.DataFrame([
    resultado["metricas"] for resultado in resultados_modelos
])

predicciones_por_imputacion = []
for resultado in resultados_modelos:
    imputacion = resultado["imputacion"]
    test = bases_prueba[imputacion]
    probabilidades = resultado["probabilidades"]
    ids = (
        test[VARIABLE_ID].to_numpy()
        if VARIABLE_ID in test.columns
        else np.arange(n_test)
    )
    predicciones_por_imputacion.append(pd.DataFrame({
        "imputacion": imputacion,
        "indice_python": np.arange(n_test),
        "id_registro": ids,
        "categoria_real": test[VARIABLE_OBJETIVO].to_numpy(),
        "categoria_predicha": resultado["prediccion"],
        "prob_clase_0": probabilidades[:, 0],
        "prob_clase_1": probabilidades[:, 1],
        "prob_clase_2": probabilidades[:, 2],
    }))

matriz_test = pd.DataFrame(
    confusion_matrix(y_test, prediccion_final, labels=CLASES),
    index=[f"real_{clase}" for clase in CLASES],
    columns=[f"predicha_{clase}" for clase in CLASES],
)

conteos = y_test.value_counts().reindex(CLASES, fill_value=0)
distribucion = pd.DataFrame({
    "conjunto": "prueba",
    "clase": CLASES,
    "n_registros": [int(conteos.loc[c]) for c in CLASES],
    "proporcion": [conteos.loc[c] / len(y_test) for c in CLASES],
})


# ============================================================
# BLOQUE 8. GUARDADO
# ============================================================

metricas_por_imputacion.to_csv(
    RUTA_RESULTADOS_PRUEBA / "metricas_por_imputacion.csv",
    index=False,
    encoding="utf-8-sig",
)
pd.concat(predicciones_por_imputacion, ignore_index=True).to_csv(
    RUTA_RESULTADOS_PRUEBA / "predicciones_prueba_por_imputacion.csv",
    index=False,
    encoding="utf-8-sig",
)
metricas_finales.to_csv(
    RUTA_RESULTADOS_PRUEBA / "metricas_finales.csv",
    index=False,
    encoding="utf-8-sig",
)
predicciones_finales.to_csv(
    RUTA_RESULTADOS_PRUEBA / "predicciones_finales.csv",
    index=False,
    encoding="utf-8-sig",
)
matriz_test.to_csv(
    RUTA_RESULTADOS_PRUEBA / "matriz_confusion.csv",
    encoding="utf-8-sig",
)
distribucion.to_csv(
    RUTA_RESULTADOS_PRUEBA / "distribucion_clases.csv",
    index=False,
    encoding="utf-8-sig",
)

configuracion_ejecucion = dict(CONFIGURACION_FINAL)
configuracion_ejecucion.update({
    "etapa": "evaluacion externa final",
    "modelos_entrenados": 5,
    "registros_entrenamiento_por_modelo": n_train,
    "correspondencia": "RF_i predice prueba_imp_i",
    "predicciones_por_registro": 5,
    "combinacion": "promedio de cinco matrices de probabilidades",
})
with (RUTA_RESULTADOS / "configuracion_ejecucion_final.json").open(
    "w", encoding="utf-8"
) as archivo:
    json.dump(configuracion_ejecucion, archivo, ensure_ascii=False, indent=4)


# ============================================================
# BLOQUE 9. RESUMEN
# ============================================================

columnas = [
    "conjunto",
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "recall_clase_0",
    "recall_clase_1",
    "recall_clase_2",
]

print("\nRESULTADO EXTERNO DEL PROMEDIO DE LOS CINCO MODELOS C53")
print(metricas_finales[columnas].to_string(index=False))
print("\n[OK] Se entrenaron únicamente cinco Random Forest finales.")
print("[OK] Cada modelo utilizó su base imputada completa.")
print("[OK] Cada RF_i predijo prueba_imp_i.")
print("[OK] Se promediaron cinco matrices de probabilidades.")
print(f"[OK] Resultados guardados en:\n{RUTA_RESULTADOS_PRUEBA}")

