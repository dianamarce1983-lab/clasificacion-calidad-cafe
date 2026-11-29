# =============================================================================
# 03 · Imputación múltiple DENTRO de cada pliegue de la validación cruzada
# -----------------------------------------------------------------------------
# Trabajo de grado: Clasificación de la calidad del café arábica (Cediel,
# Ferrucho, Pabón, 2026). Respuesta a la observación de los jurados sobre el
# posible sesgo optimista de imputar antes de la validación cruzada.
#
# QUÉ HACE
#   En el documento, MICE se ajustó UNA vez con las 1.047 filas de
#   entrenamiento y después se hizo la validación cruzada (3 × 5 pliegues). Por
#   eso, las filas que luego quedaron en cada pliegue de validación sí
#   participaron en las ecuaciones de imputación.
#
#   Este script repite la imputación 15 veces, una por partición. En cada una:
#     - las filas del pliegue de VALIDACIÓN se marcan con `ignore = TRUE`: MICE
#       las imputa, pero NO las usa para estimar sus modelos (igual que se hizo
#       con el conjunto de prueba);
#     - se usa exactamente la configuración del Rmd 01: mismos métodos (pmm /
#       cart), misma matriz de predictores manual, m = 5, maxit = 20, y
#       exclusión de id, puntaje y respuesta.
#
# QUÉ NECESITA
#   1. datos/base_final_cafe.xlsx  (la misma que usa el Rmd 01)
#   2. La carpeta 05_analisis_complementarios/insumos/
#
# QUÉ PRODUCE (en resultados/03_sensibilidad_imputacion/)
#   imputaciones_por_pliegue/split_01.csv … split_15.csv
#   control_imputacion_por_pliegue.csv
#   Esos archivos los lee el notebook 03.
#
# TIEMPO
#   Cada partición tarda aproximadamente lo mismo que la imputación original
#   (15 imputaciones en total). Si se interrumpe, al volver a ejecutar se
#   saltan las particiones ya guardadas.
# =============================================================================

# ---- 0. CONFIGURACIÓN: AJUSTAR ESTAS DOS RUTAS --------------------------------
# Rutas relativas a la raíz del repositorio (ejecutar con el directorio de
# trabajo en la raíz, p. ej. setwd("ruta/a/clasificacion-calidad-cafe")).
RUTA_PROYECTO <- "05_analisis_complementarios"
RUTA_BASE     <- "datos/base_final_cafe.xlsx"   # base completa sin imputar
# ------------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(mice)
  library(readxl)
  library(dplyr)
})

cat("R", R.version$major, ".", R.version$minor,
    "| mice", as.character(packageVersion("mice")), "\n")
if (packageVersion("mice") < "3.12.0") {
  stop("Se necesita mice >= 3.12.0 (argumento `ignore`). Actualice con install.packages('mice').")
}

SEMILLA_BASE <- 2026
M            <- 5
MAXIT        <- 20

RUTA_SALIDA <- file.path(RUTA_PROYECTO, "resultados", "03_sensibilidad_imputacion")
RUTA_SPLITS <- file.path(RUTA_SALIDA, "imputaciones_por_pliegue")
dir.create(RUTA_SPLITS, recursive = TRUE, showWarnings = FALSE)

PREDICTORES <- c("pais_origen", "altitud_metros", "variedad", "metodo_procesamiento",
                 "humedad", "defectos_categoria_1", "defectos_categoria_2", "color")
CATEGORICAS <- c("pais_origen", "variedad", "metodo_procesamiento", "color",
                 "categoria_calidad", "categoria_calidad_nombre")

# ---- 1. Carga y controles de la base ------------------------------------------
datos <- read_excel(RUTA_BASE)
requeridas <- c("id_registro", PREDICTORES, "puntaje_total",
                "categoria_calidad", "categoria_calidad_nombre")
faltan <- setdiff(requeridas, names(datos))
if (length(faltan) > 0) stop("Faltan columnas en la base: ", paste(faltan, collapse = ", "))
datos <- datos %>% mutate(across(all_of(CATEGORICAS), as.factor))

folds <- read.csv(file.path(RUTA_PROYECTO, "insumos", "pliegues", "asignacion_folds.csv"),
                  fileEncoding = "UTF-8-BOM")
ids_entrenamiento <- sort(unique(folds$id_registro))

# El entrenamiento se toma por identificador (no se vuelve a partir al azar)
entrenamiento <- datos %>%
  filter(id_registro %in% ids_entrenamiento) %>%
  arrange(id_registro) %>%
  droplevels()
stopifnot(nrow(entrenamiento) == 1047, nrow(entrenamiento) == length(ids_entrenamiento))

# Control: los valores observados deben coincidir con los de la imputación 1
# del documento. Si no coinciden, la base no es la misma versión.
referencia <- read_excel(file.path(RUTA_PROYECTO, "insumos", "bases", "entrenamiento_imp_1.xlsx")) %>%
  arrange(id_registro)
stopifnot(identical(as.numeric(referencia$id_registro), as.numeric(entrenamiento$id_registro)))
for (v in PREDICTORES) {
  obs <- !is.na(entrenamiento[[v]])
  if (any(as.character(entrenamiento[[v]][obs]) != as.character(referencia[[v]][obs]))) {
    stop("La variable ", v, " no coincide con la base usada en el documento.")
  }
}
cat("✓ La base coincide con el entrenamiento del documento (1.047 filas).\n")
cat("Faltantes por variable en entrenamiento:\n")
print(colSums(is.na(entrenamiento[, PREDICTORES])))

# ---- 2. Configuración de MICE: idéntica al Rmd 01 -----------------------------
inicio <- mice(entrenamiento, maxit = 0, printFlag = FALSE)

metodo <- inicio$method
metodo[] <- ""
metodos_propuestos <- c(altitud_metros = "pmm", humedad = "pmm", variedad = "cart",
                        metodo_procesamiento = "cart", color = "cart", pais_origen = "cart")
for (v in names(metodos_propuestos)) {
  if (anyNA(entrenamiento[[v]])) metodo[v] <- metodos_propuestos[[v]]
}

predictores <- inicio$predictorMatrix
predictores[, ] <- 0
asignar <- function(objetivo, candidatos) {
  candidatos <- setdiff(intersect(candidatos, colnames(predictores)), objetivo)
  predictores[objetivo, candidatos] <<- 1
}
asignar("altitud_metros", c("pais_origen", "metodo_procesamiento", "humedad",
                            "defectos_categoria_1", "defectos_categoria_2", "color"))
asignar("humedad", c("altitud_metros", "metodo_procesamiento",
                     "defectos_categoria_1", "defectos_categoria_2", "color"))
asignar("variedad", c("pais_origen", "altitud_metros", "metodo_procesamiento"))
asignar("metodo_procesamiento", c("pais_origen", "altitud_metros", "variedad", "humedad", "color"))
asignar("color", c("humedad", "metodo_procesamiento", "defectos_categoria_1", "defectos_categoria_2"))
asignar("pais_origen", c("altitud_metros", "variedad", "metodo_procesamiento"))

excluidas <- intersect(c("id_registro", "puntaje_total", "categoria_calidad",
                         "categoria_calidad_nombre"), colnames(predictores))
predictores[, excluidas] <- 0
predictores[excluidas, ] <- 0
metodo[excluidas] <- ""
diag(predictores) <- 0

cat("\nMétodos:\n"); print(metodo[metodo != ""])

# ---- 3. Imputación por partición ----------------------------------------------
particiones <- folds %>%
  distinct(repeticion, fold_validacion) %>%
  arrange(repeticion, fold_validacion) %>%
  mutate(split = row_number())
stopifnot(nrow(particiones) == 15)

controles <- list()
for (s in seq_len(nrow(particiones))) {
  rep_s  <- particiones$repeticion[s]
  fold_s <- particiones$fold_validacion[s]
  archivo <- file.path(RUTA_SPLITS, sprintf("split_%02d.csv", s))

  if (file.exists(archivo)) {
    cat(sprintf("Partición %02d ya existe, se omite.\n", s))
    next
  }

  asignacion <- folds %>% filter(repeticion == rep_s) %>% arrange(id_registro)
  stopifnot(identical(as.numeric(asignacion$id_registro), as.numeric(entrenamiento$id_registro)))
  es_validacion <- asignacion$fold_validacion == fold_s

  t0 <- Sys.time()
  imp <- mice(entrenamiento,
              method          = metodo,
              predictorMatrix = predictores,
              m               = M,
              maxit           = MAXIT,
              seed            = SEMILLA_BASE + s,
              ignore          = es_validacion,   # validación: se imputa, no se usa para estimar
              printFlag       = FALSE)
  minutos <- as.numeric(difftime(Sys.time(), t0, units = "mins"))

  completas <- complete(imp, action = "long") %>%
    transmute(split = s, repeticion = rep_s, fold = fold_s,
              imputacion = .imp, id_registro,
              rol = ifelse(es_validacion[.id], "validacion", "entrenamiento"),
              across(all_of(PREDICTORES)), categoria_calidad)

  # Controles de integridad
  sin_na <- sum(is.na(completas[, PREDICTORES])) == 0
  observados_ok <- all(sapply(PREDICTORES, function(v) {
    obs <- !is.na(entrenamiento[[v]])
    all(sapply(seq_len(M), function(i) {
      x <- completas[[v]][completas$imputacion == i]
      all(as.character(x[obs]) == as.character(entrenamiento[[v]][obs]))
    }))
  }))
  if (!sin_na || !observados_ok) stop("Control fallido en la partición ", s)

  write.csv(completas, archivo, row.names = FALSE, fileEncoding = "UTF-8")
  controles[[s]] <- data.frame(
    split = s, repeticion = rep_s, fold = fold_s,
    n_entrenamiento = sum(!es_validacion), n_validacion = sum(es_validacion),
    faltantes_validacion = sum(is.na(entrenamiento[es_validacion, PREDICTORES])),
    eventos_mice = if (is.null(imp$loggedEvents)) 0 else nrow(imp$loggedEvents),
    minutos = round(minutos, 2), sin_faltantes = sin_na, observados_intactos = observados_ok)
  cat(sprintf("✓ Partición %02d (rep %d, pliegue %d) · %.1f min\n", s, rep_s, fold_s, minutos))
}

# ---- 4. Resumen ---------------------------------------------------------------
if (length(controles) > 0) {
  nuevo <- bind_rows(controles)
  ruta_control <- file.path(RUTA_SALIDA, "control_imputacion_por_pliegue.csv")
  if (file.exists(ruta_control)) {
    previo <- read.csv(ruta_control)
    nuevo <- bind_rows(previo %>% filter(!split %in% nuevo$split), nuevo) %>% arrange(split)
  }
  write.csv(nuevo, ruta_control, row.names = FALSE, fileEncoding = "UTF-8")
  print(nuevo)
}
n_listos <- length(list.files(RUTA_SPLITS, pattern = "^split_\\d+\\.csv$"))
cat("\nParticiones listas:", n_listos, "de 15\n")
if (n_listos == 15) cat("✓ Listo. Ejecute ahora el notebook 03.\n")

writeLines(capture.output(sessionInfo()), file.path(RUTA_SALIDA, "sessionInfo_R.txt"))
