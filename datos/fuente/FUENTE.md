# Fuente de los datos

`arabica_data_cleaned.csv` proviene del repositorio *Coffee Quality Database* de James LeDoux, que recopiló en enero de 2018
los registros de evaluación del Coffee Quality Institute (CQI).

- Repositorio: https://github.com/jldbc/coffee-quality-database
- Licencia: MIT (la copia se incluye aquí respetando esa licencia y su atribución).

Cita en la tesis: LeDoux, J. (2018). *Coffee quality database* [Base de datos]. GitHub.

La primera columna (sin nombre) del archivo corresponde al campo `id_registro` de `datos/base_final_cafe.xlsx`. Con ella se
recuperó el propietario de cada lote para la validación agrupada por propietario (`05_analisis_complementarios`).
