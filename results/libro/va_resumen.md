# Resumen de V-a de la receta del libro

Generado por `python -m src.libro.reporte` desde `results/libro/va_metricas_*.csv`, `va_resumen.csv` y `va_info.json`.

## Conteos

* Filas (combinación por acción): 1440, evaluables 1440. Combinaciones: 288.
* Filas con al menos 30 operaciones y precisión mayor que p*: 182 de 1440.
* Filas con retorno medio neto positivo: 468. Con las dos cosas: 146.
* Filas sin operaciones: 127. Con menos de 30: 648.
* Filas con PSR[0] mayor que 0,95: 0.
* Filas con log loss menor que la constante: 722 de 1440.
* Combinaciones que cubren p* en 0, 1, 2, 3, 4 y 5 acciones: 153, 94, 35, 6, 0, 0.
* Preseleccionadas: 0.
* Ensayos de esta prueba: 2880. N total: 6325. Varianza de SR̂ por sesión en V-a: 9,0029. SR* del DSR por sesión: 11,2433.

## Combinaciones con más acciones que cubren p*

| Combinación | Acciones que cubren | Precisión − p* media | Retorno medio neto | Operaciones medias | Precisión media | p* media | Sharpe anual medio |
|---|---|---|---|---|---|---|---|
| S3_R0_30_2_F0_HGB | 3 | 0,0204 | 0,0044 % | 82,4 | 0,5468 | 0,5264 | −14,63 |
| S2_R3_10_2_F0_LR | 3 | 0,0092 | 0,0248 % | 60,4 | 0,5355 | 0,5263 | −3,84 |
| S1_R1_30_1_FL_LR | 3 | −0,0054 | 0,0200 % | 320,0 | 0,5277 | 0,5332 | −2,17 |
| S1_R1_20_2_FL_LR | 3 | −0,0072 | 0,0017 % | 186,6 | 0,5187 | 0,5259 | −3,06 |
| S3_R0_10_2_F0_LR | 3 | −0,0158 | 0,0256 % | 51,8 | 0,5161 | 0,5320 | −6,95 |
| S1_R1_20_1_F0_LR | 3 | −0,0200 | 0,0102 % | 127,0 | 0,5189 | 0,5389 | −3,77 |
| S2_R1_30_1_FL_LR | 2 | 0,0527 | 0,0491 % | 41,6 | 0,5696 | 0,5230 | −12,47 |
| S2_R1_20_1_F0_LR | 2 | 0,0471 | 0,0544 % | 24,2 | 0,5685 | 0,5263 | −15,11 |
| S3_R1_30_2_FL_HGB | 2 | 0,0296 | 0,2259 % | 28,8 | 0,5478 | 0,5182 | −35,80 |
| S2_R3_10_1_FL_LR | 2 | 0,0294 | 0,0360 % | 41,0 | 0,5692 | 0,5398 | −6,59 |

Combinación = muestreo, regla, h, k, entradas, modelo.

## Filas que cubren p* por componente

* muestreo: S1 50, S2 69, S3 63 (de 480 filas cada uno).
* regla: R0 71, R1 58, R2 14, R3 39 (de 360 filas cada uno).
* horizonte: 10 57, 20 55, 30 70 (de 480 filas cada uno).
* k: 1 84, 2 98 (de 720 filas cada uno).
* entradas: F0 97, FL 85 (de 720 filas cada uno).
* modelo: HGB 73, LR 109 (de 720 filas cada uno).

## p* y proporción de meta-etiquetas 1 en entrenamiento, media por muestreo y regla

| Muestreo | Regla | p* | Proporción de 1 | Operaciones propuestas en V-a |
|---|---|---|---|---|
| S1 | R0 | 0,5377 | 0,4139 | 41021 |
| S1 | R1 | 0,5331 | 0,4081 | 20530 |
| S1 | R2 | 0,5339 | 0,4085 | 3852 |
| S1 | R3 | 0,5419 | 0,4352 | 5368 |
| S2 | R0 | 0,5262 | 0,4299 | 4608 |
| S2 | R1 | 0,5195 | 0,4212 | 2304 |
| S2 | R2 | 0,5228 | 0,4219 | 587 |
| S2 | R3 | 0,5321 | 0,4521 | 758 |
| S3 | R0 | 0,5369 | 0,4237 | 4253 |
| S3 | R1 | 0,5309 | 0,4155 | 2095 |
| S3 | R2 | 0,5333 | 0,4117 | 1003 |
| S3 | R3 | 0,5420 | 0,4409 | 1343 |

## Parámetros fijados con entrenamiento

| Acción | d* | Ancho FFD | Tamaño de barra de dólar | c del CUSUM | Eventos S2 por minuto | Eventos S3 por minuto |
|---|---|---|---|---|---|---|
| META | 0,5 | 200 | 173,672,102 | 3,0 | 0,089 | 0,103 |
| AMZN | 0,1 | 503 | 169,346,623 | 3,0 | 0,089 | 0,105 |
| GOOGL | 0,6 | 140 | 108,419,714 | 3,0 | 0,088 | 0,102 |
| NVDA | 0,3 | 388 | 745,291,714 | 3,0 | 0,092 | 0,107 |
| MSFT | 0,4 | 282 | 169,089,655 | 3,0 | 0,088 | 0,104 |
