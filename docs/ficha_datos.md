# Ficha del conjunto de datos

Sigue las secciones de la ficha de Gebru et al. (2021). `python -m src.data.build` la genera, y las cifras salen de esa corrida.

## Motivación

- **Propósito.** Comparar tres versiones de una arquitectura Transformer en la clasificación intradía de oportunidades de compra en acciones tecnológicas estadounidenses. Las tres versiones usan las mismas barras, etiquetas y particiones.
- **Autor.** Sebastian Portocarrero Huanca, tesis de Ingeniería de Software de la Universidad San Ignacio de Loyola, con la asesoría de Jorge Castañeda.
- **Financiamiento.** Según la tabla de financiamiento del plan, el tesista aporta 95,99 % y la USIL 4,01 %. Los datos se obtuvieron con el plan gratuito de Alpaca, sin costo.

## Composición

- **Instancia.** Una barra de un minuto de una acción en la sesión regular de Nueva York, de 9:30 a 16:00, con marca de tiempo igual al inicio del minuto.
- **Acciones.** META, AMZN, GOOGL, NVDA, MSFT.
- **Tamaño.** 745 sesiones y 289 290 barras por acción, excepto META con 289 289.
- **Relación con la población.** Es el 99,07 % de las barras esperadas. Se excluyen las primeras 7 sesiones, y la muestra empieza el 2023-10-17.
- **Barras faltantes.** META tiene 1 barra faltante, el minuto 13:47 del 2025-09-12. No se rellena.
- **Datos personales.** Contiene precios y volúmenes de mercado agregados por minuto. No contiene datos de personas.
- **Etiqueta.** `etiqueta_h{h}` vale 1 si ln(cierre en t+h / cierre en t) es estrictamente mayor que 0,0005, el costo de 0,05 % de ida y vuelta, para h en 10, 20, 30. La etiqueta queda vacía si no existe barra en t+h.
- **Máscara.** `valida_h{h}` es verdadera si la ventana de 60 barras que termina en t y la etiqueta quedan en el mismo tramo, sin minutos ausentes y con entradas completas. La ventana puede cruzar sesiones y la etiqueta no.
- **Ventanas.** No se guardan en disco. Dentro de cada acción las filas son contiguas, y la ventana de la fila i son las filas i-59 a i.

### Columnas

- `symbol`, `timestamp`, `open`, `high`, `low`, `close`, `volume`, `trade_count`, `vwap`, de los crudos.
- `sesion`, fecha de la sesión.
- `retorno`, ln(cierre/cierre anterior). La primera barra de cada sesión usa ln(cierre/apertura) de esa barra, sin salto nocturno. Queda vacío en la barra posterior al minuto ausente.
- `rango`, (alto − bajo) / cierre.
- `log_volumen`, logaritmo natural del volumen.
- `minuto`, minutos desde la apertura de la sesión.
- `retorno_z`, `rango_z`, `log_volumen_z`, `minuto_z`, las cuatro anteriores estandarizadas.
- `retorno_h{h}`, `etiqueta_h{h}`, `valida_h{h}`, para cada horizonte.

### Particiones

| Tramo | Archivo | Primera barra | Última barra | Sesiones | Barras META | Barras AMZN | Barras GOOGL | Barras NVDA | Barras MSFT |
|---|---|---|---|---|---|---|---|---|---|
| Entrenamiento | train.parquet | 2023-10-17T09:30 | 2025-11-12T15:59 | 521 | 202 289 | 202 290 | 202 290 | 202 290 | 202 290 |
| Validación | val.parquet | 2025-11-13T09:30 | 2026-04-27T15:59 | 112 | 43 320 | 43 320 | 43 320 | 43 320 | 43 320 |
| Prueba | test.parquet | 2026-04-28T09:30 | 2026-10-06T15:59 | 112 | 43 680 | 43 680 | 43 680 | 43 680 | 43 680 |

### Proporción de etiquetas 1 y muestras válidas

Las proporciones se calculan sobre las muestras válidas. El desbalance se reporta y no se corrige.

| h | Tramo | % de 1 META | % de 1 AMZN | % de 1 GOOGL | % de 1 NVDA | % de 1 MSFT | Muestras META | Muestras AMZN | Muestras GOOGL | Muestras NVDA | Muestras MSFT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | Entrenamiento | 38,79 | 37,64 | 37,18 | 42,56 | 33,90 | 196 950 | 197 021 | 197 021 | 197 021 | 197 021 |
| 10 | Validación | 38,48 | 38,60 | 37,61 | 39,25 | 36,15 | 42 141 | 42 141 | 42 141 | 42 141 | 42 141 |
| 10 | Prueba | 38,87 | 37,61 | 38,17 | 39,43 | 37,79 | 42 501 | 42 501 | 42 501 | 42 501 | 42 501 |
| 20 | Entrenamiento | 41,97 | 41,22 | 41,44 | 44,99 | 38,80 | 191 730 | 191 811 | 191 811 | 191 811 | 191 811 |
| 20 | Validación | 41,68 | 41,96 | 40,93 | 42,27 | 39,83 | 41 021 | 41 021 | 41 021 | 41 021 | 41 021 |
| 20 | Prueba | 41,47 | 40,80 | 42,52 | 41,89 | 41,58 | 41 381 | 41 381 | 41 381 | 41 381 | 41 381 |
| 30 | Entrenamiento | 43,33 | 43,01 | 43,06 | 46,17 | 41,23 | 186 510 | 186 601 | 186 601 | 186 601 | 186 601 |
| 30 | Validación | 43,28 | 43,06 | 42,84 | 43,62 | 41,61 | 39 901 | 39 901 | 39 901 | 39 901 | 39 901 |
| 30 | Prueba | 42,16 | 42,26 | 44,34 | 43,22 | 43,30 | 40 261 | 40 261 | 40 261 | 40 261 | 40 261 |

## Proceso de recolección

- **Fuente.** API de Alpaca, feed sip, ajuste por split, con alpaca-py 0.44.0.
- **Fecha de descarga.** 2026-10-25 a 2026-10-25, según `data/raw/manifest.csv`.
- **Archivos crudos.** 185 Parquet, uno por acción y mes, de solo lectura, con SHA-256 en el manifiesto. El pipeline verifica los hashes antes y después de cada corrida.
- **Validación.** Completitud por sesión contra el calendario NYSE y contraste con yfinance en `data/reports/resumen_validacion.md`.

## Preprocesamiento, limpieza y etiquetado

- **Limpieza.** Orden por marca de tiempo, eliminación de duplicados y de las barras fuera de sesión, que son el posmercado de las sesiones cortas.
- **Normalización.** Media y desviación estándar muestral por acción, solo con las barras de entrenamiento, aplicadas a los tres tramos.
- **Código.** `src/data/`, un módulo por paso. Las pruebas están en `tests/test_data.py`.

| Acción | Crudas | Duplicadas | Fuera de sesión | Limpias | Faltantes | Excluidas de la muestra | Muestra | % de la población |
|---|---|---|---|---|---|---|---|---|
| META | 292 511 | 0 | 492 | 292 019 | 1 | 2 730 | 289 289 | 99,06 |
| AMZN | 292 864 | 0 | 844 | 292 020 | 0 | 2 730 | 289 290 | 99,07 |
| GOOGL | 292 534 | 0 | 514 | 292 020 | 0 | 2 730 | 289 290 | 99,07 |
| NVDA | 293 236 | 0 | 1 216 | 292 020 | 0 | 2 730 | 289 290 | 99,07 |
| MSFT | 292 458 | 0 | 438 | 292 020 | 0 | 2 730 | 289 290 | 99,07 |

### Estadísticos de normalización

| Acción | Característica | Media | Desviación | Observaciones |
|---|---|---|---|---|
| META | retorno | -5.17184e-07 | 0.000900483 | 202 288 |
| META | rango | 0.00110694 | 0.000920438 | 202 289 |
| META | log_volumen | 9.987 | 0.81696 | 202 289 |
| META | minuto | 194.033 | 112.562 | 202 289 |
| AMZN | retorno | 3.66168e-07 | 0.00077005 | 202 290 |
| AMZN | rango | 0.000966625 | 0.000799618 | 202 290 |
| AMZN | log_volumen | 11.0755 | 0.711936 | 202 290 |
| AMZN | minuto | 194.033 | 112.561 | 202 290 |
| GOOGL | retorno | 1.93626e-06 | 0.000748447 | 202 290 |
| GOOGL | rango | 0.000912912 | 0.000776001 | 202 290 |
| GOOGL | log_volumen | 10.6743 | 0.766634 | 202 290 |
| GOOGL | minuto | 194.033 | 112.561 | 202 290 |
| NVDA | retorno | 3.6136e-07 | 0.00123603 | 202 290 |
| NVDA | rango | 0.00161073 | 0.0012946 | 202 290 |
| NVDA | log_volumen | 13.162 | 0.768526 | 202 290 |
| NVDA | minuto | 194.033 | 112.561 | 202 290 |
| MSFT | retorno | 2.964e-07 | 0.000596258 | 202 290 |
| MSFT | rango | 0.000728379 | 0.000617362 | 202 290 |
| MSFT | log_volumen | 10.2406 | 0.723053 | 202 290 |
| MSFT | minuto | 194.033 | 112.561 | 202 290 |

## Usos

- **Uso previsto.** Entrenar y evaluar las tres versiones del experimento. El conjunto de prueba se evalúa una sola vez.
- **Usos no previstos.** Operar en mercado real. El sistema no se pone en operación.
- **Límites.** Cubre cinco acciones tecnológicas y un periodo de tres años, de modo que los resultados no se generalizan a otros mercados. El costo es fijo y no modela la liquidez de cada minuto. Asimetría, periodicidad intradía y salto entre cierre y apertura no se modelan en el GARCH.

## Distribución

- Los datos no se versionan, `/data/` está en `.gitignore`. Se versionan los reportes de `results/prep/` y `results/eda/`.
- Las condiciones de servicio de Alpaca limitan el uso de sus datos a fines personales y no comerciales y prohíben redistribuirlos sin autorización escrita (Alpaca Securities, s. f.).

## Mantenimiento

- **Responsable.** Sebastian Portocarrero Huanca.
- **Actualización.** `python -m src.data.build` reconstruye todo desde los crudos con los mismos hashes. No se añaden datos nuevos durante el experimento.

### Hashes de la corrida

| Archivo | Filas | SHA-256 |
|---|---|---|
| train.parquet | 1 011 449 | `eb00ce20aa3ed68f31eb88cdae8c9105f81a16768980a19f980ce23907613165` |
| val.parquet | 216 600 | `f11a5228ec18f1461862fd76ed7576e5ede71047cd8beca563799f3d3ec595a1` |
| test.parquet | 218 400 | `927a6b9791b3dea26eda02e037ef9560e4573f3553a18ba58d5471af9491ecdd` |
| normalizacion.csv | 20 | `2f0636a126a171bcbad5c0e272baf079ed261f3a11a7ea35f64337ce8fabae02` |
