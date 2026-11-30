# Datos de contexto (SPY, QQQ, XLK)

Generado por `src/info/contexto.py` el 2026-11-08 00:05 (NY). Descarga con `src/info/descarga.py`, copia de los parámetros de la primera descarga. Barras de un minuto de Alpaca, feed SIP, ajuste por splits, sesión regular de 9.30 a 16.00 de Nueva York, marca de tiempo al inicio del minuto, periodo del 2023-10-06 al 2026-10-06 inclusive. Ninguna barra posterior al 2026-10-06. Calendario NYSE de la primera validación (`data/reports/validacion_sesiones_META.csv`).

Hashes. Los 111 archivos de `data/raw_extra/manifest.csv` coinciden con su SHA-256.

Símbolos que fallaron. Ninguno. SIP respondió para los tres.

## Por símbolo

| Símbolo | Archivos | Sesiones | Sesiones cortas | Sesiones sin datos | Barras esperadas | Barras presentes | Completitud % | Faltantes | Duplicados | Fuera de grilla | Posmercado de sesiones cortas | Barras tras limpieza | Primera barra | Última barra | Feed | Ajuste |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY | 37 | 752 | 7 | 0 | 292020 | 292020 | 100.0 | 0 | 0 | 0 | 997 | 292020 | 2023-10-06 09:30 | 2026-10-06 15:59 | sip | split |
| QQQ | 37 | 752 | 7 | 0 | 292020 | 292020 | 100.0 | 0 | 0 | 0 | 883 | 292020 | 2023-10-06 09:30 | 2026-10-06 15:59 | sip | split |
| XLK | 37 | 752 | 7 | 0 | 292020 | 291996 | 99.992 | 24 | 0 | 0 | 142 | 291996 | 2023-10-06 09:30 | 2026-10-06 15:59 | sip | split |

* Barras esperadas. Minutos entre la apertura y el cierre del calendario, 390 por sesión completa y 210 por sesión corta.
* Completitud. Minutos de la sesión con barra entre minutos esperados.
* Posmercado de sesiones cortas. Barras crudas desde el cierre de las 13.00 hasta las 15.59 de las 7 sesiones cortas. Se quitan al cargar, igual que en las acciones (decisión 2).
* Barras tras limpieza. Filas que devuelve `cargar_contexto`, sin posmercado ni duplicados.

## Sesiones con barras faltantes

* SPY. Sin barras faltantes.
* QQQ. Sin barras faltantes.
* XLK. 14 sesiones con faltantes, 24 barras. 2024-09-13 (1), 2024-09-30 (3), 2024-10-04 (1), 2024-10-07 (4), 2024-10-10 (2), 2024-10-14 (1), 2024-10-18 (2), 2024-10-21 (2), 2024-12-03 (1), 2024-12-05 (1), 2025-02-05 (2), 2025-02-11 (1), 2025-02-14 (1), 2025-05-05 (2).

Detalle por sesión en `results/info/validacion_contexto.csv`.

## Alineación con las cinco acciones

Barras de la muestra de cada acción (`src.lab.datos.cargar_tabla`) sin la barra del mismo timestamp en cada activo de contexto, por tramo. No se rellena nada. La columna sin_alguno cuenta las barras a las que les falta al menos un activo de contexto.

| accion | tramo | barras | sin_SPY | sin_QQQ | sin_XLK | sin_alguno |
|---|---|---|---|---|---|---|
| META | entrenamiento | 202289 | 0 | 0 | 24 | 24 |
| META | va | 43320 | 0 | 0 | 0 | 0 |
| META | vb | 43680 | 0 | 0 | 0 | 0 |
| AMZN | entrenamiento | 202290 | 0 | 0 | 24 | 24 |
| AMZN | va | 43320 | 0 | 0 | 0 | 0 |
| AMZN | vb | 43680 | 0 | 0 | 0 | 0 |
| GOOGL | entrenamiento | 202290 | 0 | 0 | 24 | 24 |
| GOOGL | va | 43320 | 0 | 0 | 0 | 0 |
| GOOGL | vb | 43680 | 0 | 0 | 0 | 0 |
| NVDA | entrenamiento | 202290 | 0 | 0 | 24 | 24 |
| NVDA | va | 43320 | 0 | 0 | 0 | 0 |
| NVDA | vb | 43680 | 0 | 0 | 0 | 0 |
| MSFT | entrenamiento | 202290 | 0 | 0 | 24 | 24 |
| MSFT | va | 43320 | 0 | 0 | 0 | 0 |
| MSFT | vb | 43680 | 0 | 0 | 0 | 0 |

Detalle en `results/info/alineacion_contexto.csv`.

## Filas por archivo

| mes | QQQ | SPY | XLK |
|---|---|---|---|
| 2023-10 | 7020 | 7020 | 7020 |
| 2023-11 | 8099 | 8129 | 8020 |
| 2023-12 | 7800 | 7800 | 7800 |
| 2024-01 | 8190 | 8190 | 8190 |
| 2024-02 | 7800 | 7800 | 7800 |
| 2024-03 | 7800 | 7800 | 7800 |
| 2024-04 | 8580 | 8580 | 8580 |
| 2024-05 | 8580 | 8580 | 8580 |
| 2024-06 | 7410 | 7410 | 7410 |
| 2024-07 | 8537 | 8538 | 8430 |
| 2024-08 | 8580 | 8580 | 8580 |
| 2024-09 | 7800 | 7800 | 7796 |
| 2024-10 | 8970 | 8970 | 8958 |
| 2024-11 | 7723 | 7754 | 7635 |
| 2024-12 | 8114 | 8132 | 8014 |
| 2025-01 | 7800 | 7800 | 7800 |
| 2025-02 | 7410 | 7410 | 7406 |
| 2025-03 | 8190 | 8190 | 8190 |
| 2025-04 | 8190 | 8190 | 8190 |
| 2025-05 | 8190 | 8190 | 8188 |
| 2025-06 | 7800 | 7800 | 7800 |
| 2025-07 | 8554 | 8567 | 8431 |
| 2025-08 | 8190 | 8190 | 8190 |
| 2025-09 | 8190 | 8190 | 8190 |
| 2025-10 | 8970 | 8970 | 8970 |
| 2025-11 | 7401 | 7399 | 7267 |
| 2025-12 | 8525 | 8548 | 8413 |
| 2026-01 | 7800 | 7800 | 7800 |
| 2026-02 | 7410 | 7410 | 7410 |
| 2026-03 | 8580 | 8580 | 8580 |
| 2026-04 | 8190 | 8190 | 8190 |
| 2026-05 | 7800 | 7800 | 7800 |
| 2026-06 | 8190 | 8190 | 8190 |
| 2026-07 | 8580 | 8580 | 8580 |
| 2026-08 | 8190 | 8190 | 8190 |
| 2026-09 | 8190 | 8190 | 8190 |
| 2026-10 | 1560 | 1560 | 1560 |
