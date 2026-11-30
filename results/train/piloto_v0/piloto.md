# Piloto v0 de la iteración 7

Estas corridas no cuentan para el experimento (decisión 26). Usaron parada temprana y selección por F1 con umbral 0,5. El registro está en `registro_corridas.csv` y `registro_epocas.csv`.

META, h = 20, 20 configuraciones, semilla 42, tres versiones, 60 corridas completas. Commit af7ecf2. Todo se calculó con entrenamiento y validación. La prueba no se abrió. Generado por `python -m scripts.piloto_medidas` y `python -m scripts.piloto_reporte`.

La GPU estuvo compartida (decisión 25). Los tiempos sirven solo para estimar la duración, no para la tesis ni para comparar versiones. Por ejemplo, la configuración 11 dio 9,69 s por época en la versión 1 y 20,10 s en la versión 3, y esa diferencia no se puede separar de la carga de los otros programas.

Definiciones. Segundos por corrida es el tiempo de pared entre la primera y la última línea del log, que incluye la medición de inferencia. La memoria es el pico de PyTorch de cada corrida, con los datos de la acción y sin los otros procesos.

## Resumen

- Ninguna corrida falló y ninguna predijo 0 positivos exactos, así que la excepción de la decisión 24 no se usó.
- 60 de 60 corridas quedan con F1 igual o menor al de predecir siempre 1 (0,5884). El máximo es 0,3791.
- 34 de 60 corridas eligen una época con menos de 5 % de positivos.
- El experimento completo tardaría unas 24 horas, por debajo de 72.
- El umbral que maximiza el F1 no sirve como salida. En las 60 corridas lleva a predecir casi todo 1.
- Con el umbral π_train, 60 de 60 corridas siguen bajo el F1 de predecir siempre 1, y el F1 sigue casi determinado por la proporción de positivos.
- El 10 % de mayor probabilidad se concentra en la apertura, con 67,29 % en la primera hora, que tiene 16,24 % de las muestras.

## Versión 1

| Config. | s por época | Épocas corridas | Época elegida | s por corrida | MiB asignados | MiB reservados | F1 val. | % positivos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 5,99 | 9,0 | 4,0 | 63 | 2100 | 3056 | 0,0252 | 1,11 |
| 1 | 2,05 | 9,0 | 4,0 | 21 | 1028 | 1652 | 0,0192 | 0,94 |
| 2 | 1,34 | 9,0 | 4,0 | 15 | 554 | 870 | 0,0700 | 3,33 |
| 3 | 5,60 | 22,0 | 17,0 | 138 | 1255 | 2352 | 0,2833 | 18,55 |
| 4 | 4,88 | 8,0 | 3,0 | 43 | 1028 | 1640 | 0,1165 | 5,60 |
| 5 | 2,33 | 6,0 | 1,0 | 18 | 667 | 1202 | 0,0162 | 0,73 |
| 6 | 4,17 | 6,0 | 1,0 | 30 | 1975 | 3300 | 0,2262 | 11,93 |
| 7 | 4,41 | 9,0 | 4,0 | 45 | 1751 | 2844 | 0,1000 | 4,65 |
| 8 | 4,72 | 8,0 | 3,0 | 46 | 909 | 1864 | 0,1285 | 6,21 |
| 9 | 3,03 | 8,0 | 3,0 | 28 | 748 | 950 | 0,0559 | 2,73 |
| 10 | 6,99 | 9,0 | 4,0 | 70 | 2311 | 4054 | 0,1176 | 5,46 |
| 11 | 9,69 | 8,0 | 3,0 | 86 | 1255 | 2060 | 0,1498 | 7,21 |
| 12 | 11,15 | 8,0 | 3,0 | 99 | 2550 | 3322 | 0,0775 | 3,70 |
| 13 | 9,61 | 6,0 | 1,0 | 65 | 1868 | 2664 | 0,2290 | 12,47 |
| 14 | 1,92 | 6,0 | 1,0 | 14 | 748 | 1098 | 0,0049 | 0,21 |
| 15 | 8,03 | 13,0 | 8,0 | 114 | 1480 | 2262 | 0,2723 | 16,28 |
| 16 | 5,80 | 8,0 | 3,0 | 52 | 1861 | 2308 | 0,1549 | 7,42 |
| 17 | 2,16 | 9,0 | 4,0 | 22 | 915 | 1440 | 0,0096 | 0,54 |
| 18 | 1,91 | 8,0 | 3,0 | 18 | 915 | 1414 | 0,0800 | 3,71 |
| 19 | 2,05 | 9,0 | 4,0 | 21 | 748 | 950 | 0,0292 | 1,47 |
| Media | 4,89 | 8,9 | 3,9 | 50 | 1333 | 2065 | 0,1083 | 5,71 |

## Versión 2

| Config. | s por época | Épocas corridas | Época elegida | s por corrida | MiB asignados | MiB reservados | F1 val. | % positivos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 6,38 | 6,0 | 1,0 | 46 | 2105 | 3056 | 0,0215 | 0,99 |
| 1 | 2,01 | 9,0 | 4,0 | 21 | 1033 | 1652 | 0,0307 | 1,52 |
| 2 | 1,09 | 9,0 | 4,0 | 11 | 559 | 870 | 0,0700 | 3,27 |
| 3 | 6,14 | 36,0 | 31,0 | 246 | 1259 | 2354 | 0,3791 | 33,77 |
| 4 | 5,37 | 13,0 | 8,0 | 75 | 1033 | 1640 | 0,1455 | 7,50 |
| 5 | 2,37 | 6,0 | 1,0 | 17 | 672 | 1200 | 0,0101 | 0,52 |
| 6 | 3,62 | 13,0 | 8,0 | 53 | 1979 | 3300 | 0,2813 | 17,24 |
| 7 | 4,45 | 9,0 | 4,0 | 44 | 1755 | 2846 | 0,0767 | 3,68 |
| 8 | 4,85 | 13,0 | 8,0 | 72 | 909 | 1864 | 0,2561 | 14,55 |
| 9 | 2,03 | 8,0 | 3,0 | 18 | 752 | 952 | 0,0337 | 1,76 |
| 10 | 9,76 | 9,0 | 4,0 | 97 | 2317 | 4054 | 0,0800 | 3,72 |
| 11 | 8,85 | 8,0 | 3,0 | 77 | 1259 | 2060 | 0,0332 | 1,63 |
| 12 | 7,79 | 13,0 | 8,0 | 110 | 2555 | 3324 | 0,3038 | 18,60 |
| 13 | 7,58 | 6,0 | 1,0 | 52 | 1873 | 2666 | 0,1885 | 9,75 |
| 14 | 1,55 | 6,0 | 1,0 | 11 | 752 | 1098 | 0,0102 | 0,45 |
| 15 | 13,36 | 31,0 | 26,0 | 435 | 1485 | 2262 | 0,3544 | 29,72 |
| 16 | 9,38 | 13,0 | 8,0 | 131 | 1866 | 2308 | 0,1793 | 9,13 |
| 17 | 3,14 | 6,0 | 1,0 | 22 | 920 | 1440 | 0,0155 | 0,74 |
| 18 | 3,04 | 8,0 | 3,0 | 28 | 920 | 1414 | 0,0540 | 2,57 |
| 19 | 3,16 | 9,0 | 4,0 | 32 | 752 | 952 | 0,0171 | 0,85 |
| Media | 5,30 | 11,6 | 6,5 | 80 | 1338 | 2066 | 0,1270 | 8,10 |

## Versión 3

| Config. | s por época | Épocas corridas | Época elegida | s por corrida | MiB asignados | MiB reservados | F1 val. | % positivos | λ mín. | λ máx. | λ absoluto medio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 6,49 | 9,0 | 4,0 | 71 | 2100 | 3056 | 0,0254 | 1,13 | -0,0197 | 0,0248 | 0,0074 |
| 1 | 2,20 | 9,0 | 4,0 | 24 | 1028 | 1652 | 0,0193 | 0,94 | -0,0158 | 0,0044 | 0,0076 |
| 2 | 1,62 | 9,0 | 4,0 | 18 | 554 | 870 | 0,0719 | 3,45 | -0,0635 | 0,1349 | 0,0992 |
| 3 | 8,66 | 22,0 | 17,0 | 210 | 1255 | 2354 | 0,2818 | 18,46 | -0,0979 | 0,0845 | 0,0344 |
| 4 | 11,17 | 8,0 | 3,0 | 95 | 1028 | 1640 | 0,1172 | 5,65 | -0,0217 | 0,0533 | 0,0242 |
| 5 | 2,67 | 6,0 | 1,0 | 21 | 667 | 1202 | 0,0162 | 0,73 | -0,0028 | 0,0053 | 0,0030 |
| 6 | 4,29 | 6,0 | 1,0 | 30 | 1975 | 3300 | 0,2261 | 11,95 | -0,0158 | 0,0114 | 0,0070 |
| 7 | 4,36 | 9,0 | 4,0 | 44 | 1751 | 2846 | 0,1000 | 4,65 | -0,0049 | 0,0118 | 0,0076 |
| 8 | 5,06 | 8,0 | 3,0 | 51 | 909 | 1864 | 0,1294 | 6,28 | -0,0677 | 0,1115 | 0,0565 |
| 9 | 3,27 | 8,0 | 3,0 | 29 | 748 | 950 | 0,0565 | 2,78 | -0,0239 | 0,1509 | 0,0923 |
| 10 | 9,66 | 9,0 | 4,0 | 98 | 2312 | 4056 | 0,1179 | 5,48 | -0,0287 | 0,0248 | 0,0123 |
| 11 | 20,10 | 8,0 | 3,0 | 174 | 1255 | 2060 | 0,1503 | 7,24 | -0,0077 | 0,0200 | 0,0084 |
| 12 | 10,95 | 8,0 | 3,0 | 100 | 2550 | 3322 | 0,0797 | 3,80 | -0,1217 | 0,1849 | 0,0569 |
| 13 | 13,60 | 6,0 | 1,0 | 91 | 1868 | 2666 | 0,2294 | 12,50 | 0,0068 | 0,0304 | 0,0138 |
| 14 | 2,05 | 6,0 | 1,0 | 16 | 748 | 1098 | 0,0048 | 0,21 | -0,0048 | -0,0000 | 0,0026 |
| 15 | 12,78 | 13,0 | 8,0 | 175 | 1480 | 2262 | 0,2598 | 15,23 | -0,1106 | 0,1750 | 0,0779 |
| 16 | 6,25 | 8,0 | 3,0 | 56 | 1861 | 2308 | 0,1554 | 7,46 | -0,0235 | 0,0358 | 0,0149 |
| 17 | 2,38 | 9,0 | 4,0 | 24 | 915 | 1440 | 0,0097 | 0,54 | -0,0106 | 0,0069 | 0,0088 |
| 18 | 2,04 | 8,0 | 3,0 | 19 | 915 | 1414 | 0,0801 | 3,72 | -0,0142 | 0,0014 | 0,0078 |
| 19 | 2,23 | 9,0 | 4,0 | 23 | 748 | 950 | 0,0298 | 1,51 | -0,0114 | 0,0653 | 0,0311 |
| Media | 6,59 | 8,9 | 3,9 | 68 | 1333 | 2066 | 0,1080 | 5,68 | -0,0330 | 0,0569 | 0,0287 |

## Duración del experimento completo

Las 60 corridas promediaron 66,2 s y sumaron 1,10 horas. Las configuraciones que el F1 elegiría en este piloto son más largas, con 198,0 s de media, y esa cifra se usa para la fase de semillas.

| Fase | Corridas | s por corrida | Horas |
| --- | --- | --- | --- |
| Búsqueda | 900 | 66,2 | 16,6 |
| Semillas | 135 | 198,0 | 7,4 |
| Total | 1035 |  | 24,0 |

La estimación extrapola una acción y un horizonte a las demás, con la misma carga de GPU. Margen hasta 72 horas, factor 3,0. La cota sin parada temprana, con 50 épocas en todas las corridas, es de 85 horas. Ninguna corrida del piloto pasó de 36 épocas.

**Opción A, 900 corridas.** No cambia el capítulo III y cierra la decisión 8 como está. Cada grupo de versión, acción y horizonte elige su configuración. El jurado puede objetar que la selección con 20 ensayos por grupo sobreajusta validación. El alcance `version_horizonte` y el `version` usan las mismas 900 corridas (decisión 23), así que no ahorran tiempo.

**Alternativa más corta, no necesaria porque no se pasa de 72 horas.** Usar en todas las acciones y horizontes la configuración elegida en este piloto por cada versión. Solo quedaría la fase de semillas, unas 7 horas. Cambia el capítulo III y la decisión 8, y las configuraciones quedarían ajustadas a META con h = 20, lo que podría favorecer a esa acción en la comparación.

## Alarmas

| Alarma | Estado | Dato |
| --- | --- | --- |
| F1 cercano a 0 o menos de 5 % de positivos | Activa | 34 de 60 bajo 5 % (versión 1 11, versión 2 12, versión 3 11). F1 mínimo 0,0048 |
| F1 igual o menor al de predecir siempre 1 | Activa | 60 de 60 con F1 igual o menor a 0,5884 |
| λ que no se mueve de 0 | No activa, con reserva | λ absoluto medio entre 0,0026 y 0,0992. Diferencia mediana de F1 con la versión 1, misma configuración, 0,0004 |
| Pérdida que no baja | No activa, con reserva | Baja en 60 de 60. Caída mediana 0,0047. La última pérdida queda una mediana de 0,0025 bajo la entropía de la etiqueta (0,6802) |

Lectura de las reservas. Los λ se mueven, pero con el mismo inicio y la misma configuración la versión 3 casi repite a la versión 1. La pérdida baja, pero el modelo aprende poco más que la proporción de la clase.

## Probabilidades predichas y umbral

La alarma de casi siempre 0 se activa en la mayoría de configuraciones, por eso se abre este punto. Hay 41021 muestras de validación y 41,68 % de etiquetas 1. El umbral se elige y se evalúa en el mismo tramo, así que su F1 es optimista.

| V | Config. | Mediana | P5 | P95 | n > 0,5 | AUC | F1 con 0,5 | Umbral máx. | F1 máx. | % positivos con umbral máx. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0,433 | 0,375 | 0,485 | 457 | 0,551 | 0,0252 | 0,336 | 0,5884 | 100,00 |
| 1 | 1 | 0,424 | 0,370 | 0,482 | 386 | 0,551 | 0,0192 | 0,350 | 0,5884 | 99,99 |
| 1 | 2 | 0,441 | 0,373 | 0,495 | 1368 | 0,551 | 0,0700 | 0,335 | 0,5884 | 99,99 |
| 1 | 3 | 0,408 | 0,335 | 0,620 | 7611 | 0,528 | 0,2833 | 0,152 | 0,5884 | 100,00 |
| 1 | 4 | 0,436 | 0,359 | 0,502 | 2299 | 0,551 | 0,1165 | 0,318 | 0,5885 | 99,91 |
| 1 | 5 | 0,410 | 0,386 | 0,465 | 298 | 0,548 | 0,0162 | 0,299 | 0,5884 | 100,00 |
| 1 | 6 | 0,445 | 0,372 | 0,515 | 4895 | 0,552 | 0,2262 | 0,323 | 0,5884 | 100,00 |
| 1 | 7 | 0,437 | 0,363 | 0,499 | 1909 | 0,551 | 0,1000 | 0,301 | 0,5884 | 100,00 |
| 1 | 8 | 0,450 | 0,374 | 0,502 | 2549 | 0,551 | 0,1285 | 0,324 | 0,5885 | 99,95 |
| 1 | 9 | 0,438 | 0,354 | 0,494 | 1119 | 0,551 | 0,0559 | 0,322 | 0,5885 | 99,65 |
| 1 | 10 | 0,446 | 0,373 | 0,501 | 2238 | 0,551 | 0,1176 | 0,328 | 0,5887 | 99,90 |
| 1 | 11 | 0,444 | 0,367 | 0,504 | 2958 | 0,553 | 0,1498 | 0,328 | 0,5885 | 99,67 |
| 1 | 12 | 0,436 | 0,353 | 0,497 | 1517 | 0,550 | 0,0775 | 0,308 | 0,5884 | 99,99 |
| 1 | 13 | 0,456 | 0,365 | 0,516 | 5114 | 0,550 | 0,2290 | 0,304 | 0,5884 | 99,72 |
| 1 | 14 | 0,400 | 0,371 | 0,460 | 86 | 0,543 | 0,0049 | 0,362 | 0,5884 | 100,00 |
| 1 | 15 | 0,414 | 0,359 | 0,568 | 6678 | 0,548 | 0,2723 | 0,338 | 0,5885 | 99,90 |
| 1 | 16 | 0,431 | 0,361 | 0,506 | 3043 | 0,553 | 0,1549 | 0,313 | 0,5884 | 100,00 |
| 1 | 17 | 0,423 | 0,368 | 0,481 | 220 | 0,551 | 0,0096 | 0,348 | 0,5887 | 99,44 |
| 1 | 18 | 0,432 | 0,367 | 0,496 | 1523 | 0,552 | 0,0800 | 0,331 | 0,5884 | 100,00 |
| 1 | 19 | 0,431 | 0,367 | 0,487 | 603 | 0,551 | 0,0292 | 0,337 | 0,5885 | 99,47 |
| 2 | 0 | 0,420 | 0,386 | 0,478 | 405 | 0,548 | 0,0215 | 0,372 | 0,5884 | 100,00 |
| 2 | 1 | 0,434 | 0,366 | 0,489 | 624 | 0,550 | 0,0307 | 0,335 | 0,5884 | 99,99 |
| 2 | 2 | 0,435 | 0,366 | 0,495 | 1343 | 0,550 | 0,0700 | 0,322 | 0,5884 | 100,00 |
| 2 | 3 | 0,435 | 0,129 | 0,891 | 13852 | 0,502 | 0,3791 | 0,015 | 0,5884 | 100,00 |
| 2 | 4 | 0,422 | 0,353 | 0,510 | 3076 | 0,546 | 0,1455 | 0,338 | 0,5888 | 98,93 |
| 2 | 5 | 0,400 | 0,380 | 0,467 | 214 | 0,542 | 0,0101 | 0,368 | 0,5884 | 99,99 |
| 2 | 6 | 0,420 | 0,340 | 0,579 | 7070 | 0,545 | 0,2813 | 0,242 | 0,5885 | 99,95 |
| 2 | 7 | 0,437 | 0,362 | 0,496 | 1509 | 0,550 | 0,0767 | 0,305 | 0,5884 | 99,99 |
| 2 | 8 | 0,400 | 0,343 | 0,563 | 5967 | 0,553 | 0,2561 | 0,302 | 0,5884 | 100,00 |
| 2 | 9 | 0,432 | 0,356 | 0,489 | 721 | 0,551 | 0,0337 | 0,320 | 0,5884 | 99,83 |
| 2 | 10 | 0,440 | 0,372 | 0,496 | 1526 | 0,551 | 0,0800 | 0,314 | 0,5884 | 99,99 |
| 2 | 11 | 0,435 | 0,358 | 0,489 | 669 | 0,551 | 0,0332 | 0,292 | 0,5884 | 100,00 |
| 2 | 12 | 0,402 | 0,357 | 0,585 | 7629 | 0,547 | 0,3038 | 0,229 | 0,5884 | 100,00 |
| 2 | 13 | 0,453 | 0,379 | 0,510 | 3999 | 0,546 | 0,1885 | 0,327 | 0,5884 | 100,00 |
| 2 | 14 | 0,385 | 0,346 | 0,473 | 184 | 0,531 | 0,0102 | 0,324 | 0,5885 | 99,90 |
| 2 | 15 | 0,423 | 0,204 | 0,762 | 12192 | 0,510 | 0,3544 | 0,065 | 0,5885 | 99,82 |
| 2 | 16 | 0,428 | 0,358 | 0,515 | 3744 | 0,546 | 0,1793 | 0,300 | 0,5884 | 100,00 |
| 2 | 17 | 0,410 | 0,367 | 0,473 | 303 | 0,548 | 0,0155 | 0,352 | 0,5884 | 100,00 |
| 2 | 18 | 0,434 | 0,360 | 0,493 | 1056 | 0,552 | 0,0540 | 0,333 | 0,5885 | 99,86 |
| 2 | 19 | 0,426 | 0,365 | 0,482 | 349 | 0,550 | 0,0171 | 0,340 | 0,5884 | 99,73 |
| 3 | 0 | 0,433 | 0,375 | 0,485 | 464 | 0,551 | 0,0254 | 0,336 | 0,5884 | 100,00 |
| 3 | 1 | 0,424 | 0,370 | 0,482 | 387 | 0,551 | 0,0193 | 0,350 | 0,5884 | 99,99 |
| 3 | 2 | 0,441 | 0,373 | 0,496 | 1417 | 0,551 | 0,0719 | 0,335 | 0,5884 | 99,99 |
| 3 | 3 | 0,408 | 0,335 | 0,619 | 7571 | 0,528 | 0,2818 | 0,128 | 0,5884 | 100,00 |
| 3 | 4 | 0,436 | 0,359 | 0,502 | 2316 | 0,551 | 0,1172 | 0,318 | 0,5885 | 99,91 |
| 3 | 5 | 0,410 | 0,386 | 0,465 | 298 | 0,548 | 0,0162 | 0,299 | 0,5884 | 100,00 |
| 3 | 6 | 0,445 | 0,372 | 0,515 | 4900 | 0,552 | 0,2261 | 0,323 | 0,5884 | 100,00 |
| 3 | 7 | 0,437 | 0,363 | 0,499 | 1908 | 0,551 | 0,1000 | 0,301 | 0,5884 | 100,00 |
| 3 | 8 | 0,450 | 0,374 | 0,503 | 2577 | 0,551 | 0,1294 | 0,324 | 0,5885 | 99,95 |
| 3 | 9 | 0,438 | 0,354 | 0,494 | 1141 | 0,551 | 0,0565 | 0,322 | 0,5885 | 99,65 |
| 3 | 10 | 0,446 | 0,373 | 0,501 | 2250 | 0,551 | 0,1179 | 0,328 | 0,5887 | 99,90 |
| 3 | 11 | 0,444 | 0,367 | 0,504 | 2968 | 0,553 | 0,1503 | 0,328 | 0,5885 | 99,70 |
| 3 | 12 | 0,436 | 0,353 | 0,497 | 1558 | 0,550 | 0,0797 | 0,308 | 0,5884 | 99,99 |
| 3 | 13 | 0,456 | 0,365 | 0,516 | 5126 | 0,550 | 0,2294 | 0,314 | 0,5884 | 99,48 |
| 3 | 14 | 0,400 | 0,371 | 0,460 | 85 | 0,543 | 0,0048 | 0,362 | 0,5884 | 100,00 |
| 3 | 15 | 0,416 | 0,359 | 0,551 | 6248 | 0,547 | 0,2598 | 0,338 | 0,5885 | 99,88 |
| 3 | 16 | 0,431 | 0,361 | 0,506 | 3061 | 0,553 | 0,1554 | 0,313 | 0,5884 | 100,00 |
| 3 | 17 | 0,423 | 0,368 | 0,481 | 221 | 0,551 | 0,0097 | 0,348 | 0,5886 | 99,45 |
| 3 | 18 | 0,432 | 0,367 | 0,496 | 1524 | 0,552 | 0,0801 | 0,331 | 0,5884 | 100,00 |
| 3 | 19 | 0,431 | 0,367 | 0,487 | 618 | 0,551 | 0,0298 | 0,337 | 0,5885 | 99,47 |

Tres hechos para decidir.

- Las probabilidades se concentran bajo 0,5. La mediana va de 0,385 a 0,456, cerca de la proporción de la clase. Por eso pocas superan 0,5.
- El umbral máximo no encuentra una región útil. Da F1 entre 0,5884 y 0,5888, y predice positivo entre 98,93 y 100,00 % de las muestras. Es, en la práctica, predecir siempre 1.
- El F1 con 0,5 premia predecir más positivos y no discriminar mejor. Su correlación de Spearman con la proporción de positivos es 0,998 y con el AUC es -0,020. El AUC no es un indicador del estudio y aquí solo sirve de diagnóstico. Va de 0,502 a 0,553.

Configuración que el F1 elegiría por versión.

| Versión | Config. | F1 val. | % positivos | AUC | s por corrida |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | 0,2833 | 18,55 | 0,528 | 138 |
| 2 | 3 | 0,3791 | 33,77 | 0,502 | 246 |
| 3 | 3 | 0,2818 | 18,46 | 0,528 | 210 |

El protocolo elige por F1, y por eso escoge configuraciones con AUC inferior a la mediana de las 60 corridas (0,551). Eso no cambia sin tu decisión, pero un jurado puede objetarlo.

## Precisión en las muestras de mayor probabilidad

Análisis complementario para el capítulo VI, no es un indicador del estudio. Solo usa validación. Cada corrida ordena sus 41021 muestras por probabilidad predicha y mide la proporción de etiquetas 1 en el 10 % superior (4103 muestras) y en el 5 % superior (2052 muestras). La referencia es la proporción base de 41,68 %. No se elige ningún umbral, pero esta medida usa los pesos elegidos por F1 con umbral 0,5.

### 10 % superior

Supera la proporción base en 60 de 60 corridas, con valores de 42,60 a 51,55 %. La versión 3 gana a la 1 en 9 de 20 configuraciones, con diferencia mediana de -0,01 pp, y a la 2 en 17 de 20, con diferencia mediana de 1,19 pp.

| Config. | V1 % | V2 % | V3 % | V3 − V1, pp | V3 − V2, pp |
| --- | --- | --- | --- | --- | --- |
| 0 | 49,94 | 47,94 | 50,01 | 0,07 | 2,07 |
| 1 | 50,50 | 48,35 | 50,45 | -0,05 | 2,10 |
| 2 | 50,84 | 48,89 | 50,69 | -0,15 | 1,80 |
| 3 | 47,55 | 42,60 | 47,57 | 0,02 | 4,97 |
| 4 | 50,60 | 48,01 | 50,65 | 0,05 | 2,63 |
| 5 | 48,84 | 48,74 | 48,82 | -0,02 | 0,07 |
| 6 | 51,43 | 49,33 | 51,38 | -0,05 | 2,05 |
| 7 | 50,79 | 49,74 | 50,74 | -0,05 | 1,00 |
| 8 | 49,40 | 50,21 | 49,50 | 0,10 | -0,71 |
| 9 | 50,55 | 49,01 | 50,69 | 0,15 | 1,68 |
| 10 | 50,38 | 49,48 | 50,45 | 0,07 | 0,97 |
| 11 | 51,21 | 50,26 | 51,28 | 0,07 | 1,02 |
| 12 | 50,33 | 50,16 | 50,48 | 0,15 | 0,32 |
| 13 | 49,70 | 49,74 | 49,72 | 0,02 | -0,02 |
| 14 | 47,36 | 47,31 | 47,31 | -0,05 | 0,00 |
| 15 | 49,67 | 43,21 | 48,94 | -0,73 | 5,73 |
| 16 | 51,18 | 50,09 | 51,11 | -0,07 | 1,02 |
| 17 | 49,55 | 48,35 | 49,52 | -0,02 | 1,17 |
| 18 | 51,55 | 49,09 | 51,52 | -0,02 | 2,44 |
| 19 | 50,04 | 48,82 | 50,04 | 0,00 | 1,22 |
| Media | 50,07 | 48,47 | 50,04 | -0,03 | 1,58 |
| Mediana | 50,35 | 48,95 | 50,45 | -0,01 | 1,19 |

### 5 % superior

Supera la proporción base en 59 de 60 corridas, con valores de 40,98 a 51,22 %. La versión 3 gana a la 1 en 5 de 20 configuraciones, con diferencia mediana de -0,05 pp, y a la 2 en 16 de 20, con diferencia mediana de 1,56 pp.

| Config. | V1 % | V2 % | V3 % | V3 − V1, pp | V3 − V2, pp |
| --- | --- | --- | --- | --- | --- |
| 0 | 48,88 | 47,37 | 48,73 | -0,15 | 1,36 |
| 1 | 50,49 | 48,64 | 50,49 | 0,00 | 1,85 |
| 2 | 48,39 | 48,15 | 48,25 | -0,15 | 0,10 |
| 3 | 47,47 | 40,98 | 47,37 | -0,10 | 6,38 |
| 4 | 48,49 | 47,47 | 48,83 | 0,34 | 1,36 |
| 5 | 50,15 | 44,74 | 50,05 | -0,10 | 5,31 |
| 6 | 51,22 | 49,07 | 51,22 | 0,00 | 2,14 |
| 7 | 49,95 | 47,90 | 49,90 | -0,05 | 2,00 |
| 8 | 49,61 | 49,56 | 49,56 | -0,05 | 0,00 |
| 9 | 48,00 | 47,27 | 47,76 | -0,24 | 0,49 |
| 10 | 50,63 | 48,54 | 50,73 | 0,10 | 2,19 |
| 11 | 49,46 | 48,68 | 49,61 | 0,15 | 0,93 |
| 12 | 48,00 | 50,00 | 47,95 | -0,05 | -2,05 |
| 13 | 49,37 | 49,85 | 49,37 | 0,00 | -0,49 |
| 14 | 46,78 | 47,03 | 46,83 | 0,05 | -0,19 |
| 15 | 48,44 | 42,84 | 47,03 | -1,41 | 4,19 |
| 16 | 49,37 | 49,03 | 49,32 | -0,05 | 0,29 |
| 17 | 49,56 | 47,81 | 49,56 | 0,00 | 1,75 |
| 18 | 49,51 | 47,56 | 49,56 | 0,05 | 2,00 |
| 19 | 50,39 | 48,20 | 50,24 | -0,15 | 2,05 |
| Media | 49,21 | 47,53 | 49,12 | -0,09 | 1,58 |
| Mediana | 49,42 | 48,03 | 49,46 | -0,05 | 1,56 |

Límites. Hay una sola semilla por configuración, así que estas diferencias no llevan prueba estadística. Las ventanas de muestras contiguas se solapan y sus etiquetas de h = 20 también, de modo que el error muestral es mayor que el de 2052 observaciones independientes. No se revisó si las muestras superiores se concentran en ciertos minutos de la sesión o en ciertos días. Las etiquetas ya descuentan el costo, pero esta precisión no mide el retorno neto.

## Diagnóstico con el umbral π_train

Solo usa validación y las 60 corridas del piloto. No cambia el protocolo. El umbral es la proporción de etiquetas 1 del entrenamiento de META con h = 20, π_train = 0,4197. Viene del entrenamiento, así que no se ajustó en validación. Los pesos siguen siendo los de la época elegida con F1 y umbral 0,5, de modo que una selección con π_train podría dar otras épocas y otras cifras.

### Valores con cada umbral

Con π_train el F1 va de 0,3399 a 0,5585, la precisión de 0,4185 a 0,4705, el recall de 0,2661 a 0,7856 y los positivos de 23,58 a 75,58 %. 60 de 60 corridas siguen con F1 igual o menor al de predecir siempre 1 (0,5884). 0 de 60 quedan bajo 5 % de positivos.

| V | Config. | F1 0,5 | Precisión 0,5 | Recall 0,5 | % positivos 0,5 | F1 π | Precisión π | Recall π | % positivos π |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0,0252 | 0,4836 | 0,0129 | 1,11 | 0,5353 | 0,4435 | 0,6750 | 63,44 |
| 1 | 1 | 0,0192 | 0,4352 | 0,0098 | 0,94 | 0,5077 | 0,4521 | 0,5788 | 53,37 |
| 1 | 2 | 0,0700 | 0,4722 | 0,0378 | 3,33 | 0,5454 | 0,4425 | 0,7107 | 66,93 |
| 1 | 3 | 0,2833 | 0,4599 | 0,2047 | 18,55 | 0,4473 | 0,4367 | 0,4584 | 43,75 |
| 1 | 4 | 0,1165 | 0,4915 | 0,0661 | 5,60 | 0,5316 | 0,4468 | 0,6562 | 61,21 |
| 1 | 5 | 0,0162 | 0,4732 | 0,0082 | 0,73 | 0,4331 | 0,4595 | 0,4096 | 37,16 |
| 1 | 6 | 0,2262 | 0,5081 | 0,1455 | 11,93 | 0,5488 | 0,4414 | 0,7252 | 68,47 |
| 1 | 7 | 0,1000 | 0,4976 | 0,0556 | 4,65 | 0,5403 | 0,4452 | 0,6871 | 64,33 |
| 1 | 8 | 0,1285 | 0,4951 | 0,0738 | 6,21 | 0,5563 | 0,4365 | 0,7666 | 73,20 |
| 1 | 9 | 0,0559 | 0,4549 | 0,0298 | 2,73 | 0,5338 | 0,4437 | 0,6698 | 62,93 |
| 1 | 10 | 0,1176 | 0,5080 | 0,0665 | 5,46 | 0,5501 | 0,4396 | 0,7348 | 69,67 |
| 1 | 11 | 0,1498 | 0,5078 | 0,0878 | 7,21 | 0,5465 | 0,4434 | 0,7122 | 66,95 |
| 1 | 12 | 0,0775 | 0,4753 | 0,0422 | 3,70 | 0,5297 | 0,4447 | 0,6549 | 61,38 |
| 1 | 13 | 0,2290 | 0,4973 | 0,1487 | 12,47 | 0,5585 | 0,4332 | 0,7856 | 75,58 |
| 1 | 14 | 0,0049 | 0,4884 | 0,0025 | 0,21 | 0,3730 | 0,4651 | 0,3114 | 27,91 |
| 1 | 15 | 0,2723 | 0,4847 | 0,1893 | 16,28 | 0,4736 | 0,4481 | 0,5020 | 46,70 |
| 1 | 16 | 0,1549 | 0,5127 | 0,0912 | 7,42 | 0,5226 | 0,4481 | 0,6267 | 58,30 |
| 1 | 17 | 0,0096 | 0,3773 | 0,0049 | 0,54 | 0,5059 | 0,4528 | 0,5733 | 52,78 |
| 1 | 18 | 0,0800 | 0,4892 | 0,0436 | 3,71 | 0,5265 | 0,4470 | 0,6404 | 59,72 |
| 1 | 19 | 0,0292 | 0,4279 | 0,0151 | 1,47 | 0,5276 | 0,4463 | 0,6453 | 60,27 |
| 2 | 0 | 0,0215 | 0,4642 | 0,0110 | 0,99 | 0,4941 | 0,4535 | 0,5428 | 49,89 |
| 2 | 1 | 0,0307 | 0,4359 | 0,0159 | 1,52 | 0,5310 | 0,4476 | 0,6527 | 60,78 |
| 2 | 2 | 0,0700 | 0,4803 | 0,0377 | 3,27 | 0,5336 | 0,4458 | 0,6644 | 62,12 |
| 2 | 3 | 0,3791 | 0,4235 | 0,3431 | 33,77 | 0,4763 | 0,4185 | 0,5525 | 55,02 |
| 2 | 4 | 0,1455 | 0,4772 | 0,0859 | 7,50 | 0,4914 | 0,4458 | 0,5473 | 51,17 |
| 2 | 5 | 0,0101 | 0,4065 | 0,0051 | 0,52 | 0,3832 | 0,4652 | 0,3258 | 29,19 |
| 2 | 6 | 0,2813 | 0,4808 | 0,1988 | 17,24 | 0,4917 | 0,4506 | 0,5409 | 50,04 |
| 2 | 7 | 0,0767 | 0,4732 | 0,0418 | 3,68 | 0,5371 | 0,4444 | 0,6786 | 63,64 |
| 2 | 8 | 0,2561 | 0,4949 | 0,1727 | 14,55 | 0,4545 | 0,4657 | 0,4437 | 39,71 |
| 2 | 9 | 0,0337 | 0,4161 | 0,0175 | 1,76 | 0,5239 | 0,4467 | 0,6335 | 59,12 |
| 2 | 10 | 0,0800 | 0,4882 | 0,0436 | 3,72 | 0,5453 | 0,4412 | 0,7136 | 67,42 |
| 2 | 11 | 0,0332 | 0,4410 | 0,0173 | 1,63 | 0,5321 | 0,4451 | 0,6612 | 61,91 |
| 2 | 12 | 0,3038 | 0,4923 | 0,2197 | 18,60 | 0,4538 | 0,4615 | 0,4464 | 40,32 |
| 2 | 13 | 0,1885 | 0,4971 | 0,1163 | 9,75 | 0,5578 | 0,4336 | 0,7818 | 75,15 |
| 2 | 14 | 0,0102 | 0,4783 | 0,0051 | 0,45 | 0,3399 | 0,4705 | 0,2661 | 23,58 |
| 2 | 15 | 0,3544 | 0,4257 | 0,3035 | 29,72 | 0,4676 | 0,4244 | 0,5204 | 51,11 |
| 2 | 16 | 0,1793 | 0,4989 | 0,1093 | 9,13 | 0,5073 | 0,4412 | 0,5966 | 56,35 |
| 2 | 17 | 0,0155 | 0,4455 | 0,0079 | 0,74 | 0,4567 | 0,4561 | 0,4574 | 41,79 |
| 2 | 18 | 0,0540 | 0,4640 | 0,0287 | 2,57 | 0,5287 | 0,4486 | 0,6435 | 59,79 |
| 2 | 19 | 0,0171 | 0,4269 | 0,0087 | 0,85 | 0,5131 | 0,4495 | 0,5978 | 55,44 |
| 3 | 0 | 0,0254 | 0,4806 | 0,0130 | 1,13 | 0,5354 | 0,4435 | 0,6753 | 63,46 |
| 3 | 1 | 0,0193 | 0,4367 | 0,0099 | 0,94 | 0,5079 | 0,4523 | 0,5791 | 53,37 |
| 3 | 2 | 0,0719 | 0,4700 | 0,0390 | 3,45 | 0,5457 | 0,4427 | 0,7111 | 66,96 |
| 3 | 3 | 0,2818 | 0,4591 | 0,2033 | 18,46 | 0,4449 | 0,4354 | 0,4548 | 43,54 |
| 3 | 4 | 0,1172 | 0,4914 | 0,0666 | 5,65 | 0,5317 | 0,4470 | 0,6560 | 61,17 |
| 3 | 5 | 0,0162 | 0,4732 | 0,0082 | 0,73 | 0,4333 | 0,4595 | 0,4099 | 37,18 |
| 3 | 6 | 0,2261 | 0,5076 | 0,1455 | 11,95 | 0,5488 | 0,4414 | 0,7252 | 68,48 |
| 3 | 7 | 0,1000 | 0,4979 | 0,0556 | 4,65 | 0,5404 | 0,4452 | 0,6873 | 64,35 |
| 3 | 8 | 0,1294 | 0,4940 | 0,0745 | 6,28 | 0,5563 | 0,4365 | 0,7667 | 73,20 |
| 3 | 9 | 0,0565 | 0,4514 | 0,0301 | 2,78 | 0,5334 | 0,4436 | 0,6687 | 62,84 |
| 3 | 10 | 0,1179 | 0,5071 | 0,0667 | 5,48 | 0,5502 | 0,4397 | 0,7347 | 69,64 |
| 3 | 11 | 0,1503 | 0,5081 | 0,0882 | 7,24 | 0,5465 | 0,4434 | 0,7121 | 66,94 |
| 3 | 12 | 0,0797 | 0,4769 | 0,0435 | 3,80 | 0,5294 | 0,4445 | 0,6543 | 61,35 |
| 3 | 13 | 0,2294 | 0,4973 | 0,1491 | 12,50 | 0,5582 | 0,4330 | 0,7852 | 75,58 |
| 3 | 14 | 0,0048 | 0,4824 | 0,0024 | 0,21 | 0,3730 | 0,4651 | 0,3113 | 27,90 |
| 3 | 15 | 0,2598 | 0,4854 | 0,1774 | 15,23 | 0,4777 | 0,4463 | 0,5139 | 47,99 |
| 3 | 16 | 0,1554 | 0,5116 | 0,0916 | 7,46 | 0,5225 | 0,4481 | 0,6265 | 58,28 |
| 3 | 17 | 0,0097 | 0,3801 | 0,0049 | 0,54 | 0,5059 | 0,4528 | 0,5732 | 52,77 |
| 3 | 18 | 0,0801 | 0,4895 | 0,0436 | 3,72 | 0,5265 | 0,4470 | 0,6404 | 59,71 |
| 3 | 19 | 0,0298 | 0,4272 | 0,0154 | 1,51 | 0,5276 | 0,4463 | 0,6451 | 60,25 |

### Correlaciones de Spearman del F1

| Umbral | Con el AUC | Con la proporción de positivos |
| --- | --- | --- |
| 0,5 | -0,020 | 0,998 |
| π_train | 0,511 | 0,994 |

Con π_train el F1 se relaciona más con el AUC, pero sigue determinado casi por completo por la proporción de positivos.

### Versión 3 contra las versiones 1 y 2, F1 con π_train

La versión 3 gana a la 1 en 11 de 20 configuraciones, con diferencia mediana de 0,0000, y empata en 0. Gana a la 2 en 17 de 20, con diferencia mediana de 0,0144, y empata en 0. Hay una sola semilla por configuración, así que no lleva prueba estadística.

| Config. | V1 | V2 | V3 | V3 − V1 | V3 − V2 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0,5353 | 0,4941 | 0,5354 | 0,0001 | 0,0413 |
| 1 | 0,5077 | 0,5310 | 0,5079 | 0,0002 | -0,0231 |
| 2 | 0,5454 | 0,5336 | 0,5457 | 0,0002 | 0,0121 |
| 3 | 0,4473 | 0,4763 | 0,4449 | -0,0024 | -0,0314 |
| 4 | 0,5316 | 0,4914 | 0,5317 | 0,0000 | 0,0403 |
| 5 | 0,4331 | 0,3832 | 0,4333 | 0,0002 | 0,0501 |
| 6 | 0,5488 | 0,4917 | 0,5488 | 0,0000 | 0,0571 |
| 7 | 0,5403 | 0,5371 | 0,5404 | 0,0001 | 0,0033 |
| 8 | 0,5563 | 0,4545 | 0,5563 | 0,0001 | 0,1019 |
| 9 | 0,5338 | 0,5239 | 0,5334 | -0,0005 | 0,0094 |
| 10 | 0,5501 | 0,5453 | 0,5502 | 0,0001 | 0,0049 |
| 11 | 0,5465 | 0,5321 | 0,5465 | -0,0000 | 0,0144 |
| 12 | 0,5297 | 0,4538 | 0,5294 | -0,0003 | 0,0756 |
| 13 | 0,5585 | 0,5578 | 0,5582 | -0,0003 | 0,0004 |
| 14 | 0,3730 | 0,3399 | 0,3730 | -0,0000 | 0,0330 |
| 15 | 0,4736 | 0,4676 | 0,4777 | 0,0041 | 0,0102 |
| 16 | 0,5226 | 0,5073 | 0,5225 | -0,0001 | 0,0152 |
| 17 | 0,5059 | 0,4567 | 0,5059 | -0,0001 | 0,0491 |
| 18 | 0,5265 | 0,5287 | 0,5265 | 0,0000 | -0,0021 |
| 19 | 0,5276 | 0,5131 | 0,5276 | -0,0001 | 0,0144 |
| Mediana | 0,5307 | 0,5007 | 0,5305 | 0,0000 | 0,0144 |

### Configuración que elegiría el protocolo con π_train

| Versión | Config. | F1 π | Precisión π | % positivos π | AUC | AUC dentro de franja |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13 | 0,5585 | 0,4332 | 75,58 | 0,550 | 0,530 |
| 2 | 13 | 0,5578 | 0,4336 | 75,15 | 0,546 | 0,526 |
| 3 | 13 | 0,5582 | 0,4330 | 75,58 | 0,550 | 0,530 |

### Tiempo de repetir el piloto

No se puede saber sin correrlo cuántas épocas darían la parada temprana y la selección con π_train. El F1 por época con π_train no existe, porque solo quedaron los pesos de la época elegida. Evaluar con otro umbral no cuesta más. Cada época costó 5,94 s de media, con entrenamiento y validación, y con la misma GPU compartida.

| Escenario | Horas |
| --- | --- |
| Mismas épocas que el piloto | 1,10 |
| Todas las corridas con 36 épocas, el máximo observado | 3,56 |
| Todas las corridas con 50 épocas, el tope | 4,95 |

Requeriría cambiar `src/train/bucle.py` y el capítulo III, que fija el umbral en 0,5. Por eso las 60 corridas actuales no se reutilizarían.

### Concentración por franja de 30 minutos

El 10 % de mayor probabilidad se concentra en la apertura. La primera hora tiene 16,24 % de todas las muestras y 67,29 % de las muestras superiores en promedio, entre 40,82 y 83,99 % según la corrida. Desde las 12:30 hasta el final hay 51,00 % de las muestras y 11,11 % de las superiores. La proporción de etiquetas 1 en la primera hora, 46,58 y 48,15 %, supera la base, pero la franja de 11:30 a 12:00 tiene 47,35 % y recibe muchas menos muestras superiores, de modo que la concentración no sigue solo a esa proporción.

| Franja | Muestras | % de todas | % etiquetas 1 | % top V1 | % top V2 | % top V3 | % top, mín. a máx. | Razón top / todas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 09:30 a 10:00 | 3330 | 8,12 | 46,58 | 38,20 | 39,77 | 38,15 | 18,91 a 51,72 | 4,77 |
| 10:00 a 10:30 | 3331 | 8,12 | 48,15 | 29,79 | 26,38 | 29,60 | 18,11 a 40,29 | 3,52 |
| 10:30 a 11:00 | 3360 | 8,19 | 42,86 | 12,00 | 9,80 | 12,03 | 3,75 a 18,40 | 1,38 |
| 11:00 a 11:30 | 3360 | 8,19 | 45,71 | 4,88 | 5,24 | 4,95 | 1,80 a 8,97 | 0,61 |
| 11:30 a 12:00 | 3360 | 8,19 | 47,35 | 2,82 | 3,21 | 2,83 | 0,76 a 7,21 | 0,36 |
| 12:00 a 12:30 | 3360 | 8,19 | 39,97 | 2,17 | 2,65 | 2,20 | 0,56 a 6,73 | 0,29 |
| 12:30 a 13:00 | 3320 | 8,09 | 34,64 | 3,04 | 3,14 | 3,08 | 0,93 a 4,61 | 0,38 |
| 13:00 a 13:30 | 3300 | 8,04 | 41,55 | 2,59 | 2,62 | 2,65 | 0,71 a 5,85 | 0,33 |
| 13:30 a 14:00 | 3300 | 8,04 | 41,21 | 2,02 | 2,67 | 2,04 | 0,29 a 6,17 | 0,28 |
| 14:00 a 14:30 | 3300 | 8,04 | 37,79 | 0,97 | 1,41 | 0,96 | 0,15 a 5,87 | 0,14 |
| 14:30 a 15:00 | 3300 | 8,04 | 34,30 | 0,51 | 1,44 | 0,51 | 0,00 a 6,68 | 0,10 |
| 15:00 a 15:30 | 3300 | 8,04 | 39,55 | 0,68 | 1,32 | 0,68 | 0,00 a 6,17 | 0,11 |
| 15:30 a 15:40 | 1100 | 2,68 | 42,55 | 0,32 | 0,37 | 0,32 | 0,00 a 1,56 | 0,12 |

La última franja solo llega a las 15:40, porque las etiquetas no cruzan el cierre. Razón top / todas usa el promedio de las 60 corridas.

Tres medidas para leerlo.

- Una regla que solo mira la franja, con la proporción de etiquetas 1 de cada franja en validación, da AUC 0,552. Esa cifra es optimista, porque usa el mismo tramo que evalúa. Las corridas dan AUC de mediana 0,551.
- Dentro de cada franja, el AUC promedio ponderado de las corridas va de 0,498 a 0,535, con mediana 0,531. Queda algo de orden después de quitar la hora, y es menor.
- Solo por la mezcla de franjas, el 10 % superior tendría 45,54 % de etiquetas 1 en promedio. La precisión observada es 49,53 %, y la base 41,68 %.

### Volatilidad condicional en las muestras superiores

La columna g es el logaritmo de la varianza GARCH estandarizado con entrenamiento. Es la misma entrada de las versiones 2 y 3.

| Medida | Valor |
| --- | --- |
| g media de todas las muestras de validación | -0,063 |
| g media de la franja de 09:30 a 10:00 | 1,655 |
| g media de la franja de 10:00 a 10:30 | 0,935 |
| g media del 10 % superior, promedio de las 60 corridas | 1,422 |
| Spearman entre probabilidad y g, mediana de las 60 corridas | 0,853 |
| Spearman entre probabilidad y g, mínimo y máximo | 0,107 y 0,951 |

Esto describe validación de META con h = 20. No prueba la causa de la concentración. La posición del minuto es una de las entradas del modelo, y la versión 1 no recibe g.

## Opciones para el umbral

**Umbral elegido en validación.** El capítulo III cambia, porque fija el umbral en 0,5. Las corridas del piloto se reutilizan. Con este dato queda vacía, porque el F1 de las tres versiones se iguala con el de predecir siempre 1 y la estrategia abriría una posición en casi cada barra, pagando el costo en todas. No la recomiendo.

**Ponderación de la clase positiva.** El capítulo III cambia, porque dice que el desbalance se reporta y no se corrige, y también la decisión 12. Las 60 corridas no se reutilizan y el piloto se repite, unas 1,1 horas. Debería acercar las probabilidades a 0,5 y subir la proporción de positivos, pero no está medido, y aumentaría las operaciones y su costo.

**Mantener y reportar.** El capítulo III no cambia y las 60 corridas se reutilizan. La tesis tendría que declarar que todas las corridas quedan bajo el F1 de predecir siempre 1 y que muchas operan poco. La comparación entre versiones sigue siendo pareada y válida. En otras acciones pueden aparecer casos de decisión 11 o de Sharpe 0, y el Sharpe 0 ya tiene tabla aparte (decisión 10). Es la opción que recomiendo, porque respeta el protocolo aprobado y no ajusta el diseño después de ver los resultados.
