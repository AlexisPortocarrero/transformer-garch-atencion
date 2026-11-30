# Revisión del árbitro, ronda 1

Revisión de solo lectura del código de `src/lab/` y del registro (`results/lab/registro_corridas.csv`, `registro_epocas.csv`, `posiciones.md`, `posiciones_r1.csv`) hecha el 2026-11-07. No se modificó ningún otro archivo, no se usó la GPU y no se ejecutó la cola. El recálculo se hizo con un script propio fuera del repositorio.

## Hallazgos graves

Ninguno. No se encontró ninguna vía por la que el arnés o una variante lea `test.parquet`, `garch_test.parquet` o datos posteriores al 2026-10-06, ni una entrada que use información futura.

## Hallazgos medios

1. **La desviación 1 omite a `e1_l240`.** `e1_l240` cumplió la regla de ascenso (Δ AUC +0,00193 frente al umbral de 0,00172, Δ pérdida −0,00017), no usa ninguna medida de volatilidad y quedó fuera solo por el máximo de 4, que ocuparon tres variantes que la desviación descarta después por meter volatilidad realizada en V1. La decisión final se sostiene igual, porque `e1_r5_r15` tiene más Δ AUC (+0,00283) y `e1_l240` cuesta 47,1 s por época, el mismo argumento de costo de la desviación 2. Pero el texto no la nombra, y un jurado preguntaría por qué no se combinó. Recomendación, agregar una línea a la sección 8 del preregistro.
2. **Las variantes del equipo 1 con volatilidad realizada compitieron en V1.** `src/lab/variantes/equipo1/__init__.py:92-114` las define con `compite=True`, y su exclusión de la base se decidió después de ver los resultados (desviación 1). La hipótesis del equipo 1 ya había avisado del riesgo (`docs/lab/equipos/equipo1/hipotesis.md:74`), y la opción tomada es la conservadora. Conviene declararlo en la tesis como decisión posterior a la ronda 1.
3. **V-b se mostró en la tabla de la ronda 1.** `src/lab/posiciones.py:44` y `src/lab/posiciones.py:83` calculan y publican Δ AUC y Δ pérdida en V-b en `posiciones.md` antes de la decisión de la base mejorada, y la sección 1 del preregistro dice que V-b solo confirma ascensos. No hay indicio de que haya influido, porque la base elegida tiene el peor Δ AUC en V-b de las cuatro que ascendieron (−0,00664). Recomendación, declararlo y ocultar V-b en las tablas de elección de las rondas siguientes.

## Hallazgos bajos

1. Todas las corridas de la ronda 1 tienen `commit_hash` igual a `676a8b5...+cambios` (`src/lab/cola.py:125`), porque `src/lab/` no estaba en git al correr. La firma (`src/lab/variante.py:58-71`) cubre el código de la variante, no el de `bucle.py` ni `datos.py`. El código quedó después en el commit 44a1492.
2. La corrida `ref__v1_META_h20_s0_e50_p5` viene de la reproducción, con firma `0d4a472dfc2a8b34`, y la ronda 2 la reutiliza como par de V2 y V3, que tienen firma `8bade9f879fc438b` (`src/lab/cola.py:80-81`, el identificador no incluye la firma). Su hash de pesos coincide con `v1_META_h20_c00_s0` de la primera iteración, así que el comportamiento es el de la referencia.
3. `construir()` del equipo 3 vuelve al sorteo normal sin avisar si no encuentra la atención que reemplaza (`src/lab/variantes/equipo3/atenciones.py:269-271`). La hipótesis del equipo 3 dice que "lo detecta" (`docs/lab/equipos/equipo3/hipotesis.md:34`). Es la pregunta 6.
4. Las variantes del equipo 3 cambian la tasa de sus parámetros de volatilidad, 10 o 100 veces la del modelo (`src/lab/variantes/equipo3/__init__.py:14`, `:18`, `:23-26`). Solo afecta a parámetros que V1 no tiene y está documentado, pero la sección 5 dice que el equipo 3 no cambia el entrenamiento.
5. `e3_recencia_sigma` agrega la distancia |i − j| multiplicada por g_i (`atenciones.py:177-181`) y `e3_compuerta` actúa sobre la salida de la cabeza (`atenciones.py:237-238`). Las dos usan solo g como volatilidad y quedan dentro del alcance. Ninguna ascendió.
6. `e2_cabezas_2` y las de dropout cambian hiperparámetros de la atención (`src/lab/variantes/equipo2.py:16-17`, `:27`), igual para las tres versiones y sin tocar el punto donde entra g. Se acepta como tamaño y regularización del modelo.
7. La columna `entradas` del registro no cuenta g en V2 (`src/lab/cola.py:223`). El +1 se ve en `numero_parametros`, 38 401 en V2 frente a 38 369 en V1.
8. `PROHIBIDOS` (`src/lab/datos.py:28`) no se usa en el código. La protección real es que ninguna ruta del laboratorio apunta a esos archivos, más la prueba `test_construir_no_abre_prueba_ni_fechas_posteriores`.

## Lo que se verificó sin hallazgos

* Datos. `construir_tabla` lee solo `data/raw` y se detiene si hay barras posteriores al 2026-10-06 (`src/lab/datos.py:64-68`), y la caché se revisa al cargar (`src/lab/datos.py:81`). Las cinco cachés terminan el 2026-10-06, con 521, 112 y 112 sesiones en entrenamiento, V-a y V-b. Normalización y GARCH con estadísticos y parámetros de entrenamiento, con control del backcast (`src/lab/datos.py:48-58`, `:103`).
* Entradas. Las funciones solo ven `COLUMNAS_ENTRADAS`, sin etiquetas, retornos a horizonte, máscaras ni GARCH (`src/lab/datos.py:31-34`, `:85-86`). Las sumas del equipo 1 usan filas t − k + 1 a t de la misma sesión (`entradas.py:35-40`), los perfiles por minuto y el piso solo entrenamiento (`entradas.py:53-61`, `:92`), y la normalización por sesión usa la sesión anterior con el único `shift`, positivo (`entradas.py:126`).
* Selección. V-b se evalúa una sola vez, después del entrenamiento, con los pesos elegidos en V-a (`src/lab/cola.py:212`). En las 184 corridas del registro, la época elegida es el mínimo de la pérdida en V-a de `registro_epocas.csv`, el número de épocas coincide y la parada respeta la paciencia, sin ninguna discrepancia. Los diagnósticos del equipo 0 solo tocan filas y etiquetas de entrenamiento (`src/lab/cola.py:155-173`).
* Equidad. En la ronda 1, las 24 corridas del equipo 3 son de V3 y solo cambian atención, `tasa_volatilidad`, `nombres_volatilidad` y `solo_version=3`. Las del equipo 1 solo cambian entradas y longitud, y las del equipo 2 solo su campo. Todos los pares usan la misma acción, horizonte, semilla, 8 épocas, paciencia 3 y la configuración de V1 (3 capas, 8 cabezas, dimensión 32, tasa 0,0001, lote 1 024, dropout 0), salvo el campo que cambia la variante. En todo el registro, V1, V2 y V3 de una misma variante, acción, horizonte, semilla y épocas tienen los mismos capas, cabezas, dimensión, tasa, lote, dropout, longitud y entradas.

## Recálculo de la ronda 1

V1 de referencia en META, h = 20, 8 épocas y paciencia 3 dio AUC en V-a de 0,550641 con la semilla 0 y 0,551859 con la semilla 1. La desviación muestral es 0,000861, mayor que el piso de 0,0005, y el umbral es 0,001722.

El recálculo **coincide** con `results/lab/posiciones_r1.csv`. Las 49 filas son las mismas, la diferencia máxima es de 8,9 × 10⁻¹⁷ en Δ AUC y de 9,9 × 10⁻¹⁷ en Δ pérdida, y la regla y los ascensos son idénticos. Cumplen la regla 7 variantes, todas del equipo 1, y ascienden las 4 de mayor Δ AUC. Del equipo 2 y del equipo 3 no asciende ninguna. La mejor del equipo 3 es `e3_aditiva_t100`, con Δ AUC +0,000954.

La desviación 1 está bien descrita con las cifras del registro. Δ AUC de +0,00283 para `e1_r5_r15` y +0,00377 para `e1_multi`, una diferencia de 0,00094, cercana a una desviación de V1. Tres de las cuatro que ascendieron meten volatilidad realizada a 15 y 60 minutos y `e1_r5_r15` es la única sin ella. `e1_multi_l240` tarda 47,1 s por época frente a 4,2 s de la referencia. Del equipo 2 no ascendió ninguna. Le falta la mención de `e1_l240` (hallazgo medio 1).

**Tabla.** *Variantes que cumplieron la regla de ascenso en la ronda 1*

| Variante | Equipo | Δ AUC en V-a | Δ pérdida en V-a | Asciende | Volatilidad realizada |
|---|---|---|---|---|---|
| e1_todo | 1 | +0,00380 | −0,00034 | sí | sí |
| e1_multi | 1 | +0,00377 | −0,00051 | sí | sí |
| e1_r5_r15 | 1 | +0,00283 | −0,00033 | sí, base mejorada | no |
| e1_multi_l240 | 1 | +0,00282 | −0,00038 | sí | sí |
| e1_multi_l120 | 1 | +0,00271 | −0,00024 | no, máximo de 4 | sí |
| e1_sesion_multi | 1 | +0,00219 | −0,00023 | no, máximo de 4 | sí |
| e1_l240 | 1 | +0,00193 | −0,00017 | no, máximo de 4 | no |

Nota. Elaboración propia con `results/lab/registro_corridas.csv`. Δ es la media sobre las semillas 0 y 1 de la variante menos V1 de referencia.
