# Finalistas del laboratorio

Generado por `python -m src.lab.finalistas` desde `results/lab/registro.sqlite`. Reglas de `docs/lab/PREREGISTRO.md`, sección 6, con las desviaciones de la sección 8. Δ = primera menos segunda, pareadas por acción, horizonte y semilla, 50 épocas y paciencia 5. V-a elige, V-b confirma. V-b es el tramo de prueba de la primera iteración, ya evaluado una vez, y aquí es validación reutilizada (pregunta 1 de `docs/lab/PREGUNTAS.md`).

## Resultado

Ninguna variante cumple la regla de finalista. Según el preregistro, no hay finalistas. Ninguna variante de atención del equipo 3 ascendió en la ronda 1, y la única candidata, la V3 de la base mejorada con la atención aditiva actual, no mejora a V1 en V-a.

## Base mejorada

`c_base` es `e1_r5_r15`, la base de la primera iteración más los retornos a 5 y 15 minutos sumados dentro de la sesión (hipótesis y fuente en `docs/lab/equipos/equipo1/hipotesis.md`). Mismas configuraciones que V1 en la primera iteración. La tabla compara la base mejorada con la referencia de la primera iteración en META, NVDA y MSFT, y la sensibilidad `c_sens_multi` (con volatilidad realizada) con la base mejorada.

| comparacion | frente_a | pares | d_auc_va | d_perdida_va | pares_auc_va_mejor | d_auc_vb | d_perdida_vb | pares_auc_vb_mejor | d_f1_va | d_f1_vb |
|---|---|---|---|---|---|---|---|---|---|---|
| c_base V1 | ref V1 | 27 | +0.00120 | -0.00018 | 17 | -0.00147 | +0.00045 | 11 | -0.00427 | -0.01000 |
| c_base V2 | ref V2 | 27 | +0.00070 | -0.00010 | 12 | -0.00147 | +0.00029 | 8 | +0.00099 | -0.00202 |
| c_base V3 | ref V3 | 27 | +0.00121 | -0.00018 | 17 | -0.00148 | +0.00045 | 11 | -0.00422 | -0.01001 |
| c_sens_multi V1 | c_base V1 | 27 | -0.00296 | +0.00040 | 6 | +0.00041 | -0.00030 | 17 | +0.00437 | +0.01219 |
| c_sens_multi V2 | c_base V2 | 27 | -0.00217 | +0.00028 | 7 | +0.00087 | -0.00022 | 20 | -0.00186 | +0.00295 |
| c_sens_multi V3 | c_base V3 | 27 | -0.00298 | +0.00040 | 6 | +0.00039 | -0.00030 | 17 | +0.00454 | +0.01236 |

## Candidata de V3 frente a V1 y V2 (ronda 3, cinco acciones)

| comparacion | frente_a | pares | d_auc_va | d_perdida_va | pares_auc_va_mejor | d_auc_vb | d_perdida_vb | pares_auc_vb_mejor | d_f1_va | d_f1_vb |
|---|---|---|---|---|---|---|---|---|---|---|
| c_base V3 | c_base V1 | 45 | -0.00048 | -8.97e-07 | 29 | -6.49e-05 | +2.53e-05 | 25 | -0.00347 | -0.00402 |
| c_base V3 | c_base V2 | 45 | +0.00077 | -0.00018 | 29 | +0.00047 | -6.27e-05 | 28 | -0.00816 | -0.01082 |

Por acción:

| comparacion | frente_a | pares | d_auc_va | d_perdida_va | pares_auc_va_mejor | d_auc_vb | d_perdida_vb | pares_auc_vb_mejor | d_f1_va | d_f1_vb |
|---|---|---|---|---|---|---|---|---|---|---|
| c_base V3, META | c_base V1 | 9 | +9.63e-06 | -5.89e-07 | 5 | -1.01e-05 | +4.70e-07 | 4 | +6.41e-05 | -6.28e-05 |
| c_base V3, META | c_base V2 | 9 | +0.00130 | -0.00015 | 6 | +0.00101 | -0.00012 | 6 | -0.00188 | -0.00160 |
| c_base V3, AMZN | c_base V1 | 9 | +1.90e-05 | -2.93e-06 | 8 | -1.37e-06 | +2.95e-06 | 4 | -2.20e-05 | -9.85e-06 |
| c_base V3, AMZN | c_base V2 | 9 | +5.74e-05 | -7.78e-05 | 6 | +0.00282 | -0.00052 | 9 | -0.00602 | -0.00800 |
| c_base V3, GOOGL | c_base V1 | 9 | -0.00244 | +3.50e-06 | 3 | -0.00033 | +0.00012 | 4 | -0.01735 | -0.01999 |
| c_base V3, GOOGL | c_base V2 | 9 | -0.00032 | -0.00031 | 3 | -0.00025 | -0.00018 | 3 | -0.00232 | -0.00258 |
| c_base V3, NVDA | c_base V1 | 9 | +8.66e-06 | -1.03e-06 | 7 | +4.22e-06 | -8.15e-07 | 6 | -1.73e-05 | +1.09e-05 |
| c_base V3, NVDA | c_base V2 | 9 | +4.01e-05 | +5.66e-05 | 5 | -0.00314 | +0.00059 | 1 | -0.02224 | -0.02791 |
| c_base V3, MSFT | c_base V1 | 9 | +1.72e-05 | -3.44e-06 | 6 | +1.17e-05 | -1.32e-07 | 7 | -1.61e-05 | -6.92e-05 |
| c_base V3, MSFT | c_base V2 | 9 | +0.00275 | -0.00043 | 9 | +0.00193 | -7.75e-05 | 9 | -0.00832 | -0.01401 |

## Exploratorias (no compiten)

Las dos variantes de atención más cercanas al umbral de la ronda 1, sobre la base mejorada, en META, NVDA y MSFT.

| comparacion | frente_a | pares | d_auc_va | d_perdida_va | pares_auc_va_mejor | d_auc_vb | d_perdida_vb | pares_auc_vb_mejor | d_f1_va | d_f1_vb |
|---|---|---|---|---|---|---|---|---|---|---|
| c_base_e3_aditiva_t100 V3 | c_base V1 | 27 | -0.00053 | +1.73e-05 | 14 | -0.00032 | +2.55e-05 | 14 | -0.00367 | -0.00288 |
| c_base_e3_aditiva_t100 V3 | c_base V2 | 27 | +0.00082 | -0.00016 | 21 | -0.00039 | +0.00016 | 11 | -0.01449 | -0.01735 |
| c_base_e3_red_g V3 | c_base V1 | 27 | +4.80e-05 | -2.17e-05 | 16 | -0.00055 | +0.00011 | 10 | -0.00596 | -0.00395 |
| c_base_e3_red_g V3 | c_base V2 | 27 | +0.00140 | -0.00020 | 22 | -0.00062 | +0.00024 | 12 | -0.01678 | -0.01841 |

## Descartadas en la ronda 1

| variante | version | d_auc_va | d_perdida_va | motivo |
|---|---|---|---|---|
| e1_todo | 1 | +0.00380 | -0.00034 | ascendió, excluida por volatilidad realizada en V1 (desviación 1) |
| e1_multi | 1 | +0.00377 | -0.00051 | ascendió, excluida por volatilidad realizada en V1 (desviación 1) |
| e1_r5_r15 | 1 | +0.00283 | -0.00033 | ascendió, base mejorada |
| e1_multi_l240 | 1 | +0.00282 | -0.00038 | ascendió, excluida por costo de 240 barras (desviación 2) |
| e1_multi_l120 | 1 | +0.00271 | -0.00024 | cumplió la regla, fuera del máximo de 4 (desviación 5) |
| e1_sesion_multi | 1 | +0.00219 | -0.00023 | cumplió la regla, fuera del máximo de 4 (desviación 5) |
| e1_l240 | 1 | +0.00193 | -0.00017 | cumplió la regla, fuera del máximo de 4 (desviación 5) |
| e1_r5_r15_l120 | 1 | +0.00135 | -0.00011 | Δ AUC +0.00135 no supera 0.00172 |
| e1_vwap | 1 | +0.00082 | -0.00019 | Δ AUC +0.00082 no supera 0.00172 |
| e1_r30_r60 | 1 | +0.00049 | -0.00021 | Δ AUC +0.00049 no supera 0.00172 |
| e1_l120 | 1 | -0.00025 | +0.00018 | Δ AUC -0.00025 no supera 0.00172 |
| e1_apertura | 1 | -0.00090 | +0.00014 | Δ AUC -0.00090 no supera 0.00172 |
| e1_rv_l120 | 1 | -0.00123 | +0.00015 | Δ AUC -0.00123 no supera 0.00172 |
| e1_volrel_rv | 1 | -0.00179 | +4.79e-05 | Δ AUC -0.00179 no supera 0.00172 |
| e1_rv | 1 | -0.00214 | +0.00022 | Δ AUC -0.00214 no supera 0.00172 |
| e1_operaciones | 1 | -0.00220 | +0.00053 | Δ AUC -0.00220 no supera 0.00172 |
| e1_volrel | 1 | -0.00228 | +0.00032 | Δ AUC -0.00228 no supera 0.00172 |
| e1_rv_periodica | 1 | -0.00315 | +0.00031 | Δ AUC -0.00315 no supera 0.00172 |
| e1_sesion_l120 | 1 | -0.00963 | +0.00120 | Δ AUC -0.00963 no supera 0.00172 |
| e1_sesion | 1 | -0.00994 | +0.00119 | Δ AUC -0.00994 no supera 0.00172 |
| e2_dropout_02 | 1 | +0.00154 | +0.00011 | Δ AUC +0.00154 no supera 0.00172 |
| e2_dropout_01 | 1 | +0.00146 | +2.44e-05 | Δ AUC +0.00146 no supera 0.00172 |
| e2_capas_1 | 1 | +0.00113 | -0.00011 | Δ AUC +0.00113 no supera 0.00172 |
| e2_cabezas_2 | 1 | +0.00110 | -9.61e-05 | Δ AUC +0.00110 no supera 0.00172 |
| e2_dimension_64 | 1 | +0.00095 | +2.21e-05 | Δ AUC +0.00095 no supera 0.00172 |
| e2_wd_1 | 1 | +0.00056 | -1.82e-05 | Δ AUC +0.00056 no supera 0.00172 |
| e2_calentamiento | 1 | +0.00029 | +1.10e-06 | Δ AUC +0.00029 no supera 0.00172 |
| e2_lote_512 | 1 | +0.00022 | -2.79e-05 | Δ AUC +0.00022 no supera 0.00172 |
| e2_wd_01 | 1 | +1.83e-05 | +2.62e-06 | Δ AUC +0.00002 no supera 0.00172 |
| e2_recorte_1 | 1 | -2.86e-06 | -4.47e-07 | Δ AUC -0.00000 no supera 0.00172 |
| e2_coseno | 1 | -0.00137 | +0.00028 | Δ AUC -0.00137 no supera 0.00172 |
| e2_calentamiento_coseno | 1 | -0.00147 | +0.00031 | Δ AUC -0.00147 no supera 0.00172 |
| e3_aditiva_t100 | 3 | +0.00095 | -9.76e-05 | Δ AUC +0.00095 no supera 0.00172 |
| e3_red_g | 3 | +0.00095 | -0.00013 | Δ AUC +0.00095 no supera 0.00172 |
| e3_red_ij | 3 | +0.00079 | -8.85e-05 | Δ AUC +0.00079 no supera 0.00172 |
| e3_extremos | 3 | +0.00054 | -4.32e-05 | Δ AUC +0.00054 no supera 0.00172 |
| e3_regimen | 3 | +0.00043 | -3.83e-05 | Δ AUC +0.00043 no supera 0.00172 |
| e3_compuerta | 3 | +0.00042 | -2.20e-05 | Δ AUC +0.00042 no supera 0.00172 |
| e3_aditiva_t10 | 3 | +0.00035 | -3.32e-05 | Δ AUC +0.00035 no supera 0.00172 |
| e3_bilineal_ij | 3 | +0.00025 | -2.13e-05 | Δ AUC +0.00025 no supera 0.00172 |
| e3_recencia_sigma | 3 | +0.00016 | -2.02e-05 | Δ AUC +0.00016 no supera 0.00172 |
| e3_diferencia_ij | 3 | +7.81e-05 | -1.31e-05 | Δ AUC +0.00008 no supera 0.00172 |
| e3_temperatura | 3 | -0.00011 | +1.12e-05 | Δ AUC -0.00011 no supera 0.00172 |
| e3_aditiva_init | 3 | -0.00022 | +2.87e-05 | Δ AUC -0.00022 no supera 0.00172 |

