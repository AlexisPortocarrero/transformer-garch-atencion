# Ficha de modelo, versión 3

Secciones de Mitchell et al. (2019). Generada por `python -m src.eval.fichas` desde `results/train/registro_corridas.csv`, `results/eval/resumen.csv`, `results/prep/etiquetas.csv` y `results/eda/cortes.csv`.

## Detalles del modelo

- Desarrollador. Sebastian Portocarrero Huanca, tesis de Ingeniería de Software, Universidad San Ignacio de Loyola.
- Fecha. Entrenamientos finales entre 2026-11-02T10:52:22-05:00 y 2026-11-02T12:29:41-05:00. Evaluación en prueba el 02/11/2026.
- Versión. GARCH dentro de la atención, la propuesta. A los logits de atención se suma λ_{l,h} · g(σ²_j) antes del softmax, con un λ aprendible por cabeza y capa inicializado en 0. Con todos los λ en 0 es igual a la versión 1.
- Tipo. Encoder Transformer pre-norm con codificación posicional sinusoidal fija, clasificación binaria con el último token, ventana de 60 barras de un minuto. Pérdida `BCEWithLogitsLoss` sin `pos_weight`, AdamW con `weight_decay` 0,01, parada temprana con paciencia 5 sobre la pérdida de validación y máximo de 50 épocas.
- Entorno. Python 3.13.3, PyTorch 2.14.1+cu130, arch 8.0.0, CUDA 13.0, NVIDIA GeForce RTX 5070. Commit de entrenamiento a28e3d29d67a308af01059ef94c5fb1cc5ed482c.
- Un modelo por acción, horizonte y semilla (0, 1 y 2), 45 en total. Configuración elegida por la menor pérdida de validación entre 20 sorteadas.

| Acción | h (min) | Configuración | Capas | Cabezas | Dimensión | Tasa | Lote | Dropout | Parámetros |
|---|---|---|---|---|---|---|---|---|---|
| META | 10 | 17 | 1 | 2 | 64 | 0,0001 | 512 | 0,2 | 50 499 |
| META | 20 | 0 | 3 | 8 | 32 | 0,0001 | 1024 | 0,0 | 38 393 |
| META | 30 | 3 | 4 | 2 | 64 | 0,0001 | 512 | 0,0 | 200 457 |
| AMZN | 10 | 5 | 2 | 2 | 32 | 0,0001 | 1024 | 0,1 | 25 669 |
| AMZN | 20 | 4 | 2 | 2 | 64 | 0,0003 | 256 | 0,2 | 100 485 |
| AMZN | 30 | 14 | 1 | 4 | 32 | 0,0001 | 1024 | 0,2 | 12 965 |
| GOOGL | 10 | 10 | 3 | 8 | 64 | 0,0003 | 1024 | 0,2 | 150 489 |
| GOOGL | 20 | 7 | 1 | 4 | 128 | 0,0001 | 1024 | 0,1 | 199 301 |
| GOOGL | 30 | 13 | 3 | 2 | 128 | 0,0010 | 256 | 0,0 | 595 847 |
| NVDA | 10 | 18 | 1 | 2 | 64 | 0,0001 | 512 | 0,0 | 50 499 |
| NVDA | 20 | 7 | 1 | 4 | 128 | 0,0001 | 1024 | 0,1 | 199 301 |
| NVDA | 30 | 17 | 1 | 2 | 64 | 0,0001 | 512 | 0,2 | 50 499 |
| MSFT | 10 | 14 | 1 | 4 | 32 | 0,0001 | 1024 | 0,2 | 12 965 |
| MSFT | 20 | 14 | 1 | 4 | 32 | 0,0001 | 1024 | 0,2 | 12 965 |
| MSFT | 30 | 17 | 1 | 2 | 64 | 0,0001 | 512 | 0,2 | 50 499 |

- Más información. Informe de tesis y `docs/DECISIONES.md`. Licencia MIT. Consultas al autor.

## Uso previsto

- Uso principal. Comparar en un experimento controlado el efecto de dónde entra la varianza condicional GARCH en un Transformer que clasifica oportunidades de compra intradía.
- Usuarios previstos. El autor, el asesor y el jurado de la tesis.
- Fuera de alcance. Operar con dinero real, recomendar inversiones, usar otras acciones, otros periodos u otra frecuencia de barras, y cualquier uso sin repetir la evaluación.

## Factores

- Factores relevantes. Acción, horizonte, semilla, minuto de la sesión y nivel de volatilidad.
- Factores evaluados. Acción (META, AMZN, GOOGL, NVDA, MSFT), horizonte (10, 20 y 30 minutos) y semilla.

## Métricas

- Capacidad predictiva fuera de muestra. F1, precisión, recall y accuracy, con la oportunidad de compra como clase positiva.
- Utilidad económica. Ratio de Sharpe neto de costos, con la tasa DTB3 como tasa libre, y retorno acumulado neto, con un costo de 0,05 % por operación.
- Umbral de decisión. π_train, la proporción de etiquetas 1 del entrenamiento de cada acción y horizonte.
- Variación. Desviación estándar sobre las tres semillas. La comparación entre versiones usa Wilcoxon con corrección de Holm, en `results/eval/wilcoxon.csv`.

## Datos de evaluación

- Conjunto de prueba, de 28/04/2026 a 06/10/2026, 112 sesiones, evaluado una sola vez (`results/eval/LOCK`).
- Mismo preprocesamiento que el entrenamiento, con normalización y parámetros GARCH estimados solo en entrenamiento.

## Datos de entrenamiento

- Entrenamiento de 17/10/2023 a 12/11/2025, 521 sesiones. Validación de 13/11/2025 a 27/04/2026, 112 sesiones.
- Barras de un minuto de Alpaca, feed SIP, ajustadas por splits. Ficha del conjunto en `docs/ficha_datos.md`.
- Proporción de etiquetas 1, cinco acciones juntas. h = 10, entrenamiento 38,02 %, prueba 38,37 %; h = 20, entrenamiento 41,68 %, prueba 41,65 %; h = 30, entrenamiento 43,36 %, prueba 43,06 %.

## Análisis cuantitativos

Media y, entre paréntesis, desviación estándar sobre las tres semillas, en el conjunto de prueba.

| Acción | h (min) | F1 | Precisión | Recall | Accuracy | Sharpe neto | Retorno acumulado neto |
|---|---|---|---|---|---|---|---|
| META | 10 | 0,506 (0,013) | 0,418 (0,001) | 0,642 (0,043) | 0,513 (0,008) | −9,81 (0,37) | −10,690 (0,654) |
| META | 20 | 0,518 (0,012) | 0,438 (0,003) | 0,635 (0,042) | 0,510 (0,009) | −4,54 (0,45) | −8,652 (1,030) |
| META | 30 | 0,512 (0,018) | 0,443 (0,002) | 0,610 (0,051) | 0,512 (0,007) | −2,95 (0,36) | −7,073 (1,083) |
| AMZN | 10 | 0,470 (0,003) | 0,406 (0,000) | 0,557 (0,008) | 0,527 (0,001) | −13,78 (0,27) | −11,286 (0,085) |
| AMZN | 20 | 0,498 (0,045) | 0,427 (0,010) | 0,613 (0,137) | 0,504 (0,030) | −8,13 (1,90) | −12,130 (3,759) |
| AMZN | 30 | 0,477 (0,008) | 0,440 (0,005) | 0,521 (0,025) | 0,518 (0,008) | −4,86 (0,58) | −9,392 (1,287) |
| GOOGL | 10 | 0,491 (0,006) | 0,416 (0,003) | 0,599 (0,023) | 0,526 (0,007) | −11,95 (0,53) | −11,301 (0,624) |
| GOOGL | 20 | 0,471 (0,033) | 0,451 (0,003) | 0,498 (0,073) | 0,528 (0,008) | −5,15 (0,52) | −8,420 (1,079) |
| GOOGL | 30 | 0,464 (0,042) | 0,471 (0,004) | 0,461 (0,077) | 0,532 (0,004) | −2,96 (0,31) | −5,462 (0,777) |
| NVDA | 10 | 0,381 (0,041) | 0,437 (0,003) | 0,341 (0,062) | 0,567 (0,008) | −8,10 (0,58) | −7,990 (1,267) |
| NVDA | 20 | 0,327 (0,066) | 0,448 (0,001) | 0,264 (0,088) | 0,555 (0,009) | −4,97 (0,27) | −7,136 (1,871) |
| NVDA | 30 | 0,413 (0,023) | 0,459 (0,001) | 0,376 (0,037) | 0,539 (0,002) | −4,02 (0,06) | −9,506 (0,243) |
| MSFT | 10 | 0,523 (0,003) | 0,399 (0,001) | 0,757 (0,016) | 0,477 (0,006) | −16,07 (0,36) | −14,191 (0,393) |
| MSFT | 20 | 0,539 (0,015) | 0,438 (0,005) | 0,705 (0,066) | 0,500 (0,016) | −7,63 (0,89) | −11,784 (1,618) |
| MSFT | 30 | 0,503 (0,053) | 0,454 (0,004) | 0,575 (0,131) | 0,516 (0,016) | −4,11 (0,77) | −8,439 (2,048) |
| Media de las cinco | 10 | 0,474 (0,054) | 0,415 (0,014) | 0,579 (0,145) | 0,522 (0,030) | −11,94 (2,94) | −11,091 (2,131) |
| Media de las cinco | 20 | 0,471 (0,085) | 0,440 (0,010) | 0,543 (0,176) | 0,520 (0,025) | −6,08 (1,76) | −9,624 (2,720) |
| Media de las cinco | 30 | 0,474 (0,046) | 0,453 (0,012) | 0,509 (0,107) | 0,523 (0,013) | −3,78 (0,86) | −7,974 (1,898) |

## Consideraciones éticas

- Los datos son precios y volúmenes de mercado, sin datos personales.
- Un usuario podría leer las salidas como recomendaciones de compra. El modelo no se pone en operación y la ficha lo excluye de ese uso.

## Advertencias y recomendaciones

- El GARCH(1,1) no modela asimetría, periodicidad intradía ni el salto entre cierre y apertura, y no se entrena de extremo a extremo.
- El costo es fijo y no incluye deslizamiento ni impacto de mercado. Las posiciones superpuestas usan 1/h del capital (decisión 10).
- Comparar el F1 con el de predecir siempre 1 en `results/eval/complementario/triviales.csv` antes de leerlo como capacidad predictiva.
- Los tiempos de entrenamiento por época y de inferencia por barra con la GPU libre no se midieron todavía (decisión 25).
