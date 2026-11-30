# Ficha de modelo, versión 2

Secciones de Mitchell et al. (2019). Generada por `python -m src.eval.fichas` desde `results/train/registro_corridas.csv`, `results/eval/resumen.csv`, `results/prep/etiquetas.csv` y `results/eda/cortes.csv`.

## Detalles del modelo

- Desarrollador. Sebastian Portocarrero Huanca, tesis de Ingeniería de Software, Universidad San Ignacio de Loyola.
- Fecha. Entrenamientos finales entre 2026-11-02T10:50:17-05:00 y 2026-11-02T12:28:10-05:00. Evaluación en prueba el 02/11/2026.
- Versión. GARCH por entrada. La varianza condicional GARCH(1,1), transformada como g(σ²), entra como quinta característica de cada barra. La atención no recibe término de volatilidad.
- Tipo. Encoder Transformer pre-norm con codificación posicional sinusoidal fija, clasificación binaria con el último token, ventana de 60 barras de un minuto. Pérdida `BCEWithLogitsLoss` sin `pos_weight`, AdamW con `weight_decay` 0,01, parada temprana con paciencia 5 sobre la pérdida de validación y máximo de 50 épocas.
- Entorno. Python 3.13.3, PyTorch 2.14.1+cu130, arch 8.0.0, CUDA 13.0, NVIDIA GeForce RTX 5070. Commit de entrenamiento a28e3d29d67a308af01059ef94c5fb1cc5ed482c.
- Un modelo por acción, horizonte y semilla (0, 1 y 2), 45 en total. Configuración elegida por la menor pérdida de validación entre 20 sorteadas.

| Acción | h (min) | Configuración | Capas | Cabezas | Dimensión | Tasa | Lote | Dropout | Parámetros |
|---|---|---|---|---|---|---|---|---|---|
| META | 10 | 17 | 1 | 2 | 64 | 0,0001 | 512 | 0,2 | 50 561 |
| META | 20 | 2 | 1 | 2 | 32 | 0,0010 | 1024 | 0,1 | 12 993 |
| META | 30 | 3 | 4 | 2 | 64 | 0,0001 | 512 | 0,0 | 200 513 |
| AMZN | 10 | 6 | 1 | 8 | 128 | 0,0003 | 512 | 0,0 | 199 425 |
| AMZN | 20 | 0 | 3 | 8 | 32 | 0,0001 | 1024 | 0,0 | 38 401 |
| AMZN | 30 | 14 | 1 | 4 | 32 | 0,0001 | 1024 | 0,2 | 12 993 |
| GOOGL | 10 | 5 | 2 | 2 | 32 | 0,0001 | 1024 | 0,1 | 25 697 |
| GOOGL | 20 | 17 | 1 | 2 | 64 | 0,0001 | 512 | 0,2 | 50 561 |
| GOOGL | 30 | 13 | 3 | 2 | 128 | 0,0010 | 256 | 0,0 | 595 969 |
| NVDA | 10 | 0 | 3 | 8 | 32 | 0,0001 | 1024 | 0,0 | 38 401 |
| NVDA | 20 | 17 | 1 | 2 | 64 | 0,0001 | 512 | 0,2 | 50 561 |
| NVDA | 30 | 17 | 1 | 2 | 64 | 0,0001 | 512 | 0,2 | 50 561 |
| MSFT | 10 | 9 | 1 | 4 | 32 | 0,0010 | 512 | 0,2 | 12 993 |
| MSFT | 20 | 19 | 1 | 4 | 32 | 0,0003 | 512 | 0,2 | 12 993 |
| MSFT | 30 | 19 | 1 | 4 | 32 | 0,0003 | 512 | 0,2 | 12 993 |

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
| META | 10 | 0,507 (0,004) | 0,417 (0,003) | 0,647 (0,019) | 0,511 (0,007) | −10,13 (0,39) | −10,871 (0,582) |
| META | 20 | 0,517 (0,009) | 0,437 (0,004) | 0,633 (0,036) | 0,510 (0,010) | −4,50 (0,39) | −8,694 (0,970) |
| META | 30 | 0,517 (0,011) | 0,441 (0,002) | 0,626 (0,035) | 0,508 (0,006) | −3,08 (0,20) | −7,560 (0,867) |
| AMZN | 10 | 0,487 (0,007) | 0,400 (0,003) | 0,624 (0,031) | 0,506 (0,011) | −15,51 (1,04) | −12,871 (0,787) |
| AMZN | 20 | 0,489 (0,011) | 0,424 (0,002) | 0,579 (0,034) | 0,507 (0,007) | −8,16 (0,28) | −11,985 (0,762) |
| AMZN | 30 | 0,449 (0,015) | 0,446 (0,004) | 0,453 (0,033) | 0,530 (0,006) | −4,00 (0,60) | −7,605 (1,153) |
| GOOGL | 10 | 0,469 (0,009) | 0,424 (0,003) | 0,526 (0,028) | 0,546 (0,007) | −10,50 (0,56) | −9,545 (0,596) |
| GOOGL | 20 | 0,477 (0,007) | 0,452 (0,003) | 0,505 (0,018) | 0,529 (0,005) | −5,06 (0,21) | −8,400 (0,523) |
| GOOGL | 30 | 0,475 (0,080) | 0,462 (0,004) | 0,511 (0,180) | 0,520 (0,016) | −3,82 (0,61) | −7,659 (2,412) |
| NVDA | 10 | 0,395 (0,058) | 0,439 (0,001) | 0,366 (0,091) | 0,565 (0,010) | −8,06 (0,66) | −8,317 (1,574) |
| NVDA | 20 | 0,342 (0,017) | 0,442 (0,002) | 0,280 (0,022) | 0,550 (0,001) | −4,97 (0,13) | −7,993 (0,478) |
| NVDA | 30 | 0,465 (0,044) | 0,462 (0,003) | 0,473 (0,083) | 0,535 (0,003) | −3,83 (0,06) | −10,323 (0,418) |
| MSFT | 10 | 0,532 (0,002) | 0,394 (0,001) | 0,816 (0,010) | 0,457 (0,003) | −17,75 (0,34) | −15,612 (0,191) |
| MSFT | 20 | 0,520 (0,011) | 0,440 (0,002) | 0,637 (0,037) | 0,511 (0,006) | −7,09 (0,32) | −10,608 (0,675) |
| MSFT | 30 | 0,534 (0,035) | 0,451 (0,007) | 0,666 (0,123) | 0,503 (0,020) | −4,85 (1,10) | −10,311 (2,739) |
| Media de las cinco | 10 | 0,478 (0,053) | 0,415 (0,017) | 0,596 (0,158) | 0,517 (0,039) | −12,39 (3,80) | −11,443 (2,765) |
| Media de las cinco | 20 | 0,469 (0,068) | 0,439 (0,010) | 0,527 (0,139) | 0,522 (0,018) | −5,96 (1,49) | −9,536 (1,681) |
| Media de las cinco | 30 | 0,488 (0,050) | 0,452 (0,010) | 0,546 (0,126) | 0,519 (0,016) | −3,92 (0,79) | −8,691 (2,028) |

## Consideraciones éticas

- Los datos son precios y volúmenes de mercado, sin datos personales.
- Un usuario podría leer las salidas como recomendaciones de compra. El modelo no se pone en operación y la ficha lo excluye de ese uso.

## Advertencias y recomendaciones

- El GARCH(1,1) no modela asimetría, periodicidad intradía ni el salto entre cierre y apertura, y no se entrena de extremo a extremo.
- El costo es fijo y no incluye deslizamiento ni impacto de mercado. Las posiciones superpuestas usan 1/h del capital (decisión 10).
- Comparar el F1 con el de predecir siempre 1 en `results/eval/complementario/triviales.csv` antes de leerlo como capacidad predictiva.
- Los tiempos de entrenamiento por época y de inferencia por barra con la GPU libre no se midieron todavía (decisión 25).
