# Transformer con atención modulada por volatilidad GARCH

Sistema de clasificación intradía de oportunidades de compra en acciones tecnológicas estadounidenses (META, AMZN, GOOGL, NVDA y MSFT) con barras de un minuto. Compara tres versiones de un encoder Transformer:

1. Sin estructura de volatilidad (control).
2. Varianza condicional GARCH(1,1) como característica de entrada.
3. Varianza condicional GARCH dentro de la atención: `logit_ij = q_i·k_j/√d + λ_{l,h} · g(σ²_j)`, con un λ aprendible por cabeza y capa.

Una barra es oportunidad de compra cuando el retorno logarítmico a h minutos (h = 10, 20, 30) supera el costo de ida y vuelta de 0,05 %.

## Estructura

- `src/data`: limpieza, etiquetas, partición cronológica y normalización.
- `src/garch`: estimación GARCH(1,1) por acción sobre el tramo de entrenamiento.
- `src/models`: las tres versiones del Transformer, con una sola implementación de la atención.
- `src/train`: búsqueda aleatoria, parada temprana, semillas y registro de experimentos.
- `src/eval`: indicadores de clasificación, estrategia simulada neta de costos y prueba de Wilcoxon con corrección de Holm.
- `src/eda`, `src/info`, `src/lab`, `src/libro`: análisis descriptivo y análisis exploratorios posteriores a la evaluación.
- `results`: resultados agregados, parámetros GARCH, métricas y prueba de hipótesis.
- `docs/ficha_datos.md` y `docs/fichas_modelo`: ficha del conjunto de datos y fichas de modelo.
- `tests`: pruebas automáticas (`pytest`).

## Datos

Los datos crudos no se incluyen. Las condiciones de Alpaca prohíben redistribuirlos. Se descargan de la API de Alpaca (feed SIP, ajuste por splits, 6 de octubre de 2023 a 6 de octubre de 2026) con credenciales propias en un archivo `.env` (`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`). `data/raw/manifest.csv` lista el símbolo, el mes, las fechas y el hash SHA-256 de cada archivo crudo, para verificar una descarga propia.

## Entorno

Python 3.13, PyTorch 2.14.1 con CUDA 13.0, arch 8.0.0, pandas 3.0.6 y SciPy 1.18.1.

```
pip install -r requirements.txt
pytest
```

## Licencia

MIT. Ver `LICENSE`.
