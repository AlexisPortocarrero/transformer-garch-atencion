"""Fichas de modelo de las tres versiones según las secciones de Mitchell et al. (2019).

Uso: python -m src.eval.fichas

Las cifras salen de results/train y results/eval. Escribe docs/fichas_modelo/version_{1,2,3}.md.
"""

import pandas as pd

from src.data.etiquetas import HORIZONTES
from src.data.particion import cargar_cortes
from src.eda.datos import RAIZ, SIMBOLOS
from src.paquete.build import INDICADORES, es, fecha

DESTINO = RAIZ / "docs/fichas_modelo"
DESCRIPCION = {
    1: "Grupo de control. Encoder Transformer sobre barras de un minuto normalizadas, sin estructura de volatilidad. La atención no recibe término de volatilidad.",
    2: "GARCH por entrada. La varianza condicional GARCH(1,1), transformada como g(σ²), entra como quinta característica de cada barra. La atención no recibe término de volatilidad.",
    3: "GARCH dentro de la atención, la propuesta. A los logits de atención se suma λ_{l,h} · g(σ²_j) antes del softmax, con un λ aprendible por cabeza y capa inicializado en 0. Con todos los λ en 0 es igual a la versión 1.",
}


def tabla_md(filas: list[dict]) -> str:
    columnas = list(filas[0])
    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    lineas += ["| " + " | ".join(str(f[c]) for c in columnas) + " |" for f in filas]
    return "\n".join(lineas)


def ficha(version: int, finales: pd.DataFrame, resumen: pd.DataFrame, etiquetas: pd.DataFrame, cortes: pd.DataFrame) -> str:
    f = finales[finales["version"] == version]
    primera = f.iloc[0]
    configuraciones = tabla_md(
        [
            {
                "Acción": s,
                "h (min)": h,
                "Configuración": int(g["config"].iloc[0]),
                "Capas": int(g["capas"].iloc[0]),
                "Cabezas": int(g["cabezas"].iloc[0]),
                "Dimensión": int(g["dimension"].iloc[0]),
                "Tasa": es(g["tasa"].iloc[0], 4),
                "Lote": int(g["lote"].iloc[0]),
                "Dropout": es(g["dropout"].iloc[0], 1),
                "Parámetros": es(g["numero_parametros"].iloc[0]),
            }
            for s in SIMBOLOS
            for h in HORIZONTES
            for g in [f[(f["simbolo"] == s) & (f["horizonte"] == h)]]
        ]
    )
    r = resumen[resumen["version"] == version].set_index(["indicador", "simbolo", "horizonte"])
    cuantitativo = tabla_md(
        [
            {
                "Acción": "Media de las cinco" if s == "TODAS" else s,
                "h (min)": h,
                **{
                    nombre: f"{es(r.loc[(i, s, h), 'media'], d)} ({es(r.loc[(i, s, h), 'desviacion'], d)})"
                    for i, (nombre, d) in INDICADORES.items()
                },
            }
            for s in (*SIMBOLOS, "TODAS")
            for h in HORIZONTES
        ]
    )
    c = cortes.set_index("tramo")
    e = etiquetas.groupby(["tramo", "horizonte"])[["etiquetas_1", "muestras_validas"]].sum()
    proporciones = "; ".join(
        f"h = {h}, entrenamiento {es(e.loc[('entrenamiento', h), 'etiquetas_1'] / e.loc[('entrenamiento', h), 'muestras_validas'] * 100, 2)} %, prueba {es(e.loc[('prueba', h), 'etiquetas_1'] / e.loc[('prueba', h), 'muestras_validas'] * 100, 2)} %"
        for h in HORIZONTES
    )
    return f"""# Ficha de modelo, versión {version}

Secciones de Mitchell et al. (2019). Generada por `python -m src.eval.fichas` desde `results/train/registro_corridas.csv`, `results/eval/resumen.csv`, `results/prep/etiquetas.csv` y `results/eda/cortes.csv`.

## Detalles del modelo

- Desarrollador. Sebastian Portocarrero Huanca, tesis de Ingeniería de Software, Universidad San Ignacio de Loyola.
- Fecha. Entrenamientos finales entre {f['fecha_hora'].min()} y {f['fecha_hora'].max()}. Evaluación en prueba el 02/11/2026.
- Versión. {DESCRIPCION[version]}
- Tipo. Encoder Transformer pre-norm con codificación posicional sinusoidal fija, clasificación binaria con el último token, ventana de 60 barras de un minuto. Pérdida `BCEWithLogitsLoss` sin `pos_weight`, AdamW con `weight_decay` 0,01, parada temprana con paciencia 5 sobre la pérdida de validación y máximo de 50 épocas.
- Entorno. Python {primera['python']}, PyTorch {primera['pytorch']}, arch {primera['arch']}, CUDA {primera['cuda']}, {primera['gpu']}. Commit de entrenamiento {primera['commit_hash']}.
- Un modelo por acción, horizonte y semilla (0, 1 y 2), {es(len(f))} en total. Configuración elegida por la menor pérdida de validación entre 20 sorteadas.

{configuraciones}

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

- Conjunto de prueba, de {fecha(c.loc['prueba', 'primera_sesion'])} a {fecha(c.loc['prueba', 'ultima_sesion'])}, {es(c.loc['prueba', 'sesiones'])} sesiones, evaluado una sola vez (`results/eval/LOCK`).
- Mismo preprocesamiento que el entrenamiento, con normalización y parámetros GARCH estimados solo en entrenamiento.

## Datos de entrenamiento

- Entrenamiento de {fecha(c.loc['entrenamiento', 'primera_sesion'])} a {fecha(c.loc['entrenamiento', 'ultima_sesion'])}, {es(c.loc['entrenamiento', 'sesiones'])} sesiones. Validación de {fecha(c.loc['validacion', 'primera_sesion'])} a {fecha(c.loc['validacion', 'ultima_sesion'])}, {es(c.loc['validacion', 'sesiones'])} sesiones.
- Barras de un minuto de Alpaca, feed SIP, ajustadas por splits. Ficha del conjunto en `docs/ficha_datos.md`.
- Proporción de etiquetas 1, cinco acciones juntas. {proporciones}.

## Análisis cuantitativos

Media y, entre paréntesis, desviación estándar sobre las tres semillas, en el conjunto de prueba.

{cuantitativo}

## Consideraciones éticas

- Los datos son precios y volúmenes de mercado, sin datos personales.
- Un usuario podría leer las salidas como recomendaciones de compra. El modelo no se pone en operación y la ficha lo excluye de ese uso.

## Advertencias y recomendaciones

- El GARCH(1,1) no modela asimetría, periodicidad intradía ni el salto entre cierre y apertura, y no se entrena de extremo a extremo.
- El costo es fijo y no incluye deslizamiento ni impacto de mercado. Las posiciones superpuestas usan 1/h del capital (decisión 10).
- Comparar el F1 con el de predecir siempre 1 en `results/eval/complementario/triviales.csv` antes de leerlo como capacidad predictiva.
- Los tiempos de entrenamiento por época y de inferencia por barra con la GPU libre no se midieron todavía (decisión 25).
"""


def main() -> None:
    finales = pd.read_csv(RAIZ / "results/train/registro_corridas.csv").query("semilla != 42")
    resumen = pd.read_csv(RAIZ / "results/eval/resumen.csv")
    etiquetas = pd.read_csv(RAIZ / "results/prep/etiquetas.csv")
    cortes = cargar_cortes()
    DESTINO.mkdir(parents=True, exist_ok=True)
    for version in (1, 2, 3):
        (DESTINO / f"version_{version}.md").write_text(ficha(version, finales, resumen, etiquetas, cortes), encoding="utf-8", newline="\n")
    print(f"Fichas escritas en {DESTINO}")


if __name__ == "__main__":
    main()
