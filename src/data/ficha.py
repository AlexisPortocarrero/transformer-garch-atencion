"""Paso 9. Ficha del conjunto de datos según Gebru et al. (2021), con las cifras de la corrida."""

from pathlib import Path

import pandas as pd

from src.data.etiquetas import COSTO, HORIZONTES
from src.data.mascara import LARGO_VENTANA
from src.eda.datos import RAIZ, SESIONES_EXCLUIDAS, SIMBOLOS

NOMBRES_TRAMO = {"entrenamiento": "Entrenamiento", "validacion": "Validación", "prueba": "Prueba"}


def entero(valor: float) -> str:
    return f"{int(valor):,}".replace(",", " ")


def porcentaje(valor: float) -> str:
    return f"{100 * valor:.2f}".replace(".", ",")


def tabla_markdown(encabezado: list[str], filas: list[list[str]]) -> str:
    lineas = ["| " + " | ".join(encabezado) + " |", "|" + "---|" * len(encabezado)]
    lineas += ["| " + " | ".join(str(c) for c in f) + " |" for f in filas]
    return "\n".join(lineas)


def tabla_limpieza(limpieza: pd.DataFrame, muestra: pd.DataFrame) -> str:
    unidas = limpieza.merge(muestra, on="simbolo")
    return tabla_markdown(
        ["Acción", "Crudas", "Duplicadas", "Fuera de sesión", "Limpias", "Faltantes", "Excluidas de la muestra", "Muestra", "% de la población"],
        [
            [
                f.simbolo,
                entero(f.barras_crudas),
                entero(f.duplicadas_eliminadas),
                entero(f.fuera_de_sesion_eliminadas),
                entero(f.barras_limpias),
                entero(f.barras_faltantes),
                entero(f.barras_excluidas),
                entero(f.barras),
                porcentaje(f.proporcion_poblacion),
            ]
            for f in unidas.itertuples()
        ],
    )


def tabla_particion(particion: pd.DataFrame) -> str:
    primera = particion[particion["simbolo"] == SIMBOLOS[0]]
    return tabla_markdown(
        ["Tramo", "Archivo", "Primera barra", "Última barra", "Sesiones", *(f"Barras {s}" for s in SIMBOLOS)],
        [
            [
                NOMBRES_TRAMO[f.tramo],
                f"{archivo}.parquet",
                f.primera_barra[:16],
                f.ultima_barra[:16],
                entero(f.sesiones),
                *(
                    entero(particion[(particion["simbolo"] == s) & (particion["tramo"] == f.tramo)]["barras"].iloc[0])
                    for s in SIMBOLOS
                ),
            ]
            for f, archivo in zip(primera.itertuples(), ("train", "val", "test"))
        ],
    )


def tabla_proporciones(etiquetas: pd.DataFrame) -> str:
    filas = []
    for h in HORIZONTES:
        for tramo, nombre in NOMBRES_TRAMO.items():
            parte = etiquetas[(etiquetas["horizonte"] == h) & (etiquetas["tramo"] == tramo)].set_index("simbolo")
            filas.append(
                [
                    h,
                    nombre,
                    *(porcentaje(parte.loc[s, "proporcion_1"]) for s in SIMBOLOS),
                    *(entero(parte.loc[s, "muestras_validas"]) for s in SIMBOLOS),
                ]
            )
    return tabla_markdown(
        ["h", "Tramo", *(f"% de 1 {s}" for s in SIMBOLOS), *(f"Muestras {s}" for s in SIMBOLOS)],
        filas,
    )


def tabla_normalizacion(normalizacion: pd.DataFrame) -> str:
    return tabla_markdown(
        ["Acción", "Característica", "Media", "Desviación", "Observaciones"],
        [
            [f.simbolo, f.caracteristica, f"{f.media:.6g}", f"{f.desviacion:.6g}", entero(f.observaciones)]
            for f in normalizacion.itertuples()
        ],
    )


def tabla_hashes(manifiesto: pd.DataFrame) -> str:
    return tabla_markdown(
        ["Archivo", "Filas", "SHA-256"],
        [[f.archivo, entero(f.filas), f"`{f.sha256}`"] for f in manifiesto.itertuples()],
    )


def texto_ficha(r: dict[str, pd.DataFrame], crudos: pd.DataFrame) -> str:
    muestra = r["muestra"].set_index("simbolo")
    limpieza = r["limpieza"].set_index("simbolo")
    otra = muestra.loc["AMZN"]
    descargas = pd.to_datetime(crudos["descargado_utc"])
    return f"""# Ficha del conjunto de datos

Sigue las secciones de la ficha de Gebru et al. (2021). `python -m src.data.build` la genera, y las cifras salen de esa corrida.

## Motivación

- **Propósito.** Comparar tres versiones de una arquitectura Transformer en la clasificación intradía de oportunidades de compra en acciones tecnológicas estadounidenses. Las tres versiones usan las mismas barras, etiquetas y particiones.
- **Autor.** Sebastian Portocarrero Huanca, tesis de Ingeniería de Software de la Universidad San Ignacio de Loyola, con la asesoría de Jorge Castañeda.
- **Financiamiento.** Según la tabla de financiamiento del plan, el tesista aporta 95,99 % y la USIL 4,01 %. Los datos se obtuvieron con el plan gratuito de Alpaca, sin costo.

## Composición

- **Instancia.** Una barra de un minuto de una acción en la sesión regular de Nueva York, de 9:30 a 16:00, con marca de tiempo igual al inicio del minuto.
- **Acciones.** {", ".join(SIMBOLOS)}.
- **Tamaño.** {entero(otra["sesiones"])} sesiones y {entero(otra["barras"])} barras por acción, excepto META con {entero(muestra.loc["META", "barras"])}.
- **Relación con la población.** Es el {porcentaje(otra["proporcion_poblacion"])} % de las barras esperadas. Se excluyen las primeras {SESIONES_EXCLUIDAS} sesiones, y la muestra empieza el {otra["primera_sesion"]}.
- **Barras faltantes.** META tiene {entero(limpieza.loc["META", "barras_faltantes"])} barra faltante, el minuto 13:47 del 2025-09-12. No se rellena.
- **Datos personales.** Contiene precios y volúmenes de mercado agregados por minuto. No contiene datos de personas.
- **Etiqueta.** `etiqueta_h{{h}}` vale 1 si ln(cierre en t+h / cierre en t) es estrictamente mayor que {str(COSTO).replace(".", ",")}, el costo de 0,05 % de ida y vuelta, para h en {", ".join(str(h) for h in HORIZONTES)}. La etiqueta queda vacía si no existe barra en t+h.
- **Máscara.** `valida_h{{h}}` es verdadera si la ventana de {LARGO_VENTANA} barras que termina en t y la etiqueta quedan en el mismo tramo, sin minutos ausentes y con entradas completas. La ventana puede cruzar sesiones y la etiqueta no.
- **Ventanas.** No se guardan en disco. Dentro de cada acción las filas son contiguas, y la ventana de la fila i son las filas i-{LARGO_VENTANA - 1} a i.

### Columnas

- `symbol`, `timestamp`, `open`, `high`, `low`, `close`, `volume`, `trade_count`, `vwap`, de los crudos.
- `sesion`, fecha de la sesión.
- `retorno`, ln(cierre/cierre anterior). La primera barra de cada sesión usa ln(cierre/apertura) de esa barra, sin salto nocturno. Queda vacío en la barra posterior al minuto ausente.
- `rango`, (alto − bajo) / cierre.
- `log_volumen`, logaritmo natural del volumen.
- `minuto`, minutos desde la apertura de la sesión.
- `retorno_z`, `rango_z`, `log_volumen_z`, `minuto_z`, las cuatro anteriores estandarizadas.
- `retorno_h{{h}}`, `etiqueta_h{{h}}`, `valida_h{{h}}`, para cada horizonte.

### Particiones

{tabla_particion(r["particion"])}

### Proporción de etiquetas 1 y muestras válidas

Las proporciones se calculan sobre las muestras válidas. El desbalance se reporta y no se corrige.

{tabla_proporciones(r["etiquetas"])}

## Proceso de recolección

- **Fuente.** API de Alpaca, feed {crudos["feed"].iloc[0]}, ajuste por {crudos["ajuste"].iloc[0]}, con alpaca-py {crudos["alpaca_py"].iloc[0]}.
- **Fecha de descarga.** {descargas.min().date()} a {descargas.max().date()}, según `data/raw/manifest.csv`.
- **Archivos crudos.** {entero(len(crudos))} Parquet, uno por acción y mes, de solo lectura, con SHA-256 en el manifiesto. El pipeline verifica los hashes antes y después de cada corrida.
- **Validación.** Completitud por sesión contra el calendario NYSE y contraste con yfinance en `data/reports/resumen_validacion.md`.

## Preprocesamiento, limpieza y etiquetado

- **Limpieza.** Orden por marca de tiempo, eliminación de duplicados y de las barras fuera de sesión, que son el posmercado de las sesiones cortas.
- **Normalización.** Media y desviación estándar muestral por acción, solo con las barras de entrenamiento, aplicadas a los tres tramos.
- **Código.** `src/data/`, un módulo por paso. Las pruebas están en `tests/test_data.py`.

{tabla_limpieza(r["limpieza"], r["muestra"])}

### Estadísticos de normalización

{tabla_normalizacion(r["normalizacion"])}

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

{tabla_hashes(r["manifiesto_processed"])}
"""


def escribir_ficha(reportes: dict[str, pd.DataFrame], ruta: Path) -> None:
    crudos = pd.read_csv(RAIZ / "data/raw/manifest.csv")
    ruta.write_text(texto_ficha(reportes, crudos), encoding="utf-8", newline="\n")
