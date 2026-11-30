"""Escribe results/train/piloto_v0/piloto.md desde results/train/piloto_v0/medidas.csv.

Uso: python -m scripts.piloto_reporte
"""

import math

import pandas as pd

from src.eda.datos import RAIZ

MEDIDAS = RAIZ / "results/train/piloto_v0/medidas.csv"
REPORTE = RAIZ / "results/train/piloto_v0/piloto.md"
CORRIDAS_BUSQUEDA = 900
CORRIDAS_SEMILLAS = 135
LIMITE_HORAS = 72
TRIVIAL = 0.05


def num(valor: float, decimales: int = 2) -> str:
    return f"{valor:.{decimales}f}".replace(".", ",")


def tabla(encabezados: list[str], filas: list[list[str]]) -> str:
    lineas = ["| " + " | ".join(encabezados) + " |", "|" + " --- |" * len(encabezados)]
    lineas += ["| " + " | ".join(f) + " |" for f in filas]
    return "\n".join(lineas)


def tabla_version(m: pd.DataFrame, version: int) -> str:
    v = m[m["version"] == version]
    encabezados = ["Config.", "s por época", "Épocas corridas", "Época elegida", "s por corrida", "MiB asignados", "MiB reservados", "F1 val.", "% positivos"]
    if version == 3:
        encabezados += ["λ mín.", "λ máx.", "λ absoluto medio"]

    def fila(etiqueta: str, f) -> list[str]:
        celdas = [
            etiqueta,
            num(f["tiempo_epoca_s"]),
            num(f["epocas_corridas"], 1),
            num(f["epoca_elegida"], 1),
            num(f["duracion_pared_s"], 0),
            num(f["memoria_asignada_mb"], 0),
            num(f["memoria_reservada_mb"], 0),
            num(f["f1_validacion"], 4),
            num(100 * f["positivos_validacion"], 2),
        ]
        if version == 3:
            celdas += [num(f["lambda_min"], 4), num(f["lambda_max"], 4), num(f["lambda_abs_medio"], 4)]
        return celdas

    filas = [fila(str(int(f["config"])), f) for _, f in v.iterrows()]
    filas.append(fila("Media", v.drop(columns="config").mean(numeric_only=True)))
    return tabla(encabezados, filas)


def tabla_probabilidades(m: pd.DataFrame) -> str:
    filas = [
        [
            str(int(f["version"])),
            str(int(f["config"])),
            num(f["prob_mediana"], 3),
            num(f["prob_p05"], 3),
            num(f["prob_p95"], 3),
            f"{f['n_mayor_0_5']:.0f}",
            num(f["auc_validacion"], 3),
            num(f["f1_validacion"], 4),
            num(f["umbral_max_f1"], 3),
            num(f["f1_umbral_max"], 4),
            num(100 * f["positivos_umbral_max"], 2),
        ]
        for _, f in m.iterrows()
    ]
    return tabla(
        ["V", "Config.", "Mediana", "P5", "P95", "n > 0,5", "AUC", "F1 con 0,5", "Umbral máx.", "F1 máx.", "% positivos con umbral máx."],
        filas,
    )


def tabla_precision_superior(m: pd.DataFrame, columna: str) -> str:
    """Precisión en porcentaje por versión y diferencias de la versión 3 en puntos porcentuales."""
    p = 100 * m.pivot(index="config", columns="version", values=columna)
    p["d31"], p["d32"] = p[3] - p[1], p[3] - p[2]

    def fila(etiqueta: str, f) -> list[str]:
        return [etiqueta, num(f[1]), num(f[2]), num(f[3]), num(f["d31"]), num(f["d32"])]

    filas = [fila(str(int(config)), f) for config, f in p.iterrows()]
    filas.append(fila("Media", p.mean()))
    filas.append(fila("Mediana", p.median()))
    return tabla(["Config.", "V1 %", "V2 %", "V3 %", "V3 − V1, pp", "V3 − V2, pp"], filas)


def resumen_precision_superior(m: pd.DataFrame, columna: str, base: float) -> str:
    p = m.pivot(index="config", columns="version", values=columna)
    d31, d32 = p[3] - p[1], p[3] - p[2]
    return (
        f"Supera la proporción base en {int((m[columna] > base).sum())} de 60 corridas, "
        f"con valores de {num(100 * m[columna].min())} a {num(100 * m[columna].max())} %. "
        f"La versión 3 gana a la 1 en {int((d31 > 0).sum())} de 20 configuraciones, con diferencia mediana de {num(100 * d31.median())} pp, "
        f"y a la 2 en {int((d32 > 0).sum())} de 20, con diferencia mediana de {num(100 * d32.median())} pp."
    )


def tabla_umbrales(m: pd.DataFrame) -> str:
    filas = [
        [
            str(int(f["version"])),
            str(int(f["config"])),
            num(f["f1_validacion"], 4),
            num(f["precision_validacion"], 4),
            num(f["recall_validacion"], 4),
            num(100 * f["positivos_validacion"]),
            num(f["f1_pi"], 4),
            num(f["precision_pi"], 4),
            num(f["recall_pi"], 4),
            num(100 * f["positivos_pi"]),
        ]
        for _, f in m.iterrows()
    ]
    return tabla(
        ["V", "Config.", "F1 0,5", "Precisión 0,5", "Recall 0,5", "% positivos 0,5", "F1 π", "Precisión π", "Recall π", "% positivos π"],
        filas,
    )


def diferencias_f1_pi(m: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    p = m.pivot(index="config", columns="version", values="f1_pi")
    p["d31"], p["d32"] = p[3] - p[1], p[3] - p[2]
    filas = [
        [str(int(config)), num(f[1], 4), num(f[2], 4), num(f[3], 4), num(f["d31"], 4), num(f["d32"], 4)]
        for config, f in p.iterrows()
    ]
    filas.append(["Mediana", num(p[1].median(), 4), num(p[2].median(), 4), num(p[3].median(), 4), num(p["d31"].median(), 4), num(p["d32"].median(), 4)])
    return p, tabla(["Config.", "V1", "V2", "V3", "V3 − V1", "V3 − V2"], filas)


def tabla_franjas(top: pd.DataFrame, base: pd.DataFrame) -> str:
    n_top = top.groupby(["version", "config"])["n_top10"].sum().iloc[0]
    n_total = base["n_muestras"].sum()
    media = top.pivot_table(index="franja", columns="version", values="n_top10", aggfunc="mean") / n_top
    extremos = top.groupby("franja")["n_top10"].agg(["min", "max"]) / n_top
    conjunto = top.groupby("franja")["n_top10"].mean() / n_top
    filas = []
    for _, f in base.iterrows():
        franja = int(f["franja"])
        inicio = 9 * 60 + 30 + 30 * franja
        fin = inicio + (10 if franja == 12 else 30)
        todas = f["n_muestras"] / n_total
        filas.append(
            [
                f"{inicio // 60:02d}:{inicio % 60:02d} a {fin // 60:02d}:{fin % 60:02d}",
                f"{int(f['n_muestras'])}",
                num(100 * todas),
                num(100 * f["proporcion_1"]),
                num(100 * media.loc[franja, 1]),
                num(100 * media.loc[franja, 2]),
                num(100 * media.loc[franja, 3]),
                f"{num(100 * extremos.loc[franja, 'min'])} a {num(100 * extremos.loc[franja, 'max'])}",
                num(conjunto.loc[franja] / todas),
            ]
        )
    return tabla(
        ["Franja", "Muestras", "% de todas", "% etiquetas 1", "% top V1", "% top V2", "% top V3", "% top, mín. a máx.", "Razón top / todas"],
        filas,
    )


def construir(m: pd.DataFrame, top: pd.DataFrame, base: pd.DataFrame) -> str:
    n_val = int(m["n_validacion"].iloc[0])
    base_val = m["proporcion_1_validacion"].iloc[0]
    f1_siempre = m["f1_siempre_1"].iloc[0]
    triviales = int((m["positivos_validacion"] < TRIVIAL).sum())
    por_version = m[m["positivos_validacion"] < TRIVIAL].groupby("version").size()
    bajo_siempre = int((m["f1_validacion"] <= f1_siempre).sum())
    caida = m["perdida_primera"] - m["perdida_ultima"]
    sobre_base = m["entropia_base_entrenamiento"] - m["perdida_ultima"]
    elegidas = m.loc[m.groupby("version")["f1_validacion"].idxmax()]

    v1 = m[m["version"] == 1].set_index("config")
    v3 = m[m["version"] == 3].set_index("config")
    dif_v3_v1 = (v3["f1_validacion"] - v1["f1_validacion"]).abs()
    lam = m[m["version"] == 3]

    pared_busqueda = m["duracion_pared_s"].mean()
    pared_semillas = elegidas["duracion_pared_s"].mean()
    horas_busqueda = CORRIDAS_BUSQUEDA * pared_busqueda / 3600
    horas_semillas = CORRIDAS_SEMILLAS * pared_semillas / 3600
    horas_total = horas_busqueda + horas_semillas
    por_epoca = m["tiempo_epoca_s"].mean() + m["tiempo_validacion_s"].mean()
    horas_tope = (CORRIDAS_BUSQUEDA + CORRIDAS_SEMILLAS) * 50 * por_epoca / 3600

    pi = m["pi_entrenamiento"].iloc[0]
    bajo_siempre_pi = int((m["f1_pi"] <= f1_siempre).sum())
    triviales_pi = int((m["positivos_pi"] < TRIVIAL).sum())
    spearman_pi_auc = m["f1_pi"].corr(m["auc_validacion"], method="spearman")
    spearman_pi_positivos = m["f1_pi"].corr(m["positivos_pi"], method="spearman")
    dif_pi, tabla_dif_pi = diferencias_f1_pi(m)
    elegidas_pi = m.loc[m.groupby("version")["f1_pi"].idxmax()]
    filas_elegidas_pi = [
        [
            str(int(f["version"])),
            str(int(f["config"])),
            num(f["f1_pi"], 4),
            num(f["precision_pi"], 4),
            num(100 * f["positivos_pi"]),
            num(f["auc_validacion"], 3),
            num(f["auc_dentro_de_franja"], 3),
        ]
        for _, f in elegidas_pi.iterrows()
    ]
    horas_iguales = m["duracion_pared_s"].sum() / 3600
    horas_36 = 60 * m["epocas_corridas"].max() * por_epoca / 3600
    horas_50 = 60 * 50 * por_epoca / 3600

    n_top = top.groupby(["version", "config"])["n_top10"].sum().iloc[0]
    primera_hora_todas = base.loc[base["franja"] < 2, "n_muestras"].sum() / base["n_muestras"].sum()
    primera_hora = top[top["franja"] < 2].groupby(["version", "config"])["n_top10"].sum() / n_top
    ultima_mitad = top[top["franja"] >= 6].groupby(["version", "config"])["n_top10"].sum() / n_top
    ultima_mitad_todas = base.loc[base["franja"] >= 6, "n_muestras"].sum() / base["n_muestras"].sum()
    mezcla = top.merge(base[["franja", "proporcion_1"]], on="franja")
    esperada = (mezcla["n_top10"] * mezcla["proporcion_1"]).groupby([mezcla["version"], mezcla["config"]]).sum() / n_top
    auc_franja = base["auc_solo_franja"].iloc[0]

    spearman_positivos = m["f1_validacion"].corr(m["positivos_validacion"], method="spearman")
    spearman_auc = m["f1_validacion"].corr(m["auc_validacion"], method="spearman")

    filas_elegidas = [
        [
            str(int(f["version"])),
            str(int(f["config"])),
            num(f["f1_validacion"], 4),
            num(100 * f["positivos_validacion"], 2),
            num(f["auc_validacion"], 3),
            num(f["duracion_pared_s"], 0),
        ]
        for _, f in elegidas.iterrows()
    ]

    return f"""# Piloto v0 de la iteración 7

Estas corridas no cuentan para el experimento (decisión 26). Usaron parada temprana y selección por F1 con umbral 0,5. El registro está en `registro_corridas.csv` y `registro_epocas.csv`.

META, h = 20, 20 configuraciones, semilla 42, tres versiones, 60 corridas completas. Commit af7ecf2. Todo se calculó con entrenamiento y validación. La prueba no se abrió. Generado por `python -m scripts.piloto_medidas` y `python -m scripts.piloto_reporte`.

La GPU estuvo compartida (decisión 25). Los tiempos sirven solo para estimar la duración, no para la tesis ni para comparar versiones. Por ejemplo, la configuración 11 dio {num(v1.loc[11, "tiempo_epoca_s"])} s por época en la versión 1 y {num(v3.loc[11, "tiempo_epoca_s"])} s en la versión 3, y esa diferencia no se puede separar de la carga de los otros programas.

Definiciones. Segundos por corrida es el tiempo de pared entre la primera y la última línea del log, que incluye la medición de inferencia. La memoria es el pico de PyTorch de cada corrida, con los datos de la acción y sin los otros procesos.

## Resumen

- Ninguna corrida falló y ninguna predijo 0 positivos exactos, así que la excepción de la decisión 24 no se usó.
- {bajo_siempre} de 60 corridas quedan con F1 igual o menor al de predecir siempre 1 ({num(f1_siempre, 4)}). El máximo es {num(m["f1_validacion"].max(), 4)}.
- {triviales} de 60 corridas eligen una época con menos de 5 % de positivos.
- El experimento completo tardaría unas {num(horas_total, 0)} horas, por debajo de {LIMITE_HORAS}.
- El umbral que maximiza el F1 no sirve como salida. En las 60 corridas lleva a predecir casi todo 1.
- Con el umbral π_train, {bajo_siempre_pi} de 60 corridas siguen bajo el F1 de predecir siempre 1, y el F1 sigue casi determinado por la proporción de positivos.
- El 10 % de mayor probabilidad se concentra en la apertura, con {num(100 * primera_hora.mean())} % en la primera hora, que tiene {num(100 * primera_hora_todas)} % de las muestras.

## Versión 1

{tabla_version(m, 1)}

## Versión 2

{tabla_version(m, 2)}

## Versión 3

{tabla_version(m, 3)}

## Duración del experimento completo

Las 60 corridas promediaron {num(pared_busqueda, 1)} s y sumaron {num(m["duracion_pared_s"].sum() / 3600)} horas. Las configuraciones que el F1 elegiría en este piloto son más largas, con {num(pared_semillas, 1)} s de media, y esa cifra se usa para la fase de semillas.

{tabla(["Fase", "Corridas", "s por corrida", "Horas"], [
    ["Búsqueda", str(CORRIDAS_BUSQUEDA), num(pared_busqueda, 1), num(horas_busqueda, 1)],
    ["Semillas", str(CORRIDAS_SEMILLAS), num(pared_semillas, 1), num(horas_semillas, 1)],
    ["Total", str(CORRIDAS_BUSQUEDA + CORRIDAS_SEMILLAS), "", num(horas_total, 1)],
])}

La estimación extrapola una acción y un horizonte a las demás, con la misma carga de GPU. Margen hasta {LIMITE_HORAS} horas, factor {num(LIMITE_HORAS / horas_total, 1)}. La cota sin parada temprana, con 50 épocas en todas las corridas, es de {num(horas_tope, 0)} horas. Ninguna corrida del piloto pasó de {m["epocas_corridas"].max():.0f} épocas.

**Opción A, 900 corridas.** No cambia el capítulo III y cierra la decisión 8 como está. Cada grupo de versión, acción y horizonte elige su configuración. El jurado puede objetar que la selección con 20 ensayos por grupo sobreajusta validación. El alcance `version_horizonte` y el `version` usan las mismas 900 corridas (decisión 23), así que no ahorran tiempo.

**Alternativa más corta, no necesaria porque no se pasa de {LIMITE_HORAS} horas.** Usar en todas las acciones y horizontes la configuración elegida en este piloto por cada versión. Solo quedaría la fase de semillas, unas {num(horas_semillas, 0)} horas. Cambia el capítulo III y la decisión 8, y las configuraciones quedarían ajustadas a META con h = 20, lo que podría favorecer a esa acción en la comparación.

## Alarmas

{tabla(["Alarma", "Estado", "Dato"], [
    ["F1 cercano a 0 o menos de 5 % de positivos", "Activa", f"{triviales} de 60 bajo 5 % (versión 1 {por_version.get(1, 0)}, versión 2 {por_version.get(2, 0)}, versión 3 {por_version.get(3, 0)}). F1 mínimo {num(m['f1_validacion'].min(), 4)}"],
    ["F1 igual o menor al de predecir siempre 1", "Activa", f"{bajo_siempre} de 60 con F1 igual o menor a {num(f1_siempre, 4)}"],
    ["λ que no se mueve de 0", "No activa, con reserva", f"λ absoluto medio entre {num(lam['lambda_abs_medio'].min(), 4)} y {num(lam['lambda_abs_medio'].max(), 4)}. Diferencia mediana de F1 con la versión 1, misma configuración, {num(dif_v3_v1.median(), 4)}"],
    ["Pérdida que no baja", "No activa, con reserva", f"Baja en {int((caida > 0).sum())} de 60. Caída mediana {num(caida.median(), 4)}. La última pérdida queda una mediana de {num(sobre_base.median(), 4)} bajo la entropía de la etiqueta ({num(m['entropia_base_entrenamiento'].iloc[0], 4)})"],
])}

Lectura de las reservas. Los λ se mueven, pero con el mismo inicio y la misma configuración la versión 3 casi repite a la versión 1. La pérdida baja, pero el modelo aprende poco más que la proporción de la clase.

## Probabilidades predichas y umbral

La alarma de casi siempre 0 se activa en la mayoría de configuraciones, por eso se abre este punto. Hay {n_val} muestras de validación y {num(100 * m["proporcion_1_validacion"].iloc[0], 2)} % de etiquetas 1. El umbral se elige y se evalúa en el mismo tramo, así que su F1 es optimista.

{tabla_probabilidades(m)}

Tres hechos para decidir.

- Las probabilidades se concentran bajo 0,5. La mediana va de {num(m["prob_mediana"].min(), 3)} a {num(m["prob_mediana"].max(), 3)}, cerca de la proporción de la clase. Por eso pocas superan 0,5.
- El umbral máximo no encuentra una región útil. Da F1 entre {num(m["f1_umbral_max"].min(), 4)} y {num(m["f1_umbral_max"].max(), 4)}, y predice positivo entre {num(100 * m["positivos_umbral_max"].min(), 2)} y {num(100 * m["positivos_umbral_max"].max(), 2)} % de las muestras. Es, en la práctica, predecir siempre 1.
- El F1 con 0,5 premia predecir más positivos y no discriminar mejor. Su correlación de Spearman con la proporción de positivos es {num(spearman_positivos, 3)} y con el AUC es {num(spearman_auc, 3)}. El AUC no es un indicador del estudio y aquí solo sirve de diagnóstico. Va de {num(m["auc_validacion"].min(), 3)} a {num(m["auc_validacion"].max(), 3)}.

Configuración que el F1 elegiría por versión.

{tabla(["Versión", "Config.", "F1 val.", "% positivos", "AUC", "s por corrida"], filas_elegidas)}

El protocolo elige por F1, y por eso escoge configuraciones con AUC inferior a la mediana de las 60 corridas ({num(m["auc_validacion"].median(), 3)}). Eso no cambia sin tu decisión, pero un jurado puede objetarlo.

## Precisión en las muestras de mayor probabilidad

Análisis complementario para el capítulo VI, no es un indicador del estudio. Solo usa validación. Cada corrida ordena sus {n_val} muestras por probabilidad predicha y mide la proporción de etiquetas 1 en el {num(10, 0)} % superior ({math.ceil(0.10 * n_val)} muestras) y en el {num(5, 0)} % superior ({math.ceil(0.05 * n_val)} muestras). La referencia es la proporción base de {num(100 * base_val)} %. No se elige ningún umbral, pero esta medida usa los pesos elegidos por F1 con umbral 0,5.

### 10 % superior

{resumen_precision_superior(m, "precision_top10", base_val)}

{tabla_precision_superior(m, "precision_top10")}

### 5 % superior

{resumen_precision_superior(m, "precision_top05", base_val)}

{tabla_precision_superior(m, "precision_top05")}

Límites. Hay una sola semilla por configuración, así que estas diferencias no llevan prueba estadística. Las ventanas de muestras contiguas se solapan y sus etiquetas de h = 20 también, de modo que el error muestral es mayor que el de {math.ceil(0.05 * n_val)} observaciones independientes. No se revisó si las muestras superiores se concentran en ciertos minutos de la sesión o en ciertos días. Las etiquetas ya descuentan el costo, pero esta precisión no mide el retorno neto.

## Diagnóstico con el umbral π_train

Solo usa validación y las 60 corridas del piloto. No cambia el protocolo. El umbral es la proporción de etiquetas 1 del entrenamiento de META con h = 20, π_train = {num(pi, 4)}. Viene del entrenamiento, así que no se ajustó en validación. Los pesos siguen siendo los de la época elegida con F1 y umbral 0,5, de modo que una selección con π_train podría dar otras épocas y otras cifras.

### Valores con cada umbral

Con π_train el F1 va de {num(m["f1_pi"].min(), 4)} a {num(m["f1_pi"].max(), 4)}, la precisión de {num(m["precision_pi"].min(), 4)} a {num(m["precision_pi"].max(), 4)}, el recall de {num(m["recall_pi"].min(), 4)} a {num(m["recall_pi"].max(), 4)} y los positivos de {num(100 * m["positivos_pi"].min())} a {num(100 * m["positivos_pi"].max())} %. {bajo_siempre_pi} de 60 corridas siguen con F1 igual o menor al de predecir siempre 1 ({num(f1_siempre, 4)}). {triviales_pi} de 60 quedan bajo 5 % de positivos.

{tabla_umbrales(m)}

### Correlaciones de Spearman del F1

{tabla(["Umbral", "Con el AUC", "Con la proporción de positivos"], [
    ["0,5", num(spearman_auc, 3), num(spearman_positivos, 3)],
    ["π_train", num(spearman_pi_auc, 3), num(spearman_pi_positivos, 3)],
])}

Con π_train el F1 se relaciona más con el AUC, pero sigue determinado casi por completo por la proporción de positivos.

### Versión 3 contra las versiones 1 y 2, F1 con π_train

La versión 3 gana a la 1 en {int((dif_pi["d31"] > 0).sum())} de 20 configuraciones, con diferencia mediana de {num(dif_pi["d31"].median(), 4)}, y empata en {int((dif_pi["d31"] == 0).sum())}. Gana a la 2 en {int((dif_pi["d32"] > 0).sum())} de 20, con diferencia mediana de {num(dif_pi["d32"].median(), 4)}, y empata en {int((dif_pi["d32"] == 0).sum())}. Hay una sola semilla por configuración, así que no lleva prueba estadística.

{tabla_dif_pi}

### Configuración que elegiría el protocolo con π_train

{tabla(["Versión", "Config.", "F1 π", "Precisión π", "% positivos π", "AUC", "AUC dentro de franja"], filas_elegidas_pi)}

### Tiempo de repetir el piloto

No se puede saber sin correrlo cuántas épocas darían la parada temprana y la selección con π_train. El F1 por época con π_train no existe, porque solo quedaron los pesos de la época elegida. Evaluar con otro umbral no cuesta más. Cada época costó {num(por_epoca)} s de media, con entrenamiento y validación, y con la misma GPU compartida.

{tabla(["Escenario", "Horas"], [
    ["Mismas épocas que el piloto", num(horas_iguales)],
    [f"Todas las corridas con {m['epocas_corridas'].max():.0f} épocas, el máximo observado", num(horas_36)],
    ["Todas las corridas con 50 épocas, el tope", num(horas_50)],
])}

Requeriría cambiar `src/train/bucle.py` y el capítulo III, que fija el umbral en 0,5. Por eso las 60 corridas actuales no se reutilizarían.

### Concentración por franja de 30 minutos

El 10 % de mayor probabilidad se concentra en la apertura. La primera hora tiene {num(100 * primera_hora_todas)} % de todas las muestras y {num(100 * primera_hora.mean())} % de las muestras superiores en promedio, entre {num(100 * primera_hora.min())} y {num(100 * primera_hora.max())} % según la corrida. Desde las 12:30 hasta el final hay {num(100 * ultima_mitad_todas)} % de las muestras y {num(100 * ultima_mitad.mean())} % de las superiores. La proporción de etiquetas 1 en la primera hora, {num(100 * base.loc[0, "proporcion_1"])} y {num(100 * base.loc[1, "proporcion_1"])} %, supera la base, pero la franja de 11:30 a 12:00 tiene {num(100 * base.loc[4, "proporcion_1"])} % y recibe muchas menos muestras superiores, de modo que la concentración no sigue solo a esa proporción.

{tabla_franjas(top, base)}

La última franja solo llega a las 15:40, porque las etiquetas no cruzan el cierre. Razón top / todas usa el promedio de las 60 corridas.

Tres medidas para leerlo.

- Una regla que solo mira la franja, con la proporción de etiquetas 1 de cada franja en validación, da AUC {num(auc_franja, 3)}. Esa cifra es optimista, porque usa el mismo tramo que evalúa. Las corridas dan AUC de mediana {num(m["auc_validacion"].median(), 3)}.
- Dentro de cada franja, el AUC promedio ponderado de las corridas va de {num(m["auc_dentro_de_franja"].min(), 3)} a {num(m["auc_dentro_de_franja"].max(), 3)}, con mediana {num(m["auc_dentro_de_franja"].median(), 3)}. Queda algo de orden después de quitar la hora, y es menor.
- Solo por la mezcla de franjas, el 10 % superior tendría {num(100 * esperada.mean())} % de etiquetas 1 en promedio. La precisión observada es {num(100 * m["precision_top10"].mean())} %, y la base {num(100 * base_val)} %.

### Volatilidad condicional en las muestras superiores

La columna g es el logaritmo de la varianza GARCH estandarizado con entrenamiento. Es la misma entrada de las versiones 2 y 3.

{tabla(["Medida", "Valor"], [
    ["g media de todas las muestras de validación", num(m["g_media_todas"].iloc[0], 3)],
    ["g media de la franja de 09:30 a 10:00", num(base.loc[0, "g_media"], 3)],
    ["g media de la franja de 10:00 a 10:30", num(base.loc[1, "g_media"], 3)],
    ["g media del 10 % superior, promedio de las 60 corridas", num(m["g_media_top10"].mean(), 3)],
    ["Spearman entre probabilidad y g, mediana de las 60 corridas", num(m["spearman_prob_g"].median(), 3)],
    ["Spearman entre probabilidad y g, mínimo y máximo", f"{num(m['spearman_prob_g'].min(), 3)} y {num(m['spearman_prob_g'].max(), 3)}"],
])}

Esto describe validación de META con h = 20. No prueba la causa de la concentración. La posición del minuto es una de las entradas del modelo, y la versión 1 no recibe g.

## Opciones para el umbral

**Umbral elegido en validación.** El capítulo III cambia, porque fija el umbral en 0,5. Las corridas del piloto se reutilizan. Con este dato queda vacía, porque el F1 de las tres versiones se iguala con el de predecir siempre 1 y la estrategia abriría una posición en casi cada barra, pagando el costo en todas. No la recomiendo.

**Ponderación de la clase positiva.** El capítulo III cambia, porque dice que el desbalance se reporta y no se corrige, y también la decisión 12. Las 60 corridas no se reutilizan y el piloto se repite, unas {num(m["duracion_pared_s"].sum() / 3600, 1)} horas. Debería acercar las probabilidades a 0,5 y subir la proporción de positivos, pero no está medido, y aumentaría las operaciones y su costo.

**Mantener y reportar.** El capítulo III no cambia y las 60 corridas se reutilizan. La tesis tendría que declarar que todas las corridas quedan bajo el F1 de predecir siempre 1 y que muchas operan poco. La comparación entre versiones sigue siendo pareada y válida. En otras acciones pueden aparecer casos de decisión 11 o de Sharpe 0, y el Sharpe 0 ya tiene tabla aparte (decisión 10). Es la opción que recomiendo, porque respeta el protocolo aprobado y no ajusta el diseño después de ver los resultados.
"""


if __name__ == "__main__":
    carpeta = MEDIDAS.parent
    contenido = construir(pd.read_csv(MEDIDAS), pd.read_csv(carpeta / "top10_por_franja.csv"), pd.read_csv(carpeta / "franjas_base.csv"))
    REPORTE.write_text(contenido, encoding="utf-8", newline="\n")
