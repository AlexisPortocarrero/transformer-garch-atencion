"""Reporte del piloto con el diseño de la decisión 26, solo la búsqueda de META con h = 20 y semilla 42.
Toma esas 60 corridas del registro completo. Solo lee entrenamiento y validación.

Uso: python -m scripts.piloto_d26_reporte
Salida: results/train/piloto.md
"""

import json
import math
import re
from datetime import datetime

import numpy as np
import pandas as pd

from src.eda.datos import RAIZ
from src.train.configs import Rutas
from src.train.select import seleccionar

REPORTE = RAIZ / "results/train/piloto.md"
SIMBOLO = "META"
HORIZONTE = 20
SEMILLA_BUSQUEDA = 42
CORRIDAS_BUSQUEDA = 900
CORRIDAS_SEMILLAS = 135
LIMITE_HORAS = 72
INFERIOR = 0.05
SUPERIOR = 0.95
MARCA = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3} ")


def num(valor: float, decimales: int = 2) -> str:
    return f"{valor:.{decimales}f}".replace(".", ",")


def tabla(encabezados: list[str], filas: list[list[str]]) -> str:
    lineas = ["| " + " | ".join(encabezados) + " |", "|" + " --- |" * len(encabezados)]
    return "\n".join(lineas + ["| " + " | ".join(f) + " |" for f in filas])


def segundos_de_pared(identificador: str, rutas: Rutas) -> float:
    texto = (rutas.logs / f"{identificador}.log").read_text(encoding="utf-8")
    marcas = [m.group(1) for linea in texto.splitlines() if (m := MARCA.match(linea))]
    formato = "%Y-%m-%d %H:%M:%S"
    return (datetime.strptime(marcas[-1], formato) - datetime.strptime(marcas[0], formato)).total_seconds()


def lambdas(texto) -> tuple[float, float, float]:
    if not isinstance(texto, str):
        return (math.nan, math.nan, math.nan)
    valores = np.concatenate([np.ravel(v) for v in json.loads(texto).values()])
    return valores.min(), valores.max(), np.abs(valores).mean()


def tabla_version(m: pd.DataFrame, version: int) -> str:
    v = m[m["version"] == version].sort_values("config")
    encabezados = ["Config.", "Épocas corridas", "Época elegida", "Pérdida val.", "AUC", "F1", "Precisión", "Recall", "% positivos", "s por corrida", "s por época", "MiB reservados"]
    if version == 3:
        encabezados += ["λ mín.", "λ máx.", "λ absoluto medio"]

    def fila(etiqueta: str, f) -> list[str]:
        celdas = [
            etiqueta,
            num(f["epocas_corridas"], 1),
            num(f["epoca_elegida"], 1),
            num(f["perdida_validacion"], 5),
            num(f["auc_validacion"], 3),
            num(f["f1_validacion"], 4),
            num(f["precision_validacion"], 4),
            num(f["recall_validacion"], 4),
            num(100 * f["proporcion_positivos_validacion"]),
            num(f["pared_s"], 0),
            num(f["tiempo_entrenamiento_epoca_s"]),
            num(f["memoria_gpu_reservada_mb"], 0),
        ]
        if version == 3:
            celdas += [num(f["lambda_min"], 4), num(f["lambda_max"], 4), num(f["lambda_abs"], 4)]
        return celdas

    filas = [fila(str(int(f["config"])), f) for _, f in v.iterrows()]
    filas.append(fila("Media", v.drop(columns="config").mean(numeric_only=True)))
    return tabla(encabezados, filas)


def comparacion(m: pd.DataFrame, columna: str, decimales: int = 4) -> list[list[str]]:
    p = m.pivot(index="config", columns="version", values=columna)
    filas = []
    for etiqueta, d in (("V3 − V1", p[3] - p[1]), ("V3 − V2", p[3] - p[2])):
        filas.append([etiqueta, num(d.median(), decimales), f"{int((d > 0).sum())} de 20", f"{int((d == 0).sum())}"])
    return filas


def construir() -> str:
    rutas = Rutas()
    m = pd.read_csv(rutas.resultados / "registro_corridas.csv")
    m = m[(m["simbolo"] == SIMBOLO) & (m["horizonte"] == HORIZONTE) & (m["semilla"] == SEMILLA_BUSQUEDA)].reset_index(drop=True)
    e = pd.read_csv(rutas.resultados / "registro_epocas.csv")
    e = e[e["id"].isin(m["id"])]
    if len(m) != 60 or set(m["estado"]) != {"completa"}:
        raise ValueError(f"Se esperaban 60 corridas completas: {m['estado'].value_counts().to_dict()}")
    m["pared_s"] = [segundos_de_pared(i, rutas) for i in m["id"]]
    m[["lambda_min", "lambda_max", "lambda_abs"]] = [lambdas(t) for t in m["lambdas"]]

    pi = m["umbral"].iloc[0]
    base_val = m["proporcion_1_validacion"].iloc[0]
    f1_siempre = 2 * base_val / (1 + base_val)
    constante = -(base_val * math.log(pi) + (1 - base_val) * math.log(1 - pi))
    positivos = m["proporcion_positivos_validacion"]
    bajo = int((positivos < INFERIOR).sum())
    sobre = int((positivos > SUPERIOR).sum())
    ceros = int((positivos == 0).sum())
    bajo_siempre = int((m["f1_validacion"] <= f1_siempre).sum())
    lam = m[m["version"] == 3]

    primeras = e.sort_values("epoca").groupby("id")["perdida_entrenamiento"].first()
    ultimas = e.sort_values("epoca").groupby("id")["perdida_entrenamiento"].last()
    caida = primeras - ultimas
    bajo_constante = int((m["perdida_validacion"] < constante).sum())

    elegidas = seleccionar("version_accion_horizonte", rutas).merge(m, on=["version", "simbolo", "horizonte", "config"])
    filas_elegidas = [
        [
            str(int(f["version"])),
            str(int(f["config"])),
            str(int(f["epoca_elegida"])),
            num(f["perdida_validacion"], 5),
            num(f["auc_validacion"], 3),
            num(f["f1_validacion"], 4),
            num(100 * f["proporcion_positivos_validacion"]),
            num(f["pared_s"], 0),
        ]
        for _, f in elegidas.sort_values("version").iterrows()
    ]

    pared_busqueda = m["pared_s"].mean()
    pared_semillas = elegidas["pared_s"].mean()
    horas_busqueda = CORRIDAS_BUSQUEDA * pared_busqueda / 3600
    horas_semillas = CORRIDAS_SEMILLAS * pared_semillas / 3600
    horas_total = horas_busqueda + horas_semillas
    por_epoca = e["duracion_entrenamiento_s"].mean() + e["duracion_validacion_s"].mean()
    horas_tope = (CORRIDAS_BUSQUEDA + CORRIDAS_SEMILLAS) * 50 * por_epoca / 3600

    return f"""# Búsqueda de META con h = 20, diseño de la decisión 26

20 configuraciones, semilla 42, tres versiones, 60 corridas completas. Solo se usó entrenamiento y validación. La prueba no se abrió. Estas corridas son del registro oficial y cuentan para el experimento. Generado por `python -m scripts.piloto_d26_reporte`.

Hash de commit de las 60 corridas: {", ".join(f"`{h}` ({n})" for h, n in m["commit_hash"].value_counts().items())}.

Umbral π_train = {num(pi, 4)}. Proporción de etiquetas 1 en validación {num(100 * base_val)} %. La GPU estuvo compartida, así que los tiempos solo estiman la duración (decisión 25).

## Versión 1

{tabla_version(m, 1)}

## Versión 2

{tabla_version(m, 2)}

## Versión 3

{tabla_version(m, 3)}

## Alarmas

{tabla(["Alarma", "Estado", "Dato"], [
    ["Decisión 11, 0 positivos", "Activa" if ceros else "No activa", f"{ceros} de 60"],
    ["Menos de 5 % de positivos", "Activa" if bajo else "No activa", f"{bajo} de 60"],
    ["Más de 95 % de positivos", "Activa" if sobre else "No activa", f"{sobre} de 60"],
    ["F1 igual o menor al de predecir siempre 1", "Activa" if bajo_siempre else "No activa", f"{bajo_siempre} de 60 con F1 igual o menor a {num(f1_siempre, 4)}. Máximo {num(m['f1_validacion'].max(), 4)}"],
    ["λ que no se mueve de 0", "Activa" if (lam["lambda_abs"] == 0).any() else "No activa", f"λ absoluto medio entre {num(lam['lambda_abs'].min(), 4)} y {num(lam['lambda_abs'].max(), 4)}"],
    ["Pérdida de entrenamiento que no baja", "Activa" if (caida <= 0).any() else "No activa", f"Baja en {int((caida > 0).sum())} de 60. Caída mediana {num(caida.median(), 4)}"],
    ["Pérdida de validación que no supera a predecir π_train constante", "Activa" if bajo_constante < 60 else "No activa", f"{bajo_constante} de 60 bajo {num(constante, 5)}. Mínimo {num(m['perdida_validacion'].min(), 5)}"],
])}

## Versión 3 contra las líneas base, por configuración

Una sola semilla por configuración, sin prueba estadística.

F1 con π_train.

{tabla(["Comparación", "Diferencia mediana", "Gana en", "Empates"], comparacion(m, "f1_validacion"))}

Pérdida de validación, donde una diferencia negativa favorece a la versión 3.

{tabla(["Comparación", "Diferencia mediana", "Mayor en", "Empates"], comparacion(m, "perdida_validacion", 5))}

AUC, solo diagnóstico.

{tabla(["Comparación", "Diferencia mediana", "Gana en", "Empates"], comparacion(m, "auc_validacion"))}

## Relaciones entre medidas

{tabla(["Correlación de Spearman", "Valor"], [
    ["F1 y proporción de positivos", num(m["f1_validacion"].corr(positivos, method="spearman"), 3)],
    ["F1 y AUC", num(m["f1_validacion"].corr(m["auc_validacion"], method="spearman"), 3)],
    ["Pérdida de validación y AUC", num(m["perdida_validacion"].corr(m["auc_validacion"], method="spearman"), 3)],
])}

## Configuración que elige el protocolo

{tabla(["Versión", "Config.", "Época elegida", "Pérdida val.", "AUC", "F1", "% positivos", "s por corrida"], filas_elegidas)}

## Duración del experimento completo

Las 60 corridas promediaron {num(pared_busqueda, 1)} s y sumaron {num(m["pared_s"].sum() / 3600)} horas. Las configuraciones elegidas promediaron {num(pared_semillas, 1)} s, y esa cifra se usa para la fase de semillas.

{tabla(["Fase", "Corridas", "s por corrida", "Horas"], [
    ["Búsqueda", str(CORRIDAS_BUSQUEDA), num(pared_busqueda, 1), num(horas_busqueda, 1)],
    ["Semillas", str(CORRIDAS_SEMILLAS), num(pared_semillas, 1), num(horas_semillas, 1)],
    ["Total", str(CORRIDAS_BUSQUEDA + CORRIDAS_SEMILLAS), "", num(horas_total, 1)],
])}

La estimación extrapola una acción y un horizonte a las demás, con la misma carga de GPU. Las 60 corridas ya hechas descuentan {num(m["pared_s"].sum() / 3600)} horas de la búsqueda. Margen hasta {LIMITE_HORAS} horas, factor {num(LIMITE_HORAS / horas_total, 1)}. La cota con 50 épocas en todas las corridas es de {num(horas_tope, 0)} horas. Ninguna corrida pasó de {m["epocas_corridas"].max():.0f} épocas.
"""


if __name__ == "__main__":
    REPORTE.write_text(construir(), encoding="utf-8", newline="\n")
