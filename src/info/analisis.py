"""Consolida las métricas, calcula la habilidad más allá de la volatilidad y aplica la regla de señal clara.

Uso:
    python -m src.info.analisis va      escribe va_metricas.csv, va_combinaciones.csv, va_resumen.md y preseleccion.csv
    python -m src.info.analisis vb      escribe vb_metricas.csv y confirmacion.csv (requiere la evaluación de V-b)
"""

import argparse

import numpy as np
import pandas as pd

from src.info.datos import DATOS, RESULTADOS
from src.info.tablas import markdown

UMBRAL_HABILIDAD = 0.01
MINIMO_POSITIVAS = 4
ACCIONES = 5
MAXIMO_PRESELECCION = 10
CLAVE_UNIDAD = ["simbolo", "horizonte", "etiqueta", "muestreo", "tramo"]
CLAVE_COMBINACION = ["etiqueta", "horizonte", "muestreo", "entradas", "modelo"]


def consolidar(tramo: str) -> pd.DataFrame:
    archivos = sorted((DATOS / tramo).glob("*/*.csv"))
    if not archivos:
        raise SystemExit(f"No hay métricas de {tramo} en data/info/{tramo}")
    m = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
    if m.duplicated(CLAVE_UNIDAD + ["entradas", "modelo"]).any():
        raise ValueError("Combinaciones repetidas en las métricas")
    referencia = m[m["entradas"] == "VOLHORA"].set_index(CLAVE_UNIDAD)["auc"].rename("auc_volhora")
    m = m.join(referencia, on=CLAVE_UNIDAD)
    m["habilidad"] = m["auc"] - m["auc_volhora"]
    m["precision_top10_menos_base"] = m["precision_top10"] - m["proporcion_1_eval"]
    return m.sort_values(CLAVE_UNIDAD + ["entradas", "modelo"]).reset_index(drop=True)


def resumir(m: pd.DataFrame) -> pd.DataFrame:
    g = m.groupby(CLAVE_COMBINACION)
    r = g.agg(
        acciones=("simbolo", "nunique"),
        habilidad_media=("habilidad", "mean"),
        acciones_positivas=("habilidad", lambda s: int((s > 0).sum())),
        habilidad_min=("habilidad", "min"),
        auc_medio=("auc", "mean"),
        auc_volhora_medio=("auc_volhora", "mean"),
        top10_menos_base=("precision_top10_menos_base", "mean"),
        umbral_operaciones=("umbral_operaciones", "mean"),
        umbral_retorno_medio=("umbral_retorno_medio", "mean"),
        umbral_sharpe=("umbral_sharpe", "mean"),
        top10_retorno_medio=("top10_retorno_medio", "mean"),
        top10_sharpe=("top10_sharpe", "mean"),
        n_evaluacion=("n_evaluacion", "mean"),
    ).reset_index()
    return r.sort_values("habilidad_media", ascending=False).reset_index(drop=True)


def preseleccionar(r: pd.DataFrame) -> pd.DataFrame:
    candidatas = r[r["entradas"].isin(["F0", "F1", "F2", "F3"])]
    cumple = (
        (candidatas["acciones"] == ACCIONES)
        & (candidatas["habilidad_media"] > UMBRAL_HABILIDAD)
        & (candidatas["acciones_positivas"] >= MINIMO_POSITIVAS)
    )
    elegidas = candidatas[cumple].sort_values("habilidad_media", ascending=False).head(MAXIMO_PRESELECCION)
    return elegidas[CLAVE_COMBINACION + ["habilidad_media", "acciones_positivas"]].rename(
        columns={"habilidad_media": "habilidad_va", "acciones_positivas": "positivas_va"}
    )


def incrementos(m: pd.DataFrame) -> pd.DataFrame:
    """Habilidad de F1, F2 y F3 menos la de F0, pareada por unidad y modelo. Responde la pregunta 1."""
    clave = CLAVE_UNIDAD + ["modelo"]
    base = m[m["entradas"] == "F0"].set_index(clave)["auc"].rename("auc_f0")
    otros = m[m["entradas"].isin(["F1", "F2", "F3"])].join(base, on=clave)
    otros["delta_auc_vs_f0"] = otros["auc"] - otros["auc_f0"]
    return (
        otros.groupby(["entradas", "modelo", "etiqueta", "horizonte", "muestreo"])
        .agg(acciones=("simbolo", "nunique"), delta_medio=("delta_auc_vs_f0", "mean"),
             positivas=("delta_auc_vs_f0", lambda s: int((s > 0).sum())))
        .reset_index()
    )


def escribir(tabla: pd.DataFrame, nombre: str) -> None:
    tabla.to_csv(RESULTADOS / nombre, index=False, lineterminator="\n")


def analizar_va() -> None:
    m = consolidar("va")
    r = resumir(m)
    pre = preseleccionar(r)
    inc = incrementos(m)
    escribir(m, "va_metricas.csv")
    escribir(r, "va_combinaciones.csv")
    escribir(inc, "va_incrementos.csv")
    escribir(pre, "preseleccion.csv")
    columnas = ["etiqueta", "horizonte", "muestreo", "entradas", "modelo", "acciones", "habilidad_media", "acciones_positivas",
                "auc_medio", "top10_menos_base", "umbral_retorno_medio", "top10_retorno_medio"]
    por_familia = (
        inc.groupby(["entradas", "modelo"]).agg(delta_medio=("delta_medio", "mean"),
                                               unidades_positivas=("delta_medio", lambda s: int((s > 0).sum())),
                                               unidades=("delta_medio", "size")).reset_index()
    )
    with open(RESULTADOS / "va_resumen.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("# V-a, resumen de la evaluación barata\n\n")
        f.write(f"{len(m)} filas de métricas, {m['simbolo'].nunique()} acciones, {len(r)} combinaciones. ")
        f.write(f"Preseleccionadas para V-b: {len(pre)}.\n\n")
        f.write("## Las 25 combinaciones de mayor habilidad media\n\n")
        f.write(markdown(r[r["entradas"].isin(["F0", "F1", "F2", "F3"])][columnas].head(25), 5))
        f.write("\n## Incremento de AUC frente a F0 (media de las unidades de cada etiqueta, horizonte y muestreo)\n\n")
        f.write(markdown(por_familia, 5))
        f.write("\n## Preselección\n\n")
        f.write(markdown(pre, 5) if len(pre) else "Ninguna combinación cumple la regla de preselección.\n")
    print(r[r["entradas"].isin(["F0", "F1", "F2", "F3"])][columnas].head(25).to_string(index=False))
    print(por_familia.to_string(index=False))
    print(f"PRESELECCIONADAS {len(pre)}")
    print(pre.to_string(index=False))


def analizar_vb(preseleccion: str = "preseleccion.csv", salida: str = "confirmacion.csv") -> None:
    pre = pd.read_csv(RESULTADOS / preseleccion)
    m = consolidar("vb")
    r = resumir(m)
    c = pre.merge(r, on=CLAVE_COMBINACION, how="left")
    c["senal_clara"] = (c["acciones"] == ACCIONES) & (c["habilidad_media"] > 0) & (c["umbral_retorno_medio"] > 0)
    escribir(m, "vb_metricas.csv")
    escribir(c, salida)
    print(c.to_string(index=False))


def main(lista: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tramo", choices=["va", "vb"])
    p.add_argument("--preseleccion", default="preseleccion.csv")
    p.add_argument("--salida", default="confirmacion.csv")
    args = p.parse_args(lista)
    analizar_va() if args.tramo == "va" else analizar_vb(args.preseleccion, args.salida)


if __name__ == "__main__":
    main()
