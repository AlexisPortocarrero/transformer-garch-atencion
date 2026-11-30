"""Preselección en V-a y regla de señal en V-b de la receta (preregistro, secciones 9 a 11).

Uso:
  python -m src.libro.analisis va   escribe results/libro/va_resumen.csv, preseleccion.csv y va_resumen.md
  python -m src.libro.analisis vb   escribe results/libro/confirmacion.csv y confirmacion.md

No ajusta modelos. Lee results/libro/va_metricas_{SIMBOLO}.csv y vb_metricas.csv.
"""

import argparse
import json

import numpy as np
import pandas as pd

from src.libro import metricas
from src.libro.evaluar import COLUMNAS_META, RESULTADOS, leer_va

ENSAYOS_PREVIOS = 3445
MINIMO_OPERACIONES_TOMADAS = 30
ACCIONES_MINIMAS = 4
MAXIMO_PRESELECCION = 10
COMBINACION = [c for c in COLUMNAS_META if c != "simbolo"]


def nombre(fila) -> str:
    return "_".join(str(fila[c]) for c in COMBINACION)


def resumir_va(va: pd.DataFrame) -> pd.DataFrame:
    va = va.copy()
    va["cubre"] = (va["operaciones"] >= MINIMO_OPERACIONES_TOMADAS) & (va["precision"] > va["p_estrella"])
    va["ventaja"] = va["precision"] - va["p_estrella"]
    g = va.groupby(COMBINACION)
    r = g.agg(
        acciones=("simbolo", "nunique"),
        evaluables=("evaluable", "sum"),
        acciones_cubre=("cubre", "sum"),
        ventaja_media=("ventaja", "mean"),
        retorno_medio_neto=("retorno_medio_neto", "mean"),
        operaciones_media=("operaciones", "mean"),
        precision_media=("precision", "mean"),
        p_estrella_media=("p_estrella", "mean"),
        sharpe_anual_medio=("sharpe_anual", "mean"),
        psr0_medio=("psr0", "mean"),
        log_loss_medio=("log_loss", "mean"),
        log_loss_constante_medio=("log_loss_constante", "mean"),
    ).reset_index()
    r["combinacion"] = r.apply(nombre, axis=1)
    r["preseleccionable"] = (r["acciones_cubre"] >= ACCIONES_MINIMAS) & (r["retorno_medio_neto"] > 0) & (r["evaluables"] == 5)
    return r


def ensayos_totales(va: pd.DataFrame) -> int:
    return ENSAYOS_PREVIOS + int(va["ensayos"].sum())


def correr_va() -> None:
    va = leer_va()
    r = resumir_va(va)
    r.to_csv(RESULTADOS / "va_resumen.csv", index=False)
    pre = r[r["preseleccionable"]].sort_values("ventaja_media", ascending=False).head(MAXIMO_PRESELECCION)
    pre.to_csv(RESULTADOS / "preseleccion.csv", index=False)
    evaluables = va[va["evaluable"]]
    var_sr = float(np.var(evaluables["sr_sesion"], ddof=1))
    n = ensayos_totales(va)
    info = {
        "filas": len(va), "evaluables": int(len(evaluables)), "combinaciones": len(r),
        "ensayos_esta_prueba": int(va["ensayos"].sum()), "ensayos_totales": n,
        "varianza_sr_va": var_sr, "sr_referencia_dsr": metricas.sr_deflactado_ref(var_sr, n),
        "combinaciones_con_alguna_accion_que_cubre": int((r["acciones_cubre"] > 0).sum()),
        "filas_que_cubren": int(((evaluables["operaciones"] >= MINIMO_OPERACIONES_TOMADAS) & (evaluables["precision"] > evaluables["p_estrella"])).sum()),
        "filas_retorno_positivo": int((evaluables["retorno_medio_neto"] > 0).sum()),
        "preseleccionadas": len(pre),
    }
    (RESULTADOS / "va_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(pre.to_string())


def correr_vb() -> None:
    info = json.loads((RESULTADOS / "va_info.json").read_text(encoding="utf-8"))
    sr_ref = info["sr_referencia_dsr"]
    va = leer_va()
    vb = pd.read_csv(RESULTADOS / "vb_metricas.csv")
    vb["dsr"] = [metricas.psr(np.array(json.loads(e)), sr_ref) for e in vb["exceso"]]
    vb["cubre_vb"] = (vb["operaciones"] >= MINIMO_OPERACIONES_TOMADAS) & (vb["precision"] > vb["p_estrella"])
    va = va.assign(cubre_va=(va["operaciones"] >= MINIMO_OPERACIONES_TOMADAS) & (va["precision"] > va["p_estrella"]))
    unidas = vb.merge(va[["clave", "cubre_va"]], on="clave", how="left")
    unidas["cubre_ambos"] = unidas["cubre_va"] & unidas["cubre_vb"]
    g = unidas.groupby("combinacion")
    c = g.agg(acciones_cubre_ambos=("cubre_ambos", "sum"), retorno_medio_neto_vb=("retorno_medio_neto", "mean"),
              precision_media_vb=("precision", "mean"), p_estrella_media=("p_estrella", "mean"),
              operaciones_media_vb=("operaciones", "mean"), sharpe_anual_medio_vb=("sharpe_anual", "mean"),
              dsr_medio_vb=("dsr", "mean"), psr0_medio_vb=("psr0", "mean")).reset_index()
    c["senal"] = (c["acciones_cubre_ambos"] >= ACCIONES_MINIMAS) & (c["retorno_medio_neto_vb"] > 0) & (c["dsr_medio_vb"] > 0.95)
    c.to_csv(RESULTADOS / "confirmacion.csv", index=False)
    unidas.drop(columns=["exceso"]).to_csv(RESULTADOS / "vb_detalle.csv", index=False)
    print(c.to_string())


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("fase", choices=["va", "vb"])
    args = a.parse_args()
    correr_va() if args.fase == "va" else correr_vb()


if __name__ == "__main__":
    main()
