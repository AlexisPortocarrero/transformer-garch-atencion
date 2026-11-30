"""Ablación por familias en V-a (desviación 4 del preregistro, análisis secundario).

AUC de F0 más cada familia por separado frente a F0, con E0 y E2, h = 20, muestreo min, LR y HGB.
Uso: python -m src.info.familias --simbolos META NVDA --presupuesto 480
     python -m src.info.familias --resumir
"""

import argparse
import time

import pandas as pd

from src.info.datos import DATOS, RESULTADOS, SIMBOLOS
from src.info.entradas import CONTEXTO, F0, SUFIJOS_F2
from src.info.evaluar import evaluar_unidad, hechas, preparar
from src.info.tablas import markdown

FAMILIAS = {
    "momentum": ("mom5", "mom15", "mom60", "rsi14", "macd_hist", "bb_pctb", "dist_vwap", "ret_sesion", "salto_nocturno"),
    "volatilidad": ("atr14", "parkinson15", "garman_klass15", "rv15", "rv60"),
    "volumen_micro": ("vol_rel20", "tam_operacion", "clv", "spread_ar30"),
    "estacionalidad": ("min_al_cierre",),
    "indices": tuple(f"{a}_{s}" for a in CONTEXTO for s in SUFIJOS_F2),
}
ETIQUETAS = ("E0", "E2")
H = 20
SALIDA = DATOS / "familias"


def grupos(simbolo: str) -> dict[str, tuple[str, ...]]:
    otros = tuple(f"{a}_{s}" for a in SIMBOLOS if a != simbolo for s in SUFIJOS_F2)
    return {f"F0+{k}": (*F0, *v) for k, v in {**FAMILIAS, "acciones": otros}.items()}


def correr(simbolos: list[str], presupuesto: float) -> None:
    inicio = time.perf_counter()
    for simbolo in simbolos:
        accion = None
        for etiqueta in ETIQUETAS:
            ruta = SALIDA / simbolo / f"h{H}_{etiqueta}_min.csv"
            combos = [("VOLHORA", "HGB")] + [(e, m) for e in ["F0", *grupos(simbolo)] for m in ("LR", "HGB")]
            faltan = [c for c in combos if c not in hechas(ruta)]
            if not faltan or time.perf_counter() - inicio > presupuesto:
                continue
            if accion is None:
                accion = preparar(simbolo)
                accion.conjuntos.update(grupos(simbolo))
            filas = pd.DataFrame(evaluar_unidad(accion, H, etiqueta, "min", "va", faltan))
            ruta.parent.mkdir(parents=True, exist_ok=True)
            if ruta.exists():
                filas = pd.concat([pd.read_csv(ruta), filas], ignore_index=True)
            filas.to_csv(ruta, index=False, lineterminator="\n")
            print(f"{simbolo} {etiqueta}: {len(faltan)} combinaciones, {time.perf_counter() - inicio:.0f} s")


def resumir() -> None:
    m = pd.concat([pd.read_csv(a) for a in sorted(SALIDA.glob("*/*.csv"))], ignore_index=True)
    clave = ["simbolo", "etiqueta", "modelo"]
    f0 = m[m["entradas"] == "F0"].set_index(clave)["auc"].rename("auc_f0")
    d = m[m["entradas"].str.startswith("F0+")].join(f0, on=clave)
    d["delta_auc"] = d["auc"] - d["auc_f0"]
    r = (
        d.groupby(["etiqueta", "modelo", "entradas"])
        .agg(acciones=("simbolo", "nunique"), delta_medio=("delta_auc", "mean"),
             positivas=("delta_auc", lambda s: int((s > 0).sum())), delta_min=("delta_auc", "min"), delta_max=("delta_auc", "max"))
        .reset_index()
    )
    d.to_csv(RESULTADOS / "familias_metricas.csv", index=False, lineterminator="\n")
    r.to_csv(RESULTADOS / "familias.csv", index=False, lineterminator="\n")
    with open(RESULTADOS / "familias.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("# Ablación por familias en V-a (análisis secundario)\n\n")
        f.write("Delta de AUC de F0 más cada familia frente a F0, h = 20, muestreo min, mismas muestras. Media de las cinco acciones.\n\n")
        f.write(markdown(r, 5))
    print(r.to_string(index=False))


def main(lista: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--simbolos", nargs="+", default=list(SIMBOLOS))
    p.add_argument("--presupuesto", type=float, default=480.0)
    p.add_argument("--resumir", action="store_true")
    args = p.parse_args(lista)
    resumir() if args.resumir else correr(args.simbolos, args.presupuesto)


if __name__ == "__main__":
    main()
