"""Cola reanudable de la prueba de la receta (docs/libro/PREREGISTRO_RECETA.md).

Uso:
  python -m src.libro.evaluar va [--minutos 8]   ajusta con entrenamiento y evalúa en V-a, por lotes
  python -m src.libro.evaluar estado              cuenta lo hecho y lo pendiente
  python -m src.libro.evaluar vb                  solo las preseleccionadas, exige results/libro/preseleccion.csv commiteado

Nunca abre data/processed/test.parquet ni garch_test.parquet y se detiene si ve una barra posterior al 2026-10-06.
"""

import argparse
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.datos import RAIZ, SIMBOLOS
from src.eval.indicadores import cargar_dtb3, tasa_libre_diaria
from src.info.datos import cargar_accion, exigir_limite
from src.libro import caracteristicas, etiquetas, metricas, muestreo
from src.libro.modelo import MINIMO_OPERACIONES, pliegues_purgados, seleccionar, unicidad

RESULTADOS = RAIZ / "results/libro"
DATOS = RAIZ / "data/libro"
MUESTREOS = ("S1", "S2", "S3")
REGLAS = ("R0", "R1", "R2", "R3")
HORIZONTES = (10, 20, 30)
KS = (1, 2)
ENTRADAS = {"F0": caracteristicas.F0, "FL": caracteristicas.FL}
MODELOS = ("LR", "HGB")
COLUMNAS_META = ("simbolo", "muestreo", "regla", "horizonte", "k", "entradas", "modelo")


def clave(fila: dict) -> str:
    return "_".join(str(fila[c]) for c in COLUMNAS_META)


def recetas():
    for s in MUESTREOS:
        for r in REGLAS:
            for h in HORIZONTES:
                for k in KS:
                    yield s, r, h, k


# ---------------------------------------------------------------- preparación por acción (solo entrenamiento fija parámetros)

def reglas_primarias(t: pd.DataFrame, sigma: np.ndarray, signo_cusum: np.ndarray) -> dict[str, np.ndarray]:
    L = caracteristicas.log_precio(t)
    r1 = (L.ewm(span=5, adjust=False).mean() > L.ewm(span=20, adjust=False).mean()).to_numpy()
    close = t["close"]
    r2 = (close > close.shift(1).rolling(30, min_periods=30).max()).to_numpy()
    suma5 = t["retorno"].rolling(5, min_periods=5).sum().to_numpy()
    with np.errstate(invalid="ignore"):
        r3 = suma5 < -sigma * np.sqrt(5)
    return {"R0": np.ones(len(t), dtype=bool), "R1": r1, "R2": r2, "R3": r3, "_signo_cusum": signo_cusum}


def preparar_accion(simbolo: str) -> dict:
    ruta = DATOS / "cache" / f"{simbolo}.pkl"
    if ruta.exists():
        return pickle.loads(ruta.read_bytes())
    t = cargar_accion(simbolo)
    exigir_limite(t, simbolo)
    X, info = caracteristicas.preparar(t)
    sesion = t["sesion"].to_numpy()
    entrenamiento = (t["tramo"] == "entrenamiento").to_numpy()
    sigma = etiquetas.sigma_minuto(t["varianza_garch"].to_numpy())
    valor = (t["vwap"] * t["volume"]).to_numpy(dtype=np.float64)
    B = muestreo.tamano_dolar(valor, sesion, entrenamiento)
    s2 = muestreo.barras_dolar(valor, sesion, B)
    r = t["retorno"].to_numpy(dtype=np.float64)
    c = muestreo.elegir_c(r, sigma, sesion, entrenamiento)
    s3, signo = muestreo.cusum(r, sigma, sesion, c)
    completas = X.notna().all(axis=1).to_numpy() & np.isfinite(sigma)
    prep = {
        "simbolo": simbolo,
        "X": X.to_numpy(dtype=np.float64),
        "columnas": list(X.columns),
        "close": t["close"].to_numpy(dtype=np.float64),
        "sesion": sesion,
        "tramo": t["tramo"].to_numpy(),
        "sigma": sigma,
        "valida": {h: t[f"valida_h{h}"].to_numpy(dtype=bool) for h in HORIZONTES},
        "eventos": {"S1": np.ones(len(t), dtype=bool), "S2": s2, "S3": s3},
        "reglas": reglas_primarias(t, sigma, signo),
        "completas": completas,
        "parametros": {
            "simbolo": simbolo, "d": info["d"], "ancho_ffd": info["ancho_ffd"],
            "adf": {str(k): v for k, v in info["adf"].items()}, "tamano_dolar": B, "c_cusum": c,
            "tasa_eventos_entrenamiento": {"S2": float(s2[entrenamiento].mean()), "S3": float(s3[entrenamiento].mean())},
        },
    }
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(pickle.dumps(prep))
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    (RESULTADOS / f"parametros_{simbolo}.json").write_text(json.dumps(prep["parametros"], indent=2), encoding="utf-8")
    return prep


def operaciones(prep: dict, muestreo_: str, regla: str, h: int, k: int) -> dict:
    """Operaciones propuestas de una receta: índices, etiqueta, retorno de salida, fila de salida, tramo."""
    m = prep["valida"][h] & prep["completas"] & prep["eventos"][muestreo_] & prep["reglas"][regla]
    if regla == "R3" and muestreo_ == "S3":
        m &= prep["reglas"]["_signo_cusum"] == -1
    idx = np.flatnonzero(m)
    retorno, minutos, tipo = etiquetas.triple_barrera(prep["close"], idx, prep["sigma"], h, k)
    return {"idx": idx, "y": etiquetas.meta_etiqueta(retorno), "retorno": retorno, "salida": idx + minutos,
            "tipo": tipo, "tramo": prep["tramo"][idx], "sesion": prep["sesion"][idx]}


# ---------------------------------------------------------------- ajuste y evaluación

def sesiones_de(prep: dict, tramo: str) -> np.ndarray:
    return np.unique(prep["sesion"][prep["tramo"] == tramo])


def ajustar_receta(prep: dict, ops: dict, entradas: str, modelo: str):
    ent = ops["tramo"] == "entrenamiento"
    idx, y = ops["idx"][ent], ops["y"][ent]
    columnas = [prep["columnas"].index(c) for c in ENTRADAS[entradas]]
    X = prep["X"][idx][:, columnas]
    w = unicidad(idx, ops["salida"][ent], len(prep["close"]))
    w = w / w.mean()
    sesiones = sesiones_de(prep, "entrenamiento")
    sesion_idx = np.searchsorted(sesiones, ops["sesion"][ent])
    pliegues = pliegues_purgados(sesion_idx, idx, ops["salida"][ent], len(sesiones))
    return seleccionar(modelo, X, y, w, pliegues), columnas


def evaluar_tramo(prep: dict, ops: dict, ajuste, columnas: list[int], tramo: str, h: int, dtb3: pd.DataFrame,
                  p_estrella: float, base_train: float) -> dict:
    m = ops["tramo"] == tramo
    sesiones = sesiones_de(prep, tramo)
    tasa = tasa_libre_diaria(sesiones, dtb3)
    if not m.any():
        prob = np.array([])
    else:
        prob = ajuste.modelo.predict_proba(prep["X"][ops["idx"][m]][:, columnas])[:, 1]
    return metricas.resumen(ops["y"][m], prob, ops["retorno"][m], ops["sesion"][m], sesiones, h, tasa, p_estrella, base_train)


def ruta_modelo(fila: dict) -> Path:
    return DATOS / "modelos" / fila["simbolo"] / f"{clave(fila)}.pkl"


def hechas(ruta: Path) -> set[str]:
    if not ruta.exists():
        return set()
    return set(pd.read_csv(ruta, usecols=["clave"])["clave"])


def anexar(ruta: Path, filas: list[dict]) -> None:
    if not filas:
        return
    df = pd.DataFrame(filas)
    df.to_csv(ruta, mode="a", header=not ruta.exists(), index=False)


def ruta_va(simbolo: str) -> Path:
    return RESULTADOS / f"va_metricas_{simbolo}.csv"


def leer_va() -> pd.DataFrame:
    return pd.concat([pd.read_csv(ruta_va(s)) for s in SIMBOLOS if ruta_va(s).exists()], ignore_index=True)


def correr_va(minutos: float, simbolos: tuple = SIMBOLOS) -> int:
    inicio = time.time()
    dtb3 = cargar_dtb3()
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    for simbolo in simbolos:
        ruta = ruta_va(simbolo)
        ya = hechas(ruta)
        prep = preparar_accion(simbolo)
        for s, r, h, k in recetas():
            base = {"simbolo": simbolo, "muestreo": s, "regla": r, "horizonte": h, "k": k}
            claves = {clave({**base, "entradas": e, "modelo": mo}) for e in ENTRADAS for mo in MODELOS}
            if claves <= ya:
                continue
            if time.time() - inicio > minutos * 60:
                print(f"PENDIENTES {pendientes()}")
                return 1
            ops = operaciones(prep, s, r, h, k)
            ent = ops["tramo"] == "entrenamiento"
            neto_train = ops["retorno"][ent] - etiquetas.COSTO
            p_estrella = etiquetas.precision_implicita(neto_train, ops["y"][ent])
            base_train = float(ops["y"][ent].mean()) if ent.any() else float("nan")
            filas = []
            for e in ENTRADAS:
                for mo in MODELOS:
                    fila = {**base, "entradas": e, "modelo": mo}
                    fila["clave"] = clave(fila)
                    if fila["clave"] in ya:
                        continue
                    comunes = {"n_entrenamiento": int(ent.sum()), "p_estrella": p_estrella, "base_train": base_train,
                               "propuestas_va": int((ops["tramo"] == "va").sum())}
                    if ent.sum() < MINIMO_OPERACIONES or len(np.unique(ops["y"][ent])) < 2 or not np.isfinite(p_estrella):
                        filas.append({**fila, **comunes, "evaluable": False, "ensayos": 0})
                        continue
                    ajuste, columnas = ajustar_receta(prep, ops, e, mo)
                    res = evaluar_tramo(prep, ops, ajuste, columnas, "va", h, dtb3, p_estrella, base_train)
                    res.pop("_exceso")
                    destino = ruta_modelo(fila)
                    destino.parent.mkdir(parents=True, exist_ok=True)
                    destino.write_bytes(pickle.dumps({"modelo": ajuste.modelo, "columnas": columnas, "params": ajuste.params}))
                    filas.append({**fila, **comunes, "evaluable": True, "ensayos": ajuste.ensayos,
                                  "params": json.dumps(ajuste.params), "perdidas_cv": json.dumps(ajuste.perdidas_cv),
                                  **{f"{c}": v for c, v in res.items()}})
            anexar(ruta, filas)
            ya |= {f["clave"] for f in filas}
    print("PENDIENTES 0")
    return 0


def recalcular_va(simbolo: str) -> None:
    """Recalcula las métricas de V-a desde los modelos guardados, sin reajustar (desviación 1 del preregistro)."""
    dtb3 = cargar_dtb3()
    prep = preparar_accion(simbolo)
    viejo = pd.read_csv(ruta_va(simbolo))
    filas = []
    for (s, r, h, k), grupo in viejo.groupby(["muestreo", "regla", "horizonte", "k"], sort=False):
        ops = operaciones(prep, s, r, int(h), int(k))
        for _, f in grupo.iterrows():
            fila = f.to_dict()
            if not f["evaluable"]:
                filas.append(fila)
                continue
            guardado = pickle.loads(ruta_modelo(fila).read_bytes())

            class _A:
                modelo = guardado["modelo"]

            res = evaluar_tramo(prep, ops, _A, guardado["columnas"], "va", int(h), dtb3, f["p_estrella"], f["base_train"])
            res.pop("_exceso")
            fila.update(res)
            filas.append(fila)
    pd.DataFrame(filas).to_csv(ruta_va(simbolo), index=False)
    print(f"{simbolo}: recalculadas {len(filas)} filas")


def pendientes() -> int:
    total = len(SIMBOLOS) * len(MUESTREOS) * len(REGLAS) * len(HORIZONTES) * len(KS) * len(ENTRADAS) * len(MODELOS)
    return total - sum(len(hechas(ruta_va(s))) for s in SIMBOLOS)


def exigir_commiteado(ruta: Path) -> None:
    relativa = ruta.relative_to(RAIZ).as_posix()
    rastreado = subprocess.run(["git", "ls-files", "--error-unmatch", relativa], cwd=RAIZ, capture_output=True)
    sucio = subprocess.run(["git", "status", "--porcelain", relativa], cwd=RAIZ, capture_output=True, text=True)
    if rastreado.returncode != 0 or sucio.stdout.strip():
        raise RuntimeError(f"{relativa} debe estar commiteado y sin cambios antes de evaluar V-b")


def correr_vb() -> None:
    ruta_pre = RESULTADOS / "preseleccion.csv"
    exigir_commiteado(ruta_pre)
    pre = pd.read_csv(ruta_pre)
    dtb3 = cargar_dtb3()
    filas = []
    for _, p in pre.iterrows():
        for simbolo in SIMBOLOS:
            prep = preparar_accion(simbolo)
            fila = {"simbolo": simbolo, "muestreo": p["muestreo"], "regla": p["regla"], "horizonte": int(p["horizonte"]),
                    "k": int(p["k"]), "entradas": p["entradas"], "modelo": p["modelo"]}
            fila["clave"] = clave(fila)
            guardado = pickle.loads(ruta_modelo(fila).read_bytes())
            ops = operaciones(prep, fila["muestreo"], fila["regla"], fila["horizonte"], fila["k"])
            ent = ops["tramo"] == "entrenamiento"
            p_estrella = etiquetas.precision_implicita(ops["retorno"][ent] - etiquetas.COSTO, ops["y"][ent])
            base_train = float(ops["y"][ent].mean())

            class _A:
                modelo = guardado["modelo"]

            res = evaluar_tramo(prep, ops, _A, guardado["columnas"], "vb", fila["horizonte"], dtb3, p_estrella, base_train)
            exceso = res.pop("_exceso")
            filas.append({**fila, "combinacion": p["combinacion"], **res, "exceso": json.dumps(list(map(float, exceso)))})
    pd.DataFrame(filas).to_csv(RESULTADOS / "vb_metricas.csv", index=False)
    print(f"V-b evaluadas {len(filas)} filas")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("fase", choices=["va", "vb", "estado", "recalcular_va"])
    a.add_argument("--minutos", type=float, default=8.0)
    a.add_argument("--simbolo", choices=SIMBOLOS)
    args = a.parse_args()
    if args.fase == "va":
        raise SystemExit(correr_va(args.minutos, (args.simbolo,) if args.simbolo else SIMBOLOS))
    if args.fase == "recalcular_va":
        for s in ((args.simbolo,) if args.simbolo else SIMBOLOS):
            recalcular_va(s)
    elif args.fase == "vb":
        correr_vb()
    else:
        print(f"PENDIENTES {pendientes()}")


if __name__ == "__main__":
    main()
