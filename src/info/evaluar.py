"""Etapas 5 y 6. Modelos baratos por acción, horizonte, etiqueta, muestreo y entradas (preregistro, secciones 4 a 8).

Uso:
    python -m src.info.evaluar va --simbolos META NVDA --entradas F0 F2 --presupuesto 480
    python -m src.info.evaluar vb --presupuesto 480      (solo con results/info/preseleccion.csv commiteado)

Cada unidad (acción, h, etiqueta, muestreo) escribe data/info/{tramo}/{acción}/h{h}_{etiqueta}_{muestreo}.csv.
Una combinación ya escrita no se repite, así que la cola se reanuda volviendo a lanzar el mismo comando.
"""

import argparse
import math
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.eda.datos import RAIZ, calendario
from src.eval.indicadores import cargar_dtb3, simular, tasa_libre_diaria
from src.info.datos import DATOS, RESULTADOS, SIMBOLOS, cargar_accion, exigir_limite
from src.info.entradas import CONTEXTO, caracteristicas, conjuntos, estadisticos, estandarizar
from src.info.etiquetas import ETIQUETAS, HORIZONTES, MUESTREOS, etiquetar, muestreo

ENTRADAS = ("F0", "F1", "F2", "F3")
REFERENCIA_MODELO = {"VOL": "LR", "HORA": "HGB", "VOLHORA": "HGB"}
C_LR = (0.01, 0.1, 1.0)
ITER_HGB = 400
PLIEGUES = ((0.55, 0.70), (0.70, 0.85), (0.85, 1.0))
FRACCION_TOP = 0.10
PRESELECCION = RESULTADOS / "preseleccion.csv"


def hgb(iteraciones: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=1.0,
        max_iter=iteraciones, early_stopping=False, random_state=0,
    )


def lr(c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=2000)


def pliegues(sesion: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pliegues expansivos por sesiones dentro del entrenamiento."""
    unicas = np.unique(sesion)
    n = len(unicas)
    salida = []
    for hasta, valida in PLIEGUES:
        fin_tr, fin_va = unicas[int(n * hasta) - 1], unicas[int(n * valida) - 1]
        salida.append((sesion <= fin_tr, (sesion > fin_tr) & (sesion <= fin_va)))
    return salida


def perdida(y: np.ndarray, p: np.ndarray) -> float:
    return log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])


def ajustar(modelo: str, X: np.ndarray, y: np.ndarray, sesion: np.ndarray):
    """Elige el hiperparámetro con validación cruzada temporal y reajusta con todo el entrenamiento."""
    folds = [(a, b) for a, b in pliegues(sesion) if len(np.unique(y[a])) == 2 and len(np.unique(y[b])) == 2]
    if not folds:
        raise ValueError("Sin pliegues con las dos clases")
    if modelo == "LR":
        perdidas = {c: np.mean([perdida(y[b], lr(c).fit(X[a], y[a]).predict_proba(X[b])[:, 1]) for a, b in folds]) for c in C_LR}
        elegido = min(perdidas, key=lambda c: (perdidas[c], c))
        return lr(elegido).fit(X, y), elegido, perdidas[elegido]
    curvas = []
    for a, b in folds:
        m = hgb(ITER_HGB).fit(X[a], y[a])
        curvas.append([perdida(y[b], p[:, 1]) for p in m.staged_predict_proba(X[b])])
    curva = np.mean(curvas, axis=0)
    elegido = int(np.argmin(curva)) + 1
    return hgb(elegido).fit(X, y), elegido, float(curva[elegido - 1])


def superiores(p: np.ndarray, fraccion: float = FRACCION_TOP) -> np.ndarray:
    """Las ceil(fraccion · n) muestras de mayor probabilidad. Un empate en el borde lo gana la muestra anterior."""
    orden = np.argsort(-p, kind="stable")
    mascara = np.zeros(len(p), dtype=bool)
    mascara[orden[: math.ceil(fraccion * len(p))]] = True
    return mascara


@dataclass
class Accion:
    simbolo: str
    tabla: pd.DataFrame
    z: pd.DataFrame
    conjuntos: dict
    universo: dict  # h -> bool
    etiquetas: dict  # h -> DataFrame


@lru_cache(maxsize=1)
def dtb3() -> pd.DataFrame:
    return cargar_dtb3()


def otros_activos(simbolo: str) -> dict[str, pd.DataFrame]:
    from src.info.contexto import cargar_contexto

    otros = {}
    for nombre in CONTEXTO:
        if (RAIZ / "data/raw_extra" / nombre).exists():
            c = cargar_contexto(nombre)
            exigir_limite(c, nombre)
            otros[nombre] = c[["timestamp", "retorno"]]
    for s in SIMBOLOS:
        if s != simbolo:
            otros[s] = cargar_accion(s)[["timestamp", "retorno"]]
    return otros


def preparar(simbolo: str) -> Accion:
    tabla = cargar_accion(simbolo)
    otros = otros_activos(simbolo)
    faltan = [c for c in CONTEXTO if c not in otros]
    if faltan:
        print(f"AVISO {simbolo}: sin datos de contexto de {faltan}")
    crudas = caracteristicas(tabla, calendario(simbolo), otros)
    entrenamiento = (tabla["tramo"] == "entrenamiento").to_numpy()
    z = estandarizar(crudas, estadisticos(crudas, entrenamiento))
    grupos = conjuntos([s for s in SIMBOLOS if s != simbolo])
    grupos = {k: tuple(c for c in v if c in z.columns) for k, v in grupos.items()}
    definidas = z[list(grupos["F3"])].notna().all(axis=1).to_numpy()
    universo = {h: tabla[f"valida_h{h}"].to_numpy(dtype=bool) & definidas for h in HORIZONTES}
    etiquetas = {h: etiquetar(tabla, h) for h in HORIZONTES}
    return Accion(simbolo, tabla, z, grupos, universo, etiquetas)


def evaluar_unidad(a: Accion, h: int, etiqueta: str, tipo: str, tramo: str, combinaciones: list[tuple[str, str]]) -> list[dict]:
    t = a.tabla
    base = a.universo[h] & muestreo(t, h, tipo)
    y_todo = a.etiquetas[h][etiqueta].to_numpy()
    con_etiqueta = base & np.isfinite(y_todo)
    tr = con_etiqueta & (t["tramo"].to_numpy() == "entrenamiento")
    ev = con_etiqueta & (t["tramo"].to_numpy() == tramo)
    estrategia = base & (t["tramo"].to_numpy() == tramo)
    y_tr, y_ev = y_todo[tr].astype(int), y_todo[ev].astype(int)
    sesion = t["sesion"].to_numpy()
    sesiones_tramo = np.unique(sesion[t["tramo"].to_numpy() == tramo])
    tasa = tasa_libre_diaria(sesiones_tramo, dtb3())
    retorno = a.etiquetas[h]["retorno_h"].to_numpy()
    pi_train = float(y_tr.mean())
    divisor = h if tipo == "min" else 1
    filas = []
    for entradas, modelo in combinaciones:
        inicio = time.perf_counter()
        X = a.z[list(a.conjuntos[entradas])].to_numpy(dtype=np.float64)
        m, hiper, cv = ajustar(modelo, X[tr], y_tr, sesion[tr])
        p_ev = m.predict_proba(X[ev])[:, 1]
        p_es = m.predict_proba(X[estrategia])[:, 1]
        top = superiores(p_ev)
        fila = {
            "simbolo": a.simbolo, "horizonte": h, "etiqueta": etiqueta, "muestreo": tipo, "tramo": tramo,
            "entradas": entradas, "modelo": modelo, "caracteristicas": X.shape[1], "hiperparametro": hiper, "cv_perdida": cv,
            "n_entrenamiento": int(tr.sum()), "n_evaluacion": int(ev.sum()), "pi_train": pi_train,
            "proporcion_1_eval": float(y_ev.mean()), "auc": float(roc_auc_score(y_ev, p_ev)),
            "perdida_eval": perdida(y_ev, p_ev), "precision_top10": float(y_ev[top].mean()),
        }
        for nombre, pred in (("umbral", p_es > pi_train), ("top10", superiores(p_es))):
            res, netos = simular(pred, retorno[estrategia], sesion[estrategia], sesiones_tramo, tasa, divisor)
            fila |= {
                f"{nombre}_operaciones": res.operaciones,
                f"{nombre}_retorno_medio": float(netos.mean()) if len(netos) else 0.0,
                f"{nombre}_sharpe": res.sharpe,
                f"{nombre}_retorno_acumulado": res.retorno_acumulado,
            }
        fila["segundos"] = time.perf_counter() - inicio
        filas.append(fila)
    return filas


def ruta_unidad(tramo: str, simbolo: str, h: int, etiqueta: str, tipo: str):
    return DATOS / tramo / simbolo / f"h{h}_{etiqueta}_{tipo}.csv"


def hechas(ruta) -> set[tuple[str, str]]:
    if not ruta.exists():
        return set()
    previo = pd.read_csv(ruta)
    return set(zip(previo["entradas"], previo["modelo"]))


def combinaciones_va(entradas: list[str], modelos: list[str]) -> list[tuple[str, str]]:
    refs = [(r, m) for r, m in REFERENCIA_MODELO.items()]
    return refs + [(e, m) for e in entradas for m in modelos]


def preseleccion_commiteada(ruta=PRESELECCION) -> pd.DataFrame:
    if not ruta.exists():
        raise SystemExit(f"No existe {ruta.name}. V-b no se evalúa sin preselección.")
    rel = ruta.relative_to(RAIZ).as_posix()
    rastreado = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=RAIZ, capture_output=True).returncode == 0
    limpio = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=RAIZ).returncode == 0
    if not (rastreado and limpio):
        raise SystemExit(f"{rel} no está commiteado sin cambios. V-b no se evalúa.")
    return pd.read_csv(ruta)


def tareas_vb(pre: pd.DataFrame) -> dict[tuple[int, str, str], list[tuple[str, str]]]:
    tareas: dict = {}
    for f in pre.itertuples():
        clave = (int(f.horizonte), f.etiqueta, f.muestreo)
        tareas.setdefault(clave, [("VOLHORA", "HGB")])
        tareas[clave].append((f.entradas, f.modelo))
    return tareas


def main(lista: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tramo", choices=["va", "vb"])
    p.add_argument("--simbolos", nargs="+", default=list(SIMBOLOS))
    p.add_argument("--entradas", nargs="+", default=list(ENTRADAS))
    p.add_argument("--modelos", nargs="+", default=["LR", "HGB"])
    p.add_argument("--etiquetas", nargs="+", default=list(ETIQUETAS))
    p.add_argument("--horizontes", nargs="+", type=int, default=list(HORIZONTES))
    p.add_argument("--muestreos", nargs="+", default=list(MUESTREOS))
    p.add_argument("--preseleccion", default="preseleccion.csv", help="archivo de results/info con las combinaciones de V-b")
    p.add_argument("--presupuesto", type=float, default=480.0, help="segundos; no empieza unidades nuevas después")
    args = p.parse_args(lista)
    inicio = time.perf_counter()
    if args.tramo == "vb":
        tareas = tareas_vb(preseleccion_commiteada(RESULTADOS / args.preseleccion))
    else:
        todas = combinaciones_va(args.entradas, args.modelos)
        tareas = {(h, e, m): todas for h in args.horizontes for e in args.etiquetas for m in args.muestreos}
    pendientes = 0
    for simbolo in args.simbolos:
        accion = None
        for (h, etiqueta, tipo), combos in tareas.items():
            ruta = ruta_unidad(args.tramo, simbolo, h, etiqueta, tipo)
            faltan = [c for c in combos if c not in hechas(ruta)]
            if not faltan:
                continue
            if time.perf_counter() - inicio > args.presupuesto:
                pendientes += 1
                continue
            if accion is None:
                accion = preparar(simbolo)
            filas = evaluar_unidad(accion, h, etiqueta, tipo, args.tramo, faltan)
            ruta.parent.mkdir(parents=True, exist_ok=True)
            nuevo = pd.DataFrame(filas)
            if ruta.exists():
                nuevo = pd.concat([pd.read_csv(ruta), nuevo], ignore_index=True)
            nuevo.to_csv(ruta, index=False, lineterminator="\n")
            print(f"{simbolo} h{h} {etiqueta} {tipo}: {len(filas)} combinaciones, {time.perf_counter() - inicio:.0f} s")
    print(f"PENDIENTES {pendientes}")


if __name__ == "__main__":
    main()
