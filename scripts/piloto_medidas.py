"""Medidas del piloto v0, solo con validación. No cuenta para el experimento (decisión 26).

Uso: python -m scripts.piloto_medidas
Salida: results/train/piloto_v0/*.csv
"""

from src.train import determinismo  # noqa: F401, antes de la primera llamada a CUDA

import json
import math
import re
from datetime import datetime

import numpy as np
import pandas as pd
import sqlite3
import torch
from scipy.stats import rankdata, spearmanr

from src.eda.datos import RAIZ
from src.models.arquitectura import EncoderClasificador
from src.train.bucle import LOTE_EVALUACION
from src.train.configs import Hiperparametros, Rutas
from src.data.particion import ARCHIVOS
from src.train import registro
from src.train.datos import PROCESADOS, cargar_accion
from src.train.run import dispositivo

SIMBOLO = "META"
HORIZONTE = 20
MINUTOS_FRANJA = 30
SALIDA = RAIZ / "results/train/piloto_v0"
RUTAS = Rutas(SALIDA, RAIZ / "data/piloto_v0/checkpoints", RAIZ / "data/piloto_v0/logs")
MARCA = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3} ")


def segundos_de_pared(identificador: str, rutas: Rutas) -> float:
    """Del primer al último renglón del log de la corrida. Incluye la medición de inferencia."""
    marcas = [m.group(1) for linea in (rutas.logs / f"{identificador}.log").read_text(encoding="utf-8").splitlines() if (m := MARCA.match(linea))]
    formato = "%Y-%m-%d %H:%M:%S"
    return (datetime.strptime(marcas[-1], formato) - datetime.strptime(marcas[0], formato)).total_seconds()


def resumen_lambdas(texto: str | float) -> dict:
    """Las versiones 1 y 2 traen NaN, porque pandas lee así la columna vacía."""
    if not isinstance(texto, str):
        return {"lambda_min": np.nan, "lambda_max": np.nan, "lambda_abs_medio": np.nan}
    valores = np.concatenate([np.ravel(v) for v in json.loads(texto).values()])
    return {"lambda_min": valores.min(), "lambda_max": valores.max(), "lambda_abs_medio": np.abs(valores).mean()}


@torch.no_grad()
def logits_validacion(fila: dict, accion) -> tuple[np.ndarray, np.ndarray]:
    hp = Hiperparametros(fila["capas"], fila["cabezas"], fila["dimension"], fila["tasa"], fila["lote"], fila["dropout"])
    modelo = EncoderClasificador(fila["version"], hp.arquitectura()).to(accion.validacion.x.device)
    modelo.load_state_dict(torch.load(RUTAS.checkpoints / fila["id"] / "mejor.pt", map_location="cpu", weights_only=True))
    modelo.eval()
    barras = accion.validacion
    muestras = barras.validas[HORIZONTE]
    logits = torch.cat([modelo(*barras.ventanas(f)) for f in muestras.split(LOTE_EVALUACION)])
    return logits.cpu().numpy(), barras.etiquetas[HORIZONTE][muestras].cpu().numpy()


def mejor_umbral(prob: np.ndarray, y: np.ndarray) -> dict:
    """Recorre todos los cortes posibles, sin separar empates de probabilidad."""
    orden = np.argsort(-prob, kind="stable")
    vp = np.cumsum(y[orden])
    k = np.arange(1, len(y) + 1)
    corte = np.append(prob[orden][1:] != prob[orden][:-1], True)
    f1 = 2 * vp / (k + y.sum())
    i = np.flatnonzero(corte)[np.argmax(f1[corte])]
    return {
        "umbral_max_f1": prob[orden][i],
        "f1_umbral_max": f1[i],
        "precision_umbral_max": vp[i] / k[i],
        "recall_umbral_max": vp[i] / y.sum(),
        "positivos_umbral_max": k[i] / len(y),
    }


def indices_superiores(prob: np.ndarray, fraccion: float) -> np.ndarray:
    return np.argsort(-prob, kind="stable")[: math.ceil(fraccion * len(prob))]


def precision_superior(prob: np.ndarray, y: np.ndarray, fraccion: float) -> float:
    """Proporción de etiquetas 1 entre las ceil(fraccion * n) muestras de mayor probabilidad. Sin umbral elegido."""
    return y[indices_superiores(prob, fraccion)].mean()


def auc(puntaje: np.ndarray, y: np.ndarray) -> float:
    positivos = y.sum()
    return (rankdata(puntaje)[y == 1].sum() - positivos * (positivos + 1) / 2) / (positivos * (len(y) - positivos))


def metricas_con_umbral(prob: np.ndarray, y: np.ndarray, umbral: float) -> dict:
    prediccion, real = prob > umbral, y == 1
    vp = (prediccion & real).sum()
    return {
        "f1": 2 * vp / (prediccion.sum() + real.sum()),
        "precision": vp / prediccion.sum() if prediccion.any() else 0.0,
        "recall": vp / real.sum(),
        "positivos": prediccion.mean(),
    }


def franjas_validacion(accion) -> np.ndarray:
    """Franja de 30 minutos de cada muestra válida, en el mismo orden que Barras.validas."""
    barras = pd.read_parquet(
        PROCESADOS / f"{ARCHIVOS['validacion']}.parquet",
        columns=["minuto", f"valida_h{HORIZONTE}"],
        filters=[("symbol", "==", SIMBOLO)],
    )
    filas = np.flatnonzero(barras[f"valida_h{HORIZONTE}"].to_numpy())
    if not np.array_equal(filas, accion.validacion.validas[HORIZONTE].cpu().numpy()):
        raise ValueError("Las filas válidas no coinciden con las de cargar_accion")
    return (barras["minuto"].to_numpy()[filas] // MINUTOS_FRANJA).astype(int)


def medir() -> None:
    rutas = RUTAS
    conexion = sqlite3.connect(rutas.registro)
    corridas = pd.read_sql(
        "SELECT * FROM corridas WHERE estado = 'completa' AND simbolo = ? AND horizonte = ? AND semilla = 42 ORDER BY version, config",
        conexion,
        params=(SIMBOLO, HORIZONTE),
    )
    epocas = pd.read_sql("SELECT * FROM epocas", conexion)
    if len(corridas) != 60:
        raise ValueError(f"Se esperaban 60 corridas y hay {len(corridas)}")

    pi_entrenamiento = corridas["proporcion_1_entrenamiento"].unique()
    if len(pi_entrenamiento) != 1:
        raise ValueError(f"π_train no es único: {pi_entrenamiento}")
    pi_entrenamiento = pi_entrenamiento[0]

    accion = cargar_accion(SIMBOLO, dispositivo())
    franjas = franjas_validacion(accion)
    numero_franjas = franjas.max() + 1
    g = accion.validacion.g[accion.validacion.validas[HORIZONTE]].double().cpu().numpy()
    filas, superiores = [], []
    y_todas = None
    for fila in corridas.to_dict("records"):
        logits, y = logits_validacion(fila, accion)
        y_todas = y
        prob = 1 / (1 + np.exp(-logits.astype(np.float64)))
        positivos = logits > 0
        con_medio = metricas_con_umbral(prob, y, 0.5)
        for nombre in ("f1", "precision", "recall"):
            if abs(con_medio[nombre] - fila[f"{nombre}_validacion"]) > 1e-12:
                raise ValueError(f"{fila['id']}: {nombre} {con_medio[nombre]} distinto del registro")
        con_pi = metricas_con_umbral(prob, y, pi_entrenamiento)
        conteo = np.bincount(franjas[indices_superiores(prob, 0.10)], minlength=numero_franjas)
        superiores += [{"version": fila["version"], "config": fila["config"], "franja": f, "n_top10": n} for f, n in enumerate(conteo)]
        por_franja = [(auc(prob[franjas == f], y[franjas == f]), (franjas == f).sum()) for f in range(numero_franjas)]
        perdidas = epocas[epocas["id"] == fila["id"]].sort_values("epoca")["perdida_entrenamiento"]
        base = fila["proporcion_1_entrenamiento"]
        filas.append(
            {
                "version": fila["version"],
                "config": fila["config"],
                "tiempo_epoca_s": fila["tiempo_entrenamiento_epoca_s"],
                "tiempo_validacion_s": epocas[epocas["id"] == fila["id"]]["duracion_validacion_s"].mean(),
                "epocas_corridas": fila["epocas_corridas"],
                "epoca_elegida": fila["epoca_elegida"],
                "duracion_registro_s": fila["duracion_s"],
                "duracion_pared_s": segundos_de_pared(fila["id"], rutas),
                "memoria_asignada_mb": fila["memoria_gpu_asignada_mb"],
                "memoria_reservada_mb": fila["memoria_gpu_reservada_mb"],
                "f1_validacion": fila["f1_validacion"],
                "precision_validacion": fila["precision_validacion"],
                "recall_validacion": fila["recall_validacion"],
                "positivos_validacion": fila["proporcion_positivos_validacion"],
                "epoca_trivial": fila["epoca_trivial"],
                **resumen_lambdas(fila["lambdas"]),
                "perdida_primera": perdidas.iloc[0],
                "perdida_ultima": perdidas.iloc[-1],
                "entropia_base_entrenamiento": -(base * np.log(base) + (1 - base) * np.log(1 - base)),
                "prob_mediana": np.median(prob),
                "prob_p05": np.percentile(prob, 5),
                "prob_p95": np.percentile(prob, 95),
                "n_mayor_0_5": int(positivos.sum()),
                "n_validacion": len(y),
                "auc_validacion": auc(prob, y),
                "auc_dentro_de_franja": sum(a * n for a, n in por_franja) / len(y),
                "pi_entrenamiento": pi_entrenamiento,
                **{f"{nombre}_pi": valor for nombre, valor in con_pi.items()},
                "f1_siempre_1": 2 * y.mean() / (1 + y.mean()),
                "proporcion_1_validacion": y.mean(),
                **mejor_umbral(prob, y),
                "precision_top10": precision_superior(prob, y, 0.10),
                "precision_top05": precision_superior(prob, y, 0.05),
                "g_media_top10": g[indices_superiores(prob, 0.10)].mean(),
                "g_media_todas": g.mean(),
                "spearman_prob_g": spearmanr(prob, g).statistic,
            }
        )
    pd.DataFrame(filas).to_csv(SALIDA / "medidas.csv", index=False)
    pd.DataFrame(superiores).to_csv(SALIDA / "top10_por_franja.csv", index=False)
    tasa = np.array([y_todas[franjas == f].mean() for f in range(numero_franjas)])
    pd.DataFrame(
        {
            "franja": range(numero_franjas),
            "n_muestras": np.bincount(franjas),
            "proporcion_1": tasa,
            "auc_solo_franja": auc(tasa[franjas], y_todas),
            "g_media": [g[franjas == f].mean() for f in range(numero_franjas)],
        }
    ).to_csv(SALIDA / "franjas_base.csv", index=False)
    registro.exportar_csv(rutas.registro, SALIDA)


if __name__ == "__main__":
    medir()
