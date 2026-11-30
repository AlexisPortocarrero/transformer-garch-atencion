"""Métricas de la receta (preregistro, sección 9). Sharpe neto, PSR y DSR (López de Prado, 2018, §14.7.2-14.7.3)."""

import math

import numpy as np
import pandas as pd
from scipy import stats

from src.libro.etiquetas import COSTO

SESIONES_POR_ANIO = 252
EULER = 0.5772156649015329


def retornos_por_sesion(neto: np.ndarray, sesion_op: np.ndarray, sesiones: np.ndarray, h: int,
                        tasa_diaria: np.ndarray) -> np.ndarray:
    """Exceso diario: suma de netos de las operaciones que abren en la sesión, entre h, menos la tasa libre diaria."""
    por_sesion = pd.Series(neto).groupby(sesion_op).sum().reindex(sesiones, fill_value=0.0) / h
    return por_sesion.to_numpy() - tasa_diaria


def sharpe(exceso: np.ndarray) -> float:
    """Sharpe por sesión, no anualizado. 0 si la desviación es 0."""
    d = float(np.std(exceso, ddof=1)) if len(exceso) > 1 else 0.0
    return 0.0 if d == 0 else float(np.mean(exceso) / d)


def psr(exceso: np.ndarray, sr_ref: float = 0.0) -> float:
    """PSR[SR*] = Z[(SR̂ − SR*)√(T − 1) / √(1 − γ3·SR̂ + (γ4 − 1)/4·SR̂²)] (p. 203)."""
    t = len(exceso)
    sr = sharpe(exceso)
    if np.std(exceso, ddof=1) == 0:
        return float("nan")
    g3 = float(stats.skew(exceso, bias=False))
    g4 = float(stats.kurtosis(exceso, fisher=False, bias=False))
    den = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
    if den <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr - sr_ref) * math.sqrt(t - 1) / math.sqrt(den)))


def sr_deflactado_ref(varianza_sr: float, n_ensayos: int) -> float:
    """SR* = √V·((1 − γ)Z⁻¹[1 − 1/N] + γZ⁻¹[1 − 1/(N·e)]) (p. 204)."""
    z = stats.norm.ppf
    return float(math.sqrt(varianza_sr) * ((1 - EULER) * z(1 - 1 / n_ensayos) + EULER * z(1 - 1 / (n_ensayos * math.e))))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def resumen(y: np.ndarray, prob: np.ndarray, retorno_salida: np.ndarray, sesion_op: np.ndarray, sesiones: np.ndarray,
            h: int, tasa_diaria: np.ndarray, p_estrella: float, base_train: float) -> dict:
    """Métricas de una combinación en un tramo, sobre las operaciones propuestas por la regla primaria."""
    toma = prob > p_estrella
    neto = retorno_salida[toma] - COSTO
    exceso = retornos_por_sesion(neto, sesion_op[toma], sesiones, h, tasa_diaria)
    # Sin operaciones el Sharpe vale 0 y el PSR no se calcula (decisión 10, como src.eval.indicadores.simular).
    sr = sharpe(exceso) if toma.any() else 0.0
    return {
        "propuestas": int(len(y)),
        "operaciones": int(toma.sum()),
        "precision": float(y[toma].mean()) if toma.any() else float("nan"),
        "p_estrella": p_estrella,
        "retorno_medio_neto": float(neto.mean()) if toma.any() else float("nan"),
        "sr_sesion": sr,
        "sharpe_anual": sr * math.sqrt(SESIONES_POR_ANIO),
        "psr0": psr(exceso) if toma.any() else float("nan"),
        "log_loss": log_loss(y, prob),
        "log_loss_constante": log_loss(y, np.full(len(y), base_train)),
        "proporcion_1": float(y.mean()),
        "_exceso": exceso,
    }
