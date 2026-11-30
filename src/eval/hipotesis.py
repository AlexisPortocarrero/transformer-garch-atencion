"""Prueba de hipótesis. Wilcoxon unilateral pareado, Holm sobre las dos líneas base y regla de decisión 16."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

ALFA = 0.05
LINEAS_BASE = (1, 2)
PROPUESTA = 3


@dataclass(frozen=True)
class Wilcoxon:
    n: int
    n_efectivo: int
    estadistico: float
    p: float
    metodo: str


def metodo_de_scipy(diferencias: np.ndarray) -> str:
    """El método que elige scipy 1.18 con method='auto' para n ≤ 50, en scipy/stats/_wilcoxon.py."""
    distintas = diferencias[diferencias != 0]
    if (diferencias == 0).sum() == 0 and len(np.unique(np.abs(distintas))) == len(distintas):
        return "exacto"
    if len(diferencias) <= 13:
        return "permutación"
    return "normal con corrección de continuidad"


def probar(propuesta: np.ndarray, base: np.ndarray) -> Wilcoxon:
    """H1, la propuesta es mayor. Si todas las diferencias son 0, no hay evidencia y p vale 1."""
    diferencias = np.asarray(propuesta, dtype=float) - np.asarray(base, dtype=float)
    n_efectivo = int((diferencias != 0).sum())
    if n_efectivo == 0:
        return Wilcoxon(len(diferencias), 0, 0.0, 1.0, "sin diferencias distintas de 0")
    resultado = wilcoxon(propuesta, base, alternative="greater", zero_method="wilcox")
    return Wilcoxon(len(diferencias), n_efectivo, float(resultado.statistic), float(resultado.pvalue), metodo_de_scipy(diferencias))


def holm(p: list[float]) -> list[float]:
    """p corregidos de Holm (1979), en el orden de entrada."""
    m = len(p)
    orden = np.argsort(p, kind="stable")
    corregidos = np.empty(m)
    maximo = 0.0
    for rango, i in enumerate(orden):
        maximo = max(maximo, min(1.0, (m - rango) * p[i]))
        corregidos[i] = maximo
    return corregidos.tolist()


def significativa(p_corregidos: list[float]) -> bool:
    """Decisión 16. Mejora en un horizonte solo si supera a las dos líneas base."""
    return all(p < ALFA for p in p_corregidos)
