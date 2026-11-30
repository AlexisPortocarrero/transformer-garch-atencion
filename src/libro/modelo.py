"""Pesos por unicidad, validación cruzada purgada con embargo y modelos secundarios (preregistro, secciones 6 y 7)."""

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

PLIEGUES = 3
SESIONES_EMBARGO = 5
MINIMO_OPERACIONES = 200
GRILLAS = {"LR": ({"C": 0.01}, {"C": 1.0}), "HGB": ({"max_iter": 50}, {"max_iter": 200})}


def unicidad(inicio: np.ndarray, salida: np.ndarray, n_filas: int) -> np.ndarray:
    """Unicidad media de cada operación (López de Prado, 2018, §4.3-4.4).

    La operación i está abierta en las filas inicio_i+1 .. salida_i (salida = inicio + minutos hasta la salida).
    c_u es el número de operaciones abiertas en la fila u, y la unicidad es la media de 1/c_u en la vida de i.
    """
    inicio, salida = np.asarray(inicio, dtype=np.int64), np.asarray(salida, dtype=np.int64)
    if (salida <= inicio).any():
        raise ValueError("una operación sin vida")
    cambio = np.zeros(n_filas + 1)
    np.add.at(cambio, inicio + 1, 1.0)
    np.add.at(cambio, salida + 1, -1.0)
    concurrencia = np.cumsum(cambio)[:n_filas]
    inversa = np.where(concurrencia > 0, 1.0 / np.maximum(concurrencia, 1.0), 0.0)
    acumulada = np.concatenate([[0.0], np.cumsum(inversa)])
    return (acumulada[salida + 1] - acumulada[inicio + 1]) / (salida - inicio)


def pliegues_purgados(sesion_idx: np.ndarray, inicio: np.ndarray, salida: np.ndarray, n_sesiones: int,
                      pliegues: int = PLIEGUES, embargo: int = SESIONES_EMBARGO) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pliegues contiguos por sesiones con purga por solapamiento de intervalos y embargo (§7.4, pp. 105-107).

    sesion_idx es el número de sesión (0..n_sesiones−1) de cada operación de entrenamiento. Del entrenamiento de cada
    pliegue se quitan las operaciones cuyo intervalo [inicio, salida] se solapa con el de alguna operación de prueba y
    las de las `embargo` sesiones que siguen al pliegue de prueba.
    """
    limites = np.linspace(0, n_sesiones, pliegues + 1).astype(int)
    resultado = []
    for k in range(pliegues):
        a, b = limites[k], limites[k + 1]
        prueba = (sesion_idx >= a) & (sesion_idx < b)
        if not prueba.any():
            continue
        desde, hasta = inicio[prueba].min(), salida[prueba].max()
        solapa = (salida >= desde) & (inicio <= hasta)
        embargada = (sesion_idx >= b) & (sesion_idx < b + embargo)
        entrena = ~prueba & ~solapa & ~embargada
        resultado.append((np.flatnonzero(entrena), np.flatnonzero(prueba)))
    return resultado


def crear(modelo: str, params: dict):
    if modelo == "LR":
        return LogisticRegression(C=params["C"], max_iter=2000)
    if modelo == "HGB":
        return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                              l2_regularization=1.0, early_stopping=False,
                                              max_iter=params["max_iter"], random_state=0)
    raise ValueError(modelo)


def log_loss_pesada(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def ajustar(modelo: str, params: dict, X: np.ndarray, y: np.ndarray, w: np.ndarray):
    m = crear(modelo, params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m.fit(X, y, sample_weight=w)
    return m


@dataclass
class Ajuste:
    modelo: object
    params: dict
    perdidas_cv: list[float]
    ensayos: int


def seleccionar(modelo: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, pliegues) -> Ajuste:
    """Elige el hiperparámetro de menor log loss pesada media en los pliegues purgados y reajusta con todo."""
    perdidas = []
    for params in GRILLAS[modelo]:
        valores = []
        for entrena, prueba in pliegues:
            if len(np.unique(y[entrena])) < 2:
                valores.append(np.inf)
                continue
            m = ajustar(modelo, params, X[entrena], y[entrena], w[entrena])
            valores.append(log_loss_pesada(y[prueba], m.predict_proba(X[prueba])[:, 1], w[prueba]))
        perdidas.append(float(np.mean(valores)))
    mejor = int(np.argmin(perdidas))  # empate, gana el primero
    params = GRILLAS[modelo][mejor]
    return Ajuste(ajustar(modelo, params, X, y, w), params, perdidas, len(GRILLAS[modelo]))
