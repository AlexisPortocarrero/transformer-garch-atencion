"""Triple barrera del libro y meta-etiqueta (docs/libro/PREREGISTRO_RECETA.md, secciones 4 y 5).

Barreras simétricas b_t = k·σ_t·√h sobre los cierres de cada minuto, barrera vertical en h. Si se toca primero la
vertical, la salida es el retorno a h (López de Prado, 2018, p. 45). Ninguna observación se descarta. La meta-etiqueta
de una compra es 1 si el retorno de salida neto del costo es positivo.
"""

import numpy as np

COSTO = 0.0005
FACTOR = 10_000.0


def sigma_minuto(varianza_garch: np.ndarray) -> np.ndarray:
    """Desviación condicional de un minuto en unidades de retorno logarítmico (la varianza está en pb²)."""
    return np.sqrt(varianza_garch) / FACTOR


def triple_barrera(close: np.ndarray, eventos: np.ndarray, sigma: np.ndarray, h: int, k: float
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Para cada índice de evento devuelve (retorno de salida, minutos hasta la salida, tipo).

    tipo: 1 toma de ganancia, −1 límite de pérdida, 0 barrera vertical. Exige que las filas t+1..t+h existan y sean
    minutos contiguos de la misma sesión, lo que garantiza la máscara valida_h de la primera iteración.
    """
    eventos = np.asarray(eventos, dtype=np.int64)
    if len(eventos) == 0:
        vacio = np.array([], dtype=np.float64)
        return vacio, np.array([], dtype=np.int64), np.array([], dtype=np.int8)
    if eventos.max() + h >= len(close):
        raise IndexError("un evento no tiene h minutos posteriores")
    pasos = np.arange(1, h + 1)
    trayectoria = np.log(close[eventos[:, None] + pasos] / close[eventos][:, None])
    b = k * sigma[eventos] * np.sqrt(h)
    if not np.isfinite(b).all():
        raise ValueError("barrera no finita")
    arriba = trayectoria >= b[:, None]
    abajo = trayectoria <= -b[:, None]
    toque = arriba | abajo
    hay = toque.any(axis=1)
    primero = np.where(hay, toque.argmax(axis=1), h - 1)
    filas = np.arange(len(eventos))
    retorno = trayectoria[filas, primero]
    tipo = np.where(hay, np.where(arriba[filas, primero], 1, -1), 0).astype(np.int8)
    return retorno, (primero + 1).astype(np.int64), tipo


def meta_etiqueta(retorno_salida: np.ndarray, costo: float = COSTO) -> np.ndarray:
    return (retorno_salida - costo > 0).astype(np.int8)


def precision_implicita(neto: np.ndarray, etiqueta: np.ndarray) -> float:
    """p* = −π₋/(π₊ − π₋) con los pagos netos medios de ganadoras y perdedoras (López de Prado, 2018, §15.3)."""
    ganan, pierden = neto[etiqueta == 1], neto[etiqueta == 0]
    if len(ganan) == 0 or len(pierden) == 0:
        return float("nan")
    pi_mas, pi_menos = ganan.mean(), pierden.mean()
    return float(-pi_menos / (pi_mas - pi_menos))
