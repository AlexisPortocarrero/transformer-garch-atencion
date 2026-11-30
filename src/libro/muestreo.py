"""Muestreo de eventos de la receta (docs/libro/PREREGISTRO_RECETA.md, sección 3).

S1 tiempo (todo minuto), S2 barras de dólar con tamaño fijado en entrenamiento y S3 filtro CUSUM simétrico con
umbral ligado a la volatilidad GARCH, con el factor fijado en entrenamiento. Ambos se reinician en cada apertura.
Cada evento en t usa solo información hasta el cierre de t.
"""

import numpy as np

BARRAS_POR_SESION = 39
TASA_OBJETIVO = 0.1
GRILLA_C = tuple(np.round(np.arange(0.5, 10.01, 0.5), 2))


def inicios_de_sesion(sesion: np.ndarray) -> np.ndarray:
    nueva = np.ones(len(sesion), dtype=bool)
    nueva[1:] = sesion[1:] != sesion[:-1]
    return nueva


def tamano_dolar(valor: np.ndarray, sesion: np.ndarray, entrenamiento: np.ndarray) -> float:
    """Valor negociado medio por sesión del entrenamiento dividido entre 39."""
    v, s = valor[entrenamiento], sesion[entrenamiento]
    _, inversa = np.unique(s, return_inverse=True)
    por_sesion = np.bincount(inversa, weights=v)
    return float(por_sesion.mean() / BARRAS_POR_SESION)


def barras_dolar(valor: np.ndarray, sesion: np.ndarray, tamano: float) -> np.ndarray:
    """True en el minuto que completa una barra de dólar. El acumulado vuelve a 0 y se reinicia en cada apertura."""
    if tamano <= 0:
        raise ValueError("tamaño de barra no positivo")
    nueva = inicios_de_sesion(sesion)
    evento = np.zeros(len(valor), dtype=bool)
    acumulado = 0.0
    for i in range(len(valor)):
        if nueva[i]:
            acumulado = 0.0
        v = valor[i]
        if np.isfinite(v):
            acumulado += v
        if acumulado >= tamano:
            evento[i] = True
            acumulado = 0.0
    return evento


def cusum(r: np.ndarray, sigma: np.ndarray, sesion: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Filtro CUSUM simétrico (López de Prado, 2018, §2.5.2.1) con E[y] = 0 y umbral c·σ_t.

    Devuelve el indicador de evento y su signo (+1 si disparó S⁺, −1 si disparó S⁻, 0 sin evento). Un retorno o una σ
    no finitos no suman y no disparan.
    """
    nueva = inicios_de_sesion(sesion)
    signo = np.zeros(len(r), dtype=np.int8)
    s_mas = s_menos = 0.0
    for i in range(len(r)):
        if nueva[i]:
            s_mas = s_menos = 0.0
        x, umbral = r[i], c * sigma[i]
        if not (np.isfinite(x) and np.isfinite(umbral)):
            continue
        s_mas = max(0.0, s_mas + x)
        s_menos = min(0.0, s_menos + x)
        if s_mas >= umbral:
            signo[i] = 1
            s_mas = s_menos = 0.0
        elif s_menos <= -umbral:
            signo[i] = -1
            s_mas = s_menos = 0.0
    return signo != 0, signo


def elegir_c(r: np.ndarray, sigma: np.ndarray, sesion: np.ndarray, entrenamiento: np.ndarray,
             grilla: tuple = GRILLA_C) -> float:
    """El c de la grilla cuya tasa de eventos en entrenamiento queda más cerca de 1 por cada 10 minutos."""
    r, sigma, sesion = r[entrenamiento], sigma[entrenamiento], sesion[entrenamiento]
    tasas = [cusum(r, sigma, sesion, c)[0].mean() for c in grilla]
    return float(grilla[int(np.argmin(np.abs(np.array(tasas) - TASA_OBJETIVO)))])
