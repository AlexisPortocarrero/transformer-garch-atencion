"""Características de la receta (docs/libro/PREREGISTRO_RECETA.md, sección 6 y docs/libro/fuentes_receta.md).

F0 son las entradas de la tesis de la prueba de información. FL agrega diferenciación fraccional (cap. 5), CUSUM de
Chu-Stinchcombe-White barato (cap. 17), entropía plug-in (cap. 18) y lambdas de Kyle y de Amihud (cap. 19). Todo es
causal, usa solo información hasta el cierre de t, y los parámetros (d*, estadísticos) salen solo del entrenamiento.
"""

import numpy as np
import pandas as pd

from src.info.entradas import F0, base_f0, estadisticos, estandarizar

UMBRAL_FFD = 1e-4
GRILLA_D = tuple(np.round(np.arange(0.0, 1.01, 0.1), 1))
CRITICO_ADF_5 = -2.8623
VENTANAS_CSW = (15, 60, 240)
VENTANA_SIGMA_CSW = 240
VENTANA_ENTROPIA = 60
VENTANA_LAMBDA = 30
EXTRA_LIBRO = ("ffd", "csw15", "csw60", "csw240", "entropia60", "kyle30", "amihud30")
FL = (*F0, *EXTRA_LIBRO)


def log_precio(t: pd.DataFrame) -> pd.Series:
    """Log-precio sin saltos nocturnos, L_t = suma acumulada de la columna retorno de la primera iteración."""
    return t["retorno"].fillna(0.0).cumsum()


def pesos_ffd(d: float, umbral: float = UMBRAL_FFD, maximo: int = 100_000) -> np.ndarray:
    """Pesos de la diferenciación fraccional de ancho fijo (López de Prado, 2018, Snippet 5.3). w[0] multiplica a x_t."""
    w = [1.0]
    k = 1
    while k < maximo:
        siguiente = -w[-1] * (d - k + 1) / k
        if abs(siguiente) < umbral:
            break
        w.append(siguiente)
        k += 1
    return np.array(w)


def ffd(x: np.ndarray, d: float, umbral: float = UMBRAL_FFD) -> np.ndarray:
    """x̃_t = Σ_k w_k x_{t−k}. Las primeras len(w)−1 posiciones quedan vacías. Causal por construcción."""
    w = pesos_ffd(d, umbral)
    salida = np.full(len(x), np.nan)
    if len(x) >= len(w):
        salida[len(w) - 1:] = np.convolve(x, w, mode="valid")
    return salida


def estadistico_adf(y: np.ndarray) -> float:
    """t de β en Δy_t = α + β·y_{t−1} + γ·Δy_{t−1} + ε (constante, un rezago, como el Snippet 5.4)."""
    y = y[np.isfinite(y)]
    dy = np.diff(y)
    Y = dy[1:]
    X = np.column_stack([np.ones(len(Y)), y[1:-1], dy[:-1]])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    residuo = Y - X @ beta
    s2 = residuo @ residuo / (len(Y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt(cov[1, 1]))


def elegir_d(L: np.ndarray, ultimo_de_sesion_entrenamiento: np.ndarray) -> tuple[float, dict[float, float]]:
    """Menor d de la grilla cuyo ADF sobre la FFD tomada al cierre de cada sesión de entrenamiento rechaza al 5 %."""
    estadisticos_d = {}
    for d in GRILLA_D:
        serie = ffd(L, d)[ultimo_de_sesion_entrenamiento]
        estadisticos_d[d] = estadistico_adf(serie)
    for d in GRILLA_D:
        if estadisticos_d[d] < CRITICO_ADF_5:
            return float(d), estadisticos_d
    return 1.0, estadisticos_d


def _suma_movil(x: np.ndarray, n: int) -> np.ndarray:
    """Suma de x_{t−n+1..t}. Vacía si la ventana no está completa o tiene un valor no finito."""
    finito = np.isfinite(x)
    a = np.concatenate([[0.0], np.cumsum(np.where(finito, x, 0.0))])
    malos = np.concatenate([[0], np.cumsum(~finito)])
    salida = np.full(len(x), np.nan)
    if len(x) >= n:
        s = a[n:] - a[:-n]
        m = malos[n:] - malos[:-n]
        salida[n - 1:] = np.where(m == 0, s, np.nan)
    return salida


def csw(L: np.ndarray) -> dict[str, np.ndarray]:
    """S_{n,t} = (L_t − L_{t−n}) / (σ̂_t √n), σ̂_t² = media de (ΔL)² en las últimas 240 barras (§17.3.2, barato)."""
    dL = np.concatenate([[np.nan], np.diff(L)])
    sigma = np.sqrt(_suma_movil(dL**2, VENTANA_SIGMA_CSW) / VENTANA_SIGMA_CSW)
    salida = {}
    for n in VENTANAS_CSW:
        atras = np.full(len(L), np.nan)
        atras[n:] = L[n:] - L[:-n]
        salida[f"csw{n}"] = atras / (sigma * np.sqrt(n))
    return salida


def entropia_plugin(r: np.ndarray, ventana: int = VENTANA_ENTROPIA) -> np.ndarray:
    """Entropía de Shannon plug-in (§18.3) de palabras de 2 símbolos del signo del retorno en las últimas `ventana` barras.

    Símbolo 1 si r > 0 y 0 si no. Las palabras son los pares (s_{u−1}, s_u) con ambos dentro de la ventana, de modo que
    hay ventana − 1 palabras. Bits por palabra.
    """
    s = (r > 0).astype(np.int64)
    finito = np.isfinite(r)
    palabra = np.full(len(r), -1)
    palabra[1:] = 2 * s[:-1] + s[1:]
    valida = np.zeros(len(r), dtype=bool)
    valida[1:] = finito[1:] & finito[:-1]
    n = ventana - 1
    conteos = [_suma_movil(np.where(valida, (palabra == w).astype(float), np.nan), n) for w in range(4)]
    p = np.vstack(conteos) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=0)
    h[~np.isfinite(conteos[0])] = np.nan
    return h


def pendiente_sin_constante(y: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    """λ_t = Σ x·y / Σ x² en la ventana de n barras que termina en t."""
    num = _suma_movil(x * y, n)
    den = _suma_movil(x * x, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def lambdas(t: pd.DataFrame) -> dict[str, np.ndarray]:
    """Kyle (Δp sobre volumen con signo por la regla del tick) y Amihud (|r| sobre valor negociado), §19.4.1-19.4.2."""
    close = t["close"].to_numpy(dtype=np.float64)
    volumen = t["volume"].to_numpy(dtype=np.float64)
    nueva = np.ones(len(t), dtype=bool)
    nueva[1:] = t["sesion"].to_numpy()[1:] != t["sesion"].to_numpy()[:-1]
    dp = np.concatenate([[np.nan], np.diff(close)])
    dp[nueva] = (close - t["open"].to_numpy(dtype=np.float64))[nueva]  # sin salto nocturno, como `retorno`
    firmado = np.sign(dp) * volumen
    r = t["retorno"].to_numpy(dtype=np.float64)
    valor = t["vwap"].to_numpy(dtype=np.float64) * volumen
    return {
        "kyle30": pendiente_sin_constante(dp, firmado, VENTANA_LAMBDA),
        "amihud30": pendiente_sin_constante(np.abs(r), valor, VENTANA_LAMBDA),
    }


def crudas(t: pd.DataFrame, d: float) -> pd.DataFrame:
    """Todas las características crudas de una acción con el d* ya elegido en entrenamiento."""
    L = log_precio(t).to_numpy()
    columnas = {k: v.to_numpy(dtype=np.float64) for k, v in base_f0(t).items()}
    columnas["ffd"] = ffd(L, d)
    columnas.update(csw(L))
    columnas["entropia60"] = entropia_plugin(t["retorno"].to_numpy(dtype=np.float64))
    columnas.update(lambdas(t))
    salida = pd.DataFrame(columnas, index=t.index)
    return salida.replace([np.inf, -np.inf], np.nan)[list(FL)]


def ultimo_de_sesion(t: pd.DataFrame, mascara: np.ndarray) -> np.ndarray:
    """Índices del último minuto de cada sesión dentro de la máscara."""
    s = t["sesion"].to_numpy()
    ultimo = np.ones(len(t), dtype=bool)
    ultimo[:-1] = s[:-1] != s[1:]
    return np.flatnonzero(ultimo & mascara)


def preparar(t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Elige d* y los estadísticos con entrenamiento y devuelve las características estandarizadas y recortadas."""
    entrenamiento = (t["tramo"] == "entrenamiento").to_numpy()
    L = log_precio(t).to_numpy()
    d, adf = elegir_d(L, ultimo_de_sesion(t, entrenamiento))
    c = crudas(t, d)
    stats = estadisticos(c, entrenamiento)
    return estandarizar(c, stats), {"d": d, "adf": adf, "ancho_ffd": len(pesos_ffd(d)), "stats": stats}
