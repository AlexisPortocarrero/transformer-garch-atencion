"""Etiquetas de la prueba de información (preregistro, sección 3).

Ninguna etiqueta cruza el cierre de sesión. Si falta la barra t+h o cualquier barra entre t+1 y t+h,
la muestra se descarta (NaN). Las etiquetas descartadas por diseño (zona intermedia de E2, sin barrera
tocada en E3) también quedan en NaN.
"""

import numpy as np
import pandas as pd

HORIZONTES = (10, 20, 30)
UMBRAL = 0.0005
UMBRAL_ALTO = 0.002
FACTOR_GARCH = 10_000  # la varianza GARCH está en puntos básicos al cuadrado
ETIQUETAS = ("E0", "E1", "E2", "E3k1", "E3k2")
MUESTREOS = ("min", "noslap")


def camino(tabla: pd.DataFrame, h: int) -> np.ndarray:
    """Matriz (barras, h) con r_j(t) = ln(C_{t+j}/C_t), j = 1..h. NaN si t+j no es el minuto exacto de la misma sesión."""
    n = len(tabla)
    cierre = tabla["close"].to_numpy(dtype=np.float64)
    sesion = tabla["sesion"].to_numpy()
    ts = tabla["timestamp"]
    minutos = ((ts - ts.min()) / pd.Timedelta(minutes=1)).to_numpy(dtype=np.float64)
    salida = np.full((n, h), np.nan)
    origen = np.arange(n)
    for j in range(1, h + 1):
        destino = origen + j
        dentro = destino < n
        o, d = origen[dentro], destino[dentro]
        exacto = (sesion[d] == sesion[o]) & (minutos[d] - minutos[o] == j)
        salida[o[exacto], j - 1] = np.log(cierre[d[exacto]] / cierre[o[exacto]])
    return salida


def sigma_minuto(tabla: pd.DataFrame) -> np.ndarray:
    """Desviación condicional de un minuto en unidades de retorno logarítmico."""
    return np.sqrt(tabla["varianza_garch"].to_numpy(dtype=np.float64)) / FACTOR_GARCH


def primera_barrera(r: np.ndarray, barrera: np.ndarray) -> np.ndarray:
    """1 si la primera barrera tocada es la superior, 0 si es la inferior, NaN si ninguna o sin barrera."""
    b = barrera[:, None]
    arriba = r >= b
    abajo = r <= -b
    toca = arriba | abajo
    alguna = toca.any(axis=1) & np.isfinite(barrera)
    primera = np.argmax(toca, axis=1)
    etiqueta = arriba[np.arange(len(r)), primera].astype(np.float64)
    return np.where(alguna, etiqueta, np.nan)


def etiquetar(tabla: pd.DataFrame, h: int) -> pd.DataFrame:
    """Columnas E0..E3k2 (float, 1/0/NaN) y retorno r_h(t) para un horizonte."""
    r = camino(tabla, h)
    completo = np.isfinite(r).all(axis=1)
    rh = np.where(completo, r[:, -1], np.nan)
    sigma = sigma_minuto(tabla)
    etiquetas = {
        "E0": np.where(completo, (rh > UMBRAL).astype(np.float64), np.nan),
        "E1": np.where(completo, (rh > UMBRAL_ALTO).astype(np.float64), np.nan),
        "E2": np.where(completo & (rh > UMBRAL), 1.0, np.where(completo & (rh < -UMBRAL), 0.0, np.nan)),
    }
    for k in (1, 2):
        barrera = k * sigma * np.sqrt(h)
        e3 = primera_barrera(np.where(completo[:, None], r, np.nan), barrera)
        etiquetas[f"E3k{k}"] = np.where(completo, e3, np.nan)
    return pd.DataFrame({"retorno_h": rh, **etiquetas}, index=tabla.index)


def muestreo(tabla: pd.DataFrame, h: int, tipo: str) -> np.ndarray:
    """min, todas las barras. noslap, barras cuyo minuto desde la apertura es múltiplo de h."""
    if tipo == "min":
        return np.ones(len(tabla), dtype=bool)
    if tipo == "noslap":
        return (tabla["minuto"].to_numpy() % h) == 0
    raise ValueError(tipo)


def resumen(tabla: pd.DataFrame, simbolo: str) -> pd.DataFrame:
    """Proporción de 1 y número de muestras por etiqueta, horizonte, muestreo y tramo, sobre las filas valida_h."""
    filas = []
    for h in HORIZONTES:
        e = etiquetar(tabla, h)
        valida = tabla[f"valida_h{h}"].to_numpy(dtype=bool)
        for tipo in MUESTREOS:
            m = valida & muestreo(tabla, h, tipo)
            for tramo in ("entrenamiento", "va", "vb"):
                en = m & (tabla["tramo"].to_numpy() == tramo)
                for nombre in ETIQUETAS:
                    y = e[nombre].to_numpy()[en]
                    usadas = np.isfinite(y)
                    filas.append({
                        "simbolo": simbolo, "horizonte": h, "muestreo": tipo, "tramo": tramo, "etiqueta": nombre,
                        "candidatas": int(en.sum()), "muestras": int(usadas.sum()),
                        "descartadas": int((~usadas).sum()),
                        "proporcion_1": float(y[usadas].mean()) if usadas.any() else np.nan,
                    })
    return pd.DataFrame(filas)
