"""Funciones de entradas del equipo 1 (datos y entradas).

Reglas que cumplen todas las funciones de este módulo.
* Causalidad. El valor de la fila t solo usa filas <= t de la misma tabla, ordenada por tiempo.
  Las sumas móviles se cortan en el inicio de la sesión (ventanas más cortas en los primeros
  minutos), de modo que nunca cruzan el salto nocturno (decisiones 4 y 5).
* Estadísticos globales (perfil por minuto de sesión, piso de la volatilidad) solo con las filas
  de tramo == "entrenamiento".
* La normalización por sesión usa los estadísticos de la sesión anterior completa, nunca los de la
  sesión en curso. La primera sesión de la tabla queda en NaN.
* Donde el retorno de un minuto es NaN (la barra posterior a un minuto ausente, decisión 3), las
  columnas derivadas del retorno también son NaN. En las demás filas, una suma que abarca esa barra
  la omite (cuenta su retorno como 0 y no la cuenta en los promedios).
* No usan la varianza GARCH.
"""

import numpy as np
import pandas as pd

from src.lab.datos import BASE_Z

ENTRENAMIENTO = "entrenamiento"
SIN_LIMITE = 10**9  # ventana que abarca toda la sesión transcurrida


def posicion_en_sesion(sesion: np.ndarray) -> np.ndarray:
    """Número de fila dentro de su sesión, desde 0. La tabla viene ordenada por tiempo."""
    n = len(sesion)
    inicio = np.ones(n, dtype=bool)
    inicio[1:] = sesion[1:] != sesion[:-1]
    indice = np.arange(n)
    return indice - np.maximum.accumulate(np.where(inicio, indice, 0))


def suma_en_sesion(valores: np.ndarray, posicion: np.ndarray, k: int) -> np.ndarray:
    """Suma de las últimas k filas de la misma sesión, incluida t. Al inicio de la sesión, las que haya."""
    acumulada = np.concatenate([[0.0], np.cumsum(valores, dtype=np.float64)])
    t = np.arange(len(valores))
    m = np.minimum(k, posicion + 1)
    return acumulada[t + 1] - acumulada[t + 1 - m]


def _retorno(tabla: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = tabla["retorno"].to_numpy(dtype=np.float64)
    hueco = np.isnan(r)
    return r, hueco, posicion_en_sesion(tabla["sesion"].to_numpy())


def _entrenamiento(tabla: pd.DataFrame) -> np.ndarray:
    return (tabla["tramo"] == ENTRENAMIENTO).to_numpy()


def perfil_minuto(tabla: pd.DataFrame, valores: np.ndarray) -> np.ndarray:
    """Media de valores por minuto de sesión, solo con filas de entrenamiento, llevada a cada fila."""
    entrenamiento = _entrenamiento(tabla)
    minuto = tabla["minuto"].to_numpy()
    medias = pd.Series(valores[entrenamiento]).groupby(minuto[entrenamiento]).mean()
    perfil = pd.Series(minuto).map(medias).to_numpy(dtype=np.float64)
    if np.isnan(perfil).any():
        raise ValueError("Hay minutos de sesión sin observaciones en entrenamiento")
    return perfil


def retorno_en_sesion(tabla: pd.DataFrame, k: int) -> np.ndarray:
    """Retorno a k minutos como suma de los retornos de un minuto de la misma sesión (t-k+1..t)."""
    r, hueco, posicion = _retorno(tabla)
    salida = suma_en_sesion(np.where(hueco, 0.0, r), posicion, k)
    salida[hueco] = np.nan
    return salida


def retorno_desde_apertura(tabla: pd.DataFrame) -> np.ndarray:
    """Suma de los retornos de un minuto desde la primera barra de la sesión hasta t."""
    return retorno_en_sesion(tabla, SIN_LIMITE)


def volatilidad_realizada(tabla: pd.DataFrame, k: int, ajuste_periodico: bool = False) -> np.ndarray:
    """0,5·ln(media de r² en las últimas k filas de la sesión + piso).

    Con ajuste_periodico, cada r² se divide antes por la media de r² de su minuto de sesión en
    entrenamiento. El piso es el 1 % de la media de r² (ya ajustado, si corresponde) en entrenamiento
    y evita ln(0) cuando todos los retornos de la ventana son 0.
    """
    r, hueco, posicion = _retorno(tabla)
    cuadrado = np.where(hueco, 0.0, r * r)
    if ajuste_periodico:
        cuadrado = cuadrado / perfil_minuto(tabla, np.where(hueco, np.nan, r * r))
    validas = (~hueco).astype(np.float64)
    suma = suma_en_sesion(cuadrado, posicion, k)
    cuenta = suma_en_sesion(validas, posicion, k)
    entrenamiento = _entrenamiento(tabla) & ~hueco
    piso = 0.01 * cuadrado[entrenamiento].mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        salida = 0.5 * np.log(np.maximum(suma, 0.0) / cuenta + piso)
    salida[hueco] = np.nan
    return salida


def volumen_relativo(tabla: pd.DataFrame) -> np.ndarray:
    """ln(volumen) menos la media de ln(volumen) de su minuto de sesión en entrenamiento."""
    valores = tabla["log_volumen"].to_numpy(dtype=np.float64)
    return valores - perfil_minuto(tabla, valores)


def operaciones_relativas(tabla: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """ln(número de operaciones) y ln(volumen por operación), cada uno menos su perfil por minuto."""
    operaciones = np.log(tabla["trade_count"].to_numpy(dtype=np.float64))
    tamano = tabla["log_volumen"].to_numpy(dtype=np.float64) - operaciones
    return operaciones - perfil_minuto(tabla, operaciones), tamano - perfil_minuto(tabla, tamano)


def distancia_vwap(tabla: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """ln(cierre / vwap de la barra) y ln(cierre / vwap acumulado de la sesión hasta t)."""
    cierre = tabla["close"].to_numpy(dtype=np.float64)
    vwap = tabla["vwap"].to_numpy(dtype=np.float64)
    volumen = tabla["volume"].to_numpy(dtype=np.float64)
    posicion = posicion_en_sesion(tabla["sesion"].to_numpy())
    vwap_sesion = suma_en_sesion(vwap * volumen, posicion, SIN_LIMITE) / suma_en_sesion(volumen, posicion, SIN_LIMITE)
    return np.log(cierre / vwap), np.log(cierre / vwap_sesion)


def normalizar_por_sesion_previa(tabla: pd.DataFrame, columna: str) -> np.ndarray:
    """(x - media) / desviación, con la media y la desviación de la sesión anterior completa."""
    valores = tabla[columna].astype(np.float64)
    sesion = tabla["sesion"]
    estadisticos = valores.groupby(sesion, sort=False).agg(["mean", "std"]).shift(1)
    media = sesion.map(estadisticos["mean"]).to_numpy(dtype=np.float64)
    desviacion = sesion.map(estadisticos["std"]).to_numpy(dtype=np.float64)
    return (valores.to_numpy() - media) / desviacion


def base(tabla: pd.DataFrame) -> pd.DataFrame:
    return tabla[list(BASE_Z)]


def base_por_sesion(tabla: pd.DataFrame) -> pd.DataFrame:
    """Las tres entradas de precio y volumen normalizadas con la sesión anterior, más minuto_z."""
    return pd.DataFrame(
        {
            "retorno_ses": normalizar_por_sesion_previa(tabla, "retorno"),
            "rango_ses": normalizar_por_sesion_previa(tabla, "rango"),
            "log_volumen_ses": normalizar_por_sesion_previa(tabla, "log_volumen"),
            "minuto_z": tabla["minuto_z"].to_numpy(),
        },
        index=tabla.index,
    )


def armar(inicio: pd.DataFrame, nuevas: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.concat([inicio, pd.DataFrame(nuevas, index=inicio.index)], axis=1)


def retornos(tabla: pd.DataFrame, minutos: tuple[int, ...]) -> dict[str, np.ndarray]:
    return {f"r{k}": retorno_en_sesion(tabla, k) for k in minutos}


def volatilidades(tabla: pd.DataFrame, minutos: tuple[int, ...], ajuste_periodico: bool = False) -> dict[str, np.ndarray]:
    sufijo = "_aj" if ajuste_periodico else ""
    return {f"rv{k}{sufijo}": volatilidad_realizada(tabla, k, ajuste_periodico) for k in minutos}
