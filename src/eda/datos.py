"""Muestra del estudio: hashes, filtros de sesión, cortes y retornos de un minuto."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
SIMBOLOS = ("META", "AMZN", "GOOGL", "NVDA", "MSFT")
SESIONES_EXCLUIDAS = 7  # decisión 1


def verificar_hashes(manifiesto: Path = RAIZ / "data/raw/manifest.csv", raiz: Path = RAIZ) -> int:
    filas = pd.read_csv(manifiesto)
    distintos = [
        fila.archivo
        for fila in filas.itertuples()
        if hashlib.sha256((raiz / fila.archivo).read_bytes()).hexdigest() != fila.sha256
    ]
    if distintos:
        raise ValueError(f"Hash distinto del manifiesto: {distintos}")
    return len(filas)


def calendario(simbolo: str) -> pd.DataFrame:
    return pd.read_csv(RAIZ / f"data/reports/validacion_sesiones_{simbolo}.csv")


def leer_crudas(simbolo: str) -> pd.DataFrame:
    archivos = sorted((RAIZ / "data/raw" / simbolo).glob("*.parquet"))
    return pd.concat([pd.read_parquet(a) for a in archivos], ignore_index=True)


def dentro_de_sesion(barras: pd.DataFrame, cal: pd.DataFrame) -> pd.Series:
    """Barras de la sesión regular. Excluye el posmercado de las sesiones cortas (decisión 2)."""
    hora = barras["timestamp"].dt.strftime("%H:%M")
    limites = cal.set_index("fecha")
    # hh:mm con ceros a la izquierda ordena igual como texto que como hora
    return (hora >= barras["sesion"].map(limites["apertura"])) & (hora < barras["sesion"].map(limites["cierre"]))


def cargar_poblacion(simbolo: str) -> pd.DataFrame:
    barras = leer_crudas(simbolo)
    barras["sesion"] = barras["timestamp"].dt.strftime("%Y-%m-%d")
    return barras[dentro_de_sesion(barras, calendario(simbolo))].reset_index(drop=True)


def recortar_muestra(barras: pd.DataFrame) -> pd.DataFrame:
    primera = sorted(barras["sesion"].unique())[SESIONES_EXCLUIDAS]
    return barras[barras["sesion"] >= primera].reset_index(drop=True)


def calcular_cortes(sesiones: list[str]) -> pd.DataFrame:
    """Partición 70/15/15. Trunca los límites acumulados a 70 % y 85 % de las sesiones."""
    n = len(sesiones)
    limites = {
        "entrenamiento": (0, n * 70 // 100),
        "validacion": (n * 70 // 100, n * 85 // 100),
        "prueba": (n * 85 // 100, n),
    }
    return pd.DataFrame(
        [
            {
                "tramo": tramo,
                "primera_sesion": sesiones[inicio],
                "ultima_sesion": sesiones[fin - 1],
                "sesiones": fin - inicio,
                "proporcion_sesiones": (fin - inicio) / n,
            }
            for tramo, (inicio, fin) in limites.items()
        ]
    )


def tramo(barras: pd.DataFrame, cortes: pd.DataFrame, nombre: str) -> pd.DataFrame:
    fila = cortes.set_index("tramo").loc[nombre]
    return barras[barras["sesion"].between(fila["primera_sesion"], fila["ultima_sesion"])]


def calcular_retornos(barras: pd.DataFrame) -> pd.Series:
    """Retorno logarítmico de un minuto. Sin salto nocturno (decisiones 4 y 5).

    La primera barra de cada sesión usa ln(cierre/apertura) de esa barra. La barra que sigue a un
    minuto ausente queda en NaN, porque su retorno abarcaría dos minutos (decisión 3).
    """
    retorno = np.log(barras["close"] / barras["close"].shift())
    primera = barras["sesion"] != barras["sesion"].shift()
    retorno[primera] = np.log(barras["close"] / barras["open"])[primera]
    tras_hueco = ~primera & (barras["timestamp"].diff() != pd.Timedelta(minutes=1))
    retorno[tras_hueco] = np.nan
    return retorno


def retorno_a_horizonte(barras: pd.DataFrame, h: int) -> pd.Series:
    """ln(cierre en t+h / cierre en t). NaN si cruza el cierre o un minuto ausente (decisiones 3 y 4)."""
    por_sesion = barras.groupby("sesion")
    retorno = np.log(por_sesion["close"].shift(-h) / barras["close"])
    exacto = por_sesion["timestamp"].shift(-h) - barras["timestamp"] == pd.Timedelta(minutes=h)
    return retorno.where(exacto)
