"""Paso 3. Características de entrada de cada barra (decisión 6)."""

import numpy as np
import pandas as pd

from src.eda.datos import calcular_retornos

CARACTERISTICAS = ("retorno", "rango", "log_volumen", "minuto")


def minutos_desde_apertura(barras: pd.DataFrame, cal: pd.DataFrame) -> pd.Series:
    apertura = pd.to_datetime(barras["sesion"].map(cal.set_index("fecha")["apertura"]), format="%H:%M")
    return (
        barras["timestamp"].dt.hour * 60
        + barras["timestamp"].dt.minute
        - (apertura.dt.hour * 60 + apertura.dt.minute)
    )


def agregar_caracteristicas(barras: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    return barras.assign(
        retorno=calcular_retornos(barras),
        rango=(barras["high"] - barras["low"]) / barras["close"],
        log_volumen=np.log(barras["volume"]),
        minuto=minutos_desde_apertura(barras, cal),
    )
