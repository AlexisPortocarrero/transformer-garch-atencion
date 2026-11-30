"""Indicadores económicos de la estrategia simulada (decisiones 9 y 10). Los predictivos usan Confusion de src.train.bucle."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.etiquetas import COSTO
from src.data.salida import sha256
from src.eda.datos import RAIZ

FRED = RAIZ / "data/fred"
SESIONES_POR_ANIO = 252


def cargar_dtb3(carpeta: Path = FRED) -> pd.DataFrame:
    """CSV de FRED con su manifiesto. Las fechas sin dato quedan fuera y se cubren con el último valor publicado."""
    manifiesto = pd.read_csv(carpeta / "manifest.csv").iloc[0]
    ruta = carpeta / manifiesto["archivo"]
    if sha256(ruta) != manifiesto["sha256"]:
        raise ValueError(f"{ruta.name}: hash distinto del manifiesto")
    serie = pd.read_csv(ruta).dropna(subset=["DTB3"])
    return serie.assign(fecha=pd.to_datetime(serie["observation_date"])).sort_values("fecha")[["fecha", "DTB3"]]


def tasa_libre_diaria(sesiones: np.ndarray, dtb3: pd.DataFrame) -> np.ndarray:
    """(DTB3/100)/252 del último valor publicado en o antes de cada sesión (decisión 9)."""
    fechas = pd.DataFrame({"fecha": pd.to_datetime(pd.Series(sesiones))})
    unidas = pd.merge_asof(fechas.sort_values("fecha"), dtb3, on="fecha", direction="backward")
    if unidas["DTB3"].isna().any():
        raise ValueError("Hay sesiones anteriores al primer dato de DTB3")
    return (unidas.set_index("fecha").loc[fechas["fecha"], "DTB3"].to_numpy() / 100) / SESIONES_POR_ANIO


@dataclass(frozen=True)
class Estrategia:
    operaciones: int
    sharpe: float
    retorno_acumulado: float
    sharpe_cero: str  # "" si el Sharpe se calculó, o el motivo por el que vale 0


def simular(
    prediccion: np.ndarray,
    retorno: np.ndarray,
    sesion: np.ndarray,
    sesiones: np.ndarray,
    tasa_diaria: np.ndarray,
    horizonte: int,
) -> tuple[Estrategia, np.ndarray]:
    """Una posición de 1/h del capital por muestra clasificada como oportunidad, cerrada h minutos después.

    prediccion, retorno y sesion van por muestra válida. sesiones y tasa_diaria cubren todas las sesiones del
    tramo, también las que no tienen operaciones, cuyo retorno es 0. Devuelve también el retorno neto de cada operación.
    """
    netos = retorno[prediccion] - COSTO
    if not np.isfinite(netos).all():
        raise ValueError("Hay operaciones sin retorno")
    por_sesion = pd.Series(netos).groupby(sesion[prediccion]).sum().reindex(sesiones, fill_value=0.0) / horizonte
    exceso = por_sesion.to_numpy() - tasa_diaria
    desviacion = float(np.std(exceso, ddof=1)) if len(exceso) > 1 else 0.0
    if len(netos) == 0:
        motivo, sharpe = "sin operaciones", 0.0
    elif desviacion == 0:
        motivo, sharpe = "desviación 0", 0.0
    else:
        motivo, sharpe = "", float(np.mean(exceso) / desviacion * math.sqrt(SESIONES_POR_ANIO))
    resultado = Estrategia(len(netos), sharpe, float(netos.sum()), motivo)
    if not (math.isfinite(resultado.sharpe) and math.isfinite(resultado.retorno_acumulado)):
        raise ValueError("Sharpe o retorno acumulado no finito")
    return resultado, netos
