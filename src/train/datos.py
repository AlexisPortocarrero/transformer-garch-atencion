"""Datos de una acción en memoria del dispositivo. Este módulo nunca abre el tramo de prueba.

La ventana de la fila i son las filas i-59 a i. Solo se usan las filas de la máscara valida_h*.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from src.data.etiquetas import HORIZONTES
from src.data.particion import ARCHIVOS, cargar_cortes
from src.eda.datos import RAIZ
from src.models.arquitectura import LONGITUD_SECUENCIA

PROCESADOS = RAIZ / "data/processed"
ENTRADAS = ["retorno_z", "rango_z", "log_volumen_z", "minuto_z"]
TRAMOS_ENTRENABLES = ("entrenamiento", "validacion")


class TramoProhibido(ValueError):
    pass


@dataclass(frozen=True)
class Barras:
    tramo: str
    ultima_sesion: str
    x: Tensor  # (barras, 4)
    g: Tensor  # (barras,)
    etiquetas: dict[int, Tensor]  # float32, (barras,)
    validas: dict[int, Tensor]  # filas válidas por horizonte

    def ventanas(self, filas: Tensor) -> tuple[Tensor, Tensor]:
        indices = filas[:, None] + torch.arange(1 - LONGITUD_SECUENCIA, 1, device=filas.device)
        return self.x[indices], self.g[indices]


@dataclass(frozen=True)
class Accion:
    simbolo: str
    entrenamiento: Barras
    validacion: Barras


def exigir_sin_prueba(tramo: str, ultima_sesion: str | None = None) -> None:
    """Se detiene si el tramo es el de prueba, por nombre o por fecha."""
    if tramo not in TRAMOS_ENTRENABLES:
        raise TramoProhibido(f"El entrenamiento no puede usar el tramo {tramo}")
    cortes = cargar_cortes().set_index("tramo")
    if ultima_sesion is not None and ultima_sesion >= cortes.loc["prueba", "primera_sesion"]:
        raise TramoProhibido(f"El tramo {tramo} llega a {ultima_sesion}, dentro del periodo de prueba")


def comprobar_ventanas(vacias: np.ndarray, validas: np.ndarray, simbolo: str) -> None:
    acumuladas = np.concatenate([[0], np.cumsum(vacias)])
    con_vacias = acumuladas[validas + 1] - acumuladas[validas + 1 - LONGITUD_SECUENCIA]
    if (validas < LONGITUD_SECUENCIA - 1).any() or con_vacias.any():
        raise ValueError(f"{simbolo}: hay muestras válidas con ventana incompleta")


def cargar_barras(tramo: str, simbolo: str, dispositivo: torch.device, datos: Path = PROCESADOS) -> Barras:
    exigir_sin_prueba(tramo)
    nombre = ARCHIVOS[tramo]
    filtro = [("symbol", "==", simbolo)]
    etiquetas_y_mascara = [c for h in HORIZONTES for c in (f"etiqueta_h{h}", f"valida_h{h}")]
    barras = pd.read_parquet(
        datos / f"{nombre}.parquet", columns=["timestamp", "sesion", *ENTRADAS, *etiquetas_y_mascara], filters=filtro
    )
    garch = pd.read_parquet(datos / f"garch_{nombre}.parquet", columns=["timestamp", "g_varianza"], filters=filtro)
    if not barras["timestamp"].equals(garch["timestamp"]):
        raise ValueError(f"{simbolo}: {nombre} y garch_{nombre} no están alineados")
    exigir_sin_prueba(tramo, barras["sesion"].max())

    x = barras[ENTRADAS].to_numpy(dtype=np.float32)
    g = garch["g_varianza"].to_numpy(dtype=np.float32)
    vacias = np.isnan(x).any(axis=1) | np.isnan(g)
    validas = {h: np.flatnonzero(barras[f"valida_h{h}"].to_numpy()) for h in HORIZONTES}
    for filas in validas.values():
        comprobar_ventanas(vacias, filas, simbolo)
    return Barras(
        tramo=tramo,
        ultima_sesion=barras["sesion"].max(),
        x=torch.tensor(x, device=dispositivo),
        g=torch.tensor(g, device=dispositivo),
        etiquetas={
            h: torch.tensor(barras[f"etiqueta_h{h}"].to_numpy(dtype=np.float32, na_value=np.nan), device=dispositivo)
            for h in HORIZONTES
        },
        validas={h: torch.tensor(filas, device=dispositivo) for h, filas in validas.items()},
    )


def cargar_accion(simbolo: str, dispositivo: torch.device, datos: Path = PROCESADOS) -> Accion:
    return Accion(
        simbolo,
        cargar_barras("entrenamiento", simbolo, dispositivo, datos),
        cargar_barras("validacion", simbolo, dispositivo, datos),
    )
