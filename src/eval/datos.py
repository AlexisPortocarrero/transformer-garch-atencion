"""Carga de un tramo para evaluar, con las comprobaciones del hallazgo F10 de docs/auditoria_fuga.md.

Las comprobaciones corren antes de crear el LOCK. Si fallan, la evaluación no empieza.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.etiquetas import COSTO, HORIZONTES
from src.data.mascara import indice_de_grilla
from src.data.particion import ARCHIVOS, cargar_cortes
from src.data.salida import sha256
from src.eda.datos import calendario
from src.models.arquitectura import LONGITUD_SECUENCIA
from src.train.datos import ENTRADAS, PROCESADOS, Barras, comprobar_ventanas

TRAMOS_EVALUABLES = ("prueba", "validacion")  # validación solo para el ensayo previo al LOCK


@dataclass(frozen=True)
class TramoEvaluado:
    barras: Barras
    timestamp: np.ndarray
    sesion: np.ndarray
    minuto: np.ndarray
    retornos: dict[int, np.ndarray]  # ln(cierre en t+h / cierre en t) por fila


def verificar_hashes_tramo(tramo: str, datos: Path = PROCESADOS) -> None:
    nombre = ARCHIVOS[tramo]
    for manifiesto, archivo in (("manifest.csv", f"{nombre}.parquet"), ("manifest_garch.csv", f"garch_{nombre}.parquet")):
        esperado = pd.read_csv(datos / manifiesto).set_index("archivo").loc[archivo, "sha256"]
        if sha256(datos / archivo) != esperado:
            raise ValueError(f"{archivo}: hash distinto del de {manifiesto}")


def comprobar_orden_y_contiguidad(tabla: pd.DataFrame, grilla: np.ndarray, simbolo: str) -> None:
    """Hallazgo F10. Marcas de tiempo en aumento y ventanas y etiquetas de minutos seguidos según la máscara."""
    if not tabla["timestamp"].is_monotonic_increasing or tabla["timestamp"].duplicated().any():
        raise ValueError(f"{simbolo}: las marcas de tiempo no van en aumento estricto")
    if (np.diff(grilla) <= 0).any():
        raise ValueError(f"{simbolo}: la grilla de minutos no va en aumento estricto")
    atras = LONGITUD_SECUENCIA - 1
    for h in HORIZONTES:
        filas = np.flatnonzero(tabla[f"valida_h{h}"].to_numpy())
        if (filas < atras).any() or (filas + h >= len(tabla)).any():
            raise ValueError(f"{simbolo}, h = {h}: muestra válida con ventana o etiqueta fuera del tramo")
        if (grilla[filas] - grilla[filas - atras] != atras).any():
            raise ValueError(f"{simbolo}, h = {h}: ventana válida con minutos no seguidos")
        if (grilla[filas + h] - grilla[filas] != h).any():
            raise ValueError(f"{simbolo}, h = {h}: etiqueta válida que no llega a t+h minutos")


def cargar_tramo(tramo: str, simbolo: str, dispositivo: torch.device, datos: Path = PROCESADOS) -> TramoEvaluado:
    if tramo not in TRAMOS_EVALUABLES:
        raise ValueError(f"No se evalúa el tramo {tramo}")
    nombre = ARCHIVOS[tramo]
    filtro = [("symbol", "==", simbolo)]
    columnas = ["timestamp", "sesion", "minuto", *ENTRADAS]
    columnas += [c for h in HORIZONTES for c in (f"retorno_h{h}", f"etiqueta_h{h}", f"valida_h{h}")]
    tabla = pd.read_parquet(datos / f"{nombre}.parquet", columns=columnas, filters=filtro)
    garch = pd.read_parquet(datos / f"garch_{nombre}.parquet", columns=["timestamp", "g_varianza"], filters=filtro)
    if not tabla["timestamp"].equals(garch["timestamp"]):
        raise ValueError(f"{simbolo}: {nombre} y garch_{nombre} no están alineados")
    cortes = cargar_cortes().set_index("tramo").loc[tramo]
    if not tabla["sesion"].between(cortes["primera_sesion"], cortes["ultima_sesion"]).all():
        raise ValueError(f"{simbolo}: hay sesiones fuera del tramo {tramo}")

    comprobar_orden_y_contiguidad(tabla, indice_de_grilla(tabla, calendario(simbolo)), simbolo)
    for h in HORIZONTES:
        valida = tabla[f"valida_h{h}"].to_numpy()
        if not ((tabla[f"retorno_h{h}"] > COSTO).to_numpy()[valida] == (tabla[f"etiqueta_h{h}"] == 1).to_numpy()[valida]).all():
            raise ValueError(f"{simbolo}, h = {h}: la etiqueta no coincide con su retorno")
    x =tabla[ENTRADAS].to_numpy(dtype=np.float32)
    g = garch["g_varianza"].to_numpy(dtype=np.float32)
    vacias = np.isnan(x).any(axis=1) | np.isnan(g)
    validas = {h: np.flatnonzero(tabla[f"valida_h{h}"].to_numpy()) for h in HORIZONTES}
    for filas in validas.values():
        comprobar_ventanas(vacias, filas, simbolo)
    barras = Barras(
        tramo=tramo,
        ultima_sesion=tabla["sesion"].max(),
        x=torch.tensor(x, device=dispositivo),
        g=torch.tensor(g, device=dispositivo),
        etiquetas={
            h: torch.tensor(tabla[f"etiqueta_h{h}"].to_numpy(dtype=np.float32, na_value=np.nan), device=dispositivo)
            for h in HORIZONTES
        },
        validas={h: torch.tensor(filas, device=dispositivo) for h, filas in validas.items()},
    )
    return TramoEvaluado(
        barras,
        tabla["timestamp"].to_numpy(),
        tabla["sesion"].to_numpy(),
        tabla["minuto"].to_numpy(),
        {h: tabla[f"retorno_h{h}"].to_numpy(dtype=np.float64) for h in HORIZONTES},
    )
