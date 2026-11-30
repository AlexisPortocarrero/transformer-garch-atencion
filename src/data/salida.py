"""Paso 7. Un Parquet por tramo, con filas ordenadas por acción y marca de tiempo, y manifiesto SHA-256.

Dentro de una acción las filas son contiguas, de modo que la ventana de la fila i son las filas i-59 a i.
"""

import hashlib
from pathlib import Path

import pandas as pd

from src.data.particion import ARCHIVOS


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def escribir_tramos(tabla: pd.DataFrame, destino: Path) -> dict[str, int]:
    filas = {}
    for tramo, nombre in ARCHIVOS.items():
        parte = tabla[tabla["tramo"] == tramo].drop(columns="tramo")
        parte.to_parquet(destino / f"{nombre}.parquet", index=False)
        filas[f"{nombre}.parquet"] = len(parte)
    return filas


def escribir_manifiesto(destino: Path, filas: dict[str, int]) -> pd.DataFrame:
    manifiesto = pd.DataFrame(
        [{"archivo": archivo, "filas": n, "sha256": sha256(destino / archivo)} for archivo, n in filas.items()]
    )
    manifiesto.to_csv(destino / "manifest.csv", index=False, lineterminator="\n")
    return manifiesto
