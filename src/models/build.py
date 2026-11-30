"""Cuenta los parámetros por versión y genera las figuras de la sección 4.2.

Uso: python -m src.models.build
"""

from itertools import product

import pandas as pd
import torch

from src.eda.datos import RAIZ
from src.models.arquitectura import Configuracion, EncoderClasificador, VERSIONES, contar_parametros
from src.models.espacio import ESPACIO_BUSQUEDA
from src.models.figuras import generar_figuras

SALIDA = RAIZ / "results/models"


def tabla_parametros() -> pd.DataFrame:
    """Solo capas, cabezas y dimensión cambian el número de parámetros."""
    filas = []
    for capas, cabezas, dimension in product(*(ESPACIO_BUSQUEDA[c] for c in ("capas", "cabezas", "dimension"))):
        configuracion = Configuracion(capas, cabezas, dimension)
        filas.append(
            {
                "capas": capas,
                "cabezas": cabezas,
                "dimension": dimension,
                **{f"version_{v}": contar_parametros(EncoderClasificador(v, configuracion)) for v in VERSIONES},
            }
        )
    return pd.DataFrame(filas)


def construir() -> pd.DataFrame:
    torch.manual_seed(0)
    SALIDA.mkdir(parents=True, exist_ok=True)
    tabla = tabla_parametros()
    tabla.to_csv(SALIDA / "parametros.csv", index=False, lineterminator="\n")
    generar_figuras(SALIDA / "figuras")
    return tabla


if __name__ == "__main__":
    print(construir().to_string(index=False))
