"""Paso 8. Proporción de etiquetas 1 y muestras válidas por acción, horizonte y tramo."""

import pandas as pd

from src.data.etiquetas import HORIZONTES
from src.data.particion import ARCHIVOS

PROPORCION_MINIMA = 0.05
PROPORCION_MAXIMA = 0.60


def tabla_etiquetas(tabla: pd.DataFrame, simbolo: str) -> list[dict]:
    filas = []
    for h in HORIZONTES:
        for nombre in ARCHIVOS:
            parte = tabla[tabla["tramo"] == nombre]
            validas = parte.loc[parte[f"valida_h{h}"], f"etiqueta_h{h}"]
            filas.append(
                {
                    "simbolo": simbolo,
                    "horizonte": h,
                    "tramo": nombre,
                    "barras": len(parte),
                    "muestras_validas": len(validas),
                    "etiquetas_1": int(validas.sum()),
                    "proporcion_1": float(validas.mean()),
                }
            )
    return filas


def fuera_de_rango(etiquetas: pd.DataFrame) -> pd.DataFrame:
    return etiquetas[~etiquetas["proporcion_1"].between(PROPORCION_MINIMA, PROPORCION_MAXIMA)]
