"""Paso 6. Estandarización por acción con media y desviación de entrenamiento."""

import pandas as pd

from src.data.caracteristicas import CARACTERISTICAS


def estadisticos(tabla: pd.DataFrame, simbolo: str) -> pd.DataFrame:
    entrenamiento = tabla[tabla["tramo"] == "entrenamiento"]
    return pd.DataFrame(
        [
            {
                "simbolo": simbolo,
                "caracteristica": c,
                "media": entrenamiento[c].mean(),
                "desviacion": entrenamiento[c].std(),
                "observaciones": int(entrenamiento[c].notna().sum()),
            }
            for c in CARACTERISTICAS
        ]
    )


def normalizar(tabla: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    return tabla.assign(
        **{f"{f.caracteristica}_z": (tabla[f.caracteristica] - f.media) / f.desviacion for f in stats.itertuples()}
    )
