"""Paso 5. Partición cronológica por sesiones con las fechas de results/eda/cortes.csv."""

import pandas as pd

from src.eda.datos import RAIZ

ARCHIVOS = {"entrenamiento": "train", "validacion": "val", "prueba": "test"}


def cargar_cortes() -> pd.DataFrame:
    return pd.read_csv(RAIZ / "results/eda/cortes.csv")


def asignar_tramo(barras: pd.DataFrame, cortes: pd.DataFrame) -> pd.DataFrame:
    tramo = pd.Series(pd.NA, index=barras.index, dtype="str")
    for fila in cortes.itertuples():
        dentro = barras["sesion"].between(fila.primera_sesion, fila.ultima_sesion)
        if barras.loc[dentro, "sesion"].nunique() != fila.sesiones:
            raise ValueError(f"Sesiones de {fila.tramo} distintas de results/eda/cortes.csv")
        tramo[dentro] = fila.tramo
    if tramo.isna().any():
        raise ValueError("Hay barras fuera de los tres tramos")
    return barras.assign(tramo=tramo)


def resumir_particion(tabla: pd.DataFrame, simbolo: str) -> list[dict]:
    return [
        {
            "simbolo": simbolo,
            "tramo": nombre,
            "primera_sesion": parte["sesion"].iloc[0],
            "ultima_sesion": parte["sesion"].iloc[-1],
            "primera_barra": parte["timestamp"].iloc[0].isoformat(),
            "ultima_barra": parte["timestamp"].iloc[-1].isoformat(),
            "sesiones": parte["sesion"].nunique(),
            "barras": len(parte),
        }
        for nombre in ARCHIVOS
        for parte in [tabla[tabla["tramo"] == nombre]]
    ]
