"""Paso 5b. Máscara de muestra válida por barra y por horizonte."""

import numpy as np
import pandas as pd

from src.data.caracteristicas import CARACTERISTICAS
from src.data.etiquetas import HORIZONTES

LARGO_VENTANA = 60


def indice_de_grilla(barras: pd.DataFrame, cal: pd.DataFrame) -> np.ndarray:
    """Posición de cada barra en la sucesión de minutos esperados, con las sesiones una tras otra.

    Dos barras a k posiciones de la tabla son contiguas solo si su diferencia en la grilla es k.
    """
    inicio = cal.set_index("fecha")["esperadas"].cumsum().shift(fill_value=0)
    return (barras["sesion"].map(inicio) + barras["minuto"]).to_numpy()


def separadas_exacto(grilla: np.ndarray, k: int) -> np.ndarray:
    """True en i si existe la barra i + k y está a k minutos de grilla."""
    resultado = np.zeros(len(grilla), dtype=bool)
    resultado[:-k] = grilla[k:] - grilla[:-k] == k
    return resultado


def ventana_valida(barras: pd.DataFrame, grilla: np.ndarray) -> np.ndarray:
    """La ventana t-59..t no salta minutos, queda en el tramo de t y no tiene entradas vacías.

    Puede cruzar sesiones (decisión 4). Exigir entradas completas excluye también la ventana que
    empieza justo en la barra posterior a un minuto ausente, cuyo retorno está vacío (decisión 3).
    """
    atras = LARGO_VENTANA - 1
    tramo = barras["tramo"].to_numpy()
    resultado = np.zeros(len(barras), dtype=bool)
    resultado[atras:] = (grilla[atras:] - grilla[:-atras] == atras) & (tramo[atras:] == tramo[:-atras])
    completas = barras[list(CARACTERISTICAS)].notna().all(axis=1)
    return resultado & (completas.astype(float).rolling(LARGO_VENTANA).sum() == LARGO_VENTANA).to_numpy()


def agregar_mascara(barras: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    grilla = indice_de_grilla(barras, cal)
    ventana = ventana_valida(barras, grilla)
    return barras.assign(
        **{
            f"valida_h{h}": ventana & barras[f"etiqueta_h{h}"].notna().to_numpy() & separadas_exacto(grilla, h)
            for h in HORIZONTES
        }
    )
