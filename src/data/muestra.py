"""Paso 2. Muestra del 99 %, sin las primeras 7 sesiones (decisión 1)."""

import pandas as pd

from src.eda.datos import SESIONES_EXCLUIDAS, recortar_muestra


def aplicar_muestra(barras: pd.DataFrame, cal: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    muestra = recortar_muestra(barras)
    reporte = {
        "sesiones_excluidas": SESIONES_EXCLUIDAS,
        "barras_excluidas": len(barras) - len(muestra),
        "sesiones": muestra["sesion"].nunique(),
        "barras": len(muestra),
        "proporcion_poblacion": len(muestra) / cal["esperadas"].sum(),
        "primera_sesion": muestra["sesion"].iloc[0],
        "ultima_sesion": muestra["sesion"].iloc[-1],
    }
    return muestra, reporte
