"""Paso 1. Orden por marca de tiempo, duplicados y filtro de sesión (decisión 2)."""

import pandas as pd

from src.eda.datos import dentro_de_sesion


def limpiar(crudas: pd.DataFrame, cal: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ordenadas = crudas.sort_values("timestamp", kind="stable")
    duplicada = ordenadas.duplicated("timestamp")
    unicas = ordenadas[~duplicada].copy()
    unicas["sesion"] = unicas["timestamp"].dt.strftime("%Y-%m-%d")
    dentro = dentro_de_sesion(unicas, cal)
    barras = unicas[dentro].reset_index(drop=True)
    reporte = {
        "barras_crudas": len(crudas),
        "duplicadas_eliminadas": int(duplicada.sum()),
        "fuera_de_sesion_eliminadas": int((~dentro).sum()),
        "barras_limpias": len(barras),
        "barras_esperadas": int(cal["esperadas"].sum()),
        "barras_faltantes": int(cal["esperadas"].sum()) - len(barras),
    }
    return barras, reporte
