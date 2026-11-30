"""Tablas en Markdown sin dependencias extra."""

import math

import pandas as pd


def celda(valor, decimales: int) -> str:
    if isinstance(valor, float):
        if math.isnan(valor):
            return ""
        return f"{valor:.{decimales}f}"
    return str(valor)


def markdown(tabla: pd.DataFrame, decimales: int = 4) -> str:
    columnas = [str(c) for c in tabla.columns]
    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    for fila in tabla.itertuples(index=False):
        lineas.append("| " + " | ".join(celda(v, decimales) for v in fila) + " |")
    return "\n".join(lineas) + "\n"
