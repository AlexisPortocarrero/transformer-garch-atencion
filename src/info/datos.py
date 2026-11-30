"""Tablas de las acciones para la prueba de información (preregistro, sección 2).

Usa la caché del laboratorio (data/lab/cache, solo lectura), reconstruida desde data/raw con las funciones
de la primera iteración. Nunca abre data/processed/test.parquet ni garch_test.parquet.
"""

import pandas as pd

from src.eda.datos import RAIZ, SIMBOLOS
from src.lab.datos import cargar_tabla

FECHA_LIMITE = "2026-10-06"
TRAMOS = ("entrenamiento", "va", "vb")
RESULTADOS = RAIZ / "results/info"
DATOS = RAIZ / "data/info"


class FechaProhibida(ValueError):
    pass


def exigir_limite(tabla: pd.DataFrame, nombre: str = "") -> None:
    if (tabla["sesion"] > FECHA_LIMITE).any():
        raise FechaProhibida(f"{nombre}: hay barras posteriores a {FECHA_LIMITE}")


def cargar_accion(simbolo: str) -> pd.DataFrame:
    tabla = cargar_tabla(simbolo)
    exigir_limite(tabla, simbolo)
    return tabla


__all__ = ["SIMBOLOS", "TRAMOS", "RESULTADOS", "DATOS", "cargar_accion", "exigir_limite", "FechaProhibida"]
