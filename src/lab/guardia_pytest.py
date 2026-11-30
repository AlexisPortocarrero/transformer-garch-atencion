"""Plugin de pytest que impide leer los archivos de prueba de la primera iteración (regla 1 del orquestador).

Uso: python -m pytest tests -p src.lab.guardia_pytest

Una prueba que intente abrir data/processed/test.parquet o garch_test.parquet se marca como omitida
antes de leer un solo byte. No cambia ninguna prueba de tests/ y no sirve ninguna copia de esos datos.
"""

import builtins
import io
from pathlib import Path

import pytest

from src.eda.datos import RAIZ

BLOQUEADOS = {(RAIZ / "data/processed" / n).resolve() for n in ("test.parquet", "garch_test.parquet")}
omitidas: list[str] = []


def _bloqueado(ruta) -> bool:
    try:
        return Path(ruta).resolve() in BLOQUEADOS
    except (TypeError, ValueError, OSError):
        return False


def _vigilar(funcion):
    def envuelta(ruta, *a, **k):
        if _bloqueado(ruta):
            raise pytest.skip.Exception(f"regla 1 del laboratorio: no se abre {Path(ruta).name}")
        return funcion(ruta, *a, **k)

    return envuelta


def pytest_configure(config):
    import pandas as pd
    import pyarrow.parquet as pq

    builtins.open = _vigilar(builtins.open)
    io.open = _vigilar(io.open)
    pd.read_parquet = _vigilar(pd.read_parquet)
    pq.read_table = _vigilar(pq.read_table)
    pq.ParquetFile = _vigilar(pq.ParquetFile)


def pytest_runtest_logreport(report):
    if report.skipped and "regla 1 del laboratorio" in str(report.longrepr):
        omitidas.append(report.nodeid)


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"Guardia del laboratorio: {len(omitidas)} pruebas omitidas por intentar abrir la prueba de la primera iteración")
    for nodo in omitidas:
        terminalreporter.write_line(f"  {nodo}")
