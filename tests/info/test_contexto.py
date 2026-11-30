"""Pruebas de src/info/contexto.py. Sin red ni alpaca."""

import math

import numpy as np
import pandas as pd
import pytest

from src.info import contexto
from src.info.contexto import FechaProhibida, MANIFIESTO_EXTRA, preparar_contexto, verificar_hashes_extra

CAL = pd.DataFrame({
    "fecha": ["2026-10-05", "2026-10-06"],
    "apertura": ["09:30", "09:30"],
    "cierre": ["16:00", "13:00"],
})


def barras(marcas: list[str], cierres: list[float] | None = None, aperturas: list[float] | None = None) -> pd.DataFrame:
    n = len(marcas)
    cierres = cierres or [100.0 + i for i in range(n)]
    aperturas = aperturas or [c - 0.5 for c in cierres]
    return pd.DataFrame({
        "symbol": "SPY",
        "timestamp": pd.to_datetime(marcas).tz_localize("America/New_York"),
        "open": aperturas, "high": [c + 1 for c in cierres], "low": [c - 1 for c in cierres], "close": cierres,
        "volume": 1000.0, "trade_count": 10.0, "vwap": cierres,
    })


def test_rechaza_barras_posteriores_al_limite(monkeypatch):
    b = barras(["2026-10-06 09:30", "2026-10-07 09:30"])
    with pytest.raises(FechaProhibida):
        preparar_contexto(b, CAL)
    monkeypatch.setattr(contexto, "leer_extra", lambda simbolo: b)
    with pytest.raises(FechaProhibida):
        contexto.cargar_contexto("SPY")
    with pytest.raises(FechaProhibida):
        contexto.validar("SPY", b, CAL)


def test_acepta_hasta_el_limite_y_quita_posmercado_de_sesion_corta():
    b = barras(["2026-10-06 12:58", "2026-10-06 12:59", "2026-10-06 13:00", "2026-10-06 15:59"])
    salida = preparar_contexto(b, CAL)
    assert salida["timestamp"].dt.strftime("%H:%M").tolist() == ["12:58", "12:59"]
    assert list(salida.columns) == list(contexto.COLUMNAS)
    assert str(salida["timestamp"].dt.tz) == "America/New_York"


def test_quita_duplicados_y_ordena():
    b = barras(["2026-10-05 09:31", "2026-10-05 09:30", "2026-10-05 09:31"], cierres=[101.0, 100.0, 999.0])
    salida = preparar_contexto(b, CAL)
    assert len(salida) == 2
    assert salida.attrs["duplicados"] == 1
    assert salida["timestamp"].is_monotonic_increasing
    assert salida["close"].tolist() == [100.0, 101.0]


def test_retorno_primera_barra_y_tras_minuto_ausente():
    b = barras(
        ["2026-10-05 15:59", "2026-10-06 09:30", "2026-10-06 09:31", "2026-10-06 09:33", "2026-10-06 09:34"],
        cierres=[90.0, 101.0, 102.0, 103.0, 104.0], aperturas=[90.0, 100.0, 101.5, 102.5, 103.5],
    )
    r = preparar_contexto(b, CAL)["retorno"].tolist()
    assert math.isclose(r[1], math.log(101.0 / 100.0))  # ln(C/O), sin salto nocturno
    assert math.isclose(r[2], math.log(102.0 / 101.0))
    assert np.isnan(r[3])  # falta 09:32
    assert math.isclose(r[4], math.log(104.0 / 103.0))


def test_validar_cuenta_faltantes_y_duplicados():
    b = barras(["2026-10-06 09:30", "2026-10-06 09:30", "2026-10-06 09:32", "2026-10-06 13:05"])
    v = contexto.validar("SPY", b, CAL).set_index("fecha")
    assert bool(v.loc["2026-10-05", "sin_datos"]) and v.loc["2026-10-05", "faltantes"] == 390
    fila = v.loc["2026-10-06"]
    assert (fila["esperadas"], fila["presentes"], fila["duplicados"]) == (210, 3, 1)
    assert fila["faltantes"] == 208 and bool(fila["sesion_corta"])


def test_hashes_del_manifiesto():
    if not MANIFIESTO_EXTRA.exists():
        pytest.skip("No existe data/raw_extra/manifest.csv")
    assert verificar_hashes_extra() == len(pd.read_csv(MANIFIESTO_EXTRA))
