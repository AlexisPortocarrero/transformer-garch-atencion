"""Causalidad y normalización de las entradas de la prueba de información (preregistro, sección 5)."""

import numpy as np
import pandas as pd
import pytest

from src.info.entradas import F1_EXTRA, F0, caracteristicas, conjuntos, contexto_activo, estadisticos, estandarizar, grilla_minutos

SESIONES = 26
MINUTOS = 30


def calendario_sintetico() -> pd.DataFrame:
    fechas = pd.bdate_range("2024-01-02", periods=SESIONES).strftime("%Y-%m-%d")
    return pd.DataFrame({"fecha": fechas, "apertura": "09:30", "cierre": "10:00"})


def accion_sintetica(semilla: int, cal: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    ts = grilla_minutos(cal, cal["fecha"].iloc[0], cal["fecha"].iloc[-1])
    n = len(ts)
    retorno = rng.normal(0, 0.001, n)
    close = 100 * np.exp(np.cumsum(retorno))
    open_ = close * np.exp(rng.normal(0, 0.0005, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.0005, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.0005, n)))
    volume = rng.integers(1_000, 10_000, n).astype(float)
    t = pd.DataFrame({
        "timestamp": ts, "sesion": ts.strftime("%Y-%m-%d"), "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "trade_count": np.maximum(volume // 50, 1), "vwap": (high + low + close) / 3,
        "retorno": retorno, "minuto": np.tile(np.arange(MINUTOS), SESIONES),
    })
    for k in ("retorno_z", "rango_z", "log_volumen_z", "minuto_z", "g_varianza"):
        t[k] = rng.normal(0, 1, n)
    return t


def contexto_sintetico(semilla: int, cal: pd.DataFrame, faltan: tuple[int, ...] = ()) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    ts = grilla_minutos(cal, cal["fecha"].iloc[0], cal["fecha"].iloc[-1])
    c = pd.DataFrame({"timestamp": ts, "retorno": rng.normal(0, 0.001, len(ts))})
    return c.drop(index=list(faltan)).reset_index(drop=True)


POSITIVAS = ("open", "high", "low", "close", "volume", "trade_count", "vwap")


def alterar_despues(t: pd.DataFrame, corte, columnas, rng) -> pd.DataFrame:
    """Cambia los valores posteriores a corte. Precios y volúmenes siguen positivos y high/low siguen siendo extremos."""
    t = t.copy()
    despues = (t["timestamp"] > corte).to_numpy()
    n = int(despues.sum())
    for c in columnas:
        if c in POSITIVAS:
            t.loc[despues, c] = t.loc[despues, c] * rng.uniform(0.5, 1.5, n)
        else:
            t.loc[despues, c] = t.loc[despues, c] * rng.uniform(0.5, 1.5, n) + rng.normal(0, 1, n)
    if "high" in columnas:
        extremos = t.loc[despues, ["open", "close", "high", "low"]]
        t.loc[despues, "high"] = extremos.max(axis=1) * 1.001
        t.loc[despues, "low"] = extremos.min(axis=1) * 0.999
    return t


def test_las_caracteristicas_de_t_no_cambian_si_se_altera_el_futuro():
    cal = calendario_sintetico()
    t = accion_sintetica(0, cal)
    otros = {"SPY": contexto_sintetico(1, cal, faltan=(100,)), "AMZN": contexto_sintetico(2, cal)}
    antes = caracteristicas(t, cal, otros)
    rng = np.random.default_rng(9)
    for k in (650, 700, 731):
        corte = t["timestamp"].iloc[k]
        numericas = [c for c in t.columns if c not in ("timestamp", "sesion", "minuto")]
        t2 = alterar_despues(t, corte, numericas, rng)
        otros2 = {n: alterar_despues(d, corte, ["retorno"], rng) for n, d in otros.items()}
        despues = caracteristicas(t2, cal, otros2)
        hasta = t["timestamp"] <= corte
        pd.testing.assert_frame_equal(antes[hasta], despues[hasta])
        # y el futuro sí cambió, para que la prueba no pase en vacío
        assert not antes[~hasta].equals(despues[~hasta])


def test_contexto_sin_relleno():
    cal = calendario_sintetico()
    grilla = grilla_minutos(cal, cal["fecha"].iloc[0], cal["fecha"].iloc[-1])
    falta = 100
    f = contexto_activo(contexto_sintetico(1, cal, faltan=(falta,)), grilla, "SPY")
    assert np.isnan(f["SPY_r0"].iloc[falta])
    assert np.isnan(f["SPY_r1"].iloc[falta + 1])
    assert f["SPY_s5"].iloc[falta:falta + 5].isna().all()
    assert np.isfinite(f["SPY_s5"].iloc[falta + 5])
    assert f["SPY_s15"].iloc[falta:falta + 15].isna().all()
    assert np.isfinite(f["SPY_s15"].iloc[falta + 15])


def test_contexto_alinea_por_marca_de_tiempo():
    cal = calendario_sintetico()
    t = accion_sintetica(0, cal)
    spy = contexto_sintetico(1, cal)
    c = caracteristicas(t, cal, {"SPY": spy})
    np.testing.assert_allclose(c["SPY_r0"].to_numpy(), spy["retorno"].to_numpy())
    np.testing.assert_allclose(c["SPY_s5"].iloc[10], spy["retorno"].iloc[6:11].sum())


def test_conjuntos():
    c = conjuntos(["AMZN"])
    assert len(F0) == 14 and len(F1_EXTRA) == 19
    assert c["F3"] == (*c["F1"], *c["F2"][len(F0):])
    assert c["VOLHORA"] == ("g_varianza", "minuto")
    assert len(c["F2"]) == 14 + 4 * 4


def test_estandarizacion_solo_con_entrenamiento():
    cal = calendario_sintetico()
    crudas = caracteristicas(accion_sintetica(0, cal), cal, {}).dropna()
    entrenamiento = np.zeros(len(crudas), dtype=bool)
    entrenamiento[: len(crudas) // 2] = True
    stats = estadisticos(crudas, entrenamiento)
    otras = crudas.copy()
    otras[~entrenamiento] = otras[~entrenamiento] * 1000 + 7
    assert stats.equals(estadisticos(otras, entrenamiento))
    z = estandarizar(crudas, stats)
    assert z[entrenamiento].mean().abs().max() < 1e-9
    assert z.abs().max().max() <= 10


def test_variable_sin_variacion_se_detiene():
    crudas = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        estadisticos(crudas, np.array([True, True, False]))
