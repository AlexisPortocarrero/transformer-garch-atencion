"""Etiquetas de la prueba de información con series construidas a mano (preregistro, sección 3)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.info.etiquetas import camino, etiquetar, muestreo, primera_barrera, sigma_minuto


def sesion(fecha: str, cierres: list[float], inicio: str = "09:30", saltar: tuple[int, ...] = (), varianza: float = 1.0):
    """Barras de un minuto de una sesión. saltar quita esos índices (minutos ausentes)."""
    ts = pd.date_range(f"{fecha} {inicio}", periods=len(cierres), freq="1min", tz="America/New_York")
    tabla = pd.DataFrame({"timestamp": ts, "close": cierres, "sesion": fecha, "varianza_garch": varianza})
    tabla["minuto"] = np.arange(len(cierres))
    return tabla.drop(index=list(saltar)).reset_index(drop=True)


def precios(retornos_log: list[float], inicial: float = 100.0) -> list[float]:
    """Cierres cuyos ln(C_j/C_0) son exactamente los dados (C_0 primero)."""
    return [inicial] + [inicial * math.exp(r) for r in retornos_log]


def test_camino_es_log_retorno_desde_t():
    t = sesion("2024-01-02", [100, 101, 99, 102])
    r = camino(t, 2)
    assert r[0, 0] == pytest.approx(math.log(101 / 100))
    assert r[0, 1] == pytest.approx(math.log(99 / 100))
    assert r[1, 1] == pytest.approx(math.log(102 / 101))


def test_e0_e1_umbral_estricto():
    h = 1
    # retorno exactamente igual al umbral no supera, apenas por encima sí
    t = sesion("2024-01-02", [100.0, 100.0 * math.exp(0.0005), 100.0 * math.exp(0.0005) * math.exp(0.00051), 1.0])
    e = etiquetar(t, h)
    assert e["E0"].iloc[0] == 0.0
    assert e["E0"].iloc[1] == 1.0
    assert e["E1"].iloc[1] == 0.0
    t2 = sesion("2024-01-02", precios([0.0021]))
    assert etiquetar(t2, 1)["E1"].iloc[0] == 1.0


def test_e2_descarta_zona_intermedia():
    for r, esperado in [(0.0006, 1.0), (-0.0006, 0.0), (0.0003, np.nan), (-0.0005, np.nan), (0.0005, np.nan)]:
        t = sesion("2024-01-02", precios([r]))
        valor = etiquetar(t, 1)["E2"].iloc[0]
        if np.isnan(esperado):
            assert np.isnan(valor), r
        else:
            assert valor == esperado, r


def test_e3_primera_barrera():
    # varianza en puntos básicos al cuadrado, sigma = sqrt(1e4)/1e4 = 0.01, h = 4, b = k*0.01*2
    var = 1e4
    h = 4
    sube_primero = sesion("2024-01-02", precios([0.005, 0.021, -0.03, 0.0]), varianza=var)
    baja_primero = sesion("2024-01-02", precios([-0.021, 0.03, 0.0, 0.0]), varianza=var)
    ninguna = sesion("2024-01-02", precios([0.01, -0.01, 0.019, -0.019]), varianza=var)
    k2_abajo = sesion("2024-01-02", precios([0.03, -0.041, 0.05, 0.0]), varianza=var)
    assert etiquetar(sube_primero, h)["E3k1"].iloc[0] == 1.0
    assert etiquetar(baja_primero, h)["E3k1"].iloc[0] == 0.0
    assert np.isnan(etiquetar(ninguna, h)["E3k1"].iloc[0])
    # con k = 2 la barrera es 0,04: las dos primeras series no la tocan y la cuarta toca abajo primero
    assert np.isnan(etiquetar(sube_primero, h)["E3k2"].iloc[0])
    assert np.isnan(etiquetar(baja_primero, h)["E3k2"].iloc[0])
    assert etiquetar(k2_abajo, h)["E3k2"].iloc[0] == 0.0
    assert etiquetar(k2_abajo, h)["E3k1"].iloc[0] == 1.0
    # tocar exactamente la barrera cuenta, en las dos direcciones
    assert primera_barrera(np.array([[0.0, 0.02]]), np.array([0.02]))[0] == 1.0
    assert primera_barrera(np.array([[0.0, -0.02]]), np.array([0.02]))[0] == 0.0
    assert np.isnan(primera_barrera(np.array([[0.0, 0.01]]), np.array([np.nan]))[0])


def test_sigma_deshace_el_factor():
    t = sesion("2024-01-02", [100, 101], varianza=4.0)
    assert sigma_minuto(t)[0] == pytest.approx(2.0 / 10_000)


def test_no_cruza_el_cierre():
    a = sesion("2024-01-02", [100, 101, 102, 103, 104])
    b = sesion("2024-01-03", [200, 201, 202, 203, 204])
    t = pd.concat([a, b], ignore_index=True)
    e = etiquetar(t, 2)
    # las últimas 2 barras de cada sesión no tienen t+2 en la misma sesión
    for fila in (3, 4, 8, 9):
        assert e.iloc[fila].isna().all(), fila
    for fila in (0, 1, 2, 5, 6, 7):
        assert np.isfinite(e["E0"].iloc[fila]), fila


def test_minuto_ausente_descarta():
    # falta el minuto de índice 2: las muestras cuyo camino lo cruza se descartan
    t = sesion("2024-01-02", [100, 101, 102, 103, 104, 105], saltar=(2,))
    e = etiquetar(t, 2)
    # fila 0 (09:30) necesita 09:31 y 09:32, que falta
    assert e.iloc[0].isna().all()
    # fila 1 (09:31) necesita 09:32 y 09:33
    assert e.iloc[1].isna().all()
    # fila 2 (09:33) usa 09:34 y 09:35, completas
    assert np.isfinite(e["E0"].iloc[2])
    assert e["retorno_h"].iloc[2] == pytest.approx(math.log(105 / 103))


def test_muestreo_sin_solapamiento():
    t = sesion("2024-01-02", list(range(100, 160)))
    m = muestreo(t, 20, "noslap")
    assert list(np.flatnonzero(m)) == [0, 20, 40]
    assert muestreo(t, 20, "min").all()


def test_e0_coincide_con_la_tesis_en_un_caso():
    # E0 es la etiqueta de la primera iteración, ln(C_{t+h}/C_t) > 0,0005
    t = sesion("2024-01-02", precios([0.0001, 0.0004, 0.0007]))
    e = etiquetar(t, 3)
    assert e["E0"].iloc[0] == 1.0
    assert e["retorno_h"].iloc[0] == pytest.approx(0.0007)
