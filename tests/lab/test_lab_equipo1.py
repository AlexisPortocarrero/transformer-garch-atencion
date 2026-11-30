"""Pruebas del equipo 1: casos a mano de cada función, causalidad, NaN y costo de cada variante."""

import time

import numpy as np
import pandas as pd
import pytest

from src.lab.datos import BASE_Z, calcular_entradas, cargar_tabla, filas_por_tramo
from src.lab.variante import catalogo
from src.lab.variantes import equipo1
from src.lab.variantes.equipo1 import entradas as e

VARIANTES = equipo1.VARIANTES
CON_ENTRADAS = [v for v in VARIANTES if v.entradas is not None]


def tabla_mano(**columnas) -> pd.DataFrame:
    """Tabla pequeña con las columnas que piden las funciones. Lo no dado se rellena con valores fijos."""
    n = len(next(iter(columnas.values())))
    defecto = {
        "sesion": ["2024-01-02"] * n,
        "tramo": ["entrenamiento"] * n,
        "minuto": list(range(n)),
        "retorno": [0.0] * n,
        "rango": [0.01] * n,
        "close": [100.0] * n,
        "vwap": [100.0] * n,
        "volume": [1000.0] * n,
        "trade_count": [10.0] * n,
    }
    defecto.update(columnas)
    tabla = pd.DataFrame(defecto)
    tabla["log_volumen"] = np.log(tabla["volume"])
    for columna in BASE_Z:
        tabla[columna] = 0.0
    return tabla


# Casos a mano


def test_posicion_en_sesion():
    sesion = np.array(["a", "a", "a", "b", "b", "c"])
    np.testing.assert_array_equal(e.posicion_en_sesion(sesion), [0, 1, 2, 0, 1, 0])


def test_suma_en_sesion_corta_en_el_inicio_de_sesion():
    valores = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0])
    posicion = np.array([0, 1, 2, 3, 0, 1, 2])
    np.testing.assert_allclose(e.suma_en_sesion(valores, posicion, 2), [1, 3, 5, 7, 10, 30, 50])
    np.testing.assert_allclose(e.suma_en_sesion(valores, posicion, 100), [1, 3, 6, 10, 10, 30, 60])


def test_retorno_en_sesion_no_cruza_sesion_y_respeta_el_hueco():
    tabla = tabla_mano(
        sesion=["d1"] * 4 + ["d2"] * 3,
        retorno=[0.01, 0.02, np.nan, 0.03, 0.05, -0.01, 0.02],
        minuto=[0, 1, 3, 4, 0, 1, 2],
    )
    r3 = e.retorno_en_sesion(tabla, 3)
    np.testing.assert_allclose(r3, [0.01, 0.03, np.nan, 0.05, 0.05, 0.04, 0.06])
    np.testing.assert_allclose(e.retorno_desde_apertura(tabla), [0.01, 0.03, np.nan, 0.06, 0.05, 0.04, 0.06])


def test_volatilidad_realizada_a_mano():
    tabla = tabla_mano(sesion=["d1", "d1", "d1", "d2"], retorno=[0.01, -0.02, 0.03, 0.04])
    piso = 0.01 * np.mean([1e-4, 4e-4, 9e-4, 16e-4])
    esperado = 0.5 * np.log(np.array([1e-4, 2.5e-4, 6.5e-4, 16e-4]) + piso)
    np.testing.assert_allclose(e.volatilidad_realizada(tabla, 2), esperado)


def test_volatilidad_realizada_omite_el_hueco_y_lo_deja_vacio():
    tabla = tabla_mano(retorno=[0.01, np.nan, 0.03])
    piso = 0.01 * np.mean([1e-4, 9e-4])
    salida = e.volatilidad_realizada(tabla, 3)
    assert np.isnan(salida[1])
    np.testing.assert_allclose(salida[[0, 2]], 0.5 * np.log(np.array([1e-4, 5e-4]) + piso))


def test_volatilidad_ajustada_divide_por_el_perfil_de_entrenamiento():
    # Minuto 0 con r² medio 4e-4 en entrenamiento, minuto 1 con 1e-4.
    tabla = tabla_mano(
        sesion=["d1", "d1", "d2", "d2", "d3", "d3"],
        tramo=["entrenamiento"] * 4 + ["va"] * 2,
        minuto=[0, 1, 0, 1, 0, 1],
        retorno=[0.02, 0.01, -0.02, -0.01, 0.04, 0.0],
    )
    ajustado = np.array([1.0, 1.0, 1.0, 1.0, 4.0, 0.0])
    piso = 0.01 * ajustado[:4].mean()
    esperado = 0.5 * np.log(np.array([1.0, 1.0, 1.0, 1.0, 4.0, 2.0]) + piso)
    np.testing.assert_allclose(e.volatilidad_realizada(tabla, 2, ajuste_periodico=True), esperado)


def test_perfil_minuto_solo_usa_entrenamiento():
    tabla = tabla_mano(
        tramo=["entrenamiento", "entrenamiento", "va", "va"],
        minuto=[0, 0, 0, 1],
        volume=[100.0, 10000.0, 1e9, 5.0],
    )
    with pytest.raises(ValueError, match="sin observaciones"):
        e.volumen_relativo(tabla)
    tabla = tabla_mano(
        tramo=["entrenamiento", "entrenamiento", "va"],
        minuto=[0, 0, 0],
        volume=[100.0, 10000.0, 1e9],
    )
    np.testing.assert_allclose(e.volumen_relativo(tabla), np.log([100.0, 10000.0, 1e9]) - np.log(1000.0))


def test_operaciones_relativas_a_mano():
    tabla = tabla_mano(minuto=[0, 0], volume=[1000.0, 4000.0], trade_count=[10.0, 40.0])
    operaciones, tamano = e.operaciones_relativas(tabla)
    np.testing.assert_allclose(operaciones, [np.log(10) - np.log(20), np.log(40) - np.log(20)])
    np.testing.assert_allclose(tamano, [0.0, 0.0], atol=1e-12)


def test_distancia_vwap_acumula_solo_la_sesion():
    tabla = tabla_mano(
        sesion=["d1", "d1", "d2"],
        close=[101.0, 102.0, 50.0],
        vwap=[100.0, 104.0, 49.0],
        volume=[100.0, 300.0, 10.0],
    )
    barra, sesion = e.distancia_vwap(tabla)
    np.testing.assert_allclose(barra, np.log([101 / 100, 102 / 104, 50 / 49]))
    np.testing.assert_allclose(sesion, np.log([101 / 100, 102 / 103, 50 / 49]))


def test_normalizacion_usa_la_sesion_anterior():
    tabla = tabla_mano(sesion=["d1", "d1", "d2", "d2", "d3"], rango=[1.0, 3.0, 10.0, 20.0, 5.0])
    salida = e.normalizar_por_sesion_previa(tabla, "rango")
    desviacion_d1, desviacion_d2 = np.std([1.0, 3.0], ddof=1), np.std([10.0, 20.0], ddof=1)
    esperado = [np.nan, np.nan, (10 - 2) / desviacion_d1, (20 - 2) / desviacion_d1, (5 - 15) / desviacion_d2]
    np.testing.assert_allclose(salida, esperado)


def test_base_por_sesion_conserva_minuto_z():
    tabla = tabla_mano(
        sesion=["d1", "d1", "d2"], retorno=[0.01, 0.03, 0.0], rango=[0.01, 0.02, 0.03], volume=[100.0, 200.0, 300.0]
    )
    tabla["minuto_z"] = [-1.0, 0.0, 1.0]
    salida = e.base_por_sesion(tabla)
    assert list(salida.columns) == ["retorno_ses", "rango_ses", "log_volumen_ses", "minuto_z"]
    np.testing.assert_array_equal(salida["minuto_z"], [-1.0, 0.0, 1.0])


# Catálogo


def test_catalogo_del_equipo1():
    nombres = [v.nombre for v in VARIANTES]
    assert len(nombres) == len(set(nombres))
    assert all(n.startswith("e1_") for n in nombres)
    assert all(v.equipo == 1 and v.compite and v.solo_version is None for v in VARIANTES)
    assert len(equipo1.PRIORITARIAS) == 12 and len(equipo1.EXTRAS) <= 12
    assert all(v.descripcion.startswith("[extra]") for v in equipo1.EXTRAS)
    assert not any(v.descripcion.startswith("[extra]") for v in equipo1.PRIORITARIAS)
    assert sum(v.longitud == 240 for v in equipo1.PRIORITARIAS) == 1
    assert sum(v.longitud == 240 for v in VARIANTES) <= 2
    assert {v.longitud for v in VARIANTES} == {60, 120, 240}
    assert set(catalogo(("equipo1",))) == set(nombres)


# Datos reales de META


@pytest.fixture(scope="module")
def meta():
    tabla = cargar_tabla("META")
    tramo = tabla["tramo"].to_numpy()
    inicio_va = int(np.flatnonzero(tramo == "va")[0])
    # Corte a media sesión, dentro de V-a.
    corte = tabla["timestamp"].iloc[inicio_va + 20_000 + 150]
    return tabla, tabla[tabla["timestamp"] < corte].copy()


@pytest.mark.parametrize("variante", CON_ENTRADAS, ids=lambda v: v.nombre)
def test_invariancia_de_prefijo(meta, variante):
    completa, truncada = meta
    assert (truncada["tramo"] == "va").any() and not (truncada["tramo"] == "vb").any()
    x_completa = calcular_entradas(completa, variante.entradas)
    x_truncada = calcular_entradas(truncada, variante.entradas)
    assert list(x_completa.columns) == list(x_truncada.columns)
    np.testing.assert_array_equal(x_truncada.to_numpy(), x_completa.iloc[: len(truncada)].to_numpy())


@pytest.mark.parametrize("variante", VARIANTES, ids=lambda v: v.nombre)
def test_sin_nan_en_validacion_y_nan_solo_donde_se_permite(meta, variante):
    tabla, _ = meta
    inicio = time.perf_counter()
    x = calcular_entradas(tabla, variante.entradas)
    assert time.perf_counter() - inicio < 10
    vacias = x.isna().any(axis=1).to_numpy()
    tramo = tabla["tramo"].to_numpy()
    inicio_va = int(np.flatnonzero(tramo == "va")[0])
    assert not vacias[inicio_va - 239:].any()
    primera_sesion = (tabla["sesion"] == tabla["sesion"].iloc[0]).to_numpy()
    assert not (vacias & ~tabla["retorno"].isna().to_numpy() & ~primera_sesion).any()
    assert np.isfinite(x.to_numpy()[~vacias]).all()
    filas = filas_por_tramo(tabla, x, variante.longitud)  # se detiene si una ventana de V-a o V-b tiene NaN
    referencia = filas_por_tramo(tabla, calcular_entradas(tabla), 60)
    for (tramo_lab, h), f in filas.items():
        if tramo_lab == "entrenamiento":
            assert set(f) <= set(referencia[(tramo_lab, h)]) and len(f) > 0.99 * len(referencia[(tramo_lab, h)])
        else:
            np.testing.assert_array_equal(f, referencia[(tramo_lab, h)])


@pytest.mark.parametrize("variante", CON_ENTRADAS, ids=lambda v: v.nombre)
def test_alterar_validacion_no_cambia_entrenamiento(meta, variante):
    """Los estadísticos globales salen solo de entrenamiento. Cambiar V-a y V-b no mueve las filas de entrenamiento."""
    tabla, _ = meta
    alterada = tabla.copy()
    fuera = (alterada["tramo"] != "entrenamiento").to_numpy()
    for columna in ("open", "high", "low", "close", "vwap", "retorno", "rango"):
        alterada.loc[fuera, columna] = alterada.loc[fuera, columna] * 1.5
    alterada.loc[fuera, "volume"] = alterada.loc[fuera, "volume"] * 7
    alterada.loc[fuera, "trade_count"] = alterada.loc[fuera, "trade_count"] * 3
    alterada.loc[fuera, "log_volumen"] = np.log(alterada.loc[fuera, "volume"])
    original = calcular_entradas(tabla, variante.entradas).to_numpy()
    cambiada = calcular_entradas(alterada, variante.entradas).to_numpy()
    np.testing.assert_array_equal(cambiada[~fuera], original[~fuera])
