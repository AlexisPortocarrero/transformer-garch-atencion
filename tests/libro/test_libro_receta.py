"""Pruebas de la receta del libro con datos construidos a mano. No leen datos reales."""

import math

import numpy as np
import pandas as pd
import pytest

from src.libro import caracteristicas as ca
from src.libro import etiquetas as et
from src.libro import metricas as me
from src.libro import muestreo as mu
from src.libro import modelo as mo


# ---------------------------------------------------------------- muestreo

def test_barras_dolar_reinicia_en_apertura():
    valor = np.array([4, 4, 4, 1, 1, 4, 4], dtype=float)
    sesion = np.array(["a", "a", "a", "a", "b", "b", "b"])
    ev = mu.barras_dolar(valor, sesion, 8.0)
    # sesión a: acumula 4, 8 -> evento en 1; luego 4, 5 sin evento. sesión b reinicia: 1, 5, 9 -> evento en 6
    assert ev.tolist() == [False, True, False, False, False, False, True]


def test_tamano_dolar_usa_solo_entrenamiento():
    valor = np.array([39.0, 39.0, 1e9])
    sesion = np.array(["a", "b", "c"])
    ent = np.array([True, True, False])
    assert mu.tamano_dolar(valor, sesion, ent) == pytest.approx(1.0)


def test_cusum_simetrico_y_signo():
    r = np.array([0.4, 0.4, 0.4, -0.5, -0.6, 0.1])
    sigma = np.ones(6)
    sesion = np.array(["a"] * 6)
    ev, signo = mu.cusum(r, sigma, sesion, 1.0)
    # S+ 0.4, 0.8, 1.2 -> evento + en 2 y reinicio; S- -0.5, -1.1 -> evento - en 4
    assert ev.tolist() == [False, False, True, False, True, False]
    assert signo.tolist() == [0, 0, 1, 0, -1, 0]


def test_cusum_se_reinicia_en_sesion():
    r = np.array([0.6, 0.6, 0.6])
    ev, _ = mu.cusum(r, np.ones(3), np.array(["a", "b", "b"]), 1.0)
    assert ev.tolist() == [False, False, True]


def test_cusum_causal():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1, 500)
    sesion = np.repeat(np.arange(5), 100).astype(str)
    completo, _ = mu.cusum(r, np.ones(500), sesion, 2.0)
    corto, _ = mu.cusum(r[:300], np.ones(300), sesion[:300], 2.0)
    assert np.array_equal(completo[:300], corto)


def test_elegir_c_tasa_cercana_a_un_decimo():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 1, 20_000)
    sesion = np.repeat(np.arange(50), 400).astype(str)
    ent = np.ones(20_000, dtype=bool)
    c = mu.elegir_c(r, np.ones(20_000), sesion, ent)
    tasa = mu.cusum(r, np.ones(20_000), sesion, c)[0].mean()
    assert abs(tasa - 0.1) < 0.03


# ---------------------------------------------------------------- etiquetas

def test_triple_barrera_toque_superior_inferior_y_vertical():
    close = np.exp(np.array([0.0, 0.01, 0.03, 0.0, -0.03, 0.0, 0.0, 0.005, 0.004, 0.0]))
    sigma = np.full(10, 0.02 / math.sqrt(2))  # b = 1·σ·√2 = 0.02
    retorno, minutos, tipo = et.triple_barrera(close, np.array([0, 3, 6]), sigma, 2, 1)
    assert tipo.tolist() == [1, -1, 0]
    assert minutos.tolist() == [2, 1, 2]
    assert retorno == pytest.approx([0.03, -0.03, 0.004])


def test_meta_etiqueta_descuenta_costo():
    assert et.meta_etiqueta(np.array([0.0004, 0.0006, -0.01])).tolist() == [0, 1, 0]


def test_precision_implicita_valor_esperado_nulo():
    neto = np.array([0.003, 0.003, -0.002, -0.002, -0.002])
    y = np.array([1, 1, 0, 0, 0])
    p = et.precision_implicita(neto, y)
    assert p * 0.003 + (1 - p) * (-0.002) == pytest.approx(0.0)


def test_triple_barrera_exige_h_minutos():
    with pytest.raises(IndexError):
        et.triple_barrera(np.ones(5), np.array([3]), np.ones(5), 2, 1)


# ---------------------------------------------------------------- características

def _tabla(n=1500, semilla=0):
    rng = np.random.default_rng(semilla)
    r = rng.normal(0, 0.001, n)
    close = 100 * np.exp(np.cumsum(r))
    sesion = np.repeat(np.arange(n // 300), 300).astype(str)
    t = pd.DataFrame({
        "retorno": r, "close": close, "open": close * np.exp(-r), "volume": rng.integers(100, 1000, n).astype(float),
        "vwap": close, "sesion": sesion,
        "retorno_z": r / 0.001, "rango_z": rng.normal(size=n), "log_volumen_z": rng.normal(size=n),
        "minuto_z": rng.normal(size=n), "g_varianza": rng.normal(size=n),
    })
    return t


def test_pesos_ffd_d1_es_diferencia():
    assert ca.pesos_ffd(1.0).tolist() == [1.0, -1.0]
    assert ca.pesos_ffd(0.0).tolist() == [1.0]


def test_ffd_coincide_con_suma_ponderada():
    x = np.arange(20, dtype=float) ** 1.5
    w = ca.pesos_ffd(0.4, 1e-2)
    y = ca.ffd(x, 0.4, 1e-2)
    t = 15
    assert y[t] == pytest.approx(sum(w[k] * x[t - k] for k in range(len(w))))
    assert np.isnan(y[len(w) - 2])


def test_adf_distingue_paseo_aleatorio_de_ruido():
    rng = np.random.default_rng(2)
    e = rng.normal(size=3000)
    assert ca.estadistico_adf(e) < ca.CRITICO_ADF_5
    assert ca.estadistico_adf(np.cumsum(e)) > ca.CRITICO_ADF_5


def test_entropia_plugin_casos_extremos():
    r = np.ones(100)
    assert ca.entropia_plugin(r, 10)[50] == pytest.approx(0.0)
    alterna = np.where(np.arange(100) % 2 == 0, 1.0, -1.0)
    assert ca.entropia_plugin(alterna, 11)[50] == pytest.approx(1.0)  # palabras 10 y 01 en partes iguales


def test_pendiente_sin_constante():
    x = np.arange(1, 11, dtype=float)
    y = 3 * x
    assert ca.pendiente_sin_constante(y, x, 5)[9] == pytest.approx(3.0)


@pytest.mark.parametrize("corte", [400, 777, 1200])
def test_caracteristicas_libro_causales(corte):
    t = _tabla()
    completas = ca.crudas(t, 0.4)
    truncadas = ca.crudas(t.iloc[:corte].copy(), 0.4)
    a = completas.iloc[:corte].to_numpy()
    b = truncadas.to_numpy()
    assert np.allclose(a, b, equal_nan=True)


def test_elegir_d_usa_solo_las_filas_dadas():
    t = _tabla(3000)
    L = ca.log_precio(t).to_numpy()
    ultimos = ca.ultimo_de_sesion(t, np.ones(3000, dtype=bool))
    d, adf = ca.elegir_d(L, np.arange(500, 3000, 5))
    assert d in ca.GRILLA_D and len(adf) == len(ca.GRILLA_D)
    assert len(ultimos) == 10


# ---------------------------------------------------------------- pesos y validación cruzada

def test_unicidad_a_mano():
    # operación 0 abre en filas 1-2, operación 1 en filas 2-3. c = [0, 1, 2, 1]
    u = mo.unicidad(np.array([0, 1]), np.array([2, 3]), 5)
    assert u == pytest.approx([(1 + 0.5) / 2, (0.5 + 1) / 2])


def test_unicidad_sin_solapamiento_vale_uno():
    assert mo.unicidad(np.array([0, 5]), np.array([3, 8]), 10) == pytest.approx([1.0, 1.0])


def test_pliegues_purga_y_embargo():
    # 30 sesiones de 10 filas, una operación por fila que dura 3 filas y puede cruzar sesión
    inicio = np.arange(300)
    salida = inicio + 3
    sesion_idx = inicio // 10
    pl = mo.pliegues_purgados(sesion_idx, inicio, salida, 30, pliegues=3, embargo=2)
    entrena, prueba = pl[0]
    assert set(sesion_idx[prueba]) == set(range(10))
    # embargo: sesiones 10 y 11 fuera del entrenamiento
    assert not np.isin(sesion_idx[entrena], [10, 11]).any()
    # purga: ninguna operación de entrenamiento se solapa con la prueba
    assert (inicio[entrena] > salida[prueba].max()).all()
    entrena1, prueba1 = pl[1]
    assert (salida[entrena1] < inicio[prueba1].min()).sum() + (inicio[entrena1] > salida[prueba1].max()).sum() == len(entrena1)


def test_seleccionar_devuelve_modelo_ajustado():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 3))
    y = (X[:, 0] + rng.normal(size=600) > 0).astype(int)
    w = np.ones(600)
    pl = mo.pliegues_purgados(np.arange(600) // 20, np.arange(600), np.arange(600) + 1, 30)
    a = mo.seleccionar("LR", X, y, w, pl)
    assert a.ensayos == 2 and len(a.perdidas_cv) == 2
    assert a.modelo.predict_proba(X).shape == (600, 2)


# ---------------------------------------------------------------- métricas

def test_psr_y_dsr():
    rng = np.random.default_rng(4)
    bueno = rng.normal(0.01, 0.01, 112)
    assert me.psr(bueno) > 0.95
    assert me.psr(-bueno) < 0.05
    assert me.sr_deflactado_ref(0.01, 1000) > me.sr_deflactado_ref(0.01, 10) > 0


def test_resumen_opera_solo_sobre_p_estrella():
    y = np.array([1, 0, 1, 0])
    prob = np.array([0.9, 0.2, 0.6, 0.55])
    ret = np.array([0.002, -0.001, 0.003, -0.002])
    ses = np.array(["a", "a", "b", "b"])
    r = me.resumen(y, prob, ret, ses, np.array(["a", "b"]), 10, np.zeros(2), 0.5, 0.5)
    assert r["operaciones"] == 3
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["retorno_medio_neto"] == pytest.approx(np.mean([0.002, 0.003, -0.002]) - 0.0005)


def test_sin_operaciones_sharpe_cero():
    # desviación 2 del preregistro: sin operaciones el exceso es solo la tasa libre y el Sharpe debe valer 0
    y = np.array([1, 0])
    r = me.resumen(y, np.array([0.1, 0.2]), np.array([0.01, -0.01]), np.array(["a", "b"]), np.array(["a", "b", "c"]),
                   10, np.array([1e-4, 1.1e-4, 1.2e-4]), 0.5, 0.5)
    assert r["operaciones"] == 0 and r["sr_sesion"] == 0.0 and np.isnan(r["psr0"])
