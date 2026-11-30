"""Pruebas del diagnóstico del equipo 0. Datos sintéticos pequeños, solo CPU, sin datos de mercado."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.etiquetas import COSTO, etiquetar
from src.lab import diagnostico as d
from src.lab.cola import recortar_entrenamiento
from src.lab.datos import DatosAccion
from src.lab.variante import buscar, catalogo
from src.lab.variantes.equipo0 import VARIANTES
from src.train.bucle import calcular_auc


def senal_lineal(n=4000, columnas=6, semilla=0):
    rng = np.random.default_rng(semilla)
    x = rng.normal(size=(n, columnas))
    p = 1 / (1 + np.exp(-(1.5 * x[:, 0] - x[:, 1])))
    return x, (rng.random(n) < p).astype(float)


def test_auc_y_perdida_coinciden_con_las_de_la_primera_iteracion():
    rng = np.random.default_rng(1)
    puntaje = rng.integers(0, 5, 500).astype(float)  # con empates
    y = (rng.random(500) < 0.4).astype(float)
    assert d.auc(puntaje, y) == pytest.approx(calcular_auc(torch.tensor(puntaje), torch.tensor(y)), abs=1e-12)
    logits = rng.normal(size=500) * 3
    esperado = torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(logits), torch.tensor(y)).item()
    assert d.perdida_logistica(logits, y) == pytest.approx(esperado, abs=1e-12)


def test_logistica_aprende_una_senal_sintetica():
    x, y = senal_lineal()
    filas = d.logistica(x[:3000], y[:3000], x[3000:], y[3000:], grilla=(1e-4, 1e-2))
    elegida = next(f for f in filas if f["elegida"])
    assert elegida["auc_va"] > 0.8
    constante = d.perdida_logistica(np.full(1000, d.logit(y[:3000].mean())), y[3000:])
    assert elegida["perdida_va"] < constante - 0.05


def test_logistica_con_etiquetas_barajadas_no_aprende():
    # Sin señal en las entradas, el AUC queda cerca de 0,5
    rng = np.random.default_rng(6)
    x = rng.normal(size=(20000, 6))
    y = (rng.random(20000) < 0.4).astype(float)
    filas = d.logistica(x[:15000], rng.permutation(y[:15000]), x[15000:], y[15000:], grilla=(1e-2,))
    assert abs(filas[0]["auc_va"] - 0.5) < 0.03
    # Con señal, barajar no deja que la pérdida en V-a mejore a la constante. El AUC puede alejarse de
    # 0,5 en cualquier sentido, porque una dirección al azar también ordena según entradas predictivas.
    x, y = senal_lineal(n=20000)
    filas = d.logistica(x[:15000], np.random.default_rng(12345).permutation(y[:15000]), x[15000:], y[15000:],
                        grilla=(1e-2,))
    constante = d.perdida_logistica(np.full(5000, d.logit(y[:15000].mean())), y[15000:])
    assert filas[0]["perdida_va"] > constante - 1e-3


def test_boosting_baja_la_perdida_con_una_senal_no_lineal():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(6000, 4))
    y = (rng.random(6000) < np.where((x[:, 0] > 0) & (x[:, 1] > 0), 0.8, 0.25)).astype(float)
    b_tr, b_va = d.cuantizar(x[:4000], x[4000:], cortes=16)
    assert b_tr.dtype == np.uint8 and b_tr.flags.f_contiguous
    r = d.boosting(b_tr, y[:4000], b_va, y[4000:], profundidad=2, tasa=0.1, max_arboles=200, paciencia=20, cortes=16)
    assert r["curva_va"][0] == pytest.approx(d.perdida_logistica(np.full(2000, d.logit(y[:4000].mean())), y[4000:]))
    assert r["arboles"] > 0
    assert r["perdida_va"] < r["curva_va"][0] - 0.05
    assert r["auc_va"] > 0.7


def test_arbol_predice_lo_mismo_que_su_construccion():
    rng = np.random.default_rng(3)
    b = np.asfortranarray(rng.integers(0, 8, size=(500, 3)).astype(np.uint8))
    gradiente = rng.normal(size=500)
    arbol, nodo = d.construir_arbol(b, gradiente, np.full(500, 0.25), 3, 8, 1.0, 1.0)
    assert np.array_equal(arbol.nodo_de(b), nodo)


def test_ventana_termina_en_t_como_en_datosaccion():
    filas = np.array([59, 100, 250])
    indices = d.indices_ventana(filas)
    assert indices.shape == (3, 60)
    assert (indices[:, -1] == filas).all() and (indices[:, 0] == filas - 59).all()
    datos = DatosAccion("X", 60, torch.zeros(300, 4), torch.arange(300.0), {}, {})
    _, g = datos.ventanas(torch.tensor(filas))
    assert np.array_equal(g.numpy().astype(int), indices)


def test_resumenes_solo_miran_la_ventana_hasta_t():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 4)).astype(np.float32)
    g = rng.normal(size=200).astype(np.float32)
    filas = np.array([80, 120])
    antes = d.resumenes(x, g, filas, con_g=True)
    x[121:] += 100  # el futuro de la fila 120 no puede cambiar sus resúmenes
    g[121:] += 100
    x[:61] -= 100  # ni lo anterior a su ventana
    despues = d.resumenes(x, g, filas, con_g=True)
    pd.testing.assert_series_equal(antes.iloc[1], despues.iloc[1])
    assert antes.loc[1, "retorno_1"] == pytest.approx(x[120, 0])
    assert antes.loc[1, "retorno_5"] == pytest.approx(x[116:121, 0].sum(), rel=1e-6)


def tabla_sintetica():
    """Dos sesiones de entrenamiento y una de V-a de 100 minutos, con etiquetas calculadas como la tesis."""
    partes = []
    rng = np.random.default_rng(5)
    for k, (fecha, tramo) in enumerate((("2024-01-02", "entrenamiento"), ("2024-01-03", "entrenamiento"),
                                        ("2024-01-04", "va"))):
        ts = pd.date_range(f"{fecha} 09:30", periods=100, freq="min", tz="America/New_York")
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, 100)))
        partes.append(pd.DataFrame({"timestamp": ts, "sesion": fecha, "tramo": tramo, "close": close,
                                    "minuto": np.arange(100), "grilla": k * 100 + np.arange(100)}))
    tabla = etiquetar(pd.concat(partes, ignore_index=True))
    tabla["retorno"] = np.log(tabla["close"] / tabla["close"].shift())
    tabla.loc[tabla["minuto"] == 0, "retorno"] = 0.0
    return tabla


def datos_sinteticos(tabla):
    def filas_de(tramo):
        f = np.flatnonzero((tabla["tramo"] == tramo).to_numpy() & tabla["etiqueta_h20"].notna().to_numpy())
        return f[f >= 59]

    return {"simbolo": "X", "tabla": tabla,
            **{t: {"filas": filas_de(t), "y": tabla["etiqueta_h20"].to_numpy(dtype=float, na_value=np.nan)[filas_de(t)]}
               for t in ("entrenamiento", "va")}}


def test_controles_de_alineacion_pasan_y_detectan_una_etiqueta_corrida():
    tabla = tabla_sintetica()
    datos = datos_sinteticos(tabla)
    controles = d.controles_alineacion(datos).set_index("control")
    assert controles.cumple_todo.all()
    # las etiquetas no cruzan el cierre: la última fila etiquetada de cada sesión es el minuto 79
    assert tabla.groupby("sesion").apply(lambda s: s.loc[s.etiqueta_h20.notna(), "minuto"].max()).eq(79).all()
    # una etiqueta desplazada una barra (la de t+21) tiene que fallar el control
    corrida = dict(datos)
    y = tabla["etiqueta_h20"].shift(-1).to_numpy(dtype=float, na_value=np.nan)
    corrida["entrenamiento"] = {"filas": datos["entrenamiento"]["filas"], "y": y[datos["entrenamiento"]["filas"]]}
    malos = d.controles_alineacion(corrida).set_index("control")
    assert not malos.loc["etiqueta_igual_ln_cierres", "cumple_todo"]
    calculada = np.log(tabla["close"].shift(-20) / tabla["close"]) > COSTO
    filas = datos["va"]["filas"]
    assert np.array_equal(calculada.to_numpy()[filas].astype(float), datos["va"]["y"])


def test_variantes_del_equipo_0():
    nombres = [v.nombre for v in VARIANTES]
    assert set(nombres) == {"d0_frac25", "d0_frac50", "d0_sobreajuste", "d0_barajadas"}
    assert all(v.equipo == 0 and not v.compite and v.solo_version is None for v in VARIANTES)
    assert set(catalogo(("equipo0",))) == set(nombres)
    assert all(buscar(n).nombre == n for n in nombres)
    s = buscar("d0_sobreajuste")
    assert (s.muestras_entrenamiento, s.tasa, s.dropout) == (2000, 1e-3, 0.0)


def test_las_variantes_del_equipo_0_solo_tocan_entrenamiento():
    n = 12000
    y = torch.tensor((np.arange(n) % 3 == 0).astype(np.float32))
    filas = {("entrenamiento", 20): torch.arange(59, 8000), ("va", 20): torch.arange(8000, 10000),
             ("vb", 20): torch.arange(10000, n)}
    datos = DatosAccion("X", 60, torch.zeros(n, 4), torch.zeros(n), {20: y}, filas)
    entrenamiento = filas[("entrenamiento", 20)]
    for nombre, esperado in (("d0_frac25", entrenamiento[-int(round(len(entrenamiento) * 0.25)):]),
                             ("d0_frac50", entrenamiento[-int(round(len(entrenamiento) * 0.5)):]),
                             ("d0_sobreajuste", entrenamiento[:2000]), ("d0_barajadas", entrenamiento)):
        r = recortar_entrenamiento(datos, buscar(nombre))
        assert torch.equal(r.filas[("entrenamiento", 20)], esperado)
        assert torch.equal(r.filas[("va", 20)], filas[("va", 20)]) and torch.equal(r.filas[("vb", 20)], filas[("vb", 20)])
        assert torch.equal(r.etiquetas[20][8000:], y[8000:])
    barajada = recortar_entrenamiento(datos, buscar("d0_barajadas")).etiquetas[20]
    assert barajada[entrenamiento].sum() == y[entrenamiento].sum()
    assert not torch.equal(barajada[entrenamiento], y[entrenamiento])


def test_volatilidad_alta_da_mas_etiquetas_1_con_umbral_fijo():
    # Retornos simétricos con σ variable. Con umbral fijo mayor que 0, P(r > c) sube con σ.
    rng = np.random.default_rng(7)
    n = 20000
    sigma = np.exp(rng.normal(-7, 0.5, n))
    futuro = rng.normal(0, 1, n) * sigma * 5
    y = (futuro > COSTO).astype(float)
    x = np.zeros((n, 4), dtype=np.float32)
    x[:, 1] = sigma / sigma.std()
    tabla = pd.DataFrame({"retorno": rng.normal(0, 1, n) * sigma})
    filas = np.arange(59, n)
    datos = {"simbolo": "X", "tabla": tabla, "x": x, "g": np.log(sigma ** 2).astype(np.float32),
             "entrenamiento": {"filas": filas[: len(filas) // 2], "y": y[filas[: len(filas) // 2]]},
             "va": {"filas": filas[len(filas) // 2:], "y": y[filas[len(filas) // 2:]]}}
    puntajes, deciles = d.analizar_volatilidad(datos)
    assert (puntajes.loc[puntajes.puntaje == "g_varianza_en_t", "auc"] > 0.51).all()
    assert deciles.proporcion_1.iloc[-1] > deciles.proporcion_1.iloc[0] + 0.03
