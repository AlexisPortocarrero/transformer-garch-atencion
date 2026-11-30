import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.eda.analisis import (
    acf_intrasesion,
    arch_lm_concatenado,
    arch_lm_intrasesion,
    describir,
    fila_descriptiva,
    primera_semana_completa,
    proporcion_sobre_umbral,
)
from src.eda.datos import (
    RAIZ,
    SIMBOLOS,
    calcular_cortes,
    calcular_retornos,
    calendario,
    cargar_poblacion,
    recortar_muestra,
    retorno_a_horizonte,
    tramo,
    verificar_hashes,
)
from src.eda.sensibilidad import ajustar_periodicidad


@pytest.fixture(scope="module")
def poblaciones():
    return {s: cargar_poblacion(s) for s in SIMBOLOS}


def conteos_del_resumen() -> dict[str, tuple[int, int]]:
    texto = (RAIZ / "data/reports/resumen_validacion.md").read_text(encoding="utf-8")
    filas = re.findall(r"^\| (\w+) \| (\d+) \| \d+ \| \d+ \| (\d+) \|", texto, flags=re.M)
    return {simbolo: (int(sesiones), int(barras)) for simbolo, sesiones, barras in filas}


def test_conteo_de_poblacion_coincide_con_resumen_validacion(poblaciones):
    resumen = conteos_del_resumen()
    assert resumen["META"] == (752, 292019)
    assert set(resumen) == set(SIMBOLOS)
    for simbolo, barras in poblaciones.items():
        assert (barras["sesion"].nunique(), len(barras)) == resumen[simbolo]


def test_barras_por_sesion_coinciden_con_validacion(poblaciones):
    for simbolo, barras in poblaciones.items():
        obtenidas = calendario(simbolo).set_index("fecha")["obtenidas"]
        pd.testing.assert_series_equal(
            barras.groupby("sesion").size().sort_index(),
            obtenidas.sort_index(),
            check_names=False,
            check_index_type=False,
            check_dtype=False,
        )


def test_muestra_de_decision_1(poblaciones):
    esperado = {"META": 289289, "AMZN": 289290, "GOOGL": 289290, "NVDA": 289290, "MSFT": 289290}
    for simbolo, barras in poblaciones.items():
        muestra = recortar_muestra(barras)
        assert muestra["sesion"].nunique() == 745
        assert muestra["sesion"].min() == "2023-10-17"
        assert len(muestra) == esperado[simbolo]


def test_posmercado_de_sesion_corta_descartado(poblaciones):
    cal = calendario("META")
    corta = cal[cal["sesion_corta"]]["fecha"].iloc[0]
    barras = poblaciones["META"]
    de_la_sesion = barras[barras["sesion"] == corta]
    assert len(de_la_sesion) == 210
    assert de_la_sesion["timestamp"].max().strftime("%H:%M") == "12:59"


def test_barra_faltante_de_meta_no_se_rellena(poblaciones):
    assert len(poblaciones["META"].query("sesion == '2025-09-12'")) == 389


def test_cortes_son_contiguos_y_cronologicos():
    sesiones = [f"s{i:03d}" for i in range(745)]
    cortes = calcular_cortes(sesiones).set_index("tramo")
    assert cortes["sesiones"].to_dict() == {"entrenamiento": 521, "validacion": 112, "prueba": 112}
    assert cortes.loc["entrenamiento", "ultima_sesion"] == "s520"
    assert cortes.loc["validacion", "primera_sesion"] == "s521"
    assert cortes.loc["validacion", "ultima_sesion"] == "s632"
    assert cortes.loc["prueba", "primera_sesion"] == "s633"
    assert cortes.loc["prueba", "ultima_sesion"] == "s744"


def barras_a_mano(filas):
    return pd.DataFrame(
        [
            {
                "sesion": sesion,
                "timestamp": pd.Timestamp(f"{sesion} {hora}", tz="America/New_York"),
                "open": apertura,
                "close": cierre,
            }
            for sesion, hora, apertura, cierre in filas
        ]
    )


def test_retornos_a_mano():
    barras = barras_a_mano(
        [
            ("2024-01-02", "09:30", 100.0, 110.0),
            ("2024-01-02", "09:31", 110.0, 121.0),
            ("2024-01-02", "09:33", 121.0, 133.1),
            ("2024-01-03", "09:30", 200.0, 220.0),
        ]
    )
    r = calcular_retornos(barras)
    assert r[0] == pytest.approx(np.log(1.1))
    assert r[1] == pytest.approx(np.log(1.1))
    assert np.isnan(r[2])
    assert r[3] == pytest.approx(np.log(1.1))


def test_describir_a_mano():
    retornos = pd.DataFrame(
        {"sesion": ["a", "a", "b", "b"], "retorno": [0.03, 0.04, 0.06, -0.08]}
    )
    fila = describir(retornos)
    assert fila["retornos_entrenamiento"] == 4
    assert fila["retorno_medio"] == pytest.approx(0.0125)
    assert fila["volatilidad_realizada_diaria_media"] == pytest.approx(0.075)


def test_descriptiva_no_usa_validacion_ni_prueba(poblaciones):
    barras = recortar_muestra(poblaciones["AMZN"])
    cortes = calcular_cortes(sorted(barras["sesion"].unique()))
    cal = calendario("AMZN")
    alterada = barras.copy()
    primera_validacion = cortes.set_index("tramo").loc["validacion", "primera_sesion"]
    fuera = alterada["sesion"] >= primera_validacion
    alterada.loc[fuera, "close"] = alterada.loc[fuera, "close"] * 3
    assert fila_descriptiva("AMZN", alterada, cal, cortes) == fila_descriptiva("AMZN", barras, cal, cortes)


def test_arch_lm_iguala_t_por_r_cuadrado():
    r = np.random.default_rng(0).standard_normal(2000)
    demeaned = r - r.mean()
    cuadrados = demeaned**2
    y = cuadrados[3:]
    x = sm.add_constant(np.column_stack([cuadrados[3 - k : -k] for k in (1, 2, 3)]))
    esperado = len(y) * sm.OLS(y, x).fit().rsquared
    assert arch_lm_concatenado(r, rezagos=3)["estadistico_lm"] == pytest.approx(esperado, rel=1e-6)


def retornos_por_minuto(valores_por_sesion: dict[str, list[float]]) -> pd.DataFrame:
    filas = [
        {
            "sesion": sesion,
            "timestamp": pd.Timestamp(f"{sesion} 09:30", tz="America/New_York") + pd.Timedelta(minutes=i),
            "retorno": valor,
        }
        for sesion, valores in valores_por_sesion.items()
        for i, valor in enumerate(valores)
    ]
    return pd.DataFrame(filas).dropna(subset="retorno")


def test_acf_intrasesion_a_mano_no_usa_pares_entre_sesiones():
    # Cuadrados 1, 2, 3 y 4, 5. Media 3, varianza 2. Pares de rezago 1: (1,2), (2,3), (4,5).
    retornos = retornos_por_minuto({"2024-01-02": [1, 2**0.5, 3**0.5], "2024-01-03": [2, 5**0.5]})
    valores, pares = acf_intrasesion(retornos, rezagos=1)
    assert pares[0] == 3
    assert valores[0] == pytest.approx(2 / 3)


def test_acf_intrasesion_no_salta_minuto_ausente():
    retornos = retornos_por_minuto({"2024-01-02": [1.0, np.nan, 2.0, 3.0]})
    _, pares = acf_intrasesion(retornos, rezagos=1)
    assert pares[0] == 1


def test_arch_lm_intrasesion_iguala_concatenado_en_una_sesion():
    r = np.random.default_rng(2).standard_normal(390)
    retornos = retornos_por_minuto({"2024-01-02": list(r)})
    assert arch_lm_intrasesion(retornos)["estadistico_lm"] == pytest.approx(
        arch_lm_concatenado(r)["estadistico_lm"], rel=1e-6
    )
    assert arch_lm_intrasesion(retornos)["observaciones"] == 380


def test_arch_lm_intrasesion_descarta_filas_entre_sesiones():
    r = np.random.default_rng(3).standard_normal(780)
    retornos = retornos_por_minuto({"2024-01-02": list(r[:390]), "2024-01-03": list(r[390:])})
    assert arch_lm_intrasesion(retornos)["observaciones"] == 760


def test_arch_lm_separa_ruido_iid_de_garch():
    aleatorio = np.random.default_rng(1)
    z = aleatorio.standard_normal(19500)
    r = np.empty_like(z)
    varianza = 1.0
    for t, choque in enumerate(z):
        r[t] = np.sqrt(varianza) * choque
        varianza = 0.05 + 0.15 * r[t] ** 2 + 0.80 * varianza

    def por_sesiones(serie):
        dias = pd.bdate_range("2024-01-01", periods=50).strftime("%Y-%m-%d")
        return retornos_por_minuto({d: list(serie[i * 390 : (i + 1) * 390]) for i, d in enumerate(dias)})

    assert arch_lm_intrasesion(por_sesiones(z))["p_valor"] > 0.01
    assert arch_lm_intrasesion(por_sesiones(r))["p_valor"] < 1e-6


def test_ajuste_de_periodicidad_a_mano():
    retornos = retornos_por_minuto({"2024-01-02": [1.0, 2.0], "2024-01-03": [3.0, 6.0]})
    ajustado = ajustar_periodicidad(retornos)["retorno"].to_numpy()
    # Desviaciones por minuto: 09:30 {1, 3} = raíz de 2, 09:31 {2, 6} = 2 raíz de 2.
    assert ajustado == pytest.approx([1 / 2**0.5, 1 / 2**0.5, 3 / 2**0.5, 3 / 2**0.5])


def test_retorno_a_horizonte_no_cruza_cierre_ni_hueco():
    barras = barras_a_mano(
        [
            ("2024-01-02", "09:30", 100.0, 100.0),
            ("2024-01-02", "09:31", 100.0, 110.0),
            ("2024-01-02", "09:32", 110.0, 121.0),
            ("2024-01-02", "09:34", 121.0, 130.0),
            ("2024-01-03", "09:30", 200.0, 400.0),
        ]
    )
    r = retorno_a_horizonte(barras, 2)
    assert r[0] == pytest.approx(np.log(1.21))
    # 09:31 + 2 cae en 09:33, ausente. La fila dos posiciones después es 09:34 y se descarta.
    assert np.isnan(r[1])
    assert np.isnan(r[2])
    assert np.isnan(r[3])
    assert np.isnan(r[4])


def test_umbral_es_estricto():
    resultado = proporcion_sobre_umbral(np.array([0.0005, 0.0006, -0.01, 0.0]))
    assert resultado == {
        "barras_etiquetadas": 4,
        "barras_sobre_umbral": 1,
        "porcentaje_sobre_umbral": 25.0,
    }


def test_semana_salta_semana_incompleta():
    filas = []
    # 2024-01-02 es martes: esa semana tiene 4 sesiones.
    for dia in ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]:
        filas += [dia] * 390
    for dia in ["2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11", "2024-01-12"]:
        filas += [dia] * 390
    assert primera_semana_completa(pd.DataFrame({"sesion": filas})) == [
        "2024-01-08",
        "2024-01-09",
        "2024-01-10",
        "2024-01-11",
        "2024-01-12",
    ]


def test_hash_alterado_se_rechaza(tmp_path):
    archivo = tmp_path / "x.parquet"
    archivo.write_bytes(b"datos")
    manifiesto = tmp_path / "manifest.csv"
    manifiesto.write_text("archivo,sha256\nx.parquet,0000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="x.parquet"):
        verificar_hashes(manifiesto, tmp_path)


def test_tramo_entrenamiento_termina_antes_de_validacion(poblaciones):
    barras = recortar_muestra(poblaciones["MSFT"])
    cortes = calcular_cortes(sorted(barras["sesion"].unique()))
    entrenamiento = tramo(barras, cortes, "entrenamiento")
    validacion = tramo(barras, cortes, "validacion")
    assert entrenamiento["timestamp"].max() < validacion["timestamp"].min()
