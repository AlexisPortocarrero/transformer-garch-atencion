import numpy as np
import pandas as pd
import pytest

from src.data.particion import ARCHIVOS
from src.data.salida import sha256
from src.eda.datos import RAIZ, SIMBOLOS
from src.garch.build import leer_tramos
from src.garch.modelo import FACTOR, estimar, filtrar, procesar_simbolo

DATOS = RAIZ / "data/processed"
RESULTADOS = RAIZ / "results/garch"
LARGO_BACKCAST = 75


def tabla_simulada(n: int = 6_000, semilla: int = 3) -> pd.DataFrame:
    """GARCH(1,1) simulado en la escala de los retornos, 70 % entrenamiento, 15 % validación y 15 % prueba."""
    rng = np.random.default_rng(semilla)
    omega, alpha, beta = 2e-8, 0.1, 0.85
    varianza, retornos = omega / (1 - alpha - beta), np.empty(n)
    for t in range(n):
        retornos[t] = np.sqrt(varianza) * rng.standard_normal()
        varianza = omega + alpha * retornos[t] ** 2 + beta * varianza
    tramos = np.repeat(["entrenamiento", "validacion", "prueba"], [n * 70 // 100, n * 15 // 100, n - n * 85 // 100])
    return pd.DataFrame({"tramo": tramos, "retorno": retornos})


@pytest.fixture(scope="module")
def reales() -> pd.DataFrame:
    return leer_tramos(DATOS)


@pytest.fixture(scope="module")
def ajustes_reales(reales) -> dict:
    return {
        s: estimar(reales.loc[(reales["symbol"] == s) & (reales["tramo"] == "entrenamiento"), "retorno"].dropna().to_numpy())
        for s in SIMBOLOS
    }


@pytest.mark.parametrize("simbolo", SIMBOLOS)
def test_persistencia_menor_que_uno_en_las_cinco_acciones(ajustes_reales, simbolo):
    assert ajustes_reales[simbolo].persistencia < 1


@pytest.mark.parametrize("simbolo", SIMBOLOS)
def test_convergencia_real_no_se_queda_en_el_inicio(ajustes_reales, simbolo):
    ajuste = ajustes_reales[simbolo]
    assert ajuste.convergio
    assert (ajuste.alpha, ajuste.beta) != pytest.approx((0.1, 0.88), abs=1e-3)


def test_csv_de_parametros_coincide_con_una_estimacion_nueva(ajustes_reales):
    csv = pd.read_csv(RESULTADOS / "parametros.csv").set_index("simbolo")
    assert list(csv.index) == list(SIMBOLOS)
    assert csv["convergio"].all()
    for s in SIMBOLOS:
        assert csv.loc[s, "alpha"] == pytest.approx(ajustes_reales[s].alpha, rel=1e-9)
        assert csv.loc[s, "beta"] == pytest.approx(ajustes_reales[s].beta, rel=1e-9)
        assert csv.loc[s, "log_verosimilitud"] == pytest.approx(ajustes_reales[s].log_verosimilitud, rel=1e-9)


def test_factor_declarado_es_puntos_basicos_y_sin_reescalado_de_arch():
    assert FACTOR == 10_000
    y = tabla_simulada()["retorno"].to_numpy()
    assert estimar(y).varianza.mean() == pytest.approx((y * FACTOR).var(), rel=0.2)


def test_filtrar_a_mano():
    # backcast = (1 + 0,94·4 + 0,8836·9) / (1 + 0,94 + 0,8836) = 4,502196
    varianza, backcast = filtrar(np.array([1.0, -2.0, 3.0]), 0.1, 0.1, 0.8)
    assert backcast == pytest.approx(4.502196, rel=1e-6)
    assert varianza == pytest.approx([4.151976, 3.521581, 3.317265], rel=1e-6)


@pytest.mark.parametrize("multiplicador", [2.0, 50.0])
def test_cambiar_validacion_y_prueba_no_cambia_parametros_ni_estadisticos(multiplicador):
    tabla = tabla_simulada()
    alterada = tabla.copy()
    fuera = alterada["tramo"] != "entrenamiento"
    alterada.loc[fuera, "retorno"] = alterada.loc[fuera, "retorno"][::-1].to_numpy() * multiplicador

    a, backcast_a, media_a, desviacion_a, salida_a = procesar_simbolo(tabla)
    b, backcast_b, media_b, desviacion_b, salida_b = procesar_simbolo(alterada)

    assert (a.omega, a.alpha, a.beta, a.log_verosimilitud) == (b.omega, b.alpha, b.beta, b.log_verosimilitud)
    assert (backcast_a, media_a, desviacion_a) == (backcast_b, media_b, desviacion_b)
    entrenamiento = (tabla["tramo"] == "entrenamiento").to_numpy()
    np.testing.assert_array_equal(salida_a["g_varianza"][entrenamiento], salida_b["g_varianza"][entrenamiento])


def test_cambiar_validacion_y_prueba_reales_no_cambia_parametros(reales):
    tabla = reales[reales["symbol"] == "MSFT"].reset_index(drop=True)
    alterada = tabla.copy()
    fuera = alterada["tramo"] != "entrenamiento"
    alterada.loc[fuera, "retorno"] = alterada.loc[fuera, "retorno"].to_numpy() * 3 + 1e-3
    a, _, media_a, _, _ = procesar_simbolo(tabla)
    b, _, media_b, _, _ = procesar_simbolo(alterada)
    assert (a.omega, a.alpha, a.beta, media_a) == (b.omega, b.alpha, b.beta, media_b)


@pytest.mark.parametrize("fraccion", [0.2, 0.75, 0.9, 0.999])
@pytest.mark.parametrize("multiplicador", [0.0, 5.0, 100.0])
def test_sigma_t_no_mira_el_presente_ni_el_futuro(reales, fraccion, multiplicador):
    y = reales.loc[reales["symbol"] == "NVDA", "retorno"].to_numpy() * FACTOR
    parametros = (0.98, 0.104, 0.8949)
    t = int(len(y) * fraccion)
    alterada = y.copy()
    alterada[t:] = alterada[t:] * multiplicador + 1.0

    original, backcast_original = filtrar(y, *parametros)
    cambiada, backcast_cambiado = filtrar(alterada, *parametros)

    assert backcast_original == backcast_cambiado
    np.testing.assert_array_equal(original[: t + 1], cambiada[: t + 1])
    assert original[t + 1] != cambiada[t + 1]


def test_backcast_solo_usa_las_primeras_75_observaciones_de_entrenamiento():
    y = tabla_simulada()["retorno"].to_numpy() * FACTOR
    alterada = y.copy()
    alterada[LARGO_BACKCAST:] *= 7
    assert filtrar(y, 0.5, 0.1, 0.85)[1] == filtrar(alterada, 0.5, 0.1, 0.85)[1]
    alterada[LARGO_BACKCAST - 1] *= 7
    assert filtrar(y, 0.5, 0.1, 0.85)[1] != filtrar(alterada, 0.5, 0.1, 0.85)[1]


def test_fila_sin_retorno_se_omite_y_la_recursion_continua():
    tabla = tabla_simulada()
    k = 2_000
    con_hueco = tabla.copy()
    con_hueco.loc[k, "retorno"] = np.nan
    ajuste, _, _, _, salida = procesar_simbolo(con_hueco)

    assert salida["varianza_garch"].isna().tolist().count(True) == 1
    assert np.isnan(salida.loc[k, "g_varianza"])
    assert salida.loc[k + 1, "varianza_garch"] == pytest.approx(
        ajuste.omega
        + ajuste.alpha * (con_hueco.loc[k - 1, "retorno"] * FACTOR) ** 2
        + ajuste.beta * salida.loc[k - 1, "varianza_garch"],
        rel=1e-12,
    )


def test_g_tiene_media_0_y_desviacion_1_en_entrenamiento():
    tabla = tabla_simulada()
    _, _, _, _, salida = procesar_simbolo(tabla)
    g = salida.loc[salida["tramo"] == "entrenamiento", "g_varianza"]
    assert g.mean() == pytest.approx(0, abs=1e-10)
    assert g.std() == pytest.approx(1, rel=1e-10)
    assert salida.loc[salida["tramo"] != "entrenamiento", "g_varianza"].notna().all()


def test_serie_del_garch_es_la_misma_de_las_caracteristicas(reales):
    columnas = ["symbol", "sesion", "open", "close", "retorno"]
    tren = pd.read_parquet(DATOS / "train.parquet", columns=columnas)
    usada = reales[reales["tramo"] == "entrenamiento"]
    np.testing.assert_array_equal(usada["retorno"].to_numpy(), tren["retorno"].to_numpy())
    primera = tren["sesion"] != tren.groupby("symbol")["sesion"].shift()
    np.testing.assert_allclose(
        tren.loc[primera, "retorno"], np.log(tren.loc[primera, "close"] / tren.loc[primera, "open"]), rtol=1e-12
    )


@pytest.mark.parametrize("nombre", ARCHIVOS.values())
def test_salida_alineada_con_cada_tramo_y_hash_en_el_manifiesto(nombre):
    base = pd.read_parquet(DATOS / f"{nombre}.parquet", columns=["symbol", "timestamp", "valida_h10", "valida_h20", "valida_h30"])
    salida = pd.read_parquet(DATOS / f"garch_{nombre}.parquet")
    pd.testing.assert_series_equal(base["timestamp"], salida["timestamp"])
    pd.testing.assert_series_equal(base["symbol"], salida["symbol"])
    assert salida.loc[base[["valida_h10", "valida_h20", "valida_h30"]].any(axis=1), "g_varianza"].notna().all()
    manifiesto = pd.read_csv(DATOS / "manifest_garch.csv").set_index("archivo")
    assert manifiesto.loc[f"garch_{nombre}.parquet", "sha256"] == sha256(DATOS / f"garch_{nombre}.parquet")


def test_solo_la_barra_de_meta_tras_el_minuto_ausente_queda_sin_varianza():
    vacias = pd.concat(
        [pd.read_parquet(DATOS / f"garch_{n}.parquet") for n in ARCHIVOS.values()], ignore_index=True
    ).query("varianza_garch != varianza_garch")
    assert vacias["symbol"].tolist() == ["META"]
    assert vacias["timestamp"].iloc[0].strftime("%Y-%m-%d") == "2025-09-12"
