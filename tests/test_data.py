import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data.build import construir, preparar_simbolo
from src.data.caracteristicas import CARACTERISTICAS, agregar_caracteristicas
from src.data.etiquetas import etiquetar
from src.data.limpieza import limpiar
from src.data.mascara import agregar_mascara
from src.data.normalizacion import estadisticos
from src.data.particion import asignar_tramo, cargar_cortes
from src.eda.datos import (
    RAIZ,
    SIMBOLOS,
    calendario,
    leer_crudas,
    retorno_a_horizonte,
    verificar_hashes,
)

COLUMNAS_PRECIO = ["open", "high", "low", "close", "vwap"]
SIN_NORMALIZAR = [
    *CARACTERISTICAS,
    *(f"{p}_h{h}" for p in ("retorno", "etiqueta", "valida") for h in (10, 20, 30)),
]


def cal_sintetico(fechas: list[str], esperadas: int = 390) -> pd.DataFrame:
    cierre = {390: "16:00", 210: "13:00"}[esperadas]
    return pd.DataFrame({"fecha": fechas, "apertura": "09:30", "cierre": cierre, "esperadas": esperadas})


def barras_sinteticas(fechas: list[str], minutos: int = 390, cierre: float = 100.0) -> pd.DataFrame:
    tiempos = pd.concat(
        [
            pd.Series(pd.date_range(f"{f} 09:30", periods=minutos, freq="min", tz="America/New_York"))
            for f in fechas
        ],
        ignore_index=True,
    )
    return pd.DataFrame(
        {
            "timestamp": tiempos,
            "sesion": tiempos.dt.strftime("%Y-%m-%d"),
            "open": cierre,
            "high": cierre + 1,
            "low": cierre - 1,
            "close": cierre,
            "volume": 1000.0,
        }
    )


def en_minuto(barras: pd.DataFrame, fecha: str, hora: str) -> pd.Series:
    return barras["timestamp"] == pd.Timestamp(f"{fecha} {hora}", tz="America/New_York")


def cortes_sinteticos(**tramos: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"tramo": n, "primera_sesion": f[0], "ultima_sesion": f[-1], "sesiones": len(f)}
            for n, f in tramos.items()
        ]
    )


def con_mascara(barras: pd.DataFrame, cal: pd.DataFrame, cortes: pd.DataFrame) -> pd.DataFrame:
    tabla = etiquetar(agregar_caracteristicas(barras, cal))
    return agregar_mascara(asignar_tramo(tabla, cortes), cal)


# Limpieza


def test_limpieza_ordena_quita_duplicados_y_posmercado():
    cal = cal_sintetico(["2026-01-05"], 210)
    barras = barras_sinteticas(["2026-01-05"], minutos=212).drop(columns="sesion")
    desordenadas = pd.concat([barras.iloc[::-1], barras.iloc[[0, 1]]], ignore_index=True)
    limpias, reporte = limpiar(desordenadas, cal)
    assert limpias["timestamp"].is_monotonic_increasing
    assert limpias["timestamp"].is_unique
    assert limpias["timestamp"].iloc[-1].strftime("%H:%M") == "12:59"
    assert reporte == {
        "barras_crudas": 214,
        "duplicadas_eliminadas": 2,
        "fuera_de_sesion_eliminadas": 2,
        "barras_limpias": 210,
        "barras_esperadas": 210,
        "barras_faltantes": 0,
    }


# Etiquetas


@pytest.mark.parametrize(
    "cierre_futuro,esperada",
    [(100.06, 1), (100.04, 0), (99.0, 0)],
    ids=["sube_mas_que_el_costo", "sube_menos_que_el_costo", "baja"],
)
def test_etiqueta_a_mano(cierre_futuro, esperada):
    barras = barras_sinteticas(["2026-01-05"])
    barras.loc[en_minuto(barras, "2026-01-05", "10:10"), "close"] = cierre_futuro
    fila = etiquetar(barras)[en_minuto(barras, "2026-01-05", "10:00")].iloc[0]
    assert fila["etiqueta_h10"] == esperada
    assert fila["retorno_h10"] == pytest.approx(np.log(cierre_futuro / 100.0))


def test_etiqueta_es_estricta_con_el_costo():
    barras = barras_sinteticas(["2026-01-05"], cierre=1.0)
    barras.loc[en_minuto(barras, "2026-01-05", "10:10"), "close"] = np.exp(0.0005)
    assert etiquetar(barras)[en_minuto(barras, "2026-01-05", "10:00")]["etiqueta_h10"].iloc[0] == 0


def test_etiqueta_no_cruza_el_cierre_de_sesion():
    fechas = ["2026-01-05", "2026-01-06"]
    barras = barras_sinteticas(fechas)
    barras.loc[barras["sesion"] == "2026-01-06", "close"] = 200.0
    tabla = etiquetar(barras)
    primera = tabla[tabla["sesion"] == fechas[0]]
    assert primera["etiqueta_h10"].isna().tolist() == [False] * 380 + [True] * 10
    assert primera["etiqueta_h30"].isna().tolist() == [False] * 360 + [True] * 30
    assert primera["etiqueta_h10"].dropna().eq(0).all()


def test_etiqueta_usa_marca_de_tiempo_y_no_posicion_con_hueco():
    barras = barras_sinteticas(["2026-01-05"])
    barras = barras[~en_minuto(barras, "2026-01-05", "10:05")].reset_index(drop=True)
    # La fila diez posiciones después de 10:00 es 10:11. Una etiqueta por posición daría 1.
    barras.loc[en_minuto(barras, "2026-01-05", "10:11"), "close"] = 200.0
    tabla = etiquetar(barras)
    assert tabla[en_minuto(barras, "2026-01-05", "10:00")]["etiqueta_h10"].iloc[0] == 0
    assert pd.isna(tabla[en_minuto(barras, "2026-01-05", "09:55")]["etiqueta_h10"].iloc[0])


# Máscara


def test_mascara_ventana_cruza_sesiones_y_etiqueta_no():
    fechas = ["2026-01-05", "2026-01-06"]
    cortes = cortes_sinteticos(entrenamiento=fechas)
    tabla = con_mascara(barras_sinteticas(fechas), cal_sintetico(fechas), cortes)
    assert not tabla["valida_h10"].iloc[58]
    assert tabla["valida_h10"].iloc[59]
    assert tabla["valida_h10"].iloc[379]
    assert tabla["valida_h10"].iloc[380:390].sum() == 0
    assert tabla["valida_h10"].iloc[390]
    assert tabla["valida_h10"].sum() == 780 - 59 - 20


def test_mascara_no_cruza_de_tramo_en_ventana():
    fechas = ["2026-01-05", "2026-01-06"]
    cortes = cortes_sinteticos(entrenamiento=fechas[:1], validacion=fechas[1:])
    tabla = con_mascara(barras_sinteticas(fechas), cal_sintetico(fechas), cortes)
    validacion = tabla[tabla["tramo"] == "validacion"]
    assert not validacion["valida_h10"].iloc[:59].any()
    assert validacion["valida_h10"].iloc[59]


def test_mascara_excluye_hueco_en_ventana_y_etiqueta():
    fechas = ["2026-01-05"]
    barras = barras_sinteticas(fechas)
    barras = barras[~en_minuto(barras, fechas[0], "12:00")].reset_index(drop=True)
    tabla = con_mascara(barras, cal_sintetico(fechas), cortes_sinteticos(entrenamiento=fechas))
    valida = tabla.set_index(tabla["timestamp"].dt.strftime("%H:%M"))["valida_h10"]
    assert valida["11:49"]
    assert not valida["11:50"]  # t+10 es el minuto ausente
    assert not valida["11:59"]  # t+10 existe, pero la etiqueta cruza el hueco
    assert not valida["12:01"]  # primera barra sin retorno
    assert not valida["13:00"]  # la ventana empieza en la barra sin retorno
    assert valida["13:01"]


# Datos reales


@pytest.fixture(scope="module")
def corrida(tmp_path_factory):
    salidas = tmp_path_factory.mktemp("corrida")
    construir(salidas / "datos", salidas / "resultados", salidas / "ficha.md")
    return salidas


@pytest.fixture(scope="module")
def tramos(corrida):
    return {n: pd.read_parquet(corrida / "datos" / f"{n}.parquet") for n in ("train", "val", "test")}


def por_simbolo(parte: pd.DataFrame, simbolo: str) -> pd.DataFrame:
    return parte[parte["symbol"] == simbolo].reset_index(drop=True)


def test_mascara_real_de_meta_excluye_el_hueco(tramos):
    meta = por_simbolo(tramos["train"], "META")
    hueco = pd.Timestamp("2025-09-12 13:47", tz="America/New_York")
    minutos = (meta["timestamp"] - hueco) / pd.Timedelta(minutes=1)
    assert 0 not in minutos.values
    for h in (10, 20, 30):
        valida = meta[f"valida_h{h}"]
        # etiqueta que llega al hueco o lo cruza: t en [hueco - h, hueco)
        assert not valida[minutos.between(-h, -1)].any()
        assert valida[minutos == -h - 1].all()
        # ventana con la barra posterior al hueco: t en [hueco + 1, hueco + 60]
        assert not valida[minutos.between(1, 60)].any()
        assert valida[minutos == 61].all()


@pytest.mark.parametrize(
    "archivo,h,simbolo,esperadas",
    [
        # barras - h por sesión - 59 de la primera ventana completa
        ("train", 10, "AMZN", 202290 - 521 * 10 - 59),
        ("train", 30, "AMZN", 202290 - 521 * 30 - 59),
        ("val", 20, "MSFT", 43320 - 112 * 20 - 59),
        ("test", 10, "NVDA", 43680 - 112 * 10 - 59),
        # META además pierde la etiqueta de las h barras previas al hueco y 60 ventanas tras el hueco
        ("train", 10, "META", 202289 - 521 * 10 - 59 - 10 - 60),
        ("train", 30, "META", 202289 - 521 * 30 - 59 - 30 - 60),
    ],
)
def test_muestras_validas_contadas_a_mano(tramos, archivo, h, simbolo, esperadas):
    assert por_simbolo(tramos[archivo], simbolo)[f"valida_h{h}"].sum() == esperadas


def test_cada_archivo_solo_tiene_sesiones_de_su_tramo(tramos):
    cortes = cargar_cortes().set_index("tramo")
    for archivo, tramo in (("train", "entrenamiento"), ("val", "validacion"), ("test", "prueba")):
        sesiones = tramos[archivo]["sesion"]
        assert sesiones.min() == cortes.loc[tramo, "primera_sesion"]
        assert sesiones.max() == cortes.loc[tramo, "ultima_sesion"]
        assert sesiones.nunique() == cortes.loc[tramo, "sesiones"]


def test_ventana_y_etiqueta_de_cada_muestra_caben_en_su_archivo(tramos):
    for parte in tramos.values():
        for simbolo in SIMBOLOS:
            tabla = por_simbolo(parte, simbolo)
            assert tabla["timestamp"].is_monotonic_increasing
            for h in (10, 20, 30):
                posiciones = np.flatnonzero(tabla[f"valida_h{h}"])
                assert posiciones.min() >= 59
                assert posiciones.max() + h < len(tabla)
                llegada = tabla["timestamp"].to_numpy()[posiciones + h]
                salida = tabla["timestamp"].to_numpy()[posiciones]
                assert ((llegada - salida) == np.timedelta64(h, "m")).all()
                assert (tabla["sesion"].to_numpy()[posiciones + h] == tabla["sesion"].to_numpy()[posiciones]).all()


def test_ultimas_barras_de_entrenamiento_no_miran_validacion(tramos):
    for simbolo in SIMBOLOS:
        tabla = por_simbolo(tramos["train"], simbolo)
        for h in (10, 20, 30):
            assert tabla[f"etiqueta_h{h}"].iloc[-h:].isna().all()
            assert not tabla[f"valida_h{h}"].iloc[-h:].any()
            assert tabla[f"valida_h{h}"].iloc[-h - 1]


def test_etiquetas_validas_coinciden_con_retorno_de_la_eda(tramos):
    meta = por_simbolo(tramos["train"], "META")
    for h in (10, 20, 30):
        valida = meta[f"valida_h{h}"]
        independiente = retorno_a_horizonte(meta, h)
        assert independiente[valida].notna().all()
        assert ((independiente[valida] > 0.0005).astype(int) == meta.loc[valida, f"etiqueta_h{h}"].astype(int)).all()


def test_muestra_final_por_accion(corrida):
    muestra = pd.read_csv(corrida / "resultados/muestra.csv").set_index("simbolo")
    assert muestra["barras"].to_dict() == {"META": 289289, "AMZN": 289290, "GOOGL": 289290, "NVDA": 289290, "MSFT": 289290}
    assert (muestra["sesiones"] == 745).all()
    assert (muestra["primera_sesion"] == "2023-10-17").all()


@pytest.fixture(scope="module")
def crudas_meta():
    return leer_crudas("META")


def perturbar_fuera_de(crudas: pd.DataFrame, cortes: pd.DataFrame, tramo: str) -> pd.DataFrame:
    fila = cortes.set_index("tramo").loc[tramo]
    fechas = crudas["timestamp"].dt.strftime("%Y-%m-%d")
    fuera = ~fechas.between(fila["primera_sesion"], fila["ultima_sesion"])
    alteradas = crudas.copy()
    azar = np.random.default_rng(0).uniform(0.5, 2.0, fuera.sum())
    for columna in COLUMNAS_PRECIO:
        alteradas.loc[fuera, columna] = alteradas.loc[fuera, columna] * azar
    alteradas.loc[fuera, "volume"] = alteradas.loc[fuera, "volume"] * 3
    return alteradas


@pytest.fixture(scope="module")
def preparado_meta(crudas_meta):
    return preparar_simbolo("META", crudas_meta, calendario("META"), cargar_cortes())


@pytest.mark.parametrize("tramo", ["entrenamiento", "validacion", "prueba"])
def test_alterar_otros_tramos_no_cambia_entradas_etiquetas_ni_mascara(crudas_meta, preparado_meta, tramo):
    cortes = cargar_cortes()
    alterado = preparar_simbolo("META", perturbar_fuera_de(crudas_meta, cortes, tramo), calendario("META"), cortes)
    columnas = ["timestamp", *COLUMNAS_PRECIO, *SIN_NORMALIZAR]
    actual = alterado.tabla[alterado.tabla["tramo"] == tramo][columnas].reset_index(drop=True)
    base = preparado_meta.tabla[preparado_meta.tabla["tramo"] == tramo][columnas].reset_index(drop=True)
    assert_frame_equal(actual, base)


def test_alterar_validacion_y_prueba_no_cambia_estadisticos(crudas_meta, preparado_meta):
    cortes = cargar_cortes()
    alterado = preparar_simbolo("META", perturbar_fuera_de(crudas_meta, cortes, "entrenamiento"), calendario("META"), cortes)
    assert_frame_equal(alterado.normalizacion, preparado_meta.normalizacion)
    columnas_z = [f"{c}_z" for c in CARACTERISTICAS]
    assert_frame_equal(
        alterado.tabla[alterado.tabla["tramo"] == "entrenamiento"][columnas_z],
        preparado_meta.tabla[preparado_meta.tabla["tramo"] == "entrenamiento"][columnas_z],
    )


def test_estadisticos_a_mano_solo_con_entrenamiento():
    fechas = ["2026-01-05", "2026-01-06"]
    cortes = cortes_sinteticos(entrenamiento=fechas[:1], validacion=fechas[1:])
    barras = barras_sinteticas(fechas)
    barras.loc[barras["sesion"] == fechas[0], "volume"] = np.exp(2.0)
    barras.loc[barras["sesion"] == fechas[1], "volume"] = np.exp(50.0)
    tabla = con_mascara(barras, cal_sintetico(fechas), cortes)
    fila = estadisticos(tabla, "X").set_index("caracteristica").loc["log_volumen"]
    assert fila["media"] == pytest.approx(2.0)
    assert fila["observaciones"] == 390


def test_entrenamiento_normalizado_tiene_media_0_y_desviacion_1(tramos):
    meta = por_simbolo(tramos["train"], "META")
    for c in CARACTERISTICAS:
        assert meta[f"{c}_z"].mean() == pytest.approx(0.0, abs=1e-9)
        assert meta[f"{c}_z"].std() == pytest.approx(1.0)


# Reproducibilidad


def test_dos_corridas_dan_los_mismos_hashes(corrida, tmp_path):
    construir(tmp_path / "datos", tmp_path / "resultados", tmp_path / "ficha.md")
    primera = pd.read_csv(corrida / "datos/manifest.csv")
    segunda = pd.read_csv(tmp_path / "datos/manifest.csv")
    assert_frame_equal(primera, segunda)
    assert len(primera) == 4
    for archivo in ("etiquetas", "limpieza", "muestra", "particion", "normalizacion"):
        assert (corrida / f"resultados/{archivo}.csv").read_bytes() == (tmp_path / f"resultados/{archivo}.csv").read_bytes()


def test_manifiesto_versionado_coincide_con_la_corrida(corrida):
    assert_frame_equal(
        pd.read_csv(RAIZ / "results/prep/manifiesto_processed.csv"),
        pd.read_csv(corrida / "datos/manifest.csv"),
    )


def test_hashes_de_crudos_no_cambian(corrida):
    assert verificar_hashes() == 185
