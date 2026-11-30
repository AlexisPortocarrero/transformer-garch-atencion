"""Pruebas del arnés del laboratorio: sin prueba ni fechas posteriores, equivalencia con la primera iteración."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from src.lab import datos as lab_datos
from src.lab.bucle import crear_optimizador, factor_tasa
from src.lab.cola import recortar_entrenamiento
from src.lab.datos import (
    BASE_Z, FECHA_LIMITE, FechaProhibida, a_dispositivo, calcular_entradas, cargar_tabla, exigir_hasta_limite,
    filas_por_tramo,
)
from src.lab.modelo import ModeloLab
from src.lab.variante import REFERENCIA, Variante, catalogo
from src.models.arquitectura import Configuracion
from src.train.bucle import crear_optimizador as optimizador_iteracion_1

CONFIG = Configuracion(capas=2, cabezas=4, dimension=16, dropout=0.0)


@pytest.fixture(scope="module")
def meta():
    return cargar_tabla("META")


def test_construir_no_abre_prueba_ni_fechas_posteriores(monkeypatch):
    original = pd.read_parquet
    abiertos = []

    def vigilado(ruta, *a, **k):
        abiertos.append(str(ruta))
        if any(str(ruta).replace("\\", "/").endswith(p) for p in lab_datos.PROHIBIDOS):
            raise AssertionError(f"El laboratorio abrió {ruta}")
        return original(ruta, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", vigilado)
    tabla = lab_datos.construir_tabla("META")
    assert abiertos and all("data/raw" in a.replace("\\", "/") for a in abiertos)
    assert tabla["sesion"].max() <= FECHA_LIMITE
    assert set(tabla["tramo"]) == {"entrenamiento", "va", "vb"}


def test_fecha_posterior_se_detiene():
    with pytest.raises(FechaProhibida):
        exigir_hasta_limite(pd.DataFrame({"sesion": ["2026-10-06", "2026-10-07"]}))


def test_tramos_coinciden_con_la_primera_iteracion(meta):
    filtro = [("symbol", "==", "META")]
    tr = pd.read_parquet("data/processed/train.parquet", filters=filtro)
    va = pd.read_parquet("data/processed/val.parquet", filters=filtro)
    gv = pd.read_parquet("data/processed/garch_val.parquet", filters=filtro)
    assert (meta["tramo"] == "entrenamiento").sum() == len(tr)
    assert (meta["tramo"] == "va").sum() == len(va)
    sub = meta[meta["tramo"] == "va"].reset_index(drop=True)
    assert sub["timestamp"].equals(va["timestamp"])
    for c in [*BASE_Z, "etiqueta_h20", "valida_h10", "valida_h20", "valida_h30"]:
        assert np.array_equal(sub[c].to_numpy(float, na_value=np.nan), va[c].to_numpy(float, na_value=np.nan), equal_nan=True)
    assert np.array_equal(sub["g_varianza"].to_numpy(np.float32), gv["g_varianza"].to_numpy(np.float32))
    assert meta.loc[meta["tramo"] == "vb", "sesion"].min() == "2026-04-28"
    assert meta.loc[meta["tramo"] == "vb", "sesion"].nunique() == 112


def test_filas_de_referencia_son_las_de_la_primera_iteracion(meta):
    filas = filas_por_tramo(meta, calcular_entradas(meta), 60)
    for h in (10, 20, 30):
        valida = meta[f"valida_h{h}"].to_numpy(bool)
        for t in ("entrenamiento", "va", "vb"):
            assert np.array_equal(filas[(t, h)], np.flatnonzero(valida & (meta["tramo"] == t).to_numpy()))


def test_ventanas_largas_conservan_muestras_de_validacion(meta):
    base = filas_por_tramo(meta, calcular_entradas(meta), 60)
    larga = filas_por_tramo(meta, calcular_entradas(meta), 240)
    for t in ("va", "vb"):
        assert np.array_equal(base[(t, 20)], larga[(t, 20)])
    assert set(larga[("entrenamiento", 20)]) <= set(base[("entrenamiento", 20)])


def test_v3_con_lambda_cero_reproduce_v1():
    torch.manual_seed(0)
    v1 = ModeloLab(1, CONFIG, 60, 4)
    v3 = ModeloLab(3, CONFIG, 60, 4)
    faltantes = v3.load_state_dict(v1.state_dict(), strict=False)
    assert all(k.endswith("atencion.lambdas") for k in faltantes.missing_keys)
    v1.eval(), v3.eval()
    x, g = torch.randn(5, 60, 4), torch.randn(5, 60)
    assert torch.equal(v1(x, g), v3(x, g))


def test_optimizador_de_referencia_igual_al_de_la_primera_iteracion():
    modelo = ModeloLab(3, CONFIG, 60, 4)
    lab, original = crear_optimizador(modelo, 1e-4, REFERENCIA), optimizador_iteracion_1(modelo, 1e-4)
    for a, b in zip(lab.param_groups, original.param_groups):
        assert [id(p) for p in a["params"]] == [id(p) for p in b["params"]]
        assert a["weight_decay"] == b["weight_decay"] and a["lr"] == b["lr"]


def test_referencia_sin_cambios_de_tasa():
    assert all(factor_tasa(p, 100, 8, REFERENCIA) == 1.0 for p in range(0, 800, 37))


def test_diagnosticos_no_tocan_validacion(meta):
    datos = a_dispositivo("META", meta, calcular_entradas(meta), 60, torch.device("cpu"))
    v = replace(Variante("d0_x", 0), fraccion_entrenamiento=0.25, barajar_etiquetas=True)
    recortado = recortar_entrenamiento(datos, v)
    for h in (10, 20, 30):
        for t in ("va", "vb"):
            assert torch.equal(recortado.filas[(t, h)], datos.filas[(t, h)])
            f = datos.filas[(t, h)]
            assert not torch.isnan(datos.etiquetas[h][f]).any()
            assert torch.equal(recortado.etiquetas[h][f], datos.etiquetas[h][f])
        assert len(recortado.filas[("entrenamiento", h)]) == round(len(datos.filas[("entrenamiento", h)]) * 0.25)


def test_entradas_de_todas_las_variantes_son_causales(meta):
    """Invariancia de prefijo: cortar la tabla dentro de V-a no cambia las entradas anteriores al corte."""
    corte = meta.index[meta["tramo"] == "va"][20_000]
    corta = meta.iloc[: corte + 1]
    vistas = set()
    for v in catalogo().values():
        if v.entradas is None or v.entradas in vistas:
            continue
        vistas.add(v.entradas)
        completa = calcular_entradas(meta, v.entradas).iloc[: corte + 1]
        truncada = calcular_entradas(corta, v.entradas)
        assert np.allclose(completa.to_numpy(), truncada.to_numpy(), rtol=0, atol=1e-12, equal_nan=True), v.nombre


def test_funciones_de_entradas_solo_ven_columnas_permitidas(meta):
    """La tabla que reciben no tiene etiquetas, retornos futuros, máscaras ni GARCH, así que no pueden usarlos."""
    vista = lab_datos.tabla_para_entradas(meta)
    prohibidas = [c for c in vista.columns if c.startswith(("etiqueta", "retorno_h", "valida", "g_", "varianza", "grilla"))]
    assert not prohibidas
    for v in catalogo().values():
        if v.entradas is not None:
            assert len(v.entradas(vista.copy())) == len(vista), v.nombre


def test_crudos_posteriores_al_limite_se_detienen(monkeypatch):
    falsas = pd.DataFrame({"timestamp": pd.to_datetime(["2026-10-06 15:59", "2026-10-07 09:30"]).tz_localize("America/New_York")})
    monkeypatch.setattr(lab_datos, "leer_crudas", lambda simbolo: falsas)
    with pytest.raises(FechaProhibida):
        lab_datos.construir_tabla("META")


def test_entrenamiento_coincide_con_train_parquet(meta):
    tr = pd.read_parquet("data/processed/train.parquet", filters=[("symbol", "==", "META")])
    sub = meta[meta["tramo"] == "entrenamiento"].reset_index(drop=True)
    assert sub["timestamp"].equals(tr["timestamp"])
    for c in [*BASE_Z, "etiqueta_h10", "etiqueta_h20", "etiqueta_h30", "valida_h10", "valida_h20", "valida_h30"]:
        assert np.array_equal(sub[c].to_numpy(float, na_value=np.nan), tr[c].to_numpy(float, na_value=np.nan), equal_nan=True), c
