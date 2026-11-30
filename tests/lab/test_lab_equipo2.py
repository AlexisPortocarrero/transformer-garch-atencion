"""Pruebas de las variantes del equipo 2. Solo CPU, sin datos de mercado."""

import math
from dataclasses import fields, replace

import pytest
import torch

from src.lab import bucle
from src.lab.cola import hiperparametros
from src.lab.datos import DatosAccion
from src.lab.modelo import ModeloLab
from src.lab.variante import REFERENCIA, Variante, buscar, catalogo
from src.lab.variantes.equipo2 import PACIENCIA_RONDA_2, VARIANTES
from src.models.arquitectura import CARACTERISTICAS_BASE, LONGITUD_SECUENCIA, contar_parametros

PARES = [(s, h) for s in ("META", "NVDA", "MSFT") for h in (10, 20, 30)]
CAMPOS_EQUIPO_2 = {"capas", "cabezas", "dimension", "tasa", "lote", "dropout", "weight_decay",
                   "calentamiento_epocas", "coseno", "recorte", "paciencia"}
CAMPOS_PROPIOS = {"nombre", "equipo", "descripcion"}


def modelo_de(variante: Variante, simbolo: str, h: int, version: int) -> ModeloLab:
    hp = hiperparametros(simbolo, h, variante)
    torch.manual_seed(0)
    return ModeloLab(version, hp.arquitectura(), variante.longitud, CARACTERISTICAS_BASE, variante.atencion)


def test_lista_valida():
    nombres = [v.nombre for v in VARIANTES]
    assert 1 <= len(VARIANTES) <= 12
    assert len(set(nombres)) == len(nombres)
    assert all(n.startswith("e2_") for n in nombres)
    assert all(v.equipo == 2 and v.compite for v in VARIANTES)
    assert set(catalogo(("equipo2",))) == set(nombres)
    assert all(buscar(n).nombre == n for n in nombres)
    assert PACIENCIA_RONDA_2.nombre not in nombres


@pytest.mark.parametrize("variante", [*VARIANTES, PACIENCIA_RONDA_2], ids=lambda v: v.nombre)
def test_solo_cambia_campos_del_equipo_2(variante):
    cambiados = {c.name for c in fields(Variante) if getattr(variante, c.name) != getattr(REFERENCIA, c.name)}
    assert cambiados - CAMPOS_PROPIOS, "la variante no cambia nada"
    assert cambiados - CAMPOS_PROPIOS <= CAMPOS_EQUIPO_2
    assert variante.longitud == LONGITUD_SECUENCIA and variante.entradas is None and variante.atencion is None


@pytest.mark.parametrize("variante", VARIANTES, ids=lambda v: v.nombre)
def test_cambia_algo_en_la_ronda_1(variante):
    """En META, h = 20 cada variante difiere de la referencia, en la configuración o en el bucle."""
    misma_configuracion = hiperparametros("META", 20, variante) == hiperparametros("META", 20, REFERENCIA)
    mismo_bucle = all(getattr(variante, c) == getattr(REFERENCIA, c)
                      for c in ("weight_decay", "calentamiento_epocas", "coseno", "recorte"))
    assert not (misma_configuracion and mismo_bucle)


@pytest.mark.parametrize("variante", VARIANTES, ids=lambda v: v.nombre)
@pytest.mark.parametrize("simbolo,h", PARES)
def test_modelo_valido_en_los_9_pares(variante, simbolo, h):
    hp = hiperparametros(simbolo, h, variante)
    assert hp.dimension % hp.cabezas == 0
    x = torch.randn(3, variante.longitud, CARACTERISTICAS_BASE, generator=torch.Generator().manual_seed(1))
    g = torch.randn(3, variante.longitud, generator=torch.Generator().manual_seed(2))
    for version in (1, 2, 3):
        modelo = modelo_de(variante, simbolo, h, version).eval()
        with torch.no_grad():
            salida = modelo(x, g)
        assert salida.shape == (3,) and torch.isfinite(salida).all()
        optimizador = bucle.crear_optimizador(modelo, hp.tasa, variante)
        assert optimizador.param_groups[0]["weight_decay"] == variante.weight_decay
        assert optimizador.param_groups[1]["weight_decay"] == 0.0
        if version == 3:
            lambdas = {id(b.atencion.lambdas) for b in modelo.bloques}
            assert {id(p) for p in optimizador.param_groups[1]["params"]} == lambdas


def test_referencia_meta_h20_es_la_configuracion_0():
    hp = hiperparametros("META", 20, REFERENCIA)
    assert (hp.capas, hp.cabezas, hp.dimension, hp.tasa, hp.lote, hp.dropout) == (3, 8, 32, 1e-4, 1024, 0.0)


def test_conteo_de_parametros():
    ref = contar_parametros(modelo_de(REFERENCIA, "META", 20, 1))
    assert ref == 38_369  # docs/fichas_modelo/version_1.md, META h = 20
    cuenta = {v.nombre: contar_parametros(modelo_de(v, "META", 20, 1)) for v in VARIANTES}
    for nombre in ("e2_dropout_02", "e2_dropout_01", "e2_wd_01", "e2_wd_1", "e2_recorte_1", "e2_calentamiento",
                   "e2_calentamiento_coseno", "e2_coseno", "e2_lote_512", "e2_cabezas_2"):
        assert cuenta[nombre] == ref  # las cabezas no cambian el número de pesos en V1
    assert cuenta["e2_capas_1"] < ref < cuenta["e2_dimension_64"] < 4 * ref
    # en V3 cada capa suma un λ por cabeza
    v3 = contar_parametros(modelo_de(buscar("e2_cabezas_2"), "META", 20, 3))
    assert v3 - cuenta["e2_cabezas_2"] == 3 * 2
    for variante in VARIANTES:
        for simbolo, h in PARES:
            assert 5_000 < contar_parametros(modelo_de(variante, simbolo, h, 1)) < 700_000


def curva(variante: Variante, pasos_epoca: int, max_epocas: int) -> list[float]:
    return [bucle.factor_tasa(p, pasos_epoca, max_epocas, variante) for p in range(pasos_epoca * max_epocas + 50)]


def test_factor_tasa_referencia_y_sin_calendario():
    for v in [REFERENCIA, *(v for v in VARIANTES if not v.coseno and not v.calentamiento_epocas)]:
        assert set(curva(v, 100, 8)) == {1.0}


def test_factor_tasa_calentamiento():
    v = buscar("e2_calentamiento")
    c = curva(v, 100, 8)
    assert c[0] == pytest.approx(1 / 50) and c[24] == pytest.approx(0.5) and c[49] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(c[:49], c[1:50]))
    assert set(c[50:]) == {1.0}
    # el calentamiento se mide en épocas, no depende del máximo de la ronda
    assert curva(v, 100, 50)[:400] == c[:400]


def test_factor_tasa_coseno():
    v = buscar("e2_coseno")
    c = curva(v, 100, 8)
    assert c[0] == 1.0 and c[400] == pytest.approx(0.5) and c[800] == pytest.approx(0.0, abs=1e-12)
    assert all(a >= b for a, b in zip(c, c[1:]))
    assert all(x == pytest.approx(0.0, abs=1e-12) for x in c[800:])
    # con 50 épocas el coseno apenas baja en las primeras épocas, que son las que se eligen en la ronda 2
    c50 = curva(v, 100, 50)
    assert c50[600] == pytest.approx(0.5 * (1 + math.cos(math.pi * 600 / 5000)))
    assert c50[600] > 0.96 and c[600] < 0.15


def test_factor_tasa_calentamiento_coseno():
    v = buscar("e2_calentamiento_coseno")
    c = curva(v, 100, 8)
    assert c[0] == pytest.approx(1 / 50) and c[49] == pytest.approx(1.0) and c[50] == pytest.approx(1.0)
    assert c[50 + 375] == pytest.approx(0.5)
    assert c[800] == pytest.approx(0.0, abs=1e-12)
    assert max(c) == pytest.approx(1.0)


def datos_falsos(muestras: int = 96, h: int = 20) -> DatosAccion:
    barras = muestras + LONGITUD_SECUENCIA - 1
    generador = torch.Generator().manual_seed(3)
    etiquetas = (torch.rand(barras, generator=generador) < 0.4).float()
    filas = torch.arange(LONGITUD_SECUENCIA - 1, barras)
    return DatosAccion("META", LONGITUD_SECUENCIA, torch.randn(barras, CARACTERISTICAS_BASE, generator=generador),
                       torch.randn(barras, generator=generador), {h: etiquetas},
                       {("entrenamiento", h): filas, ("va", h): filas[:32], ("vb", h): filas[32:64]})


@pytest.mark.parametrize("variante", VARIANTES, ids=lambda v: v.nombre)
def test_una_epoca_en_cpu(variante):
    """El bucle del laboratorio acepta cada variante y deja la tasa base al terminar la época."""
    hp = replace(hiperparametros("META", 20, variante), lote=32)
    datos = datos_falsos()
    modelo = ModeloLab(3, hp.arquitectura(), variante.longitud, datos.entradas, variante.atencion)
    optimizador = bucle.crear_optimizador(modelo, hp.tasa, variante)
    estado = bucle.EstadoLab()
    perdida = bucle.pasar_epoca(modelo, optimizador, datos, 20, hp, variante, torch.Generator().manual_seed(0),
                                estado, max_epocas=8)
    assert math.isfinite(perdida) and estado.paso == 3
    assert [g["lr"] for g in optimizador.param_groups] == [hp.tasa, hp.tasa * variante.tasa_volatilidad]
