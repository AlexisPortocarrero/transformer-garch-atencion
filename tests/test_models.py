import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.eda.datos import RAIZ
from src.models.alarma import epoca_trivial, proporcion_positivos
from src.models.arquitectura import (
    Configuracion,
    EncoderClasificador,
    VERSIONES,
    atencion_producto_punto,
    contar_parametros,
)
from src.models.build import tabla_parametros
from src.models.espacio import ESPACIO_BUSQUEDA

CONFIGURACION = Configuracion(capas=3, cabezas=4, dimension=32, dropout=0.1)
LONGITUD = 60
DISPOSITIVOS = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="sin GPU"))]
PROCESADOS = RAIZ / "data/processed"


def crear(version: int, semilla: int = 0, configuracion: Configuracion = CONFIGURACION) -> EncoderClasificador:
    torch.manual_seed(semilla)
    return EncoderClasificador(version, configuracion)


def lote(semilla: int = 1, tamano: int = 8, dispositivo: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    generador = torch.Generator().manual_seed(semilla)
    x = torch.randn(tamano, LONGITUD, 4, generator=generador)
    g = torch.randn(tamano, LONGITUD, generator=generador)
    return x.to(dispositivo), g.to(dispositivo)


def lambdas(modelo: EncoderClasificador) -> list[nn.Parameter]:
    return [b.atencion.lambdas for b in modelo.bloques]


def fijar_lambdas(modelo: EncoderClasificador, valor: float) -> None:
    with torch.no_grad():
        for l in lambdas(modelo):
            l.fill_(valor)


def v3_con_pesos_de_v1(dispositivo: str = "cpu") -> tuple[EncoderClasificador, EncoderClasificador]:
    v1 = crear(1)
    v3 = crear(3, semilla=99)
    resultado = v3.load_state_dict(v1.state_dict(), strict=False)
    assert sorted(resultado.missing_keys) == [f"bloques.{i}.atencion.lambdas" for i in range(CONFIGURACION.capas)]
    assert resultado.unexpected_keys == []
    return v1.to(dispositivo), v3.to(dispositivo)


@pytest.mark.parametrize("dispositivo", DISPOSITIVOS)
def test_lambda_cero_da_exactamente_la_salida_de_la_version_1(dispositivo):
    v1, v3 = v3_con_pesos_de_v1(dispositivo)
    assert all((l == 0).all() for l in lambdas(v3))
    x, g = lote(dispositivo=dispositivo)
    v1.eval(), v3.eval()
    with torch.no_grad():
        salida_v1, salida_v3 = v1(x, g), v3(x, g)
    assert salida_v1.dtype == torch.float32
    assert torch.equal(salida_v1, salida_v3)


def test_lambda_cero_tambien_es_igual_con_dropout_activo_y_la_misma_semilla():
    v1, v3 = v3_con_pesos_de_v1()
    x, g = lote()
    torch.manual_seed(5)
    salida_v1 = v1(x, g)
    torch.manual_seed(5)
    assert torch.equal(salida_v1, v3(x, g))


def test_lambda_distinto_de_cero_cambia_la_salida():
    v1, v3 = v3_con_pesos_de_v1()
    fijar_lambdas(v3, 0.5)
    x, g = lote()
    v1.eval(), v3.eval()
    with torch.no_grad():
        assert (v1(x, g) - v3(x, g)).abs().max() > 1e-4


def test_gradiente_de_lambda_no_es_cero_en_ninguna_capa_partiendo_de_cero():
    v3 = crear(3).eval()
    x, g = lote()
    v3(x, g).sum().backward()
    for l in lambdas(v3):
        assert l.grad.shape == (CONFIGURACION.cabezas,)
        assert (l.grad != 0).all()


def test_cada_capa_tiene_sus_propios_lambda():
    v3 = crear(3)
    ids = {id(l) for l in lambdas(v3)}
    assert len(ids) == CONFIGURACION.capas
    assert all(l.numel() == CONFIGURACION.cabezas for l in lambdas(v3))


def test_dimensiones_de_las_matrices_de_atencion_iguales_en_las_tres_versiones():
    x, g = lote(tamano=8)
    for version in VERSIONES:
        _, pesos = crear(version).atender(x, g)
        assert len(pesos) == 3
        for p in pesos:
            assert p.shape == (8, 4, 60, 60)
            assert torch.allclose(p.sum(dim=-1), torch.ones(8, 4, 60))


def test_atencion_a_mano_suma_el_sesgo_antes_del_softmax():
    q = torch.tensor([[1.0, 0.0]])
    k = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v = torch.tensor([[10.0], [20.0]])
    # logits sin sesgo 1/√2 y 0. El sesgo 0 y 1/√2 los iguala, de modo que los pesos son 0,5 y 0,5.
    sesgo = torch.tensor([[0.0, 2**-0.5]])
    salida, pesos = atencion_producto_punto(q, k, v, sesgo, nn.Identity())
    assert pesos[0].tolist() == pytest.approx([0.5, 0.5])
    assert salida[0].tolist() == pytest.approx([15.0])


def test_sesgo_de_la_version_3_depende_de_la_barra_atendida_y_de_la_cabeza():
    atencion = crear(3, configuracion=Configuracion(capas=1, cabezas=2, dimension=32)).bloques[0].atencion
    with torch.no_grad():
        atencion.lambdas.copy_(torch.tensor([2.0, -1.0]))
    sesgo = atencion.sesgo(torch.tensor([[1.0, 3.0, -2.0]]))
    assert sesgo.tolist() == [[[[2.0, 6.0, -4.0]], [[-1.0, -3.0, 2.0]]]]


@pytest.mark.parametrize("version", [1, 2])
def test_sesgo_es_de_ceros_float_en_las_versiones_1_y_2(version):
    atencion = crear(version).bloques[0].atencion
    sesgo = atencion.sesgo(torch.ones(8, LONGITUD))
    assert sesgo.dtype == torch.float32
    assert sesgo.shape == (8, 4, 1, LONGITUD)
    assert (sesgo == 0).all()
    assert atencion.lambdas is None


def test_g_solo_llega_por_su_punto_de_entrada():
    x, g = lote()
    otra_g = g + 1.0
    v1, v2, v3 = crear(1).eval(), crear(2).eval(), crear(3).eval()
    fijar_lambdas(v3, 0.5)
    with torch.no_grad():
        assert torch.equal(v1(x, g), v1(x, otra_g))
        assert not torch.equal(v2(x, g), v2(x, otra_g))
        assert not torch.equal(v3(x, g), v3(x, otra_g))


def test_version_2_recibe_cinco_entradas_y_las_otras_cuatro():
    assert [crear(v).proyeccion.in_features for v in (1, 2, 3)] == [4, 5, 4]


@pytest.mark.parametrize("version", [1, 2, 3])
def test_misma_semilla_misma_salida(version):
    x, g = lote()
    a, b = crear(version, semilla=7), crear(version, semilla=7)
    torch.manual_seed(11)
    salida_a = a(x, g)
    torch.manual_seed(11)
    assert torch.equal(salida_a, b(x, g))
    assert not torch.equal(crear(version, semilla=8).eval()(x, g), a.eval()(x, g))


def test_conteo_de_parametros_a_mano():
    c = Configuracion(capas=1, cabezas=2, dimension=32)
    # Proyección 160, q k v y salida 4224, red densa 8352, tres normas 192, cabeza 33.
    assert contar_parametros(crear(1, configuracion=c)) == 12961
    assert contar_parametros(crear(2, configuracion=c)) == 12961 + 32
    assert contar_parametros(crear(3, configuracion=c)) == 12961 + 2


def test_tabla_de_parametros_cubre_el_espacio():
    tabla = tabla_parametros()
    assert len(tabla) == 36
    assert ((tabla["version_2"] - tabla["version_1"]) == tabla["dimension"]).all()
    assert ((tabla["version_3"] - tabla["version_1"]) == tabla["capas"] * tabla["cabezas"]).all()
    assert tabla[["capas", "cabezas", "dimension"]].drop_duplicates().shape[0] == 36


def test_todas_las_dimensiones_del_espacio_son_divisibles_por_las_cabezas():
    assert all(d % h == 0 for d in ESPACIO_BUSQUEDA["dimension"] for h in ESPACIO_BUSQUEDA["cabezas"])


def test_proporcion_de_positivos_usa_el_umbral_de_decision():
    logits = torch.tensor([1.0, 0.0, -1.0, 2.0])
    assert proporcion_positivos(logits, 0.5) == 0.5  # logit 0 no supera 0,5
    assert proporcion_positivos(logits, 0.3) == 0.75  # logit de 0,3 es -0,8473


def test_alarma_de_epoca_trivial_es_estricta_en_sus_limites():
    assert epoca_trivial(0.96)
    assert epoca_trivial(0.04)
    assert not epoca_trivial(0.95)
    assert not epoca_trivial(0.05)
    assert not epoca_trivial(0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sin GPU")
@pytest.mark.parametrize("version", [1, 2, 3])
def test_paso_adelante_y_atras_en_gpu_con_lote_real(version):
    if not (PROCESADOS / "train.parquet").exists():
        pytest.skip("data/processed no disponible")
    columnas = ["symbol", "retorno_z", "rango_z", "log_volumen_z", "minuto_z", "etiqueta_h10", "valida_h10"]
    datos = pd.read_parquet(PROCESADOS / "train.parquet", columns=columnas)
    datos["g_varianza"] = pd.read_parquet(PROCESADOS / "garch_train.parquet", columns=["g_varianza"])["g_varianza"].to_numpy()
    amzn = datos[datos["symbol"] == "AMZN"].reset_index(drop=True)
    finales = amzn.index[amzn["valida_h10"]][:32]
    filas = [amzn.iloc[i - LONGITUD + 1 : i + 1] for i in finales]
    x = torch.tensor(np.stack([f[["retorno_z", "rango_z", "log_volumen_z", "minuto_z"]].to_numpy() for f in filas]), dtype=torch.float32)
    g = torch.tensor(np.stack([f["g_varianza"].to_numpy() for f in filas]), dtype=torch.float32)
    y = torch.tensor(amzn.loc[finales, "etiqueta_h10"].to_numpy(), dtype=torch.float32)
    assert x.shape == (32, 60, 4) and x.isfinite().all() and g.isfinite().all()

    modelo = crear(version).to("cuda")
    logits = modelo(x.to("cuda"), g.to("cuda"))
    perdida = nn.BCEWithLogitsLoss()(logits, y.to("cuda"))
    perdida.backward()

    assert logits.device.type == "cuda" and logits.shape == (32,)
    assert perdida.isfinite()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in modelo.parameters())
