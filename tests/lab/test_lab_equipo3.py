"""Pruebas de las variantes del equipo 3. Solo CPU, entradas aleatorias pequeñas, sin datos de mercado."""

import pytest
import torch

from src.lab.bucle import crear_optimizador
from src.lab.modelo import ModeloLab
from src.lab.variante import Variante, buscar
from src.lab.variantes.equipo3 import SIN_INICIO_NEUTRO, VARIANTES
from src.models.arquitectura import CARACTERISTICAS_BASE, Configuracion

PEQUENA = Configuracion(capas=2, cabezas=4, dimension=16)
REFERENCIA_META_H20 = Configuracion(capas=3, cabezas=8, dimension=32)  # configuración 0
LONGITUD = 12
NOMBRES = [v.nombre for v in VARIANTES]


def modelos(variante: Variante, configuracion: Configuracion = PEQUENA, longitud: int = LONGITUD):
    torch.manual_seed(0)
    v1 = ModeloLab(1, configuracion, longitud, CARACTERISTICAS_BASE).eval()
    torch.manual_seed(1)
    v3 = ModeloLab(3, configuracion, longitud, CARACTERISTICAS_BASE, variante.atencion).eval()
    faltan = v3.load_state_dict(v1.state_dict(), strict=False)
    assert not faltan.unexpected_keys
    return v1, v3, set(faltan.missing_keys)


def entradas(lote: int = 3, longitud: int = LONGITUD, semilla: int = 7):
    generador = torch.Generator().manual_seed(semilla)
    x = torch.randn(lote, longitud, CARACTERISTICAS_BASE, generator=generador)
    g = 1.5 * torch.randn(lote, longitud, generator=generador)  # con barras por encima del umbral de extremos
    return x, g


def volatilidad(modelo: ModeloLab, nuevos: set[str]) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in modelo.named_parameters() if n in nuevos}


def fijar(parametros: dict[str, torch.nn.Parameter], neutro: bool, semilla: int = 3) -> None:
    generador = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for p in parametros.values():
            p.copy_(torch.zeros_like(p) if neutro else 0.8 * torch.randn(p.shape, generator=generador))


def test_lista_valida():
    assert 1 <= len(VARIANTES) <= 12
    assert len(set(NOMBRES)) == len(NOMBRES)
    for v in VARIANTES:
        assert v.nombre.startswith("e3_") and v.equipo == 3 and v.solo_version == 3 and v.compite
        assert v.admite(3) and not v.admite(1) and not v.admite(2)
        assert buscar(v.nombre) is v
        assert len(v.firma()) == 16
    assert len({v.firma() for v in VARIANTES}) == len(VARIANTES)
    assert SIN_INICIO_NEUTRO <= set(NOMBRES)


@pytest.mark.parametrize("variante", VARIANTES, ids=NOMBRES)
def test_no_cambia_nada_fuera_de_la_atencion(variante):
    referencia = Variante("x", 3)
    for campo in ("entradas", "longitud", "capas", "cabezas", "dimension", "tasa", "lote", "dropout", "weight_decay",
                  "calentamiento_epocas", "coseno", "recorte", "paciencia", "fraccion_entrenamiento",
                  "muestras_entrenamiento", "barajar_etiquetas"):
        assert getattr(variante, campo) == getattr(referencia, campo), campo


@pytest.mark.parametrize("variante", VARIANTES, ids=NOMBRES)
def test_neutra_reproduce_v1(variante):
    v1, v3, nuevos = modelos(variante)
    parametros = volatilidad(v3, nuevos)
    assert parametros and set(parametros) == nuevos
    fijar(parametros, neutro=True)
    x, g = entradas()
    with torch.no_grad():
        salida_1, pesos_1 = v1.atender(x, g)
        salida_3, pesos_3 = v3.atender(x, g)
    assert torch.equal(salida_1, salida_3)
    assert all(torch.equal(a, b) for a, b in zip(pesos_1, pesos_3))
    assert pesos_3[0].shape == (3, PEQUENA.cabezas, LONGITUD, LONGITUD)


@pytest.mark.parametrize("variante", VARIANTES, ids=NOMBRES)
def test_neutra_reproduce_v1_en_la_configuracion_de_referencia(variante):
    v1, v3, nuevos = modelos(variante, REFERENCIA_META_H20, 60)
    fijar(volatilidad(v3, nuevos), neutro=True)
    x, g = entradas(lote=4, longitud=60)
    with torch.no_grad():
        assert torch.equal(v1(x, g), v3(x, g))


@pytest.mark.parametrize("variante", [v for v in VARIANTES if v.nombre not in SIN_INICIO_NEUTRO],
                         ids=[n for n in NOMBRES if n not in SIN_INICIO_NEUTRO])
def test_inicio_neutro(variante):
    """Sin tocar nada, la variante recién creada ya da la salida de V1 con los mismos pesos comunes."""
    v1, v3, _ = modelos(variante)
    x, g = entradas()
    with torch.no_grad():
        assert torch.equal(v1(x, g), v3(x, g))


def test_aditiva_init_no_empieza_neutra():
    variante = buscar("e3_aditiva_init")
    v1, v3, _ = modelos(variante)
    x, g = entradas()
    with torch.no_grad():
        assert not torch.equal(v1(x, g), v3(x, g))
    for bloque in v3.bloques:
        assert torch.equal(bloque.atencion.lambdas.detach(), torch.linspace(-0.5, 0.5, PEQUENA.cabezas))


@pytest.mark.parametrize("variante", VARIANTES, ids=NOMBRES)
def test_misma_inicializacion_que_v1_con_la_misma_semilla(variante):
    """Los pesos comunes y el generador global quedan como en V1, para parear por semilla."""
    torch.manual_seed(5)
    v1 = ModeloLab(1, PEQUENA, LONGITUD, CARACTERISTICAS_BASE)
    estado_1 = torch.get_rng_state()
    torch.manual_seed(5)
    v3 = ModeloLab(3, PEQUENA, LONGITUD, CARACTERISTICAS_BASE, variante.atencion)
    assert torch.equal(estado_1, torch.get_rng_state())
    pesos_3 = v3.state_dict()
    for nombre, valor in v1.state_dict().items():
        assert torch.equal(valor, pesos_3[nombre]), nombre


@pytest.mark.parametrize("variante", VARIANTES, ids=NOMBRES)
def test_no_neutra_cambia_la_salida_y_depende_de_g(variante):
    v1, v3, nuevos = modelos(variante)
    fijar(volatilidad(v3, nuevos), neutro=False)
    x, g = entradas()
    _, otra_g = entradas(semilla=11)
    with torch.no_grad():
        salida = v3(x, g)
        assert not torch.equal(salida, v1(x, g))
        assert not torch.allclose(salida, v3(x, otra_g))
    # V1 no depende de g, la diferencia viene solo de la atención de la variante
    with torch.no_grad():
        assert torch.equal(v1(x, g), v1(x, otra_g))


@pytest.mark.parametrize("variante", VARIANTES, ids=NOMBRES)
def test_gradiente_llega_a_los_parametros_de_volatilidad(variante):
    _, v3, nuevos = modelos(variante)
    x, g = entradas()
    # Desde el inicio, al menos un parámetro de volatilidad de cada capa recibe gradiente
    v3.train()
    v3(x, g).square().sum().backward()
    for indice in range(PEQUENA.capas):
        prefijo = f"bloques.{indice}.atencion."
        normas = [p.grad.abs().sum().item() for n, p in v3.named_parameters()
                  if n in nuevos and n.startswith(prefijo) and p.grad is not None]
        assert normas and max(normas) > 0, prefijo
    # Fuera del punto neutro, todos reciben gradiente
    v3.zero_grad(set_to_none=True)
    fijar(volatilidad(v3, nuevos), neutro=False)
    v3(x, g).square().sum().backward()
    for nombre, p in volatilidad(v3, nuevos).items():
        assert p.grad is not None and p.grad.abs().sum().item() > 0, nombre


@pytest.mark.parametrize("variante", VARIANTES, ids=NOMBRES)
def test_optimizador_sin_weight_decay_para_volatilidad(variante):
    _, v3, nuevos = modelos(variante)
    tasa = 1e-4
    optimizador = crear_optimizador(v3, tasa, variante)
    resto, grupo_volatilidad = optimizador.param_groups
    ids_volatilidad = {id(p) for p in grupo_volatilidad["params"]}
    assert ids_volatilidad == {id(p) for p in volatilidad(v3, nuevos).values()}
    assert not ids_volatilidad & {id(p) for p in resto["params"]}
    assert grupo_volatilidad["weight_decay"] == 0.0
    assert grupo_volatilidad["lr"] == pytest.approx(tasa * variante.tasa_volatilidad)
    assert resto["weight_decay"] == variante.weight_decay and resto["lr"] == tasa
    assert len(ids_volatilidad) + len(resto["params"]) == len(list(v3.parameters()))


def test_costo_de_la_atencion_por_constantes():
    """Ninguna variante agrega más de 2 % de parámetros a la configuración de referencia."""
    torch.manual_seed(0)
    base = sum(p.numel() for p in ModeloLab(1, REFERENCIA_META_H20, 60, CARACTERISTICAS_BASE).parameters())
    for variante in VARIANTES:
        torch.manual_seed(0)
        modelo = ModeloLab(3, REFERENCIA_META_H20, 60, CARACTERISTICAS_BASE, variante.atencion)
        assert sum(p.numel() for p in modelo.parameters()) <= 1.02 * base, variante.nombre
