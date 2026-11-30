"""Variantes del equipo 1, datos y entradas. Hipótesis y fuentes en docs/lab/equipos/equipo1/hipotesis.md.

VARIANTES va en orden de prioridad. Las 12 de PRIORITARIAS son las de la ronda 1. Las de EXTRAS
llevan "[extra]" en la descripción y solo corren si el diagnóstico muestra techo en los datos.
Cada función de entradas es de nivel de módulo y con nombre propio, para que la firma de la
variante (src.lab.variante.Variante.firma) dependa de su código y no de una dirección de memoria.
"""

from src.lab.variante import Variante
from src.lab.variantes.equipo1 import entradas as e


def entradas_retornos(tabla):
    return e.armar(e.base(tabla), e.retornos(tabla, (5, 15)))


def entradas_volumen_relativo(tabla):
    return e.armar(e.base(tabla), {"volumen_rel": e.volumen_relativo(tabla)})


def entradas_volatilidad(tabla):
    return e.armar(e.base(tabla), e.volatilidades(tabla, (15, 60)))


def entradas_volumen_volatilidad(tabla):
    return e.armar(e.base(tabla), {"volumen_rel": e.volumen_relativo(tabla), **e.volatilidades(tabla, (15, 60))})


def entradas_volatilidad_periodica(tabla):
    return e.armar(e.base(tabla), {"volumen_rel": e.volumen_relativo(tabla), **e.volatilidades(tabla, (15, 60), True)})


def entradas_multi(tabla):
    return e.armar(
        e.base(tabla),
        {**e.retornos(tabla, (5, 15)), "volumen_rel": e.volumen_relativo(tabla), **e.volatilidades(tabla, (15, 60))},
    )


def entradas_sesion(tabla):
    return e.base_por_sesion(tabla)


def entradas_sesion_multi(tabla):
    return e.armar(
        e.base_por_sesion(tabla),
        {**e.retornos(tabla, (5, 15)), "volumen_rel": e.volumen_relativo(tabla), **e.volatilidades(tabla, (15, 60))},
    )


def entradas_apertura(tabla):
    return e.armar(e.base(tabla), {"r_apertura": e.retorno_desde_apertura(tabla), **e.retornos(tabla, (5, 15))})


def entradas_retornos_largos(tabla):
    return e.armar(e.base(tabla), e.retornos(tabla, (30, 60)))


def entradas_vwap(tabla):
    barra, sesion = e.distancia_vwap(tabla)
    return e.armar(e.base(tabla), {"vwap_barra": barra, "vwap_sesion": sesion})


def entradas_operaciones(tabla):
    operaciones, tamano = e.operaciones_relativas(tabla)
    return e.armar(e.base(tabla), {"operaciones_rel": operaciones, "tamano_rel": tamano})


def entradas_todo(tabla):
    barra, sesion = e.distancia_vwap(tabla)
    operaciones, tamano = e.operaciones_relativas(tabla)
    return e.armar(
        e.base(tabla),
        {
            **e.retornos(tabla, (5, 15)),
            "r_apertura": e.retorno_desde_apertura(tabla),
            "volumen_rel": e.volumen_relativo(tabla),
            **e.volatilidades(tabla, (15, 60)),
            "vwap_barra": barra,
            "vwap_sesion": sesion,
            "operaciones_rel": operaciones,
            "tamano_rel": tamano,
        },
    )


def _v(nombre: str, descripcion: str, entradas=None, longitud: int = 60) -> Variante:
    return Variante(nombre, 1, descripcion, entradas=entradas, longitud=longitud)


PRIORITARIAS = [
    _v("e1_multi", "Base más r5, r15, volumen relativo al minuto, volatilidad realizada a 15 y 60", entradas_multi),
    _v("e1_rv", "Base más volatilidad realizada de la sesión a 15 y 60 minutos", entradas_volatilidad),
    _v("e1_volrel", "Base más ln(volumen) relativo a su media del minuto de sesión en entrenamiento", entradas_volumen_relativo),
    _v("e1_r5_r15", "Base más retornos a 5 y 15 minutos sumados dentro de la sesión", entradas_retornos),
    _v("e1_l120", "Entradas base con ventana de 120 barras", longitud=120),
    _v("e1_sesion", "Retorno, rango y ln(volumen) normalizados con la sesión anterior, más minuto_z", entradas_sesion),
    _v("e1_multi_l120", "e1_multi con ventana de 120 barras", entradas_multi, 120),
    _v("e1_volrel_rv", "Base más volumen relativo y volatilidad realizada a 15 y 60", entradas_volumen_volatilidad),
    _v("e1_rv_periodica", "Base más volumen relativo y volatilidad realizada ajustada por minuto de sesión", entradas_volatilidad_periodica),
    _v("e1_sesion_multi", "e1_sesion más r5, r15, volumen relativo y volatilidad realizada", entradas_sesion_multi),
    _v("e1_apertura", "Base más retorno desde la apertura, r5 y r15", entradas_apertura),
    _v("e1_l240", "Entradas base con ventana de 240 barras", longitud=240),
]

EXTRAS = [
    _v("e1_multi_l240", "[extra] e1_multi con ventana de 240 barras", entradas_multi, 240),
    _v("e1_r5_r15_l120", "[extra] e1_r5_r15 con ventana de 120 barras", entradas_retornos, 120),
    _v("e1_rv_l120", "[extra] e1_rv con ventana de 120 barras", entradas_volatilidad, 120),
    _v("e1_sesion_l120", "[extra] e1_sesion con ventana de 120 barras", entradas_sesion, 120),
    _v("e1_r30_r60", "[extra] Base más retornos a 30 y 60 minutos sumados dentro de la sesión", entradas_retornos_largos),
    _v("e1_vwap", "[extra] Base más distancia del cierre al vwap de la barra y al vwap acumulado de la sesión", entradas_vwap),
    _v("e1_operaciones", "[extra] Base más número de operaciones y volumen por operación relativos al minuto", entradas_operaciones),
    _v("e1_todo", "[extra] e1_multi más retorno desde la apertura, vwap y operaciones", entradas_todo),
]

VARIANTES = PRIORITARIAS + EXTRAS
