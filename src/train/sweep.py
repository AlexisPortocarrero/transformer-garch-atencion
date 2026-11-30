"""Orquestador reanudable. Salta las corridas completas y retoma las cortadas desde su checkpoint.

Uso: python -m src.train.sweep --fase busqueda
     python -m src.train.select
     python -m src.train.sweep --fase semillas
"""

import argparse
import sys

from src.train import determinismo  # noqa: F401, antes de la primera llamada a CUDA

import pandas as pd

from src.data.etiquetas import HORIZONTES
from src.eda.datos import SIMBOLOS
from src.models.arquitectura import VERSIONES
from src.train import registro
from src.train.configs import (
    ALCANCE_DECISION_8,
    ALCANCES,
    SEMILLAS_FINALES,
    VALORES_PROMEDIADOS,
    Corrida,
    Rutas,
    cargar_configuraciones,
    plan_busqueda,
)
from src.train.datos import cargar_accion
from src.train.run import (
    CODIGO_DECISION_11,
    agregar_argumentos_comunes,
    construir_contexto,
    dispositivo,
    ejecutar_corrida,
    predice_siempre_cero,
    rutas_de,
)
from src.train.select import corridas_finales


def plan_semillas(rutas: Rutas, alcance: str | None) -> list[Corrida]:
    if not rutas.seleccion.exists():
        raise FileNotFoundError(f"Falta {rutas.seleccion}. Corre python -m src.train.select antes de la fase semillas")
    seleccion = pd.read_csv(rutas.seleccion)
    declarados = set(seleccion["alcance"])
    if alcance is not None and declarados != {alcance}:
        raise ValueError(f"{rutas.seleccion} tiene el alcance {declarados}, no {alcance}")
    return corridas_finales(seleccion, SEMILLAS_FINALES)


def filtros_validos(alcance: str, simbolo: str | None, horizonte: int | None) -> bool:
    """Un alcance compartido promedia sobre toda la grilla, así que no admite recortar lo que promedia."""
    recortadas = {"simbolo": simbolo, "horizonte": horizonte}
    return all(valor is None or columna in ALCANCES[alcance] for columna, valor in recortadas.items())


def listar_sin_positivos(plan: list[Corrida], rutas: Rutas) -> None:
    """Lee el registro, así que también cuenta las corridas completadas antes de relanzar."""
    casos = []
    for corrida in plan:
        fila = registro.leer(rutas.registro, corrida.identificador)
        if fila is not None and predice_siempre_cero(fila):
            casos.append(corrida.identificador)
    print(f"Excepción del piloto a la decisión 11. {len(casos)} corridas predicen siempre 0 en validación: {casos}")


def ejecutar_plan(plan: list[Corrida], rutas: Rutas, max_epocas: int, sin_detener: bool = False) -> int:
    configuraciones = cargar_configuraciones(rutas.configs)
    pendientes = [c for c in plan if not registro.esta_completa(rutas.registro, c.identificador)]
    print(f"{len(plan)} corridas en el plan, {len(plan) - len(pendientes)} ya completas")
    if not pendientes:
        return 0

    contexto = construir_contexto()
    accion = None
    for numero, corrida in enumerate(pendientes, 1):
        print(f"[{numero}/{len(pendientes)}] {corrida.identificador}")
        if accion is None or accion.simbolo != corrida.simbolo:
            accion = cargar_accion(corrida.simbolo, dispositivo())
        fila = ejecutar_corrida(corrida, accion, configuraciones[corrida.config], contexto, rutas, max_epocas)
        if predice_siempre_cero(fila) and not sin_detener:
            print(
                f"Decisión 11. {corrida.identificador} predice siempre 0 en validación. Se detiene el trabajo. "
                "La corrida queda completa y al relanzar el comando se sigue con la siguiente."
            )
            return CODIGO_DECISION_11
    return 0


def main(lista: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", required=True, choices=("busqueda", "semillas"))
    parser.add_argument("--alcance", choices=ALCANCES, help="Decisión 8. Debe coincidir con la selección.")
    parser.add_argument("--version", type=int, choices=sorted(VERSIONES))
    parser.add_argument("--symbol", choices=SIMBOLOS)
    parser.add_argument("--h", type=int, choices=HORIZONTES)
    parser.add_argument(
        "--sin-detener",
        action="store_true",
        help="Solo para el piloto (decisión 24). La decisión 11 no detiene, y los casos se listan al final.",
    )
    agregar_argumentos_comunes(parser)
    argumentos = parser.parse_args(lista)
    rutas = rutas_de(parser, argumentos)

    if argumentos.fase == "busqueda":
        alcance = argumentos.alcance or ALCANCE_DECISION_8
        if not filtros_validos(alcance, argumentos.symbol, argumentos.h):
            parser.error(f"El alcance {alcance} promedia sobre {sorted(VALORES_PROMEDIADOS)}, no se puede recortar")
        plan = plan_busqueda(argumentos.version, argumentos.symbol, argumentos.h)
    else:
        plan = [
            c
            for c in plan_semillas(rutas, argumentos.alcance)
            if (argumentos.version in (None, c.version))
            and (argumentos.symbol in (None, c.simbolo))
            and (argumentos.h in (None, c.horizonte))
        ]
    codigo = ejecutar_plan(plan, rutas, argumentos.max_epocas, argumentos.sin_detener)
    if argumentos.sin_detener:
        listar_sin_positivos(plan, rutas)
    registro.exportar_csv(rutas.registro, rutas.resultados)
    return codigo


if __name__ == "__main__":
    sys.exit(main())
