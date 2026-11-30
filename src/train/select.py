"""Elige la configuración con menor pérdida de validación (decisión 26) y escribe results/train/seleccion.csv.

Uso: python -m src.train.select --alcance version_accion_horizonte
"""

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from src.train import registro
from src.train.configs import (
    ALCANCE_DECISION_8,
    ALCANCES,
    NUMERO_CONFIGURACIONES,
    SEMILLA_BUSQUEDA,
    TODAS,
    VALORES_PROMEDIADOS,
    Corrida,
    Rutas,
)


def seleccionar(alcance: str, rutas: Rutas) -> pd.DataFrame:
    """Un grupo con corridas debe tener todas las combinaciones que promedia. En un empate gana la configuración menor."""
    filas = pd.DataFrame(registro.completas_con_semilla(rutas.registro, SEMILLA_BUSQUEDA))
    if filas.empty:
        raise ValueError("No hay corridas de búsqueda completas en el registro")

    claves = list(ALCANCES[alcance])
    promediadas = [c for c in VALORES_PROMEDIADOS if c not in claves]
    esperadas = NUMERO_CONFIGURACIONES
    for columna in promediadas:
        esperadas *= len(VALORES_PROMEDIADOS[columna])

    elegidas = []
    for grupo, parte in filas.groupby(claves):
        if len(parte) != esperadas:
            raise ValueError(f"Grupo {grupo} de {alcance}: {len(parte)} corridas de {esperadas}. Falta terminar la búsqueda")
        promedio = parte.groupby("config")["perdida_validacion"].mean().sort_index()
        elegidas.append(
            {
                "alcance": alcance,
                **dict(zip(claves, grupo)),
                **{c: TODAS for c in promediadas},
                "config": int(promedio.idxmin()),
                "perdida_validacion_promedio": promedio.min(),
                "corridas_promediadas": esperadas // NUMERO_CONFIGURACIONES,
            }
        )
    columnas = ["alcance", "version", "simbolo", "horizonte", "config", "perdida_validacion_promedio", "corridas_promediadas"]
    return pd.DataFrame(elegidas)[columnas]


def corridas_finales(seleccion: pd.DataFrame, semillas: tuple[int, ...]) -> list[Corrida]:
    """Expande cada fila a sus acciones y horizontes. Ordenado por acción, para cargar cada acción una sola vez."""
    corridas = []
    for fila in seleccion.itertuples():
        simbolos = VALORES_PROMEDIADOS["simbolo"] if fila.simbolo == TODAS else (fila.simbolo,)
        horizontes = VALORES_PROMEDIADOS["horizonte"] if str(fila.horizonte) == TODAS else (int(fila.horizonte),)
        corridas += [Corrida(int(fila.version), s, h, int(fila.config), n) for s, h, n in product(simbolos, horizontes, semillas)]
    orden = VALORES_PROMEDIADOS["simbolo"]
    return sorted(corridas, key=lambda c: (orden.index(c.simbolo), c.horizonte, c.version, c.semilla))


def main(lista: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alcance", choices=ALCANCES, default=ALCANCE_DECISION_8)
    parser.add_argument("--salida", type=Path)
    argumentos = parser.parse_args(lista)
    rutas = Rutas.bajo(argumentos.salida) if argumentos.salida else Rutas()
    tabla = seleccionar(argumentos.alcance, rutas)
    rutas.seleccion.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(rutas.seleccion, index=False, lineterminator="\n")
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
