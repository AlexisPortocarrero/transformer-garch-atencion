"""Las 20 configuraciones se sortean una sola vez y las tres versiones usan las mismas (decisión 13)."""

import json
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from src.data.etiquetas import HORIZONTES
from src.eda.datos import RAIZ, SIMBOLOS
from src.models.arquitectura import Configuracion, VERSIONES
from src.models.espacio import ESPACIO_BUSQUEDA

NUMERO_CONFIGURACIONES = 20
SEMILLA_SORTEO = 42
SEMILLA_BUSQUEDA = 42  # decisión 15
SEMILLAS_FINALES = (0, 1, 2)  # decisión 15

# Columnas que definen un grupo de selección. Lo que falta se promedia (decisión 8).
ALCANCES = {
    "version_accion_horizonte": ("version", "simbolo", "horizonte"),
    "version_horizonte": ("version", "horizonte"),
    "version": ("version",),
}
ALCANCE_DECISION_8 = "version_accion_horizonte"
VALORES_PROMEDIADOS = {"simbolo": SIMBOLOS, "horizonte": HORIZONTES}
TODAS = "todas"


@dataclass(frozen=True)
class Hiperparametros:
    capas: int
    cabezas: int
    dimension: int
    tasa: float
    lote: int
    dropout: float

    def arquitectura(self) -> Configuracion:
        return Configuracion(self.capas, self.cabezas, self.dimension, self.dropout)


@dataclass(frozen=True)
class Corrida:
    version: int
    simbolo: str
    horizonte: int
    config: int
    semilla: int

    @property
    def identificador(self) -> str:
        return f"v{self.version}_{self.simbolo}_h{self.horizonte}_c{self.config:02d}_s{self.semilla}"


@dataclass(frozen=True)
class Rutas:
    resultados: Path = RAIZ / "results/train"
    checkpoints: Path = RAIZ / "data/checkpoints"
    logs: Path = RAIZ / "data/logs"

    @classmethod
    def bajo(cls, raiz: Path) -> "Rutas":
        return cls(raiz / "results", raiz / "checkpoints", raiz / "logs")

    @property
    def registro(self) -> Path:
        return self.resultados / "registro/registro.sqlite"

    @property
    def configs(self) -> Path:
        return self.resultados / "configs.json"

    @property
    def seleccion(self) -> Path:
        return self.resultados / "seleccion.csv"


def sortear() -> list[Hiperparametros]:
    claves = ("capas", "cabezas", "dimension", "tasa", "lote", "dropout")
    combinaciones = list(product(*(ESPACIO_BUSQUEDA[c] for c in claves)))
    elegidas = random.Random(SEMILLA_SORTEO).sample(combinaciones, NUMERO_CONFIGURACIONES)
    return [Hiperparametros(*c) for c in elegidas]


def cargar_configuraciones(ruta: Path) -> list[Hiperparametros]:
    """Lee el sorteo guardado. Solo sortea si el archivo no existe."""
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        contenido = {"semilla": SEMILLA_SORTEO, "configuraciones": [vars(c) for c in sortear()]}
        ruta.write_text(json.dumps(contenido, indent=2) + "\n", encoding="utf-8", newline="\n")
    return [Hiperparametros(**c) for c in json.loads(ruta.read_text(encoding="utf-8"))["configuraciones"]]


def plan_busqueda(version: int | None = None, simbolo: str | None = None, horizonte: int | None = None) -> list[Corrida]:
    """Ordenado por acción, para cargar cada acción una sola vez."""
    return [
        Corrida(v, s, h, c, SEMILLA_BUSQUEDA)
        for s in ([simbolo] if simbolo else SIMBOLOS)
        for h in ([horizonte] if horizonte else HORIZONTES)
        for v in ([version] if version else VERSIONES)
        for c in range(NUMERO_CONFIGURACIONES)
    ]
