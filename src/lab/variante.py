"""Interfaz común de las variantes del laboratorio y catálogo de todos los equipos.

Una variante es un conjunto de cambios sobre la referencia. Los campos en None o en su valor por
defecto dejan la referencia intacta, de modo que Variante("ref", 0) es la primera iteración.

Equipo 1 cambia entradas y longitud. Equipo 2 cambia hiperparámetros y entrenamiento. Equipo 3 solo
cambia la atención de V3 (campo atencion, tasa_volatilidad, nombres_volatilidad) y debe fijar
solo_version=3.
"""

import hashlib
import importlib
import inspect
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Callable

import pandas as pd
from torch import nn

from src.models.arquitectura import LONGITUD_SECUENCIA, Configuracion, Version

EQUIPOS = ("base", "equipo0", "equipo1", "equipo2", "equipo3", "combinadas")


@dataclass(frozen=True)
class Variante:
    nombre: str
    equipo: int
    descripcion: str = ""
    # Equipo 1. La función recibe la tabla de src.lab.datos.COLUMNAS_ENTRADAS y devuelve las columnas
    # de entrada. Debe ser causal: la fila t solo usa filas <= t, y estadísticos solo de entrenamiento.
    entradas: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    longitud: int = LONGITUD_SECUENCIA
    # Equipo 2. None conserva el valor de la configuración de referencia.
    capas: int | None = None
    cabezas: int | None = None
    dimension: int | None = None
    tasa: float | None = None
    lote: int | None = None
    dropout: float | None = None
    weight_decay: float = 0.01
    calentamiento_epocas: float = 0.0  # calentamiento lineal de la tasa, en épocas
    coseno: bool = False  # decaimiento coseno hasta 0 a lo largo del máximo de épocas
    recorte: float | None = None  # norma máxima del gradiente
    paciencia: int | None = None  # None usa la paciencia de la ronda
    # Equipo 3. Fábrica de la atención de cada bloque, con forward(x, g) -> (salida, pesos).
    atencion: Callable[[Configuracion, Version], nn.Module] | None = None
    tasa_volatilidad: float = 1.0  # multiplica la tasa de los parámetros de volatilidad
    nombres_volatilidad: tuple[str, ...] = ("atencion.lambdas",)  # sin weight decay
    solo_version: int | None = None
    compite: bool = True  # False si queda fuera del alcance del preregistro
    # Equipo 0, solo diagnóstico. Nunca compiten.
    fraccion_entrenamiento: float = 1.0  # se queda con el tramo final del entrenamiento, el más reciente
    muestras_entrenamiento: int | None = None  # primeras N muestras válidas, para la prueba de sobreajuste
    barajar_etiquetas: bool = False  # permuta las etiquetas de entrenamiento con semilla fija 12345

    def firma(self) -> str:
        """Resume los campos y el código de las funciones, para no reanudar con otra definición."""
        partes = []
        for campo in fields(self):
            valor = getattr(self, campo.name)
            if callable(valor):
                try:
                    # todo el paquete donde vive la función, para cubrir sus funciones auxiliares
                    carpeta = Path(inspect.getsourcefile(valor)).parent
                    valor = inspect.getsource(valor) + "".join(p.read_text(encoding="utf-8") for p in sorted(carpeta.glob("*.py")))
                except (OSError, TypeError):
                    valor = f"{getattr(valor, '__module__', '')}.{getattr(valor, '__qualname__', repr(valor))}"
            partes.append(f"{campo.name}={valor!r}")
        return hashlib.sha256("|".join(partes).encode()).hexdigest()[:16]

    def admite(self, version: int) -> bool:
        return self.solo_version is None or self.solo_version == version


REFERENCIA = Variante("ref", 0, "Referencia, idéntica a la primera iteración")


def combinar(nombre: str, *variantes: Variante, descripcion: str = "") -> Variante:
    """Junta cambios de equipos distintos. Se detiene si dos variantes cambian el mismo campo."""
    defecto = {c.name: c.default for c in fields(Variante)}
    cambios: dict = {}
    for v in variantes:
        for campo in fields(Variante):
            if campo.name in ("nombre", "equipo", "descripcion", "compite"):
                continue
            valor = getattr(v, campo.name)
            if valor != defecto[campo.name]:
                if campo.name in cambios and cambios[campo.name] != valor:
                    raise ValueError(f"{nombre}: {campo.name} lo cambian dos variantes")
                cambios[campo.name] = valor
    return replace(REFERENCIA, nombre=nombre, equipo=9, descripcion=descripcion, **cambios)


PREFIJOS = {"ref": "base", "d0_": "equipo0", "e1_": "equipo1", "e2_": "equipo2", "e3_": "equipo3", "c_": "combinadas"}


def modulo_de(nombre: str) -> str:
    for prefijo, equipo in PREFIJOS.items():
        if nombre.startswith(prefijo):
            return equipo
    raise KeyError(f"La variante {nombre} no tiene un prefijo conocido {tuple(PREFIJOS)}")


def catalogo(equipos: tuple[str, ...] = EQUIPOS) -> dict[str, Variante]:
    todas: dict[str, Variante] = {}
    for equipo in equipos:
        try:
            modulo = importlib.import_module(f"src.lab.variantes.{equipo}")
        except ModuleNotFoundError as error:
            if error.name == f"src.lab.variantes.{equipo}":
                continue
            raise
        for v in getattr(modulo, "VARIANTES", []):
            if v.nombre in todas:
                raise ValueError(f"Variante repetida: {v.nombre}")
            todas[v.nombre] = v
    return todas


def buscar(nombre: str) -> Variante:
    """Importa solo el módulo del equipo de la variante, para que un equipo a medio escribir no rompa a otro."""
    todas = catalogo((modulo_de(nombre),))
    if nombre not in todas:
        raise KeyError(f"No existe la variante {nombre}")
    return todas[nombre]
