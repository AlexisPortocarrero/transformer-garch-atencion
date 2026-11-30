"""Modelo del laboratorio. Reutiliza EncoderClasificador de la primera iteración sin modificarlo.

Con la variante de referencia es exactamente EncoderClasificador. Una variante puede cambiar el número
de entradas (equipo 1), la longitud (equipo 1) o la atención de cada bloque (equipo 3).
"""

from torch import nn

from src.models.arquitectura import CARACTERISTICAS_BASE, Configuracion, EncoderClasificador


class ModeloLab(EncoderClasificador):
    def __init__(self, numero_version: int, configuracion: Configuracion, longitud: int, entradas: int, fabrica_atencion=None):
        super().__init__(numero_version, configuracion, longitud)
        if entradas != CARACTERISTICAS_BASE:
            self.proyeccion = nn.Linear(entradas + self.version.g_en_entrada, configuracion.dimension)
        if fabrica_atencion is not None:
            if not self.version.g_en_atencion:
                raise ValueError("Una atención alternativa solo se aplica a la versión 3")
            for bloque in self.bloques:
                bloque.atencion = fabrica_atencion(configuracion, self.version)
