"""Espacio de búsqueda (decisión 12). Elección del investigador, acotada por el cómputo disponible."""

ESPACIO_BUSQUEDA = {
    "capas": (1, 2, 3, 4),
    "cabezas": (2, 4, 8),
    "dimension": (32, 64, 128),
    "tasa": (1e-4, 3e-4, 1e-3),
    "lote": (256, 512, 1024),
    "dropout": (0.0, 0.1, 0.2),
}
