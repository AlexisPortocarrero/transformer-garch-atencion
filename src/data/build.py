"""Convierte data/raw en los tramos de data/processed, sin fuga de información.

Uso: python -m src.data.build
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.caracteristicas import agregar_caracteristicas
from src.data.etiquetas import etiquetar
from src.data.ficha import escribir_ficha
from src.data.limpieza import limpiar
from src.data.mascara import agregar_mascara
from src.data.muestra import aplicar_muestra
from src.data.normalizacion import estadisticos, normalizar
from src.data.particion import asignar_tramo, cargar_cortes, resumir_particion
from src.data.reportes import fuera_de_rango, tabla_etiquetas
from src.data.salida import escribir_manifiesto, escribir_tramos
from src.eda.datos import RAIZ, SIMBOLOS, calendario, leer_crudas, verificar_hashes


@dataclass(frozen=True)
class Preparado:
    tabla: pd.DataFrame
    limpieza: dict
    muestra: dict
    normalizacion: pd.DataFrame


def preparar_simbolo(simbolo: str, crudas: pd.DataFrame, cal: pd.DataFrame, cortes: pd.DataFrame) -> Preparado:
    barras, limpieza = limpiar(crudas, cal)
    muestra, reporte_muestra = aplicar_muestra(barras, cal)
    tabla = agregar_caracteristicas(muestra, cal)
    tabla = etiquetar(tabla)
    tabla = asignar_tramo(tabla, cortes)
    tabla = agregar_mascara(tabla, cal)
    stats = estadisticos(tabla, simbolo)
    return Preparado(normalizar(tabla, stats), limpieza, reporte_muestra, stats)


def guardar_csv(tabla: pd.DataFrame, ruta: Path) -> None:
    tabla.to_csv(ruta, index=False, lineterminator="\n")


def construir(
    datos: Path = RAIZ / "data/processed",
    resultados: Path = RAIZ / "results/prep",
    ficha: Path = RAIZ / "docs/ficha_datos.md",
) -> pd.DataFrame:
    verificar_hashes()
    datos.mkdir(parents=True, exist_ok=True)
    resultados.mkdir(parents=True, exist_ok=True)
    cortes = cargar_cortes()
    tablas, limpieza, muestra, normalizacion, particion, etiquetas = [], [], [], [], [], []
    for simbolo in SIMBOLOS:
        p = preparar_simbolo(simbolo, leer_crudas(simbolo), calendario(simbolo), cortes)
        tablas.append(p.tabla)
        limpieza.append({"simbolo": simbolo, **p.limpieza})
        muestra.append({"simbolo": simbolo, **p.muestra})
        normalizacion.append(p.normalizacion)
        particion.extend(resumir_particion(p.tabla, simbolo))
        etiquetas.extend(tabla_etiquetas(p.tabla, simbolo))

    filas = escribir_tramos(pd.concat(tablas, ignore_index=True), datos)
    normalizacion = pd.concat(normalizacion, ignore_index=True)
    guardar_csv(normalizacion, datos / "normalizacion.csv")
    filas["normalizacion.csv"] = len(normalizacion)
    manifiesto = escribir_manifiesto(datos, filas)

    reportes = {
        "limpieza": pd.DataFrame(limpieza),
        "muestra": pd.DataFrame(muestra),
        "particion": pd.DataFrame(particion),
        "etiquetas": pd.DataFrame(etiquetas),
        "normalizacion": normalizacion,
        "manifiesto_processed": manifiesto,
    }
    for nombre, reporte in reportes.items():
        guardar_csv(reporte, resultados / f"{nombre}.csv")
    escribir_ficha(reportes, ficha)
    verificar_hashes()
    return reportes["etiquetas"]


if __name__ == "__main__":
    fuera = fuera_de_rango(construir())
    if fuera.empty:
        print("Proporciones de etiquetas 1 dentro de 5 % a 60 %.")
    else:
        print(f"AVISO. Proporciones de etiquetas 1 fuera de 5 % a 60 %:\n{fuera.to_string(index=False)}")
