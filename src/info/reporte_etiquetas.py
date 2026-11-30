"""Etapa 3. Proporción de 1 y número de muestras por etiqueta, horizonte, muestreo, tramo y acción.

Uso: python -m src.info.reporte_etiquetas
Comprueba además que E0 coincide con la etiqueta de la primera iteración en todas las filas valida_h.
"""

import numpy as np
import pandas as pd

from src.info.datos import RESULTADOS, SIMBOLOS, cargar_accion
from src.info.etiquetas import HORIZONTES, etiquetar, resumen
from src.info.tablas import markdown


def comprobar_e0(tabla: pd.DataFrame, simbolo: str) -> None:
    for h in HORIZONTES:
        valida = tabla[f"valida_h{h}"].to_numpy(dtype=bool)
        e0 = etiquetar(tabla, h)["E0"].to_numpy()[valida]
        tesis = tabla[f"etiqueta_h{h}"].to_numpy(dtype=np.float64, na_value=np.nan)[valida]
        if not np.array_equal(e0, tesis):
            raise ValueError(f"{simbolo} h={h}: E0 difiere de la etiqueta de la primera iteración")


def main() -> None:
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    partes = []
    for simbolo in SIMBOLOS:
        tabla = cargar_accion(simbolo)
        comprobar_e0(tabla, simbolo)
        partes.append(resumen(tabla, simbolo))
    r = pd.concat(partes, ignore_index=True)
    r.to_csv(RESULTADOS / "etiquetas.csv", index=False, lineterminator="\n")
    media = (
        r.groupby(["etiqueta", "horizonte", "muestreo", "tramo"])
        .agg(muestras=("muestras", "sum"), proporcion_1=("proporcion_1", "mean"), descartadas=("descartadas", "sum"))
        .reset_index()
    )
    with open(RESULTADOS / "etiquetas.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("# Etiquetas de la prueba de información\n\n")
        f.write("Suma de muestras de las cinco acciones y media simple de la proporción de 1 por acción, sobre las filas valida_h. ")
        f.write("E0 coincide con la etiqueta de la primera iteración en todas las filas valida_h de las cinco acciones. ")
        f.write("Detalle por acción en `etiquetas.csv`.\n\n")
        f.write(markdown(media))
    print(media.to_string(index=False))


if __name__ == "__main__":
    main()
