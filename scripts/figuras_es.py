"""Vuelve a dibujar las Figuras 8 y 9 con coma decimal, desde results/eval/metricas.csv.

Uso: python -m scripts.figuras_es
Salida: results/eval/figuras_es/

No corre ningún modelo ni modifica src/eval/, cuyos hashes están en results/eval/LOCK. Repite el dibujo de
src.eval.analisis.figura_por_version y solo agrega el formato de los ejes. Las demás figuras del informe ya
usan coma decimal.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from src.data.etiquetas import HORIZONTES
from src.eda.analisis import con_coma, configurar_estilo
from src.eda.datos import RAIZ
from src.eval.analisis import HIPOTESIS_GENERAL, INDICADORES, leer_metricas, pares
from src.eval.evaluar import RutasEvaluacion

SALIDA = RAIZ / "results/eval/figuras_es"


def figura_por_version(m, indicador: str, ruta) -> None:
    configurar_estilo()
    figura, ejes = plt.subplots(1, len(HORIZONTES), figsize=(9, 3.2), sharey=True)
    for eje, h in zip(ejes, HORIZONTES):
        tabla = pares(m, indicador, h)
        for _, valores in tabla.iterrows():
            eje.plot(tabla.columns, valores.to_numpy(), color="0.75", linewidth=0.6, zorder=1)
        eje.scatter(np.repeat(tabla.columns, len(tabla)), tabla.T.to_numpy().ravel(), s=9, color="0.35", zorder=2)
        eje.scatter(tabla.columns, tabla.mean(), marker="_", s=300, color="black", zorder=3)
        eje.set_xticks(list(tabla.columns), [f"V{v}" for v in tabla.columns])
        eje.yaxis.set_major_formatter(FuncFormatter(con_coma))
        eje.set_title(f"h = {h}")
    ejes[0].set_ylabel(INDICADORES[indicador])
    figura.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta)
    plt.close(figura)


def main() -> None:
    m = leer_metricas(RutasEvaluacion())
    for indicador in HIPOTESIS_GENERAL:
        figura_por_version(m, indicador, SALIDA / f"figura_{indicador}_prueba.png")


if __name__ == "__main__":
    main()
