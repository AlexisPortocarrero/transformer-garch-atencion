"""Compara el ensayo sobre validación con lo que guardó el entrenamiento y deja la evidencia en results/eval.

Uso: python -m src.eval.ensayo --salida CARPETA_DEL_ENSAYO
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.evaluar import RutasEvaluacion
from src.train.configs import Rutas

DESTINO = RutasEvaluacion().resultados / "ensayo_validacion"


def comparar(metricas: pd.DataFrame, corridas: pd.DataFrame) -> pd.DataFrame:
    r = corridas.set_index("id").loc[metricas["id"]]
    return pd.DataFrame(
        {
            "id": metricas["id"].to_numpy(),
            "confusion_igual": (
                (metricas[["vp", "vn", "fp", "fn"]].to_numpy() == r[["vp_validacion", "vn_validacion", "fp_validacion", "fn_validacion"]].to_numpy())
            ).all(axis=1),
            "diferencia_f1": np.abs(metricas["f1"].to_numpy() - r["f1_validacion"].to_numpy()),
            "diferencia_auc": np.abs(metricas["auc"].to_numpy() - r["auc_validacion"].to_numpy()),
            "diferencia_umbral": np.abs(metricas["umbral"].to_numpy() - r["umbral"].to_numpy()),
        }
    )


def main(lista: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    rutas = RutasEvaluacion.bajo(parser.parse_args(lista).salida)
    DESTINO.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rutas.lock, DESTINO / "LOCK_ensayo.json")
    metricas = pd.read_csv(rutas.metricas)
    comparacion = comparar(metricas, pd.read_csv(Rutas().resultados / "registro_corridas.csv"))
    comparacion.to_csv(DESTINO / "comparacion.csv", index=False, lineterminator="\n")
    print(f"Matriz de confusión igual en {comparacion['confusion_igual'].sum()} de {len(comparacion)} modelos")


if __name__ == "__main__":
    main()
