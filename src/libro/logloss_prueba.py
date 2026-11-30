"""Log loss de los 135 modelos finales en la prueba original frente a un predictor constante igual a π_train.

Uso: python -m src.libro.logloss_prueba

Propuesta C3 de docs/libro/PROPUESTAS.md. Análisis posterior a la prueba. No corre ningún modelo y no elige nada.
Lee solo results/eval/metricas.csv y las predicciones ya guardadas por src/eval/evaluar.py (data/eval/predicciones/),
cuyo SHA-256 se comprueba contra el registrado en metricas.csv. No abre data/processed/test.parquet ni
garch_test.parquet. El umbral de metricas.csv es π_train (decisión 26).
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.datos import RAIZ

SALIDA = RAIZ / "results/libro"
PROHIBIDOS = {"test.parquet", "garch_test.parquet"}


def log_loss(y: np.ndarray, logit: np.ndarray) -> float:
    """Entropía cruzada binaria media en nats, calculada desde el logit de forma estable."""
    y = y.astype(np.float64)
    z = logit.astype(np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def log_loss_constante(y: np.ndarray, p: float) -> float:
    y = y.astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def por_modelo(metricas: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for _, m in metricas.iterrows():
        ruta = RAIZ / m["archivo_predicciones"]
        if ruta.name in PROHIBIDOS:
            raise RuntimeError(f"archivo prohibido: {ruta}")
        if sha256(ruta) != m["sha256_predicciones"]:
            raise RuntimeError(f"SHA-256 distinto del registrado en metricas.csv: {ruta}")
        d = pd.read_parquet(ruta, columns=["etiqueta", "logit"])
        y = d["etiqueta"].to_numpy()
        ll = log_loss(y, d["logit"].to_numpy())
        llc = log_loss_constante(y, float(m["umbral"]))
        filas.append(
            {
                "id": m["id"],
                "version": int(m["version"]),
                "simbolo": m["simbolo"],
                "horizonte": int(m["horizonte"]),
                "semilla": int(m["semilla"]),
                "muestras": len(d),
                "pi_train": float(m["umbral"]),
                "proporcion_1_prueba": float(y.mean()),
                "log_loss": ll,
                "log_loss_constante": llc,
                "diferencia": ll - llc,
                "mejora_constante": ll < llc,
            }
        )
    return pd.DataFrame(filas)


def resumen(pm: pd.DataFrame) -> pd.DataFrame:
    grupos = pm.groupby(["simbolo", "horizonte", "version"])
    r = grupos.agg(
        pi_train=("pi_train", "first"),
        proporcion_1_prueba=("proporcion_1_prueba", "first"),
        log_loss_constante=("log_loss_constante", "first"),
        log_loss_media=("log_loss", "mean"),
        diferencia_media=("diferencia", "mean"),
        modelos_mejores=("mejora_constante", "sum"),
        modelos=("mejora_constante", "size"),
    ).reset_index()
    return r


def main() -> None:
    metricas = pd.read_csv(RAIZ / "results/eval/metricas.csv")
    pm = por_modelo(metricas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    pm.to_csv(SALIDA / "logloss_prueba_modelos.csv", index=False)
    r = resumen(pm)
    r.to_csv(SALIDA / "logloss_prueba.csv", index=False)
    total = pm.groupby("version").agg(log_loss=("log_loss", "mean"), constante=("log_loss_constante", "mean"),
                                      diferencia=("diferencia", "mean"), mejores=("mejora_constante", "sum"),
                                      modelos=("mejora_constante", "size"))
    total.to_csv(SALIDA / "logloss_prueba_version.csv")
    por_h = pm.groupby(["horizonte", "version"]).agg(log_loss=("log_loss", "mean"), constante=("log_loss_constante", "mean"),
                                                    diferencia=("diferencia", "mean"), mejores=("mejora_constante", "sum"),
                                                    modelos=("mejora_constante", "size"))
    por_h.to_csv(SALIDA / "logloss_prueba_horizonte.csv")
    print(por_h)
    print(total)
    print(f"modelos con log loss menor que la constante: {int(pm['mejora_constante'].sum())} de {len(pm)}")


if __name__ == "__main__":
    main()
