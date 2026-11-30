"""Estima el GARCH(1,1) por acción y guarda la varianza condicional y g(σ²) de los tres tramos.

Uso: python -m src.garch.build
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.particion import ARCHIVOS
from src.data.salida import sha256
from src.eda.datos import RAIZ, SIMBOLOS, verificar_hashes
from src.garch.modelo import FACTOR, modelo, procesar_simbolo

COLUMNAS_LECTURA = ["symbol", "timestamp", "retorno"]  # sin etiquetas
COLUMNAS_SALIDA = ["symbol", "timestamp", "varianza_garch", "log_varianza_garch", "g_varianza"]
FACTORES_COMPARADOS = (100, 1_000, 10_000, 100_000)


def verificar_processed(datos: Path) -> None:
    manifiesto = pd.read_csv(datos / "manifest.csv")
    distintos = [f.archivo for f in manifiesto.itertuples() if sha256(datos / f.archivo) != f.sha256]
    if distintos:
        raise ValueError(f"Hash distinto del manifiesto de data/processed: {distintos}")


def leer_tramos(datos: Path) -> pd.DataFrame:
    return pd.concat(
        [
            pd.read_parquet(datos / f"{nombre}.parquet", columns=COLUMNAS_LECTURA).assign(tramo=tramo)
            for tramo, nombre in ARCHIVOS.items()
        ],
        ignore_index=True,
    )


def fila_comparacion(y_original: np.ndarray, simbolo: str, factor: int, media: str) -> dict:
    """Parámetros en la escala original, para comparar factores. La log-verosimilitud suma n ln(factor)."""
    m = modelo(y_original * factor, media)
    res = m.fit(disp="off")
    inicio = m.volatility.starting_values(m.resids(m.starting_values()))
    return {
        "simbolo": simbolo,
        "factor": factor,
        "media": media,
        "codigo_optimizador": res.convergence_flag,
        "igual_al_inicio": bool(np.allclose(res.params.iloc[-3:], inicio, rtol=1e-6, atol=0)),
        "omega_original": res.params["omega"] / factor**2,
        "alpha": res.params["alpha[1]"],
        "beta": res.params["beta[1]"],
        "persistencia": res.params["alpha[1]"] + res.params["beta[1]"],
        "log_verosimilitud_original": res.loglikelihood + len(y_original) * np.log(factor),
        "mu_original": res.params["mu"] / factor if media == "Constant" else np.nan,
        "t_mu": res.tvalues["mu"] if media == "Constant" else np.nan,
    }


def comparar_especificaciones(y_original: np.ndarray, simbolo: str) -> list[dict]:
    return [
        *(fila_comparacion(y_original, simbolo, f, "Zero") for f in FACTORES_COMPARADOS),
        fila_comparacion(y_original, simbolo, FACTOR, "Constant"),
    ]


def construir(datos: Path = RAIZ / "data/processed", resultados: Path = RAIZ / "results/garch") -> pd.DataFrame:
    verificar_hashes()
    verificar_processed(datos)
    resultados.mkdir(parents=True, exist_ok=True)
    tabla = leer_tramos(datos)

    parametros, comparacion, partes = [], [], []
    for simbolo in SIMBOLOS:
        filas = tabla[tabla["symbol"] == simbolo].reset_index(drop=True)
        ajuste, backcast, media, desviacion, salida = procesar_simbolo(filas)
        if not ajuste.convergio:
            raise ValueError(f"GARCH de {simbolo} sin convergencia: {ajuste}")
        if ajuste.persistencia >= 1:
            raise ValueError(f"Persistencia de {simbolo} no menor que 1: {ajuste.persistencia}")
        retornos = filas.loc[filas["tramo"] == "entrenamiento", "retorno"].dropna().to_numpy()
        parametros.append(
            {
                "simbolo": simbolo,
                "factor": FACTOR,
                "media": "cero",
                "distribucion": "normal",
                "observaciones": len(retornos),
                "filas_omitidas": int(filas["retorno"].isna().sum()),
                "omega": ajuste.omega,
                "alpha": ajuste.alpha,
                "beta": ajuste.beta,
                "persistencia": ajuste.persistencia,
                "log_verosimilitud": ajuste.log_verosimilitud,
                "ee_omega": ajuste.ee_omega,
                "ee_alpha": ajuste.ee_alpha,
                "ee_beta": ajuste.ee_beta,
                "convergio": ajuste.convergio,
                "codigo_optimizador": ajuste.codigo_optimizador,
                "mejor_reinicio": ajuste.mejor_reinicio,
                "backcast": backcast,
                "media_log_varianza": media,
                "desviacion_log_varianza": desviacion,
            }
        )
        comparacion.extend(comparar_especificaciones(retornos, simbolo))
        partes.append(salida)

    unida = pd.concat(partes, ignore_index=True)
    manifiesto = []
    for tramo, nombre in ARCHIVOS.items():
        parte = unida.loc[unida["tramo"] == tramo, COLUMNAS_SALIDA]
        archivo = f"garch_{nombre}.parquet"
        parte.to_parquet(datos / archivo, index=False)
        manifiesto.append({"archivo": archivo, "filas": len(parte), "sha256": sha256(datos / archivo)})

    parametros = pd.DataFrame(parametros)
    salidas = {
        datos / "manifest_garch.csv": pd.DataFrame(manifiesto),
        resultados / "manifiesto_garch.csv": pd.DataFrame(manifiesto),
        resultados / "parametros.csv": parametros,
        resultados / "comparacion_especificacion.csv": pd.DataFrame(comparacion),
    }
    for ruta, contenido in salidas.items():
        contenido.to_csv(ruta, index=False, lineterminator="\n")
    verificar_hashes()
    return parametros


if __name__ == "__main__":
    print(construir()[["simbolo", "omega", "alpha", "beta", "persistencia", "log_verosimilitud", "convergio"]].to_string(index=False))
