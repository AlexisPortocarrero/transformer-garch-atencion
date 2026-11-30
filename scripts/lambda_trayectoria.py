"""Trayectoria de λ en las 45 corridas de semillas de la versión 3. Solo entrenamiento y validación.

Repite cada corrida con su semilla y su configuración, guarda λ y su gradiente en cada paso del optimizador
y comprueba que los pesos de la época elegida tienen el hash del registro. La cota de movimiento es tasa por
pasos, lo que avanza AdamW si el gradiente de λ mantiene el signo, porque cada paso mueve cerca de la tasa.
El resto de los parámetros se mide con la misma cota, como referencia.

Uso: python -m scripts.lambda_trayectoria
Salida: results/train/lambda/
"""

from src.train import determinismo  # antes de la primera llamada a CUDA

import logging
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.eda.datos import RAIZ
from src.models.arquitectura import EncoderClasificador
from src.train import bucle
from src.train.configs import SEMILLAS_FINALES, Rutas, cargar_configuraciones
from src.train.datos import cargar_accion
from src.train.run import dispositivo

SALIDA = RAIZ / "results/train/lambda"
VERSION = 3
NOMBRE_LAMBDA = "atencion.lambdas"
CREAR_OPTIMIZADOR = bucle.crear_optimizador


def silencioso() -> logging.Logger:
    log = logging.getLogger("lambda_trayectoria")
    log.propagate = False
    log.addHandler(logging.NullHandler())
    return log


class Grabadora:
    """λ de todas las capas en un vector, con su gradiente antes de cada paso y su valor después."""

    def __init__(self):
        self.gradientes: list[torch.Tensor] = []
        self.valores: list[torch.Tensor] = []

    def crear_optimizador(self, modelo: torch.nn.Module, tasa: float) -> torch.optim.AdamW:
        optimizador = CREAR_OPTIMIZADOR(modelo, tasa)
        lambdas = [p for n, p in modelo.named_parameters() if n.endswith(NOMBRE_LAMBDA)]
        optimizador.register_step_pre_hook(
            lambda *_: self.gradientes.append(torch.cat([p.grad.detach().clone() for p in lambdas]))
        )
        optimizador.register_step_post_hook(lambda *_: self.valores.append(torch.cat([p.detach().clone() for p in lambdas])))
        return optimizador


def cambios_de_signo(gradiente: np.ndarray) -> float:
    signos = np.sign(gradiente[gradiente != 0])
    return float((signos[1:] != signos[:-1]).mean()) if len(signos) > 1 else math.nan


def coherencia(gradiente: np.ndarray) -> float:
    """|Σ g| / Σ |g|. 1 si el signo nunca cambia, cerca de 0 si se cancela."""
    return float(abs(gradiente.sum()) / np.abs(gradiente).sum())


def poner_lambdas(modelo: torch.nn.Module, cero: bool, pesos: dict) -> None:
    modelo.load_state_dict(pesos)
    if cero:
        with torch.no_grad():
            for nombre, parametro in modelo.named_parameters():
                if nombre.endswith(NOMBRE_LAMBDA):
                    parametro.zero_()


def replicar(fila: pd.Series, accion, hp, carpeta: Path, log: logging.Logger) -> tuple[dict, list[dict], list[dict]]:
    horizonte, semilla = int(fila["horizonte"]), int(fila["semilla"])
    grabadora = Grabadora()
    bucle.crear_optimizador = grabadora.crear_optimizador
    try:
        determinismo.fijar_determinismo(semilla)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        modelo = EncoderClasificador(VERSION, hp.arquitectura()).to(accion.entrenamiento.x.device)
        inicial = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        estado = bucle.entrenar(
            modelo, hp, accion.entrenamiento, accion.validacion, horizonte, semilla,
            carpeta / f"{fila['id']}.pt", "replica", bucle.MAX_EPOCAS, log,
        )
    finally:
        bucle.crear_optimizador = CREAR_OPTIMIZADOR

    gradientes = torch.stack(grabadora.gradientes).double().cpu().numpy()
    lambdas = np.vstack([np.zeros((1, gradientes.shape[1])), torch.stack(grabadora.valores).double().cpu().numpy()])
    pasos_epoca = math.ceil(len(accion.entrenamiento.validas[horizonte]) / hp.lote)
    if len(gradientes) != pasos_epoca * len(estado.historial):
        raise ValueError(f"{fila['id']}: {len(gradientes)} pasos, se esperaban {pasos_epoca * len(estado.historial)}")
    elegida = estado.mejor_epoca
    pasos = elegida * pasos_epoca
    cota = hp.tasa * pasos

    elementos = []
    for j in range(gradientes.shape[1]):
        trayecto, g = lambdas[: pasos + 1, j], gradientes[:pasos, j]
        elementos.append(
            {
                "id": fila["id"],
                "capa": j // hp.cabezas,
                "cabeza": j % hp.cabezas,
                "lambda_elegida": trayecto[-1],
                "lambda_maximo_absoluto": np.abs(trayecto).max(),
                "recorrido": np.abs(np.diff(trayecto)).sum(),
                "fraccion_cota_neta": abs(trayecto[-1]) / cota,
                "fraccion_cota_recorrido": np.abs(np.diff(trayecto)).sum() / cota,
                "cambios_signo": cambios_de_signo(g),
                "coherencia": coherencia(g),
                "gradiente_positivo": float((g > 0).mean()),
            }
        )

    epocas = []
    for k in range(1, len(estado.historial) + 1):
        bloque = gradientes[(k - 1) * pasos_epoca : k * pasos_epoca]
        for j in range(gradientes.shape[1]):
            epocas.append(
                {
                    "id": fila["id"],
                    "epoca": k,
                    "elegida": int(k == elegida),
                    "capa": j // hp.cabezas,
                    "cabeza": j % hp.cabezas,
                    "lambda": lambdas[k * pasos_epoca, j],
                    "gradiente_medio": bloque[:, j].mean(),
                    "gradiente_absoluto_medio": np.abs(bloque[:, j]).mean(),
                    "cambios_signo": cambios_de_signo(bloque[:, j]),
                    "coherencia": coherencia(bloque[:, j]),
                }
            )

    elegidos = estado.mejores_pesos
    resto = [n for n in elegidos if not n.endswith(NOMBRE_LAMBDA)]
    movimiento_resto = torch.cat([(elegidos[n].double() - inicial[n].double()).abs().flatten() for n in resto])

    medidas = {}
    for cero in (False, True):
        poner_lambdas(modelo, cero, elegidos)
        sufijo = "_sin_lambda" if cero else ""
        for tramo, barras in (("validacion", accion.validacion), ("entrenamiento", accion.entrenamiento)):
            evaluacion = bucle.evaluar(modelo, barras, horizonte, estado.umbral)
            medidas[f"perdida_{tramo}{sufijo}"] = evaluacion.perdida
            medidas[f"auc_{tramo}{sufijo}"] = evaluacion.auc

    e = pd.DataFrame(elementos)
    corrida = {
        "id": fila["id"],
        "simbolo": fila["simbolo"],
        "horizonte": horizonte,
        "semilla": semilla,
        "config": int(fila["config"]),
        "capas": hp.capas,
        "cabezas": hp.cabezas,
        "tasa": hp.tasa,
        "lote": hp.lote,
        "pasos_por_epoca": pasos_epoca,
        "epocas_corridas": len(estado.historial),
        "epoca_elegida": elegida,
        "pasos_hasta_elegida": pasos,
        "cota_tasa_por_pasos": cota,
        "hash_igual_al_registro": bucle.hash_pesos(elegidos) == fila["hash_pesos"],
        "perdida_validacion_registro": fila["perdida_validacion"],
        "lambda_absoluto_medio": e["lambda_elegida"].abs().mean(),
        "lambda_absoluto_maximo": e["lambda_elegida"].abs().max(),
        "lambda_maximo_en_trayecto": e["lambda_maximo_absoluto"].max(),
        "fraccion_cota_neta_media": e["fraccion_cota_neta"].mean(),
        "fraccion_cota_recorrido_media": e["fraccion_cota_recorrido"].mean(),
        "fraccion_cota_resto_media": movimiento_resto.mean().item() / cota,
        "cambios_signo_medio": e["cambios_signo"].mean(),
        "coherencia_media": e["coherencia"].mean(),
        "coherencia_maxima": e["coherencia"].max(),
        **medidas,
    }
    return corrida, elementos, epocas


def main() -> None:
    rutas = Rutas()
    registro = pd.read_csv(rutas.resultados / "registro_corridas.csv")
    filas = registro[(registro["version"] == VERSION) & registro["semilla"].isin(SEMILLAS_FINALES)]
    if len(filas) != 45 or set(filas["estado"]) != {"completa"}:
        raise ValueError(f"Se esperaban 45 corridas completas de la versión 3: {len(filas)}")
    configuraciones = cargar_configuraciones(rutas.configs)
    log = silencioso()
    corridas, elementos, epocas = [], [], []
    with tempfile.TemporaryDirectory() as temporal:
        for simbolo, grupo in filas.groupby("simbolo", sort=False):
            accion = cargar_accion(simbolo, dispositivo())
            for _, fila in grupo.iterrows():
                corrida, e, p = replicar(fila, accion, configuraciones[int(fila["config"])], Path(temporal), log)
                corridas.append(corrida)
                elementos += e
                epocas += p
                print(
                    f"{fila['id']}. Hash igual {corrida['hash_igual_al_registro']}. |λ| medio {corrida['lambda_absoluto_medio']:.5f}. "
                    f"Fracción de la cota {corrida['fraccion_cota_neta_media']:.3f}. Coherencia {corrida['coherencia_media']:.3f}",
                    flush=True,
                )
            del accion
    SALIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(corridas).to_csv(SALIDA / "lambda_corridas.csv", index=False)
    pd.DataFrame(elementos).to_csv(SALIDA / "lambda_elementos.csv", index=False)
    pd.DataFrame(epocas).to_csv(SALIDA / "lambda_epocas.csv", index=False)


if __name__ == "__main__":
    main()
