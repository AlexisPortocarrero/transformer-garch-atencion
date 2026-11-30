"""Una corrida de entrenamiento, reanudable y registrada.

Uso: python -m src.train.run --version V --symbol S --h H --config C --seed N
"""

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version as version_de
from pathlib import Path

from src.train import determinismo  # antes de la primera llamada a CUDA

import pandas as pd
import torch

from src.data.etiquetas import COSTO, HORIZONTES
from src.data.particion import ARCHIVOS, cargar_cortes
from src.data.salida import sha256
from src.eda.datos import RAIZ, SIMBOLOS, verificar_hashes
from src.models.alarma import epoca_trivial
from src.models.arquitectura import LONGITUD_SECUENCIA, EncoderClasificador, VERSIONES, contar_parametros
from src.train import registro
from src.train.bucle import MAX_EPOCAS, PACIENCIA, WEIGHT_DECAY, Confusion, entrenar, hash_pesos, medir_inferencia_ms
from src.train.configs import Corrida, Hiperparametros, Rutas, cargar_configuraciones
from src.train.datos import PROCESADOS, Accion, cargar_accion

CODIGO_DECISION_11 = 2


@dataclass(frozen=True)
class Contexto:
    hash_conjunto: str
    commit_hash: str
    python: str
    pytorch: str
    arch: str
    cuda: str
    gpu: str
    proporciones_particion: str


def dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def verificar_insumos(datos: Path = PROCESADOS) -> str:
    """Comprueba crudos, entrenamiento y validación contra sus manifiestos, sin leer los archivos de prueba.

    El hash del conjunto resume los dos manifiestos, que también fijan los archivos de prueba.
    """
    verificar_hashes()
    prohibidos = {f"{ARCHIVOS['prueba']}.parquet", f"garch_{ARCHIVOS['prueba']}.parquet"}
    manifiestos = [datos / "manifest.csv", datos / "manifest_garch.csv"]
    filas = pd.concat([pd.read_csv(m) for m in manifiestos])
    distintos = [f.archivo for f in filas.itertuples() if f.archivo not in prohibidos and sha256(datos / f.archivo) != f.sha256]
    if distintos:
        raise ValueError(f"Hash distinto del manifiesto: {distintos}")
    return "".join(sha256(m) for m in manifiestos)


def commit_actual() -> str:
    """Un árbol con cambios en el código queda marcado, para no confundirlo con el commit."""

    def git(*argumentos: str) -> str:
        return subprocess.run(["git", *argumentos], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()

    cambios = git("status", "--porcelain", "--", "src", "requirements.txt")
    return git("rev-parse", "HEAD") + ("+cambios" if cambios else "")


def construir_contexto() -> Contexto:
    disponible = torch.cuda.is_available()
    return Contexto(
        hash_conjunto=verificar_insumos(),
        commit_hash=commit_actual(),
        python=sys.version.split()[0],
        pytorch=torch.__version__,
        arch=version_de("arch"),
        cuda=torch.version.cuda or "sin CUDA",
        gpu=torch.cuda.get_device_name(0) if disponible else "cpu",
        proporciones_particion=cargar_cortes().set_index("tramo")["proporcion_sesiones"].to_json(),
    )


def campos_de_insumos(simbolo: str, horizonte: int) -> dict:
    """Copia de results/prep y results/garch. La proporción de prueba no exige abrir la prueba."""
    etiquetas = pd.read_csv(RAIZ / "results/prep/etiquetas.csv")
    etiquetas = etiquetas[(etiquetas["simbolo"] == simbolo) & (etiquetas["horizonte"] == horizonte)].set_index("tramo")
    normalizacion = pd.read_csv(RAIZ / "results/prep/normalizacion.csv")
    garch = pd.read_csv(RAIZ / "results/garch/parametros.csv").set_index("simbolo").loc[simbolo]
    return {
        "costo": COSTO,
        **{f"proporcion_1_{tramo}": etiquetas.loc[tramo, "proporcion_1"] for tramo in ARCHIVOS},
        "normalizacion": normalizacion[normalizacion["simbolo"] == simbolo].drop(columns="simbolo").to_json(orient="records"),
        "garch": garch[["omega", "alpha", "beta", "persistencia", "log_verosimilitud"]].to_json(),
    }


def lambdas_por_capa(pesos: dict) -> str | None:
    """Valores de λ_{l,h} de la época elegida. Vacío en las versiones 1 y 2."""
    valores = {nombre: pesos[nombre].tolist() for nombre in sorted(pesos) if nombre.endswith("atencion.lambdas")}
    return json.dumps(valores) if valores else None


def reiniciar_memoria_gpu() -> None:
    """Vacía la caché de la corrida anterior, para que el pico reservado sea el de esta corrida."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def picos_memoria_gpu_mb() -> dict:
    """Picos de esta corrida en PyTorch, incluidos los datos de la acción. Sin GPU valen 0."""
    disponible = torch.cuda.is_available()
    return {
        "memoria_gpu_asignada_mb": torch.cuda.max_memory_allocated() / 2**20 if disponible else 0.0,
        "memoria_gpu_reservada_mb": torch.cuda.max_memory_reserved() / 2**20 if disponible else 0.0,
    }


def crear_log(corrida: Corrida, rutas: Rutas) -> logging.Logger:
    rutas.logs.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(f"corrida.{corrida.identificador}")
    log.setLevel(logging.INFO)
    log.propagate = False
    formato = logging.Formatter("%(asctime)s %(message)s")
    for manejador in (
        logging.FileHandler(rutas.logs / f"{corrida.identificador}.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ):
        manejador.setFormatter(formato)
        log.addHandler(manejador)
    return log


def cerrar_log(log: logging.Logger) -> None:
    for manejador in list(log.handlers):
        manejador.close()
        log.removeHandler(manejador)


def ejecutar_corrida(
    corrida: Corrida,
    accion: Accion,
    hp: Hiperparametros,
    contexto: Contexto,
    rutas: Rutas,
    max_epocas: int = MAX_EPOCAS,
) -> dict:
    """Devuelve la fila del registro. Una corrida completa no se repite y una cortada sigue desde su checkpoint."""
    identificador = corrida.identificador
    if registro.esta_completa(rutas.registro, identificador):
        return registro.leer(rutas.registro, identificador)

    carpeta = rutas.checkpoints / identificador
    carpeta.mkdir(parents=True, exist_ok=True)
    checkpoint = carpeta / "ultimo.pt"
    clave = {"id": identificador, **asdict(corrida)}
    registro.marcar_en_curso(rutas.registro, clave, datetime.now().astimezone().isoformat(timespec="seconds"))

    log = crear_log(corrida, rutas)
    try:
        log.info("Inicio de %s con %s en %s", identificador, hp, contexto.gpu)
        determinismo.fijar_determinismo(corrida.semilla)
        reiniciar_memoria_gpu()
        modelo =EncoderClasificador(corrida.version, hp.arquitectura()).to(accion.entrenamiento.x.device)
        estado = entrenar(
            modelo,
            hp,
            accion.entrenamiento,
            accion.validacion,
            corrida.horizonte,
            corrida.semilla,
            checkpoint,
            contexto.commit_hash,
            max_epocas,
            log,
        )

        modelo.load_state_dict(estado.mejores_pesos)
        latencia = medir_inferencia_ms(modelo, accion.validacion, corrida.horizonte)
        archivo_pesos = carpeta / "mejor.pt"
        torch.save(estado.mejores_pesos, archivo_pesos)

        epocas = estado.historial
        duraciones = [e["duracion_entrenamiento_s"] for e in epocas]
        c = Confusion(**estado.mejor_confusion)
        trivial = epoca_trivial(estado.mejor_proporcion)
        campos = {
            **asdict(contexto),
            **campos_de_insumos(corrida.simbolo, corrida.horizonte),
            "longitud_secuencia": LONGITUD_SECUENCIA,
            **asdict(hp),
            "optimizador": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "perdida": "BCEWithLogitsLoss",
            "epocas_maximas": max_epocas,
            "paciencia": PACIENCIA,
            "umbral": estado.umbral,
            "numero_parametros": contar_parametros(modelo),
            "epocas_corridas": len(epocas),
            "epoca_elegida": estado.mejor_epoca,
            "duracion_s": sum(duraciones) + sum(e["duracion_validacion_s"] for e in epocas),
            "archivo_pesos": archivo_pesos.relative_to(RAIZ).as_posix()
            if archivo_pesos.is_relative_to(RAIZ)
            else archivo_pesos.as_posix(),
            "hash_pesos": hash_pesos(estado.mejores_pesos),
            "vp_validacion": c.vp,
            "vn_validacion": c.vn,
            "fp_validacion": c.fp,
            "fn_validacion": c.fn,
            "precision_validacion": c.precision,
            "recall_validacion": c.recall,
            "f1_validacion": c.f1,
            "accuracy_validacion": c.accuracy,
            "proporcion_positivos_validacion": estado.mejor_proporcion,
            "perdida_validacion": estado.mejor_perdida,
            "auc_validacion": estado.mejor_auc,
            "epoca_trivial": int(trivial),
            "lambdas": lambdas_por_capa(estado.mejores_pesos),
            "tiempo_entrenamiento_epoca_s": sum(duraciones) / len(duraciones),
            "tiempo_inferencia_barra_ms": latencia,
            **picos_memoria_gpu_mb(),
        }
        registro.completar(rutas.registro, identificador, campos, epocas)
        checkpoint.unlink()
        log.info(
            "Fin de %s. Época elegida %d, pérdida de validación %.5f, AUC %.4f, F1 %.5f, positivos %.4f, época trivial %s",
            identificador,
            estado.mejor_epoca,
            estado.mejor_perdida,
            estado.mejor_auc,
            c.f1,
            estado.mejor_proporcion,
            trivial,
        )
    finally:
        cerrar_log(log)
    return registro.leer(rutas.registro, identificador)


def predice_siempre_cero(fila: dict) -> bool:
    """Decisión 11. Se mira solo validación."""
    return fila["proporcion_positivos_validacion"] == 0


def agregar_argumentos_comunes(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--salida", type=Path, help="Carpeta aparte para pruebas de humo. Sin ella se usa el registro oficial.")
    parser.add_argument("--max-epocas", type=int, default=MAX_EPOCAS, help="Distinto de 50 exige --salida.")


def rutas_de(parser: argparse.ArgumentParser, argumentos: argparse.Namespace) -> Rutas:
    if argumentos.max_epocas != MAX_EPOCAS and argumentos.salida is None:
        parser.error("--max-epocas distinto de 50 exige --salida, para no mezclarlo con el registro oficial")
    return Rutas.bajo(argumentos.salida) if argumentos.salida else Rutas()


def main(lista: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True, choices=sorted(VERSIONES))
    parser.add_argument("--symbol", required=True, choices=SIMBOLOS)
    parser.add_argument("--h", type=int, required=True, choices=HORIZONTES)
    parser.add_argument("--config", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    agregar_argumentos_comunes(parser)
    argumentos = parser.parse_args(lista)
    rutas = rutas_de(parser, argumentos)

    configuraciones = cargar_configuraciones(rutas.configs)
    corrida = Corrida(argumentos.version, argumentos.symbol, argumentos.h, argumentos.config, argumentos.seed)
    fila = ejecutar_corrida(
        corrida,
        cargar_accion(argumentos.symbol, dispositivo()),
        configuraciones[argumentos.config],
        construir_contexto(),
        rutas,
        argumentos.max_epocas,
    )
    print(f"{corrida.identificador}. Pérdida de validación {fila['perdida_validacion']:.5f}. F1 {fila['f1_validacion']:.5f}. Pesos {fila['hash_pesos']}")
    if predice_siempre_cero(fila):
        print("Decisión 11. La época elegida predice siempre 0 en validación. Revisar antes de seguir.")
        return CODIGO_DECISION_11
    return 0


if __name__ == "__main__":
    sys.exit(main())
