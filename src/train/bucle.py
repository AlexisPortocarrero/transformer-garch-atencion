"""Bucle de entrenamiento con parada temprana y checkpoint por época, igual para las tres versiones."""

import hashlib
import logging
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from scipy.stats import rankdata
from torch import Tensor, nn

from src.models.alarma import predecir, proporcion_positivos
from src.models.arquitectura import EncoderClasificador
from src.train.configs import Hiperparametros
from src.train.datos import Barras, exigir_sin_prueba
from src.train.determinismo import estado_aleatorio, restaurar_estado_aleatorio, sincronizar

MAX_EPOCAS = 50
PACIENCIA = 5
WEIGHT_DECAY = 0.01
LOTE_EVALUACION = 4096
CALENTAMIENTO_INFERENCIA = 100
MEDIDAS_INFERENCIA = 1000


@dataclass(frozen=True)
class Confusion:
    vp: int
    vn: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        return self.vp / (self.vp + self.fp) if self.vp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.vp / (self.vp + self.fn) if self.vp + self.fn else 0.0

    @property
    def f1(self) -> float:
        return 2 * self.vp / (2 * self.vp + self.fp + self.fn) if self.vp + self.fp + self.fn else 0.0

    @property
    def accuracy(self) -> float:
        return (self.vp + self.vn) / (self.vp + self.vn + self.fp + self.fn)


def calcular_confusion(logits: Tensor, y: Tensor, umbral: float) -> Confusion:
    prediccion, real = predecir(logits, umbral), y == 1
    return Confusion(
        vp=(prediccion & real).sum().item(),
        vn=(~prediccion & ~real).sum().item(),
        fp=(prediccion & ~real).sum().item(),
        fn=(~prediccion & real).sum().item(),
    )


@dataclass
class EstadoEntrenamiento:
    epoca: int = 0
    umbral: float = 0.0
    mejor_perdida: float = math.inf
    mejor_epoca: int = 0
    sin_mejora: int = 0
    mejor_confusion: dict = field(default_factory=dict)
    mejor_proporcion: float = 0.0
    mejor_auc: float = 0.0
    mejores_pesos: dict = field(default_factory=dict)
    historial: list[dict] = field(default_factory=list)


def crear_optimizador(modelo: nn.Module, tasa: float) -> torch.optim.AdamW:
    """λ es el único parámetro sin decaimiento, porque el decaimiento lo empujaría hacia la versión 1 (decisión 12)."""
    lambdas, resto = [], []
    for nombre, parametro in modelo.named_parameters():
        (lambdas if nombre.endswith("atencion.lambdas") else resto).append(parametro)
    return torch.optim.AdamW(
        [{"params": resto, "weight_decay": WEIGHT_DECAY}, {"params": lambdas, "weight_decay": 0.0}], lr=tasa
    )


def hash_pesos(pesos: dict[str, Tensor]) -> str:
    resumen = hashlib.sha256()
    for nombre in sorted(pesos):
        resumen.update(nombre.encode())
        resumen.update(pesos[nombre].cpu().numpy().tobytes())
    return resumen.hexdigest()


def guardar_checkpoint(ruta: Path, contenido: dict) -> None:
    temporal = ruta.with_suffix(".tmp")
    torch.save(contenido, temporal)
    os.replace(temporal, ruta)


def pasar_epoca(
    modelo: nn.Module,
    optimizador: torch.optim.Optimizer,
    barras: Barras,
    horizonte: int,
    lote: int,
    generador: torch.Generator,
) -> float:
    modelo.train()
    muestras = barras.validas[horizonte]
    orden = muestras[torch.randperm(len(muestras), generator=generador).to(muestras.device)]
    perdida = nn.BCEWithLogitsLoss()
    acumulada = torch.zeros((), device=muestras.device)
    for filas in orden.split(lote):
        valor = perdida(modelo(*barras.ventanas(filas)), barras.etiquetas[horizonte][filas])
        optimizador.zero_grad()
        valor.backward()
        optimizador.step()
        acumulada += valor.detach() * len(filas)
    return (acumulada / len(muestras)).item()


def proporcion_entrenamiento(entrenamiento: Barras, horizonte: int) -> float:
    """π_train de la decisión 26, sobre las muestras válidas. Recibe solo el tramo de entrenamiento."""
    if entrenamiento.tramo != "entrenamiento":
        raise ValueError(f"π_train se calcula con entrenamiento, no con {entrenamiento.tramo}")
    return entrenamiento.etiquetas[horizonte][entrenamiento.validas[horizonte]].double().mean().item()


def calcular_auc(logits: Tensor, y: Tensor) -> float:
    """Solo diagnóstico. Empates con rango promedio."""
    puntaje, real = logits.double().cpu().numpy(), y.cpu().numpy() == 1
    positivos, negativos = real.sum(), (~real).sum()
    return float((rankdata(puntaje)[real].sum() - positivos * (positivos + 1) / 2) / (positivos * negativos))


@dataclass(frozen=True)
class Evaluacion:
    confusion: Confusion
    proporcion: float
    perdida: float
    auc: float


@torch.no_grad()
def evaluar(modelo: nn.Module, barras: Barras, horizonte: int, umbral: float) -> Evaluacion:
    modelo.eval()
    muestras = barras.validas[horizonte]
    logits = torch.cat([modelo(*barras.ventanas(filas)) for filas in muestras.split(LOTE_EVALUACION)])
    y = barras.etiquetas[horizonte][muestras]
    return Evaluacion(
        calcular_confusion(logits, y, umbral),
        proporcion_positivos(logits, umbral),
        nn.functional.binary_cross_entropy_with_logits(logits, y).item(),
        calcular_auc(logits, y),
    )


def entrenar(
    modelo: EncoderClasificador,
    hp: Hiperparametros,
    entrenamiento: Barras,
    validacion: Barras,
    horizonte: int,
    semilla: int,
    ruta_checkpoint: Path,
    commit: str,
    max_epocas: int,
    log: logging.Logger,
) -> EstadoEntrenamiento:
    for barras, tramo in ((entrenamiento, "entrenamiento"), (validacion, "validacion")):
        exigir_sin_prueba(barras.tramo, barras.ultima_sesion)
        if barras.tramo != tramo:
            raise ValueError(f"Se esperaba el tramo {tramo} y llegó {barras.tramo}")

    optimizador = crear_optimizador(modelo, hp.tasa)
    generador = torch.Generator().manual_seed(semilla)
    estado = EstadoEntrenamiento()
    if ruta_checkpoint.exists():
        guardado = torch.load(ruta_checkpoint, map_location="cpu", weights_only=False)
        if guardado["commit"] != commit:
            raise ValueError(f"{ruta_checkpoint} viene del commit {guardado['commit']}, no de {commit}")
        modelo.load_state_dict(guardado["modelo"])
        optimizador.load_state_dict(guardado["optimizador"])
        estado = EstadoEntrenamiento(**guardado["estado"])
        generador.set_state(guardado["generador"])
        restaurar_estado_aleatorio(guardado["aleatorio"])
        log.info("Reanuda desde el checkpoint de la época %d", estado.epoca)
    estado.umbral = proporcion_entrenamiento(entrenamiento, horizonte)

    while estado.epoca < max_epocas and estado.sin_mejora < PACIENCIA:
        estado.epoca += 1
        sincronizar()
        inicio = time.perf_counter()
        perdida = pasar_epoca(modelo, optimizador, entrenamiento, horizonte, hp.lote, generador)
        sincronizar()
        fin_entrenamiento = time.perf_counter()
        evaluacion = evaluar(modelo, validacion, horizonte, estado.umbral)
        sincronizar()
        fin_validacion = time.perf_counter()

        estado.historial.append(
            {
                "epoca": estado.epoca,
                "perdida_entrenamiento": perdida,
                "perdida_validacion": evaluacion.perdida,
                "auc_validacion": evaluacion.auc,
                "f1_validacion": evaluacion.confusion.f1,
                "proporcion_positivos_validacion": evaluacion.proporcion,
                "duracion_entrenamiento_s": fin_entrenamiento - inicio,
                "duracion_validacion_s": fin_validacion - fin_entrenamiento,
            }
        )
        if evaluacion.perdida < estado.mejor_perdida:
            estado.mejor_perdida = evaluacion.perdida
            estado.mejor_epoca = estado.epoca
            estado.sin_mejora = 0
            estado.mejor_confusion = asdict(evaluacion.confusion)
            estado.mejor_proporcion = evaluacion.proporcion
            estado.mejor_auc = evaluacion.auc
            estado.mejores_pesos = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            estado.sin_mejora += 1
        guardar_checkpoint(
            ruta_checkpoint,
            {
                "commit": commit,
                "modelo": modelo.state_dict(),
                "optimizador": optimizador.state_dict(),
                "estado": asdict(estado),
                "generador": generador.get_state(),
                "aleatorio": estado_aleatorio(),
            },
        )
        log.info(
            "Época %d. Pérdida %.5f. Pérdida de validación %.5f. AUC %.4f. F1 con umbral %.4f %.5f. Positivos %.4f. Entrenamiento %.2f s. Validación %.2f s",
            estado.epoca,
            perdida,
            evaluacion.perdida,
            evaluacion.auc,
            estado.umbral,
            evaluacion.confusion.f1,
            evaluacion.proporcion,
            fin_entrenamiento - inicio,
            fin_validacion - fin_entrenamiento,
        )
    return estado


@torch.no_grad()
def medir_inferencia_ms(modelo: nn.Module, barras: Barras, horizonte: int) -> float:
    """Latencia de una ventana con lote 1, mediana de 1000 pasadas tras 100 de calentamiento (decisión 12)."""
    modelo.eval()
    x, g = barras.ventanas(barras.validas[horizonte][:1])
    for _ in range(CALENTAMIENTO_INFERENCIA):
        modelo(x, g)
    medidas = []
    for _ in range(MEDIDAS_INFERENCIA):
        sincronizar()
        inicio = time.perf_counter()
        modelo(x, g)
        sincronizar()
        medidas.append(time.perf_counter() - inicio)
    return statistics.median(medidas) * 1000
