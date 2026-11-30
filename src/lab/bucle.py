"""Bucle del laboratorio. Con la variante de referencia hace lo mismo que src/train/bucle.py.

Agrega lo que el equipo 2 necesita (calentamiento, coseno, recorte, weight decay), micro-lotes con
gradiente acumulado cuando una ventana larga no cabe en la GPU, un límite de tiempo por llamada con
checkpoint por época, y la evaluación de V-b con los pesos de la época elegida en V-a.
"""

import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn

from src.lab.datos import DatosAccion
from src.lab.variante import Variante
from src.models.alarma import predecir, proporcion_positivos
from src.train.bucle import calcular_auc, calcular_confusion, guardar_checkpoint
from src.train.configs import Hiperparametros
from src.train.determinismo import estado_aleatorio, restaurar_estado_aleatorio, sincronizar

MEMORIA_ATENCION = 3e9  # bytes para logits y pesos de atención guardados en un micro-lote
LOTE_EVALUACION = 4096


def crear_optimizador(modelo: nn.Module, tasa: float, variante: Variante) -> torch.optim.AdamW:
    volatilidad, resto = [], []
    for nombre, parametro in modelo.named_parameters():
        es_volatilidad = any(nombre.endswith(n) or f".{n}." in f".{nombre}." for n in variante.nombres_volatilidad)
        (volatilidad if es_volatilidad else resto).append(parametro)
    return torch.optim.AdamW(
        [
            {"params": resto, "weight_decay": variante.weight_decay},
            {"params": volatilidad, "weight_decay": 0.0, "lr": tasa * variante.tasa_volatilidad},
        ],
        lr=tasa,
    )


def factor_tasa(paso: int, pasos_epoca: int, max_epocas: int, variante: Variante) -> float:
    """Multiplicador de la tasa en el paso (desde 0). 1 en la referencia."""
    calentamiento = variante.calentamiento_epocas * pasos_epoca
    if calentamiento and paso < calentamiento:
        return (paso + 1) / calentamiento
    if variante.coseno:
        total = max_epocas * pasos_epoca
        avance = (paso - calentamiento) / max(1.0, total - calentamiento)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, avance)))
    return 1.0


def tamano_micro(lote: int, capas: int, cabezas: int, longitud: int, memoria: float) -> int:
    por_muestra = capas * cabezas * longitud * longitud * 4 * 4
    return max(1, min(lote, int(memoria // por_muestra)))


@dataclass
class EstadoLab:
    epoca: int = 0
    paso: int = 0
    umbral: float = 0.0
    mejor_perdida: float = math.inf
    mejor_epoca: int = 0
    sin_mejora: int = 0
    mejor_va: dict = field(default_factory=dict)
    mejores_pesos: dict = field(default_factory=dict)
    historial: list[dict] = field(default_factory=list)
    terminado: bool = False


def pasar_epoca(modelo, optimizador, datos: DatosAccion, h: int, hp: Hiperparametros, variante: Variante,
                generador: torch.Generator, estado: EstadoLab, max_epocas: int) -> float:
    modelo.train()
    muestras = datos.filas[("entrenamiento", h)]
    orden = muestras[torch.randperm(len(muestras), generator=generador).to(muestras.device)]
    perdida = nn.BCEWithLogitsLoss()
    micro = tamano_micro(hp.lote, hp.capas, hp.cabezas, datos.longitud, MEMORIA_ATENCION)
    pasos_epoca = math.ceil(len(muestras) / hp.lote)
    tasas_base = [grupo["lr"] for grupo in optimizador.param_groups]
    acumulada = torch.zeros((), device=muestras.device)
    for filas in orden.split(hp.lote):
        factor = factor_tasa(estado.paso, pasos_epoca, max_epocas, variante)
        if factor != 1.0:
            for grupo, base in zip(optimizador.param_groups, tasas_base):
                grupo["lr"] = base * factor
        optimizador.zero_grad()
        if micro >= len(filas):
            valor = perdida(modelo(*datos.ventanas(filas)), datos.etiquetas[h][filas])
            valor.backward()
            valor = valor.detach()
        else:
            valor = torch.zeros((), device=muestras.device)
            for parte in filas.split(micro):
                v = perdida(modelo(*datos.ventanas(parte)), datos.etiquetas[h][parte]) * (len(parte) / len(filas))
                v.backward()
                valor += v.detach()
        if variante.recorte is not None:
            nn.utils.clip_grad_norm_(modelo.parameters(), variante.recorte)
        optimizador.step()
        estado.paso += 1
        acumulada += valor * len(filas)
    for grupo, base in zip(optimizador.param_groups, tasas_base):
        grupo["lr"] = base
    return (acumulada / len(muestras)).item()


@torch.no_grad()
def logits_de(modelo, datos: DatosAccion, filas: Tensor, hp: Hiperparametros) -> Tensor:
    modelo.eval()
    # 4096 como la primera iteración con 60 barras; se reduce con el cuadrado de la longitud
    lote = max(64, int(LOTE_EVALUACION * min(1.0, (60 / datos.longitud) ** 2)))
    return torch.cat([modelo(*datos.ventanas(parte)) for parte in filas.split(lote)])


def medidas(logits: Tensor, y: Tensor, umbral: float) -> dict:
    c = calcular_confusion(logits, y, umbral)
    return {
        "perdida": nn.functional.binary_cross_entropy_with_logits(logits, y).item(),
        "auc": calcular_auc(logits, y),
        "f1": c.f1,
        "proporcion_positivos": proporcion_positivos(logits, umbral),
        "proporcion_1": y.double().mean().item(),
        **asdict(c),
    }


def evaluar_tramo(modelo, datos: DatosAccion, tramo: str, h: int, umbral: float, hp: Hiperparametros) -> dict:
    filas = datos.filas[(tramo, h)]
    return medidas(logits_de(modelo, datos, filas, hp), datos.etiquetas[h][filas], umbral)


def umbral_entrenamiento(datos: DatosAccion, h: int) -> float:
    """π_train sobre las muestras válidas de entrenamiento (decisión 26)."""
    return datos.etiquetas[h][datos.filas[("entrenamiento", h)]].double().mean().item()


def entrenar(modelo, hp: Hiperparametros, variante: Variante, datos: DatosAccion, h: int, semilla: int,
             ruta_checkpoint: Path, firma: str, max_epocas: int, paciencia: int, fin: float, log) -> EstadoLab:
    """Devuelve el estado. Si se acaba el tiempo (time.monotonic() > fin) antes de una época, sale sin terminar."""
    optimizador = crear_optimizador(modelo, hp.tasa, variante)
    generador = torch.Generator().manual_seed(semilla)
    estado = EstadoLab()
    if ruta_checkpoint.exists():
        guardado = torch.load(ruta_checkpoint, map_location="cpu", weights_only=False)
        if guardado["firma"] == firma:
            modelo.load_state_dict(guardado["modelo"])
            optimizador.load_state_dict(guardado["optimizador"])
            estado = EstadoLab(**guardado["estado"])
            generador.set_state(guardado["generador"])
            restaurar_estado_aleatorio(guardado["aleatorio"])
            log(f"Reanuda desde la época {estado.epoca}")
        else:
            log("Checkpoint de otra definición, empieza de cero")
    estado.umbral = umbral_entrenamiento(datos, h)

    while estado.epoca < max_epocas and estado.sin_mejora < paciencia:
        if time.monotonic() > fin:
            return estado
        estado.epoca += 1
        sincronizar()
        inicio = time.perf_counter()
        perdida = pasar_epoca(modelo, optimizador, datos, h, hp, variante, generador, estado, max_epocas)
        sincronizar()
        fin_entrenamiento = time.perf_counter()
        va = evaluar_tramo(modelo, datos, "va", h, estado.umbral, hp)
        sincronizar()
        fila = {
            "epoca": estado.epoca,
            "perdida_entrenamiento": perdida,
            "perdida_va": va["perdida"],
            "auc_va": va["auc"],
            "f1_va": va["f1"],
            "proporcion_positivos_va": va["proporcion_positivos"],
            "duracion_entrenamiento_s": fin_entrenamiento - inicio,
            "duracion_validacion_s": time.perf_counter() - fin_entrenamiento,
        }
        estado.historial.append(fila)
        if va["perdida"] < estado.mejor_perdida:
            estado.mejor_perdida, estado.mejor_epoca, estado.sin_mejora = va["perdida"], estado.epoca, 0
            estado.mejor_va = va
            estado.mejores_pesos = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            estado.sin_mejora += 1
        guardar_checkpoint(
            ruta_checkpoint,
            {
                "firma": firma,
                "modelo": modelo.state_dict(),
                "optimizador": optimizador.state_dict(),
                "estado": asdict(estado),
                "generador": generador.get_state(),
                "aleatorio": estado_aleatorio(),
            },
        )
        log(
            f"Época {estado.epoca}. Pérdida {perdida:.5f}. V-a pérdida {va['perdida']:.5f} AUC {va['auc']:.4f} "
            f"F1 {va['f1']:.4f} positivos {va['proporcion_positivos']:.3f}. {fila['duracion_entrenamiento_s']:.1f} s"
        )
    estado.terminado = True
    return estado


@torch.no_grad()
def medir_inferencia_ms(modelo, datos: DatosAccion, h: int, calentamiento: int = 20, repeticiones: int = 200) -> float:
    """Latencia con lote 1, mediana tras calentamiento. Menos repeticiones que la primera iteración."""
    modelo.eval()
    x, g = datos.ventanas(datos.filas[("va", h)][:1])
    for _ in range(calentamiento):
        modelo(x, g)
    tiempos = []
    for _ in range(repeticiones):
        sincronizar()
        inicio = time.perf_counter()
        modelo(x, g)
        sincronizar()
        tiempos.append(time.perf_counter() - inicio)
    return statistics.median(tiempos) * 1000
