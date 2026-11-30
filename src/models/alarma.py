"""Alarma de época trivial (decisión 12). No cambia el protocolo, se revisa en el piloto."""

import math

from torch import Tensor

LIMITE_INFERIOR = 0.05
LIMITE_SUPERIOR = 0.95


def predecir(logits: Tensor, umbral: float) -> Tensor:
    """Probabilidad mayor que el umbral, comparada como logit en doble precisión."""
    return logits.double() > math.log(umbral / (1 - umbral))


def proporcion_positivos(logits: Tensor, umbral: float) -> float:
    return predecir(logits, umbral).float().mean().item()


def epoca_trivial(proporcion: float) -> bool:
    return proporcion > LIMITE_SUPERIOR or proporcion < LIMITE_INFERIOR
