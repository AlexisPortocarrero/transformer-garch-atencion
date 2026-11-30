"""Determinismo completo. Este módulo se importa antes de la primera llamada a CUDA."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random

import numpy as np
import torch


def fijar_determinismo(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def estado_aleatorio() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restaurar_estado_aleatorio(estado: dict) -> None:
    random.setstate(estado["python"])
    np.random.set_state(estado["numpy"])
    torch.set_rng_state(estado["torch"])
    if estado["cuda"]:
        torch.cuda.set_rng_state_all(estado["cuda"])


def sincronizar() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
