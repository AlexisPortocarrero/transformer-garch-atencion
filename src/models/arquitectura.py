"""Encoder Transformer único para las tres versiones de la variable independiente.

Todo el código es común. VERSIONES fija el único punto donde entra la varianza condicional.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

LONGITUD_SECUENCIA = 60
CARACTERISTICAS_BASE = 4  # retorno, rango, log_volumen, minuto (decisión 6)


@dataclass(frozen=True)
class Version:
    g_en_entrada: bool
    g_en_atencion: bool


VERSIONES = {
    1: Version(g_en_entrada=False, g_en_atencion=False),
    2: Version(g_en_entrada=True, g_en_atencion=False),
    3: Version(g_en_entrada=False, g_en_atencion=True),
}


@dataclass(frozen=True)
class Configuracion:
    capas: int
    cabezas: int
    dimension: int
    dropout: float = 0.0


def atencion_producto_punto(q: Tensor, k: Tensor, v: Tensor, sesgo: Tensor, dropout: nn.Module) -> tuple[Tensor, Tensor]:
    """logit_ij = q_i·k_j/√d + b_ij, antes del softmax. Devuelve la salida y los pesos."""
    logits = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1]) + sesgo
    pesos = logits.softmax(dim=-1)
    return dropout(pesos) @ v, pesos


class AtencionMulticabeza(nn.Module):
    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__()
        c = configuracion
        self.cabezas = c.cabezas
        self.dim_cabeza = c.dimension // c.cabezas
        self.q = nn.Linear(c.dimension, c.dimension)
        self.k = nn.Linear(c.dimension, c.dimension)
        self.v = nn.Linear(c.dimension, c.dimension)
        self.salida = nn.Linear(c.dimension, c.dimension)
        self.dropout = nn.Dropout(c.dropout)
        self.lambdas = nn.Parameter(torch.zeros(c.cabezas)) if version.g_en_atencion else None

    def dividir(self, x: Tensor) -> Tensor:
        lote, longitud, _ = x.shape
        return x.view(lote, longitud, self.cabezas, self.dim_cabeza).transpose(1, 2)

    def sesgo(self, g: Tensor) -> Tensor:
        """b_ij con forma (lote, cabezas, 1, longitud). Depende solo de la barra atendida j."""
        if self.lambdas is None:
            return torch.zeros(g.shape[0], self.cabezas, 1, g.shape[1], dtype=g.dtype, device=g.device)
        return self.lambdas.view(1, -1, 1, 1) * g[:, None, None, :]

    def forward(self, x: Tensor, g: Tensor) -> tuple[Tensor, Tensor]:
        salida, pesos = atencion_producto_punto(
            self.dividir(self.q(x)), self.dividir(self.k(x)), self.dividir(self.v(x)), self.sesgo(g), self.dropout
        )
        return self.salida(salida.transpose(1, 2).flatten(2)), pesos


class BloqueEncoder(nn.Module):
    """Bloque pre-norm."""

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__()
        d = configuracion.dimension
        self.norma_atencion = nn.LayerNorm(d)
        self.atencion = AtencionMulticabeza(configuracion, version)
        self.norma_densa = nn.LayerNorm(d)
        self.densa = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(configuracion.dropout),
            nn.Linear(4 * d, d),
        )
        self.dropout = nn.Dropout(configuracion.dropout)

    def forward(self, x: Tensor, g: Tensor) -> tuple[Tensor, Tensor]:
        atendida, pesos = self.atencion(self.norma_atencion(x), g)
        x = x + self.dropout(atendida)
        return x + self.dropout(self.densa(self.norma_densa(x))), pesos


def codificacion_posicional(longitud: int, dimension: int) -> Tensor:
    """Codificación sinusoidal fija de Vaswani et al. (2017), sin parámetros entrenables."""
    posicion = torch.arange(longitud, dtype=torch.float32)[:, None]
    frecuencia = torch.exp(torch.arange(0, dimension, 2, dtype=torch.float32) * (-math.log(10_000.0) / dimension))
    codigo = torch.zeros(longitud, dimension)
    codigo[:, 0::2] = torch.sin(posicion * frecuencia)
    codigo[:, 1::2] = torch.cos(posicion * frecuencia)
    return codigo


class EncoderClasificador(nn.Module):
    """Recibe x (lote, longitud, 4) y g (lote, longitud). Devuelve un logit por ventana, del último token."""

    def __init__(self, numero_version: int, configuracion: Configuracion, longitud: int = LONGITUD_SECUENCIA):
        super().__init__()
        self.version = VERSIONES[numero_version]
        c = configuracion
        self.proyeccion = nn.Linear(CARACTERISTICAS_BASE + self.version.g_en_entrada, c.dimension)
        self.register_buffer("posicion", codificacion_posicional(longitud, c.dimension), persistent=False)
        self.dropout = nn.Dropout(c.dropout)
        self.bloques = nn.ModuleList(BloqueEncoder(c, self.version) for _ in range(c.capas))
        self.norma_final = nn.LayerNorm(c.dimension)
        self.cabeza = nn.Linear(c.dimension, 1)

    def atender(self, x: Tensor, g: Tensor) -> tuple[Tensor, list[Tensor]]:
        if self.version.g_en_entrada:
            x = torch.cat([x, g[..., None]], dim=-1)
        h = self.dropout(self.proyeccion(x) + self.posicion)
        pesos = []
        for bloque in self.bloques:
            h, p = bloque(h, g)
            pesos.append(p)
        return self.cabeza(self.norma_final(h)[:, -1]).squeeze(-1), pesos

    def forward(self, x: Tensor, g: Tensor) -> Tensor:
        return self.atender(x, g)[0]


def contar_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
