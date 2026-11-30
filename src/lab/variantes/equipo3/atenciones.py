"""Atenciones alternativas de la versión 3 (equipo 3). Razones y fuentes en docs/lab/equipos/equipo3/hipotesis.md.

Todas heredan de AtencionMulticabeza y solo cambian cómo entra g = g(σ²), el logaritmo estandarizado de la
varianza condicional GARCH (decisión 7), por barra. Ninguna recibe otra medida de volatilidad.

Forma general, en la cabeza h de la capa l:
    logit_ij = (q_i·k_j/√d) · f_ij(g) + b_ij(g)
    salida_i = c_i(g) · Σ_j softmax_j(logit_ij) v_j
Con los parámetros de volatilidad en 0, f = 1, b = 0 y c = 1 exactos en coma flotante, y la salida es
idéntica (torch.equal) a la de la versión 1 con los mismos pesos comunes.

Inicialización. ModeloLab construye primero el encoder de la versión 3 y después reemplaza la atención de
cada bloque con la fábrica. Si la fábrica creara proyecciones nuevas, q, k, v y salida tendrían otro
sorteo que en V1 con la misma semilla, y el generador global quedaría corrido. Para que la comparación
pareada por semilla con V1 no mezcle el efecto de la variante con otro sorteo, construir() crea el
módulo sin consumir el generador global y copia q, k, v y salida de la atención que reemplaza.
"""

import inspect
import math

import torch
from torch import Tensor, nn

from src.models.arquitectura import AtencionMulticabeza, BloqueEncoder, Configuracion, Version

UMBRAL_EXTREMO = 1.0  # g estandarizado, una desviación de entrenamiento sobre la media
OCULTAS = 8  # unidades de las redes pequeñas que aprenden g


class AtencionE3(AtencionMulticabeza):
    """Base del equipo 3. Las subclases sobrescriben factor, sesgo o compuerta."""

    usa_lambdas = False
    nombres = ()  # sufijos de los parámetros de volatilidad propios, sin el prefijo "atencion."

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        if not self.usa_lambdas:
            self.lambdas = None

    def escalar(self) -> nn.Parameter:
        return nn.Parameter(torch.zeros(self.cabezas))

    def factor(self, g: Tensor) -> Tensor | None:
        """f_ij que multiplica los logits escalados. None equivale a 1."""
        return None

    def compuerta(self, g: Tensor) -> Tensor | None:
        """c_i que multiplica la salida de cada cabeza, forma (lote, cabezas, longitud, 1). None equivale a 1."""
        return None

    def forward(self, x: Tensor, g: Tensor) -> tuple[Tensor, Tensor]:
        q, k, v = self.dividir(self.q(x)), self.dividir(self.k(x)), self.dividir(self.v(x))
        logits = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        f = self.factor(g)
        if f is not None:
            logits = logits * f
        pesos = (logits + self.sesgo(g)).softmax(dim=-1)
        salida = self.dropout(pesos) @ v
        c = self.compuerta(g)
        if c is not None:
            salida = salida * c
        return self.salida(salida.transpose(1, 2).flatten(2)), pesos


def por_cabeza(parametro: Tensor) -> Tensor:
    return parametro.view(1, -1, 1, 1)


def de_clave(g: Tensor) -> Tensor:
    """g_j con forma (lote, 1, 1, longitud)."""
    return g[:, None, None, :]


def de_consulta(g: Tensor) -> Tensor:
    """g_i con forma (lote, 1, longitud, 1)."""
    return g[:, None, :, None]


class AditivaInicial(AtencionE3):
    """b_ij = λ_{l,h}·g_j, como la V3 actual, con λ iniciado repartido entre -0,5 y 0,5 por cabeza."""

    usa_lambdas = True
    nombres = ("lambdas",)

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        with torch.no_grad():
            self.lambdas.copy_(torch.linspace(-0.5, 0.5, self.cabezas))


class Temperatura(AtencionE3):
    """f_i = 2σ(θ_{l,h}·g_i), es decir logits divididos por τ_i = 1 / (2σ(θ·g_i)), según la barra que consulta."""

    nombres = ("thetas",)

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.thetas = self.escalar()

    def factor(self, g: Tensor) -> Tensor:
        return 2 * torch.sigmoid(por_cabeza(self.thetas) * de_consulta(g))


class Regimen(AtencionE3):
    """b_ij = (λ_{l,h} + δ_{l,h}·(2r − 1))·g_j, con r = σ(media de g en la ventana) como régimen de la ventana."""

    usa_lambdas = True
    nombres = ("lambdas", "deltas")

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.deltas = self.escalar()

    def sesgo(self, g: Tensor) -> Tensor:
        regimen = 2 * torch.sigmoid(g.mean(dim=1)) - 1  # (lote,)
        escala = self.lambdas[None, :] + self.deltas[None, :] * regimen[:, None]  # (lote, cabezas)
        return escala[:, :, None, None] * de_clave(g)


class Extremos(AtencionE3):
    """b_ij = λ_{l,h}·g_j + κ_{l,h}·max(0, g_j − 1). El segundo término solo actúa en las barras de varianza extrema."""

    usa_lambdas = True
    nombres = ("lambdas", "kappas")

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.kappas = self.escalar()

    def sesgo(self, g: Tensor) -> Tensor:
        exceso = torch.relu(g - UMBRAL_EXTREMO)
        return por_cabeza(self.lambdas) * de_clave(g) + por_cabeza(self.kappas) * de_clave(exceso)


class Diferencia(AtencionE3):
    """f_ij = exp(−γ_{l,h}·|g_i − g_j|), decaimiento de los logits por la diferencia de varianza entre las dos barras."""

    nombres = ("gammas",)

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.gammas = self.escalar()

    def factor(self, g: Tensor) -> Tensor:
        distancia = (de_consulta(g) - de_clave(g)).abs()  # (lote, 1, L, L)
        return torch.exp(-por_cabeza(self.gammas) * distancia)


class Bilineal(AtencionE3):
    """b_ij = λ_{l,h}·g_j + μ_{l,h}·g_i·g_j. El segundo término hace que la preferencia por g_j dependa de g_i."""

    usa_lambdas = True
    nombres = ("lambdas", "mus")

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.mus = self.escalar()

    def sesgo(self, g: Tensor) -> Tensor:
        return por_cabeza(self.lambdas) * de_clave(g) + por_cabeza(self.mus) * de_consulta(g) * de_clave(g)


class RecenciaVolatil(AtencionE3):
    """b_ij = −m_{l,h}·g_i·|i − j|/L. Sesgo de recencia tipo ALiBi cuya pendiente depende solo de g_i.

    No hay pendiente constante, que sería información de posición y no de volatilidad.
    """

    nombres = ("pendientes",)

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.pendientes = self.escalar()

    def sesgo(self, g: Tensor) -> Tensor:
        longitud = g.shape[1]
        posicion = torch.arange(longitud, device=g.device, dtype=g.dtype)
        distancia = (posicion[:, None] - posicion[None, :]).abs() / longitud  # (L, L)
        return -por_cabeza(self.pendientes) * de_consulta(g) * distancia


class RedG(AtencionE3):
    """b_ij = φ_{l}(g_j)_h, con φ una red 1 → 8 → cabezas con GELU y la última capa en 0."""

    nombres = ("red_g",)

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.red_g = nn.Sequential(nn.Linear(1, OCULTAS), nn.GELU(), nn.Linear(OCULTAS, self.cabezas))
        nn.init.zeros_(self.red_g[2].weight)
        nn.init.zeros_(self.red_g[2].bias)

    def sesgo(self, g: Tensor) -> Tensor:
        return self.red_g(g[..., None]).transpose(1, 2)[:, :, None, :]  # (lote, cabezas, 1, L)


class ParIJ(nn.Module):
    """ψ(g_i, g_j) = W₂·GELU(a·g_i + b·g_j + c). La primera capa es separable, para no repetir la entrada en L²."""

    def __init__(self, cabezas: int):
        super().__init__()
        self.consulta = nn.Linear(1, OCULTAS)
        self.clave = nn.Linear(1, OCULTAS, bias=False)
        self.salida = nn.Linear(OCULTAS, cabezas)
        nn.init.zeros_(self.salida.weight)
        nn.init.zeros_(self.salida.bias)

    def forward(self, g: Tensor) -> Tensor:
        oculta = self.consulta(g[..., None])[:, :, None, :] + self.clave(g[..., None])[:, None, :, :]  # (lote, L, L, 8)
        return self.salida(nn.functional.gelu(oculta)).permute(0, 3, 1, 2)  # (lote, cabezas, L, L)


class RedIJ(AtencionE3):
    """b_ij = ψ_{l}(g_i, g_j)_h, red pequeña sobre el par de varianzas, con la última capa en 0."""

    nombres = ("red_ij",)

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.red_ij = ParIJ(self.cabezas)

    def sesgo(self, g: Tensor) -> Tensor:
        return self.red_ij(g)


class CompuertaSalida(AtencionE3):
    """c_i = 2σ(β_{l,h}·g_i). Cada cabeza pesa más o menos en la salida según la varianza de la barra que consulta."""

    nombres = ("betas",)

    def __init__(self, configuracion: Configuracion, version: Version):
        super().__init__(configuracion, version)
        self.betas = self.escalar()

    def compuerta(self, g: Tensor) -> Tensor:
        return 2 * torch.sigmoid(por_cabeza(self.betas) * de_consulta(g))


COMUNES = ("q.", "k.", "v.", "salida.")


def atencion_reemplazada() -> tuple[AtencionMulticabeza, int] | None:
    """Busca en la pila el bloque de ModeloLab cuya atención se está reemplazando y su índice."""
    from src.lab.modelo import ModeloLab

    marco = inspect.currentframe()
    try:
        marco = marco.f_back
        while marco is not None:
            locales = marco.f_locals
            bloque, modelo = locales.get("bloque"), locales.get("self")
            if isinstance(bloque, BloqueEncoder) and isinstance(modelo, ModeloLab):
                indice = next(i for i, b in enumerate(modelo.bloques) if b is bloque)
                return bloque.atencion, indice
            marco = marco.f_back
    finally:
        del marco
    return None


def construir(clase: type[AtencionE3], configuracion: Configuracion, version: Version) -> AtencionE3:
    """Crea la atención sin mover el generador global y con q, k, v y salida de la atención reemplazada.

    Las redes pequeñas se sortean con un generador propio de la semilla y del índice del bloque. Fuera de
    ModeloLab (sin atención que reemplazar) se crea con el generador global, como cualquier módulo.
    """
    encontrada = atencion_reemplazada()
    if encontrada is None:
        return clase(configuracion, version)
    original, indice = encontrada
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed((torch.initial_seed() + 1009 * (indice + 1)) % 2**63)
        modulo = clase(configuracion, version)
    comunes = {k: v for k, v in original.state_dict().items() if k.startswith(COMUNES)}
    faltan = modulo.load_state_dict(comunes, strict=False)
    if faltan.unexpected_keys or any(k.startswith(COMUNES) for k in faltan.missing_keys):
        raise RuntimeError(f"No se copiaron las proyecciones comunes: {faltan}")
    return modulo


# Una fábrica por variante, con su propio código, para que Variante.firma() las distinga.

def fabrica_aditiva_inicial(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(AditivaInicial, configuracion, version)


def fabrica_temperatura(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(Temperatura, configuracion, version)


def fabrica_regimen(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(Regimen, configuracion, version)


def fabrica_extremos(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(Extremos, configuracion, version)


def fabrica_diferencia(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(Diferencia, configuracion, version)


def fabrica_bilineal(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(Bilineal, configuracion, version)


def fabrica_recencia(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(RecenciaVolatil, configuracion, version)


def fabrica_red_g(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(RedG, configuracion, version)


def fabrica_red_ij(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(RedIJ, configuracion, version)


def fabrica_compuerta(configuracion: Configuracion, version: Version) -> nn.Module:
    return construir(CompuertaSalida, configuracion, version)


def nombres_de(clase: type[AtencionE3]) -> tuple[str, ...]:
    """Sufijos para Variante.nombres_volatilidad."""
    return tuple(f"atencion.{n}" for n in clase.nombres)
