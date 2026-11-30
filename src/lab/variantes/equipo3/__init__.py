"""Variantes del equipo 3, formas de incorporar g(σ²) en la atención de la versión 3.

Razones y fuentes en docs/lab/equipos/equipo3/hipotesis.md. VARIANTES está ordenada por prioridad.
Todas usan solo g, el logaritmo estandarizado de la varianza condicional GARCH de la primera iteración,
y compiten. No cambian entradas, tamaño, capas, cabezas ni entrenamiento, salvo la tasa de los
parámetros de volatilidad (tasa_volatilidad), que no tienen weight decay. Las dos primeras solo cambian
la tasa de λ en la V3 actual. Las demás usan una tasa 10 veces la del modelo, igual que e3_aditiva_t10,
para que la comparación entre formas no mezcle el efecto de la tasa.
"""

from src.lab.variante import Variante
from src.lab.variantes.equipo3 import atenciones as a

TASA_FORMAS = 10.0


def variante(nombre: str, descripcion: str, fabrica, clase, tasa: float = TASA_FORMAS) -> Variante:
    return Variante(nombre, 3, descripcion, atencion=fabrica, tasa_volatilidad=tasa,
                    nombres_volatilidad=a.nombres_de(clase), solo_version=3)


VARIANTES = [
    Variante("e3_aditiva_t10", 3, "V3 actual, λ·g_j, con la tasa de λ 10 veces la del modelo",
             tasa_volatilidad=10.0, solo_version=3),
    Variante("e3_aditiva_t100", 3, "V3 actual, λ·g_j, con la tasa de λ 100 veces la del modelo",
             tasa_volatilidad=100.0, solo_version=3),
    variante("e3_aditiva_init", "V3 actual, λ·g_j, con λ iniciado de -0,5 a 0,5 entre cabezas y tasa ×10",
             a.fabrica_aditiva_inicial, a.AditivaInicial),
    variante("e3_temperatura", "Logits multiplicados por 2σ(θ·g_i), temperatura según la varianza de la consulta",
             a.fabrica_temperatura, a.Temperatura),
    variante("e3_regimen", "Sesgo (λ + δ·(2σ(media de g) − 1))·g_j, λ según el régimen de la ventana",
             a.fabrica_regimen, a.Regimen),
    variante("e3_extremos", "Sesgo λ·g_j + κ·max(0, g_j − 1), término propio para varianza extrema",
             a.fabrica_extremos, a.Extremos),
    variante("e3_diferencia_ij", "Logits multiplicados por exp(−γ·|g_i − g_j|), decaimiento por diferencia de varianza",
             a.fabrica_diferencia, a.Diferencia),
    variante("e3_bilineal_ij", "Sesgo λ·g_j + μ·g_i·g_j, preferencia por g_j según g_i",
             a.fabrica_bilineal, a.Bilineal),
    variante("e3_recencia_sigma", "Sesgo de recencia −m·g_i·|i − j|/L, pendiente tipo ALiBi según g_i",
             a.fabrica_recencia, a.RecenciaVolatil),
    variante("e3_red_g", "Sesgo φ(g_j) por cabeza, red 1 → 8 → cabezas con la última capa en 0",
             a.fabrica_red_g, a.RedG),
    variante("e3_compuerta", "Salida de cada cabeza multiplicada por 2σ(β·g_i), compuerta por varianza",
             a.fabrica_compuerta, a.CompuertaSalida),
    variante("e3_red_ij", "Sesgo ψ(g_i, g_j) por cabeza, red separable 2 → 8 → cabezas con la última capa en 0",
             a.fabrica_red_ij, a.RedIJ),
]

# Sin inicio neutro. Con sus parámetros de volatilidad en 0 sí reproduce a V1.
SIN_INICIO_NEUTRO = {"e3_aditiva_init"}
