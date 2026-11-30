"""GARCH(1,1) de media cero con arch: estimación en entrenamiento y filtrado con parámetros fijos (decisiones 19 a 21)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model

FACTOR = 10_000  # puntos básicos, decisión 19
INICIOS_DE_REINICIO = ((0.2, 0.75), (0.15, 0.84))
HOLGURA_REINICIO = 0.01


@dataclass(frozen=True)
class Ajuste:
    omega: float
    alpha: float
    beta: float
    log_verosimilitud: float
    ee_omega: float
    ee_alpha: float
    ee_beta: float
    codigo_optimizador: int
    mejor_reinicio: float
    varianza: np.ndarray

    @property
    def persistencia(self) -> float:
        return self.alpha + self.beta

    @property
    def convergio(self) -> bool:
        """El código 0 no basta: arch lo devuelve también cuando se queda en el punto inicial."""
        return self.codigo_optimizador == 0 and self.mejor_reinicio - self.log_verosimilitud < HOLGURA_REINICIO


def modelo(y: np.ndarray, media: str = "Zero"):
    return arch_model(y, mean=media, vol="GARCH", p=1, q=1, dist="normal", rescale=False)


def estimar(retornos: np.ndarray, factor: int = FACTOR) -> Ajuste:
    y = retornos * factor
    res = modelo(y).fit(disp="off")
    reinicios = [
        modelo(y).fit(disp="off", starting_values=np.array([y.var() * (1 - a - b), a, b])).loglikelihood
        for a, b in INICIOS_DE_REINICIO
    ]
    omega, alpha, beta = res.params
    ee_omega, ee_alpha, ee_beta = res.std_err
    return Ajuste(
        omega,
        alpha,
        beta,
        res.loglikelihood,
        ee_omega,
        ee_alpha,
        ee_beta,
        res.convergence_flag,
        max(reinicios),
        res.conditional_volatility**2,
    )


def recursion(y: np.ndarray, omega: float, alpha: float, beta: float, backcast: float) -> np.ndarray:
    varianza = np.empty(len(y))
    previa, cuadrado = backcast, backcast
    for t, valor in enumerate(y):
        varianza[t] = previa = omega + alpha * cuadrado + beta * previa
        cuadrado = valor * valor
    return varianza


def filtrar(y: np.ndarray, omega: float, alpha: float, beta: float) -> tuple[np.ndarray, float]:
    """Varianza condicional con parámetros fijos. Devuelve también el backcast usado.

    fix() acota la varianza con estadísticos de toda la serie, lo que dejaría entrar el futuro si una
    cota llegara a activarse. Por eso el resultado se contrasta con la recursión sin cotas.
    """
    m = modelo(y)
    varianza = m.fix([omega, alpha, beta]).conditional_volatility ** 2
    backcast = m.volatility.backcast(y)
    if not np.allclose(varianza, recursion(y, omega, alpha, beta, backcast), rtol=1e-9, atol=0):
        raise ValueError("arch activó una cota de varianza. La serie filtrada dependería del futuro.")
    return varianza, backcast


def procesar_simbolo(tabla: pd.DataFrame) -> tuple[Ajuste, float, float, float, pd.DataFrame]:
    """Recibe filas ordenadas de una acción, con columnas tramo y retorno.

    La fila sin retorno se omite de la recursión y queda sin varianza (decisión 21). Devuelve el ajuste,
    el backcast, la media y la desviación de ln σ² en entrenamiento, y la tabla con las columnas nuevas.
    """
    entrenamiento = (tabla["tramo"] == "entrenamiento").to_numpy()
    con_retorno = tabla["retorno"].notna().to_numpy()
    ajuste = estimar(tabla.loc[entrenamiento & con_retorno, "retorno"].to_numpy())

    varianza, backcast = filtrar(
        tabla.loc[con_retorno, "retorno"].to_numpy() * FACTOR, ajuste.omega, ajuste.alpha, ajuste.beta
    )
    if not np.allclose(varianza[: len(ajuste.varianza)], ajuste.varianza, rtol=1e-9, atol=0):
        raise ValueError("El filtrado no reproduce la varianza de la estimación en entrenamiento.")

    columna = np.full(len(tabla), np.nan)
    columna[con_retorno] = varianza
    logaritmo = pd.Series(np.log(columna), index=tabla.index)
    media, desviacion = logaritmo[entrenamiento].mean(), logaritmo[entrenamiento].std()
    return (
        ajuste,
        backcast,
        media,
        desviacion,
        tabla.assign(varianza_garch=columna, log_varianza_garch=logaritmo, g_varianza=(logaritmo - media) / desviacion),
    )
