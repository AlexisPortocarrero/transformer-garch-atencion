"""Tramos del laboratorio: entrenamiento, V-a y V-b, reconstruidos en memoria desde data/raw.

Nunca abre data/processed/test.parquet ni garch_test.parquet. V-b (2026-04-28 a 2026-10-06) se
reconstruye con las mismas funciones de src/data y src/garch, que no se modifican. Ninguna fila
posterior a FECHA_LIMITE entra al laboratorio.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from src.data.build import preparar_simbolo
from src.data.etiquetas import HORIZONTES
from src.data.mascara import indice_de_grilla
from src.data.particion import cargar_cortes
from src.eda.datos import RAIZ, calendario, leer_crudas
from src.garch.modelo import FACTOR, filtrar

FECHA_LIMITE = "2026-10-06"
TRAMOS = {"entrenamiento": "entrenamiento", "validacion": "va", "prueba": "vb"}
TRAMOS_LAB = ("entrenamiento", "va", "vb")
BASE_Z = ("retorno_z", "rango_z", "log_volumen_z", "minuto_z")
CACHE = RAIZ / "data/lab/cache"
PROHIBIDOS = ("test.parquet", "garch_test.parquet")

# Columnas que ve una función de entradas. Sin etiquetas, retornos futuros, máscaras ni GARCH.
COLUMNAS_ENTRADAS = (
    "timestamp", "sesion", "tramo", "open", "high", "low", "close", "volume", "trade_count", "vwap",
    "retorno", "rango", "log_volumen", "minuto", *BASE_Z,
)


class FechaProhibida(ValueError):
    pass


def exigir_hasta_limite(tabla: pd.DataFrame) -> None:
    if (tabla["sesion"] > FECHA_LIMITE).any():
        raise FechaProhibida(f"Hay barras posteriores a {FECHA_LIMITE}")


def varianza_garch(tabla: pd.DataFrame, simbolo: str) -> pd.DataFrame:
    """Filtra con los parámetros ya estimados en entrenamiento (results/garch/parametros.csv)."""
    p = pd.read_csv(RAIZ / "results/garch/parametros.csv").set_index("simbolo").loc[simbolo]
    con_retorno = tabla["retorno"].notna().to_numpy()
    varianza, backcast = filtrar(tabla.loc[con_retorno, "retorno"].to_numpy() * FACTOR, p.omega, p.alpha, p.beta)
    if not np.isclose(backcast, p.backcast, rtol=1e-12, atol=0):
        raise ValueError(f"{simbolo}: el backcast difiere del guardado en entrenamiento")
    columna = np.full(len(tabla), np.nan)
    columna[con_retorno] = varianza
    logaritmo = np.log(columna)
    return tabla.assign(
        varianza_garch=columna,
        g_varianza=(logaritmo - p.media_log_varianza) / p.desviacion_log_varianza,
    )


def construir_tabla(simbolo: str) -> pd.DataFrame:
    crudas = leer_crudas(simbolo)
    if crudas["timestamp"].max().strftime("%Y-%m-%d") > FECHA_LIMITE:
        raise FechaProhibida(f"{simbolo}: data/raw tiene barras posteriores a {FECHA_LIMITE}")
    cal = calendario(simbolo)
    tabla = preparar_simbolo(simbolo, crudas, cal, cargar_cortes()).tabla
    exigir_hasta_limite(tabla)
    tabla = varianza_garch(tabla, simbolo)
    tabla["tramo"] = tabla["tramo"].map(TRAMOS)
    tabla["grilla"] = indice_de_grilla(tabla, cal)
    return tabla.reset_index(drop=True)


def cargar_tabla(simbolo: str, cache: Path = CACHE) -> pd.DataFrame:
    ruta = cache / f"{simbolo}.parquet"
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        construir_tabla(simbolo).to_parquet(ruta, index=False)
    tabla = pd.read_parquet(ruta)
    exigir_hasta_limite(tabla)
    return tabla


def tabla_para_entradas(tabla: pd.DataFrame) -> pd.DataFrame:
    return tabla[list(COLUMNAS_ENTRADAS)].copy()


def calcular_entradas(tabla: pd.DataFrame, funcion=None) -> pd.DataFrame:
    """Columnas de entrada del modelo. Las de BASE_Z pasan igual; las demás se estandarizan con entrenamiento."""
    if funcion is None:
        return tabla[list(BASE_Z)].copy()
    crudas = funcion(tabla_para_entradas(tabla))
    if len(crudas) != len(tabla):
        raise ValueError("La función de entradas cambió el número de filas")
    entrenamiento = (tabla["tramo"] == "entrenamiento").to_numpy()
    salida = {}
    for columna in crudas.columns:
        valores = crudas[columna].to_numpy(dtype=np.float64)
        if columna in BASE_Z and np.array_equal(valores, tabla[columna].to_numpy(), equal_nan=True):
            salida[columna] = valores
            continue
        media, desviacion = np.nanmean(valores[entrenamiento]), np.nanstd(valores[entrenamiento], ddof=1)
        if not np.isfinite(desviacion) or desviacion == 0:
            raise ValueError(f"La entrada {columna} no varía en entrenamiento")
        salida[columna] = (valores - media) / desviacion
    return pd.DataFrame(salida, index=tabla.index)


def ventana_contigua(grilla: np.ndarray, vacias: np.ndarray, longitud: int) -> np.ndarray:
    """True en i si las filas i-L+1..i son minutos contiguos y ninguna tiene entradas vacías."""
    atras = longitud - 1
    resultado = np.zeros(len(grilla), dtype=bool)
    resultado[atras:] = grilla[atras:] - grilla[:-atras] == atras
    acumuladas = np.concatenate([[0], np.cumsum(vacias)])
    sin_vacias = np.zeros(len(grilla), dtype=bool)
    sin_vacias[atras:] = acumuladas[longitud:] - acumuladas[:-longitud] == 0
    return resultado & sin_vacias


@dataclass(frozen=True)
class DatosAccion:
    """Toda la acción en el dispositivo. Las filas de cada tramo indexan x, g y etiquetas."""

    simbolo: str
    longitud: int
    x: Tensor  # (barras, entradas)
    g: Tensor  # (barras,)
    etiquetas: dict[int, Tensor]
    filas: dict[tuple[str, int], Tensor]  # (tramo, horizonte) -> índices

    def ventanas(self, filas: Tensor) -> tuple[Tensor, Tensor]:
        indices = filas[:, None] + torch.arange(1 - self.longitud, 1, device=filas.device)
        return self.x[indices], self.g[indices]

    @property
    def entradas(self) -> int:
        return self.x.shape[1]


def filas_por_tramo(tabla: pd.DataFrame, entradas: pd.DataFrame, longitud: int) -> dict[tuple[str, int], np.ndarray]:
    """Entrenamiento usa sus filas válidas cuya ventana de L barras es contigua y queda en entrenamiento.

    V-a y V-b usan exactamente las filas válidas de la primera iteración, para que toda variante se
    evalúe sobre las mismas muestras. Si una de esas ventanas tuviera entradas vacías, se detiene.
    """
    vacias = entradas.isna().any(axis=1).to_numpy() | np.isnan(tabla["g_varianza"].to_numpy())
    contigua = ventana_contigua(tabla["grilla"].to_numpy(), vacias, longitud)
    tramo = tabla["tramo"].to_numpy()
    inicio_tramo = {t: int(np.flatnonzero(tramo == t)[0]) for t in TRAMOS_LAB}
    filas = {}
    for h in HORIZONTES:
        valida = tabla[f"valida_h{h}"].to_numpy(dtype=bool)
        indice = np.arange(len(tabla))
        entrenamiento = valida & contigua & (tramo == "entrenamiento") & (indice - (longitud - 1) >= inicio_tramo["entrenamiento"])
        filas[("entrenamiento", h)] = np.flatnonzero(entrenamiento)
        for t in ("va", "vb"):
            elegidas = np.flatnonzero(valida & (tramo == t))
            if not contigua[elegidas].all():
                raise ValueError(f"{tabla['symbol'].iloc[0]}: hay ventanas de {t} con entradas vacías o saltos")
            filas[(t, h)] = elegidas
    return filas


def a_dispositivo(
    simbolo: str, tabla: pd.DataFrame, entradas: pd.DataFrame, longitud: int, dispositivo: torch.device
) -> DatosAccion:
    filas = filas_por_tramo(tabla, entradas, longitud)
    return DatosAccion(
        simbolo=simbolo,
        longitud=longitud,
        x=torch.tensor(entradas.to_numpy(dtype=np.float32), device=dispositivo),
        g=torch.tensor(tabla["g_varianza"].to_numpy(dtype=np.float32), device=dispositivo),
        etiquetas={
            h: torch.tensor(tabla[f"etiqueta_h{h}"].to_numpy(dtype=np.float32, na_value=np.nan), device=dispositivo)
            for h in HORIZONTES
        },
        filas={clave: torch.tensor(f, device=dispositivo) for clave, f in filas.items()},
    )
