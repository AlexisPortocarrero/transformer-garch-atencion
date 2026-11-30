"""Conjuntos de entradas F0, F1, F2 y F3 y las referencias (preregistro, sección 5).

Cada característica de la barra t usa solo información hasta el cierre de t. Las ventanas pueden cruzar
sesiones (decisión 4) y los retornos usan la columna `retorno`, sin salto nocturno. La estandarización
usa solo las filas de entrenamiento.
"""

import numpy as np
import pandas as pd

RECORTE = 10.0
LN2 = np.log(2.0)

F0 = (
    "retorno_z", "rango_z", "log_volumen_z", "minuto_z", "g_varianza",
    *(f"retorno_z_l{k}" for k in range(1, 6)),
    "media60_retorno_z", "desv60_retorno_z", "media60_rango_z", "media60_log_volumen_z",
)
F1_EXTRA = (
    "mom5", "mom15", "mom60", "rsi14", "macd_hist", "bb_pctb", "dist_vwap", "ret_sesion", "salto_nocturno",
    "atr14", "parkinson15", "garman_klass15", "rv15", "rv60",
    "vol_rel20", "tam_operacion", "clv", "spread_ar30", "min_al_cierre",
)
CONTEXTO = ("SPY", "QQQ", "XLK")
SUFIJOS_F2 = ("r0", "r1", "s5", "s15")
REFERENCIAS = {"VOL": ("g_varianza",), "HORA": ("minuto",), "VOLHORA": ("g_varianza", "minuto")}


def columnas_f2(otros: list[str]) -> tuple[str, ...]:
    return tuple(f"{a}_{s}" for a in (*CONTEXTO, *otros) for s in SUFIJOS_F2)


def conjuntos(otros: list[str]) -> dict[str, tuple[str, ...]]:
    f2 = columnas_f2(otros)
    return {
        "F0": F0,
        "F1": (*F0, *F1_EXTRA),
        "F2": (*F0, *f2),
        "F3": (*F0, *F1_EXTRA, *f2),
        **REFERENCIAS,
    }


def _rodante(s: pd.Series, n: int, como: str) -> pd.Series:
    r = s.rolling(n, min_periods=n)
    return getattr(r, como)()


def base_f0(t: pd.DataFrame) -> dict[str, pd.Series]:
    c = {k: t[k] for k in ("retorno_z", "rango_z", "log_volumen_z", "minuto_z", "g_varianza")}
    for k in range(1, 6):
        c[f"retorno_z_l{k}"] = t["retorno_z"].shift(k)
    c["media60_retorno_z"] = _rodante(t["retorno_z"], 60, "mean")
    c["desv60_retorno_z"] = _rodante(t["retorno_z"], 60, "std")
    c["media60_rango_z"] = _rodante(t["rango_z"], 60, "mean")
    c["media60_log_volumen_z"] = _rodante(t["log_volumen_z"], 60, "mean")
    return c


def indicadores_f1(t: pd.DataFrame, cal: pd.DataFrame) -> dict[str, pd.Series]:
    """Indicadores de docs/info/fuentes.md sobre el log-precio sin saltos L_t = suma acumulada de retorno."""
    r = t["retorno"]
    r0 = r.fillna(0.0)
    L = r0.cumsum()
    nueva = t["sesion"] != t["sesion"].shift()
    o, h, l, cl, v = (t[k] for k in ("open", "high", "low", "close", "volume"))
    c = {}
    for n in (5, 15, 60):
        c[f"mom{n}"] = _rodante(r, n, "sum")
    ganancia = r0.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    perdida = (-r0).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    suma = ganancia + perdida
    c["rsi14"] = (100 * ganancia / suma).where(suma > 0, 50.0)
    macd = L.ewm(span=12, adjust=False).mean() - L.ewm(span=26, adjust=False).mean()
    c["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    media20 = _rodante(L, 20, "mean")
    desv20 = L.rolling(20, min_periods=20).std(ddof=0)
    c["bb_pctb"] = ((L - (media20 - 2 * desv20)) / (4 * desv20)).where(desv20 > 0, 0.5).where(desv20.notna())
    grupo = t["sesion"]
    vwap_sesion = (t["vwap"] * v).groupby(grupo).cumsum() / v.groupby(grupo).cumsum()
    c["dist_vwap"] = np.log(cl / vwap_sesion)
    c["ret_sesion"] = r.groupby(grupo).cumsum()
    apertura = o.where(nueva).groupby(grupo).transform("first")
    cierre_previo = cl.shift().where(nueva).groupby(grupo).transform("first")
    c["salto_nocturno"] = np.log(apertura / cierre_previo)
    # precios logarítmicos. En la primera barra de la sesión el cierre previo es la apertura (fuentes.md, V1 y Q4)
    lh, ll, lc, lo = np.log(h), np.log(l), np.log(cl), np.log(o)
    cierre_previo_log = lc.shift().where(~nueva, lo)
    rango_verdadero = pd.concat([lh - ll, (lh - cierre_previo_log).abs(), (ll - cierre_previo_log).abs()], axis=1).max(axis=1)
    c["atr14"] = rango_verdadero.ewm(alpha=1 / 14, adjust=False).mean()
    hl2 = (lh - ll) ** 2
    c["parkinson15"] = np.sqrt(_rodante(hl2, 15, "mean") / (4 * LN2))
    gk = 0.5 * hl2 - (2 * LN2 - 1) * np.log(cl / o) ** 2
    c["garman_klass15"] = np.sqrt(_rodante(gk, 15, "mean").clip(lower=0))
    c["rv15"] = np.sqrt(_rodante(r**2, 15, "sum"))
    c["rv60"] = np.sqrt(_rodante(r**2, 60, "sum"))
    previa20 = v.groupby(t["minuto"]).transform(lambda s: s.shift(1).rolling(20, min_periods=20).mean())
    c["vol_rel20"] = np.log1p(v) - np.log1p(previa20)
    c["tam_operacion"] = np.log(v / t["trade_count"].where(t["trade_count"] > 0))
    amplitud = h - l
    c["clv"] = (((cl - l) - (h - cl)) / amplitud).where(amplitud > 0, 0.0)
    eta = (lh + ll) / 2
    q = 4 * (lc - eta).shift() * (cierre_previo_log - eta)
    c["spread_ar30"] = np.sqrt(q.rolling(30, min_periods=30).mean().clip(lower=0))
    limites = cal.set_index("fecha")["cierre"]
    cierre_hhmm = pd.to_datetime(t["sesion"].map(limites), format="%H:%M")
    minuto_dia = t["timestamp"].dt.hour * 60 + t["timestamp"].dt.minute
    c["min_al_cierre"] = (cierre_hhmm.dt.hour * 60 + cierre_hhmm.dt.minute) - minuto_dia - 1
    return c


def grilla_minutos(cal: pd.DataFrame, primera: str, ultima: str) -> pd.DatetimeIndex:
    """Todos los minutos de sesión regular entre dos sesiones, con la hora de cierre del calendario."""
    partes = []
    for fila in cal[(cal["fecha"] >= primera) & (cal["fecha"] <= ultima)].itertuples():
        inicio = pd.Timestamp(f"{fila.fecha} {fila.apertura}", tz="America/New_York")
        fin = pd.Timestamp(f"{fila.fecha} {fila.cierre}", tz="America/New_York")
        partes.append(pd.date_range(inicio, fin, freq="1min", inclusive="left"))
    return partes[0].append(partes[1:]) if len(partes) > 1 else partes[0]


def contexto_activo(retornos: pd.DataFrame, grilla: pd.DatetimeIndex, nombre: str) -> pd.DataFrame:
    """Retorno de la barra t y t-1 y acumulados de 5 y 15 minutos de otro activo, sobre la grilla completa.

    Un minuto ausente deja vacías las características cuya ventana lo contiene. No se rellena.
    """
    r = pd.Series(retornos["retorno"].to_numpy(dtype=np.float64), index=pd.DatetimeIndex(retornos["timestamp"]).as_unit("ns"))
    if r.index.duplicated().any():
        raise ValueError(f"{nombre}: marcas de tiempo duplicadas")
    r = r.reindex(grilla.as_unit("ns"))
    return pd.DataFrame(
        {
            f"{nombre}_r0": r,
            f"{nombre}_r1": r.shift(1),
            f"{nombre}_s5": _rodante(r, 5, "sum"),
            f"{nombre}_s15": _rodante(r, 15, "sum"),
        }
    )


def caracteristicas(t: pd.DataFrame, cal: pd.DataFrame, otros: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Todas las características crudas de una acción. otros: nombre -> DataFrame con timestamp y retorno."""
    columnas = {**base_f0(t), **indicadores_f1(t, cal), "minuto": t["minuto"].astype(np.float64)}
    salida = pd.DataFrame(columnas, index=t.index)
    if otros:
        grilla = grilla_minutos(cal, t["sesion"].iloc[0], t["sesion"].iloc[-1])
        ts = pd.DatetimeIndex(t["timestamp"]).as_unit("ns")
        for nombre, datos in otros.items():
            f = contexto_activo(datos, grilla, nombre)
            unidas = f.reindex(ts)
            for col in f.columns:
                salida[col] = unidas[col].to_numpy()
    return salida.replace([np.inf, -np.inf], np.nan)


def estadisticos(crudas: pd.DataFrame, entrenamiento: np.ndarray) -> pd.DataFrame:
    parte = crudas[entrenamiento]
    stats = pd.DataFrame({"media": parte.mean(), "desviacion": parte.std(ddof=1)})
    malas = stats.index[~np.isfinite(stats["desviacion"]) | (stats["desviacion"] == 0)]
    if len(malas):
        raise ValueError(f"Características sin variación en entrenamiento: {list(malas)}")
    return stats


def estandarizar(crudas: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    z = (crudas - stats["media"]) / stats["desviacion"]
    return z.clip(-RECORTE, RECORTE)
