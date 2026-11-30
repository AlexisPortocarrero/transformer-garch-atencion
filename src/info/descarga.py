"""Descarga barras de un minuto de SPY, QQQ y XLK desde Alpaca, con los mismos parámetros de la primera descarga.

Copia de D:/General/tesis-datos-alpaca/src/data/descargar_alpaca.py con estos cambios:
- Símbolos SPY, QQQ y XLK. Archivos en data/raw_extra/{SIMBOLO}/{AAAA-MM}.parquet y manifiesto en
  data/raw_extra/manifest.csv, con las mismas columnas.
- Solo feed SIP. Se prueba con una petición pequeña por símbolo. Si un símbolo falla, se anota y se
  sigue con los demás (no se cae a IEX, para no mezclar feeds con las acciones).
- Ninguna barra posterior al 2026-10-06. La petición del último mes termina el 2026-10-06 23:59:59 NY,
  y antes de guardar se filtra y se verifica que no quede ninguna barra posterior.
- Credenciales de D:/General/tesis-datos-alpaca/.env. Nunca se imprimen.
- alpaca se importa dentro de las funciones, para que el módulo se importe sin alpaca-py.
- Presupuesto de tiempo por llamada. Al agotarse no se empieza otro mes. Se reanuda volviendo a correr.

Uso, desde la raíz del repositorio y con el Python del sistema (tiene alpaca-py y python-dotenv):
    python -m src.info.descarga [SIMBOLO ...] [--max-segundos 480]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import stat
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

SIMBOLOS = ["SPY", "QQQ", "XLK"]
FECHA_INICIO = date(2023, 10, 6)  # inclusive
FECHA_FIN = date(2026, 10, 6)  # inclusive. Ningún dato posterior.
AJUSTE = "split"  # Adjustment.SPLIT, igual que las acciones
FEED = "sip"  # DataFeed.SIP, igual que las acciones
NY = ZoneInfo("America/New_York")
APERTURA = (9, 30)
CIERRE = (16, 0)  # la última barra válida empieza a las 15:59

RAIZ = Path(__file__).resolve().parents[2]
DIR_RAW = RAIZ / "data" / "raw_extra"
DIR_LOGS = RAIZ / "results" / "info" / "logs"
MANIFIESTO = DIR_RAW / "manifest.csv"
ESTADO = RAIZ / "results" / "info" / "descarga_simbolos.csv"
ENV = Path(r"D:\General\tesis-datos-alpaca\.env")
COLUMNAS_MANIFIESTO = [
    "simbolo", "archivo", "fecha_inicio", "fecha_fin", "descargado_utc",
    "feed", "ajuste", "filas", "sha256", "alpaca_py",
]

PAUSA_MINIMA_S = 0.4
REINTENTOS = 6
ESPERA_BASE_S = 2.0

log = logging.getLogger("descarga_extra")


def configurar_log() -> Path:
    DIR_LOGS.mkdir(parents=True, exist_ok=True)
    ruta = DIR_LOGS / f"descarga_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(ruta, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)
    return ruta


def crear_cliente():
    from alpaca.data.historical import StockHistoricalDataClient
    from dotenv import load_dotenv

    load_dotenv(ENV)
    clave = os.environ.get("ALPACA_API_KEY")
    secreto = os.environ.get("ALPACA_SECRET_KEY")
    if not clave or not secreto:
        raise SystemExit(f"Faltan ALPACA_API_KEY / ALPACA_SECRET_KEY en {ENV}")
    return StockHistoricalDataClient(clave, secreto)


def sha256_de(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def meses_del_periodo(inicio: date, fin: date) -> list[tuple[date, date]]:
    meses = []
    actual = date(inicio.year, inicio.month, 1)
    while actual <= fin:
        siguiente = date(actual.year + (actual.month == 12), actual.month % 12 + 1, 1)
        meses.append((max(actual, inicio), min(siguiente - timedelta(days=1), fin)))
        actual = siguiente
    return meses


def a_utc(dia: date, hora: int, minuto: int, segundo: int = 0) -> datetime:
    return datetime(dia.year, dia.month, dia.day, hora, minuto, segundo, tzinfo=NY).astimezone(timezone.utc)


_ultima_peticion = 0.0


def pedir_barras(cliente, simbolo: str, inicio_utc: datetime, fin_utc: datetime) -> pd.DataFrame:
    """Barras de 1 minuto con pausa mínima y reintentos con espera exponencial."""
    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    global _ultima_peticion
    if fin_utc > a_utc(FECHA_FIN, 23, 59, 59):
        raise ValueError(f"La petición termina después de {FECHA_FIN}")
    solicitud = StockBarsRequest(
        symbol_or_symbols=simbolo, timeframe=TimeFrame.Minute,
        start=inicio_utc, end=fin_utc, adjustment=Adjustment(AJUSTE), feed=DataFeed(FEED),
    )
    for intento in range(1, REINTENTOS + 1):
        espera = PAUSA_MINIMA_S - (time.monotonic() - _ultima_peticion)
        if espera > 0:
            time.sleep(espera)
        _ultima_peticion = time.monotonic()
        try:
            return cliente.get_stock_bars(solicitud).df
        except APIError as e:
            if getattr(e, "status_code", None) == 403 or "subscription" in str(e).lower():
                raise
            error = e
        except Exception as e:  # cortes de red, timeouts
            error = e
        pausa = ESPERA_BASE_S * 2 ** (intento - 1)
        log.warning("%s %s→%s intento %d/%d falló (%s). Reintento en %.0f s",
                    simbolo, inicio_utc, fin_utc, intento, REINTENTOS, str(error)[:120], pausa)
        time.sleep(pausa)
    raise RuntimeError(f"{simbolo}: se agotaron los reintentos para {inicio_utc}→{fin_utc}")


def probar_sip(cliente, simbolo: str) -> str:
    """Petición pequeña con SIP. Devuelve "" si funciona o el motivo del fallo."""
    prueba_ini = a_utc(date(2024, 6, 7), 10, 0)
    try:
        df = pedir_barras(cliente, simbolo, prueba_ini, prueba_ini + timedelta(minutes=5))
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:160]}"
    return "" if df is not None and len(df) else "la petición de prueba no devolvió barras"


def solo_sesion_regular(df: pd.DataFrame) -> pd.DataFrame:
    """UTC a Nueva York, 9:30 <= t < 16:00 y nada posterior a FECHA_FIN."""
    columnas = ["timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
    if df is None or df.empty:
        vacio = pd.DataFrame({c: pd.Series(dtype="float64") for c in columnas[1:]})
        vacio.insert(0, "timestamp", pd.Series(dtype=f"datetime64[ns, {NY.key}]"))
        vacio.insert(0, "symbol", pd.Series(dtype="string"))
        return vacio
    df = df.reset_index()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(NY)
    minutos = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    dentro = (minutos >= APERTURA[0] * 60 + APERTURA[1]) & (minutos < CIERRE[0] * 60 + CIERRE[1])
    dentro &= df["timestamp"].dt.date <= FECHA_FIN
    df = df.loc[dentro, ["symbol"] + [c for c in columnas if c in df.columns]].reset_index(drop=True)
    if len(df) and df["timestamp"].dt.date.max() > FECHA_FIN:
        raise ValueError(f"Quedaron barras posteriores a {FECHA_FIN}")
    return df


def leer_manifiesto() -> set[str]:
    if not MANIFIESTO.exists():
        return set()
    with MANIFIESTO.open(encoding="utf-8", newline="") as f:
        return {fila["archivo"] for fila in csv.DictReader(f)}


def registrar(fila: dict) -> None:
    nuevo = not MANIFIESTO.exists()
    MANIFIESTO.parent.mkdir(parents=True, exist_ok=True)
    with MANIFIESTO.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_MANIFIESTO)
        if nuevo:
            w.writeheader()
        w.writerow(fila)


def guardar_inmutable(df: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    df.to_parquet(temporal, engine="pyarrow", index=False)
    temporal.replace(ruta)
    os.chmod(ruta, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def descargar_mes(cliente, simbolo: str, desde: date, hasta: date, registrados: set[str]) -> None:
    import alpaca

    ruta = DIR_RAW / simbolo / f"{desde:%Y-%m}.parquet"
    relativo = ruta.relative_to(RAIZ).as_posix()
    if ruta.exists():
        if relativo not in registrados:
            log.warning("%s existe pero no está en el manifiesto; se registra sin volver a descargar.", relativo)
            registrar({"simbolo": simbolo, "archivo": relativo, "fecha_inicio": desde.isoformat(),
                       "fecha_fin": hasta.isoformat(), "descargado_utc": "desconocido (archivo previo)",
                       "feed": "desconocido", "ajuste": AJUSTE, "filas": len(pd.read_parquet(ruta)),
                       "sha256": sha256_de(ruta), "alpaca_py": alpaca.__version__})
        else:
            log.info("%s ya descargado; no se toca.", relativo)
        return
    crudo = pedir_barras(cliente, simbolo, a_utc(desde, 0, 0), a_utc(hasta, 23, 59, 59))
    df = solo_sesion_regular(crudo)
    guardar_inmutable(df, ruta)
    registrar({"simbolo": simbolo, "archivo": relativo, "fecha_inicio": desde.isoformat(),
               "fecha_fin": hasta.isoformat(), "descargado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "feed": FEED, "ajuste": AJUSTE, "filas": len(df), "sha256": sha256_de(ruta),
               "alpaca_py": alpaca.__version__})
    log.info("%s: %d barras de sesión regular (de %d recibidas)", relativo, len(df), 0 if crudo is None else len(crudo))


def guardar_estado(simbolo: str, sip_ok: bool, motivo: str) -> None:
    filas = pd.read_csv(ESTADO, dtype=str, keep_default_na=False) if ESTADO.exists() else pd.DataFrame(
        columns=["simbolo", "sip_ok", "motivo", "probado_utc"])
    filas = filas[filas["simbolo"] != simbolo]
    nueva = {"simbolo": simbolo, "sip_ok": str(sip_ok), "motivo": motivo,
             "probado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    ESTADO.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([filas, pd.DataFrame([nueva])], ignore_index=True).to_csv(ESTADO, index=False)


def main() -> None:
    import alpaca

    parser = argparse.ArgumentParser()
    parser.add_argument("simbolos", nargs="*", default=SIMBOLOS)
    parser.add_argument("--max-segundos", type=float, default=480.0)
    args = parser.parse_args()
    inicio = time.monotonic()
    ruta_log = configurar_log()
    log.info("Inicio. Símbolos=%s periodo=%s→%s feed=%s ajuste=%s alpaca-py=%s pandas=%s",
             args.simbolos, FECHA_INICIO, FECHA_FIN, FEED, AJUSTE, alpaca.__version__, pd.__version__)
    cliente = crear_cliente()
    registrados = leer_manifiesto()
    pendientes = False
    for simbolo in args.simbolos:
        motivo = probar_sip(cliente, simbolo)
        guardar_estado(simbolo, motivo == "", motivo)
        if motivo:
            log.error("%s: SIP no disponible (%s). Se sigue con los demás.", simbolo, motivo)
            continue
        log.info("%s: SIP disponible.", simbolo)
        for desde, hasta in meses_del_periodo(FECHA_INICIO, FECHA_FIN):
            if time.monotonic() - inicio > args.max_segundos:
                pendientes = True
                break
            descargar_mes(cliente, simbolo, desde, hasta, registrados)
        if pendientes:
            break
    if pendientes:
        log.info("Presupuesto de tiempo agotado. Vuelve a correr el comando para reanudar.")
    log.info("Fin%s. Manifiesto: %s · Log: %s", " parcial" if pendientes else "", MANIFIESTO, ruta_log)


if __name__ == "__main__":
    main()
