"""Barras de contexto (SPY, QQQ, XLK) de data/raw_extra: hashes, carga limpia, validación y alineación.

Usa las funciones de src.eda.datos sin modificarlas y el calendario NYSE de la primera validación
(data/reports/validacion_sesiones_META.csv). Ninguna barra posterior a FECHA_LIMITE entra. No se rellena nada.

Uso, con el Python del proyecto:
    .venv\\Scripts\\python.exe -m src.info.contexto
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.datos import RAIZ, SIMBOLOS, calcular_retornos, calendario, dentro_de_sesion, verificar_hashes

CONTEXTO = ("SPY", "QQQ", "XLK")
FECHA_LIMITE = "2026-10-06"
DIR_EXTRA = RAIZ / "data/raw_extra"
MANIFIESTO_EXTRA = DIR_EXTRA / "manifest.csv"
DIR_RESULTADOS = RAIZ / "results/info"
NY = "America/New_York"
COLUMNAS = ("timestamp", "sesion", "open", "high", "low", "close", "volume", "trade_count", "vwap", "retorno")

log = logging.getLogger(__name__)


class FechaProhibida(ValueError):
    pass


def verificar_hashes_extra(manifiesto: Path = MANIFIESTO_EXTRA, raiz: Path = RAIZ) -> int:
    return verificar_hashes(manifiesto, raiz)


def leer_extra(simbolo: str, directorio: Path = DIR_EXTRA) -> pd.DataFrame:
    archivos = sorted((directorio / simbolo).glob("*.parquet"))
    if not archivos:
        raise FileNotFoundError(f"No hay Parquet de {simbolo} en {directorio}")
    barras = pd.concat([pd.read_parquet(a) for a in archivos], ignore_index=True)
    barras["timestamp"] = pd.to_datetime(barras["timestamp"]).dt.tz_convert(NY)
    return barras


def exigir_hasta_limite(barras: pd.DataFrame) -> None:
    if len(barras) and barras["timestamp"].dt.strftime("%Y-%m-%d").max() > FECHA_LIMITE:
        raise FechaProhibida(f"Hay barras posteriores a {FECHA_LIMITE}")


def preparar_contexto(barras: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Sesión regular del calendario, sin duplicados de timestamp, ordenada y con el retorno de un minuto."""
    exigir_hasta_limite(barras)
    barras = barras.copy()
    barras["sesion"] = barras["timestamp"].dt.strftime("%Y-%m-%d")
    barras = barras[dentro_de_sesion(barras, cal)]
    barras = barras.sort_values("timestamp", kind="stable")
    duplicados = int(barras["timestamp"].duplicated().sum())
    if duplicados:
        log.warning("Se eliminaron %d barras con timestamp duplicado", duplicados)
    barras = barras.drop_duplicates("timestamp", keep="first").reset_index(drop=True)
    barras["retorno"] = calcular_retornos(barras)
    salida = barras[list(COLUMNAS)].reset_index(drop=True)
    salida.attrs["duplicados"] = duplicados
    return salida


def cargar_contexto(simbolo: str) -> pd.DataFrame:
    return preparar_contexto(leer_extra(simbolo), calendario("META"))


def validar(simbolo: str, barras: pd.DataFrame | None = None, cal: pd.DataFrame | None = None) -> pd.DataFrame:
    """Por sesión del calendario: esperadas, presentes, faltantes, duplicados, fuera de grilla, sin datos.

    Igual que validar_sesiones de la primera validación. Cuenta sobre las barras crudas, antes de limpiar.
    """
    barras = leer_extra(simbolo) if barras is None else barras
    cal = calendario("META") if cal is None else cal
    exigir_hasta_limite(barras)
    ts = barras["timestamp"]
    por_fecha = ts.groupby(ts.dt.strftime("%Y-%m-%d"))
    grupos = por_fecha.groups
    filas = []
    for s in cal.itertuples():
        apertura = pd.Timestamp(f"{s.fecha} {s.apertura}", tz=NY)
        cierre = pd.Timestamp(f"{s.fecha} {s.cierre}", tz=NY)
        grilla = pd.date_range(apertura, cierre, freq="1min", inclusive="left")
        t = ts.loc[grupos[s.fecha]] if s.fecha in grupos else ts.iloc[0:0]
        dentro = t[(t >= apertura) & (t < cierre)]
        unicas = pd.DatetimeIndex(dentro.unique())
        en_grilla = int(unicas.isin(grilla).sum())
        filas.append({
            "simbolo": simbolo, "fecha": s.fecha, "apertura": s.apertura, "cierre": s.cierre,
            "sesion_corta": len(grilla) < 390, "esperadas": len(grilla), "presentes": len(dentro),
            "faltantes": len(grilla) - en_grilla, "duplicados": len(dentro) - len(unicas),
            "fuera_de_grilla": len(unicas) - en_grilla, "sin_datos": len(dentro) == 0,
        })
    salida = pd.DataFrame(filas)
    salida["pct_faltantes"] = (salida["faltantes"] / salida["esperadas"] * 100).round(2)
    return salida


def fuera_de_sesion(simbolo: str, barras: pd.DataFrame, cal: pd.DataFrame) -> dict:
    """Barras crudas fuera de la sesión del calendario, como orden_y_fuera_de_sesion de la primera validación."""
    ts = barras["timestamp"]
    sesion = ts.dt.strftime("%Y-%m-%d")
    con_sesion = sesion.isin(set(cal["fecha"]))
    tmp = barras.assign(sesion=sesion)
    dentro = dentro_de_sesion(tmp, cal).fillna(False).astype(bool)
    return {
        "simbolo": simbolo, "barras": len(barras), "ordenadas": bool(ts.is_monotonic_increasing),
        "retrocesos": int((ts.diff().dt.total_seconds() < 0).sum()),
        "en_dia_sin_sesion": int((~con_sesion).sum()),
        "despues_del_cierre_de_sesion": int((con_sesion & ~dentro).sum()),
        "primera_barra": ts.min().strftime("%Y-%m-%d %H:%M"), "ultima_barra": ts.max().strftime("%Y-%m-%d %H:%M"),
    }


def _ns(ts: pd.Series) -> np.ndarray:
    return ts.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()


def alineacion(contextos: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Por acción y tramo: barras de la muestra sin la barra del mismo timestamp en cada activo de contexto."""
    from src.lab.datos import cargar_tabla

    marcas = {c: _ns(b["timestamp"]) for c, b in contextos.items()}
    filas = []
    for accion in SIMBOLOS:
        tabla = cargar_tabla(accion)
        ts = _ns(tabla["timestamp"])
        faltan = {c: ~np.isin(ts, m) for c, m in marcas.items()}
        alguno = np.logical_or.reduce(list(faltan.values()))
        for tramo in ("entrenamiento", "va", "vb"):
            en = (tabla["tramo"] == tramo).to_numpy()
            fila = {"accion": accion, "tramo": tramo, "barras": int(en.sum())}
            fila.update({f"sin_{c}": int((f & en).sum()) for c, f in faltan.items()})
            fila["sin_alguno"] = int((alguno & en).sum())
            filas.append(fila)
    return pd.DataFrame(filas)


def tabla_md(df: pd.DataFrame) -> str:
    cab = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return cab + "".join("| " + " | ".join("" if pd.isna(v) else str(v) for v in fila) + " |\n"
                         for fila in df.itertuples(index=False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    n_archivos = verificar_hashes_extra()
    manifiesto = pd.read_csv(MANIFIESTO_EXTRA)
    estado_ruta = DIR_RESULTADOS / "descarga_simbolos.csv"
    estado = pd.read_csv(estado_ruta, dtype=str, keep_default_na=False) if estado_ruta.exists() else None
    cal = calendario("META")
    disponibles = [c for c in CONTEXTO if (DIR_EXTRA / c).is_dir() and any((DIR_EXTRA / c).glob("*.parquet"))]

    sesiones, resumen, fuera, contextos, faltantes_txt = [], [], [], {}, []
    for simbolo in disponibles:
        crudas = leer_extra(simbolo)
        ses = validar(simbolo, crudas, cal)
        sesiones.append(ses)
        contextos[simbolo] = cargar_contexto(simbolo)
        orden = fuera_de_sesion(simbolo, crudas, cal)
        fuera.append(orden)
        m = manifiesto[manifiesto["simbolo"] == simbolo]
        esperadas, faltan = int(ses["esperadas"].sum()), int(ses["faltantes"].sum())
        resumen.append({
            "Símbolo": simbolo, "Archivos": len(m), "Sesiones": len(ses), "Sesiones cortas": int(ses["sesion_corta"].sum()),
            "Sesiones sin datos": int(ses["sin_datos"].sum()), "Barras esperadas": esperadas,
            "Barras presentes": int(ses["presentes"].sum()),
            "Completitud %": round((esperadas - faltan) / esperadas * 100, 3), "Faltantes": faltan,
            "Duplicados": int(ses["duplicados"].sum()), "Fuera de grilla": int(ses["fuera_de_grilla"].sum()),
            "Posmercado de sesiones cortas": orden["despues_del_cierre_de_sesion"],
            "Barras tras limpieza": len(contextos[simbolo]),
            "Primera barra": orden["primera_barra"], "Última barra": orden["ultima_barra"],
            "Feed": ", ".join(sorted(m["feed"].astype(str).unique())),
            "Ajuste": ", ".join(sorted(m["ajuste"].astype(str).unique())),
        })
        con_faltas = ses[ses["faltantes"] > 0]
        detalle = ", ".join(f"{f.fecha} ({f.faltantes})" for f in con_faltas.itertuples())
        faltantes_txt.append(f"* {simbolo}. {len(con_faltas)} sesiones con faltantes, {faltan} barras. {detalle}."
                             if len(con_faltas) else f"* {simbolo}. Sin barras faltantes.")

    validacion = pd.concat(sesiones, ignore_index=True)
    validacion.to_csv(DIR_RESULTADOS / "validacion_contexto.csv", index=False)
    alin = alineacion(contextos)
    alin.to_csv(DIR_RESULTADOS / "alineacion_contexto.csv", index=False)

    filas_archivo = manifiesto.assign(mes=manifiesto["archivo"].str.extract(r"(\d{4}-\d{2})\.parquet$")[0]).pivot(
        index="mes", columns="simbolo", values="filas").reset_index()
    fallidos = []
    if estado is not None:
        fallidos = [f"{r.simbolo} ({r.motivo})" for r in estado.itertuples() if r.sip_ok != "True"]
    no_descargados = [c for c in CONTEXTO if c not in disponibles]
    texto = f"""# Datos de contexto (SPY, QQQ, XLK)

Generado por `src/info/contexto.py` el {pd.Timestamp.now(tz=NY):%Y-%m-%d %H:%M} (NY). Descarga con `src/info/descarga.py`, copia de los parámetros de la primera descarga. Barras de un minuto de Alpaca, feed SIP, ajuste por splits, sesión regular de 9.30 a 16.00 de Nueva York, marca de tiempo al inicio del minuto, periodo del 2023-10-06 al 2026-10-06 inclusive. Ninguna barra posterior al 2026-10-06. Calendario NYSE de la primera validación (`data/reports/validacion_sesiones_META.csv`).

Hashes. Los {n_archivos} archivos de `data/raw_extra/manifest.csv` coinciden con su SHA-256.

Símbolos que fallaron. {", ".join(fallidos + no_descargados) if fallidos or no_descargados else "Ninguno. SIP respondió para los tres."}

## Por símbolo

{tabla_md(pd.DataFrame(resumen))}
* Barras esperadas. Minutos entre la apertura y el cierre del calendario, 390 por sesión completa y 210 por sesión corta.
* Completitud. Minutos de la sesión con barra entre minutos esperados.
* Posmercado de sesiones cortas. Barras crudas desde el cierre de las 13.00 hasta las 15.59 de las 7 sesiones cortas. Se quitan al cargar, igual que en las acciones (decisión 2).
* Barras tras limpieza. Filas que devuelve `cargar_contexto`, sin posmercado ni duplicados.

## Sesiones con barras faltantes

{chr(10).join(faltantes_txt)}

Detalle por sesión en `results/info/validacion_contexto.csv`.

## Alineación con las cinco acciones

Barras de la muestra de cada acción (`src.lab.datos.cargar_tabla`) sin la barra del mismo timestamp en cada activo de contexto, por tramo. No se rellena nada. La columna sin_alguno cuenta las barras a las que les falta al menos un activo de contexto.

{tabla_md(alin)}
Detalle en `results/info/alineacion_contexto.csv`.

## Filas por archivo

{tabla_md(filas_archivo)}"""
    (DIR_RESULTADOS / "datos_contexto.md").write_text(texto, encoding="utf-8")
    print(pd.DataFrame(resumen).to_string())
    print(alin.to_string())


if __name__ == "__main__":
    main()
