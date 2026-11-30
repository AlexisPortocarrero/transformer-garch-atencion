"""Iteración 2: evidencia de heterocedasticidad condicional en el tramo de entrenamiento.

Uso: python -m src.eda.analisis
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
from scipy import stats
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.stattools import acf

from src.eda.datos import (
    RAIZ,
    SIMBOLOS,
    calcular_cortes,
    calcular_retornos,
    calendario,
    cargar_poblacion,
    recortar_muestra,
    retorno_a_horizonte,
    tramo,
    verificar_hashes,
)

SALIDA = RAIZ / "results/eda"
REZAGOS_ARCH = 10
REZAGOS_ACF = 60
SIMBOLO_SEMANA = SIMBOLOS[0]  # primera acción de la lista del estudio
BARRAS_SESION_COMPLETA = 390
MINUTO_APERTURA = 9 * 60 + 30
UMBRAL_COSTO = 0.0005
HORIZONTES = (10, 20, 30)


def retornos_de_entrenamiento(barras: pd.DataFrame, cortes: pd.DataFrame) -> pd.DataFrame:
    entrenamiento = tramo(barras, cortes, "entrenamiento")
    return pd.DataFrame(
        {
            "sesion": entrenamiento["sesion"],
            "timestamp": entrenamiento["timestamp"],
            "retorno": calcular_retornos(entrenamiento),
        }
    ).dropna(subset="retorno")


def describir(retornos: pd.DataFrame) -> dict:
    r = retornos["retorno"]
    realizada = np.sqrt((r**2).groupby(retornos["sesion"]).sum())
    return {
        "retornos_entrenamiento": len(r),
        "retorno_medio": r.mean(),
        "desviacion_estandar": r.std(),
        "asimetria": stats.skew(r),
        "curtosis_exceso": stats.kurtosis(r),
        "volatilidad_realizada_diaria_media": realizada.mean(),
    }


def fila_descriptiva(simbolo: str, barras: pd.DataFrame, cal: pd.DataFrame, cortes: pd.DataFrame) -> dict:
    esperadas = cal[cal["fecha"].isin(barras["sesion"].unique())]["esperadas"].sum()
    entrenamiento = tramo(barras, cortes, "entrenamiento")
    return {
        "simbolo": simbolo,
        "sesiones": barras["sesion"].nunique(),
        "barras": len(barras),
        "barras_faltantes": int(esperadas) - len(barras),
        "sesiones_entrenamiento": entrenamiento["sesion"].nunique(),
        "barras_entrenamiento": len(entrenamiento),
        **describir(retornos_de_entrenamiento(barras, cortes)),
    }


def arch_lm_concatenado(r: np.ndarray, rezagos: int = REZAGOS_ARCH) -> dict:
    """Versión anterior, con pares entre sesiones. Solo para la comparación antes y después."""
    # El reescalado a porcentaje solo mejora el condicionamiento de la regresión. LM no cambia.
    prueba = het_arch(100 * (r - r.mean()), nlags=rezagos, result_object=True)
    return {
        "rezagos": rezagos,
        "observaciones": len(r) - rezagos,
        "estadistico_lm": prueba.lm,
        "p_valor": prueba.lmpval,
    }


def matriz_por_minuto(retornos: pd.DataFrame, valores: np.ndarray) -> np.ndarray:
    """Sesiones en filas y minutos desde la apertura en columnas. NaN donde no hay retorno."""
    fila = pd.factorize(retornos["sesion"])[0]
    columna = (retornos["timestamp"].dt.hour * 60 + retornos["timestamp"].dt.minute - MINUTO_APERTURA).to_numpy()
    matriz = np.full((fila.max() + 1, BARRAS_SESION_COMPLETA), np.nan)
    matriz[fila, columna] = valores
    return matriz


def arch_lm_intrasesion(retornos: pd.DataFrame, rezagos: int = REZAGOS_ARCH) -> dict:
    """ARCH-LM (T por R cuadrado) con filas cuyos rezagos caen en la misma sesión y son contiguos."""
    r = retornos["retorno"].to_numpy()
    cuadrados = matriz_por_minuto(retornos, (100 * (r - r.mean())) ** 2)
    y = cuadrados[:, rezagos:].ravel()
    x = np.column_stack(
        [cuadrados[:, rezagos - k : BARRAS_SESION_COMPLETA - k].ravel() for k in range(1, rezagos + 1)]
    )
    validas = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y, x = y[validas], x[validas]
    x = np.column_stack([np.ones(len(y)), x])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    r2 = 1 - ((y - x @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    lm = len(y) * r2
    return {
        "rezagos": rezagos,
        "observaciones": len(y),
        "estadistico_lm": lm,
        "p_valor": stats.chi2.sf(lm, rezagos),
    }


def acf_intrasesion(retornos: pd.DataFrame, rezagos: int = REZAGOS_ACF) -> tuple[np.ndarray, np.ndarray]:
    """ACF de los retornos al cuadrado para k = 1..rezagos, con pares de la misma sesión.

    Media y varianza son globales. La covarianza de cada rezago promedia sobre sus pares válidos.
    """
    r = retornos["retorno"].to_numpy()
    x = matriz_por_minuto(retornos, r**2)
    x = x - np.nanmean(x)
    varianza = np.nanmean(x**2)
    productos = [x[:, :-k] * x[:, k:] for k in range(1, rezagos + 1)]
    return (
        np.array([np.nanmean(p) / varianza for p in productos]),
        np.array([np.isfinite(p).sum() for p in productos]),
    )


def proporcion_sobre_umbral(retorno: np.ndarray) -> dict:
    sobre = int((retorno > UMBRAL_COSTO).sum())
    return {
        "barras_etiquetadas": len(retorno),
        "barras_sobre_umbral": sobre,
        "porcentaje_sobre_umbral": 100 * sobre / len(retorno),
    }


def primera_semana_completa(barras_entrenamiento: pd.DataFrame) -> list[str]:
    """Primera semana de lunes a viernes con las cinco sesiones de 390 barras."""
    por_sesion = barras_entrenamiento.groupby("sesion").size()
    fechas = pd.to_datetime(por_sesion.index)
    semanas = pd.Series(por_sesion.values, index=por_sesion.index).groupby(
        fechas.to_period("W-SUN").astype(str)
    )
    for _, sesiones in sorted(semanas):
        if len(sesiones) == 5 and (sesiones == BARRAS_SESION_COMPLETA).all():
            return list(sesiones.index)
    raise ValueError("El tramo de entrenamiento no tiene una semana completa")


def con_coma(valor: float, _posicion=None) -> str:
    return f"{valor:g}".replace(".", ",").replace("-", "−")


def configurar_estilo() -> None:
    # fallback_to_default=False falla si falta la fuente en vez de sustituirla en silencio.
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def figura_acf(acf_por_simbolo: pd.DataFrame, bandas: dict[str, float]) -> None:
    figura, ejes = plt.subplots(len(SIMBOLOS), 1, figsize=(6.3, 8.0), sharex=True, sharey=True)
    rezagos = acf_por_simbolo["rezago"]
    for eje, simbolo in zip(ejes, SIMBOLOS):
        eje.axhspan(-bandas[simbolo], bandas[simbolo], color="0.8", lw=0)
        eje.bar(rezagos, acf_por_simbolo[simbolo], width=0.7, color="black")
        eje.axhline(0, color="black", lw=0.6)
        eje.text(0.99, 0.88, simbolo, transform=eje.transAxes, ha="right", va="top")
        eje.yaxis.set_major_formatter(FuncFormatter(con_coma))
        eje.set_xlim(0, REZAGOS_ACF + 1)
    ejes[-1].set_xlabel("Rezago (minutos)")
    figura.supylabel("Autocorrelación de los retornos al cuadrado", fontsize=11)
    figura.tight_layout()
    figura.savefig(SALIDA / "figura_acf_retornos_cuadrado.png")
    plt.close(figura)


def figura_semana(semana: pd.DataFrame) -> None:
    figura, eje = plt.subplots(figsize=(6.3, 3.2))
    posicion = np.arange(len(semana))
    eje.plot(posicion, semana["retorno_cuadrado"] * 1e6, color="black", lw=0.5)
    inicios = np.flatnonzero(semana["sesion"] != semana["sesion"].shift())
    for inicio in inicios[1:]:
        eje.axvline(inicio, color="0.6", lw=0.6, ls="--")
    eje.set_xticks(inicios + BARRAS_SESION_COMPLETA / 2)
    eje.set_xticklabels([pd.Timestamp(s).strftime("%d/%m/%Y") for s in semana["sesion"].iloc[inicios]])
    eje.tick_params(axis="x", length=0)
    eje.set_xlim(0, len(semana))
    eje.yaxis.set_major_formatter(FuncFormatter(con_coma))
    eje.set_xlabel("Sesión")
    eje.set_ylabel(r"Retorno al cuadrado ($\times 10^{-6}$)")
    figura.tight_layout()
    figura.savefig(SALIDA / "figura_semana_retornos_cuadrado.png")
    plt.close(figura)


def figura_umbral(por_horizonte: dict[int, np.ndarray]) -> None:
    figura, ejes = plt.subplots(len(HORIZONTES), 1, figsize=(6.3, 6.8), sharex=True)
    # Solo acota el dibujo. Los porcentajes se calculan con todas las barras.
    limite = np.quantile(np.abs(por_horizonte[max(HORIZONTES)]), 0.99) * 100
    bordes = np.linspace(-limite, limite, 81)
    for eje, h in zip(ejes, HORIZONTES):
        retorno = por_horizonte[h] * 100
        eje.hist(retorno, bins=bordes, weights=np.full(len(retorno), 100 / len(retorno)), color="0.65")
        eje.axvline(UMBRAL_COSTO * 100, color="black", lw=1.0, ls="--")
        porcentaje = proporcion_sobre_umbral(por_horizonte[h])["porcentaje_sobre_umbral"]
        eje.text(
            0.99,
            0.92,
            f"h = {h} minutos\n{porcentaje:.1f} % a la derecha del umbral".replace(".", ","),
            transform=eje.transAxes,
            ha="right",
            va="top",
        )
        eje.set_xlim(-limite, limite)
        eje.xaxis.set_major_formatter(FuncFormatter(con_coma))
        eje.yaxis.set_major_formatter(FuncFormatter(con_coma))
    ejes[-1].set_xlabel("Retorno logarítmico (%)")
    figura.supylabel("Barras (%)", fontsize=11)
    figura.tight_layout()
    figura.savefig(SALIDA / "figura_umbral_costo.png")
    plt.close(figura)


def figura_colas(retorno: np.ndarray) -> None:
    figura, eje = plt.subplots(figsize=(6.3, 3.6))
    r = retorno * 100
    limite = np.abs(r).max()
    densidad, bordes, _ = eje.hist(r, bins=np.linspace(-limite, limite, 201), density=True, color="0.65")
    x = np.linspace(-limite, limite, 2001)
    eje.plot(x, stats.norm.pdf(x, r.mean(), r.std()), color="black", lw=1.0)
    eje.set_yscale("log")
    eje.set_ylim(densidad[densidad > 0].min() / 2, densidad.max() * 2)
    eje.set_xlim(bordes[0], bordes[-1])
    eje.xaxis.set_major_formatter(FuncFormatter(con_coma))
    eje.set_xlabel("Retorno logarítmico de un minuto (%)")
    eje.set_ylabel("Densidad (escala logarítmica)")
    figura.tight_layout()
    figura.savefig(SALIDA / "figura_colas_pesadas.png")
    plt.close(figura)


def main() -> None:
    print(f"Hashes verificados: {verificar_hashes()} archivos")
    SALIDA.mkdir(parents=True, exist_ok=True)
    configurar_estilo()

    muestras = {s: recortar_muestra(cargar_poblacion(s)) for s in SIMBOLOS}
    sesiones = sorted(muestras[SIMBOLOS[0]]["sesion"].unique())
    if any(sorted(m["sesion"].unique()) != sesiones for m in muestras.values()):
        raise ValueError("Las acciones no comparten las mismas sesiones")
    cortes = calcular_cortes(sesiones)
    for s, barras in muestras.items():
        cortes[f"barras_{s}"] = [len(tramo(barras, cortes, t)) for t in cortes["tramo"]]
    cortes.to_csv(SALIDA / "cortes.csv", index=False)

    pd.DataFrame(
        [fila_descriptiva(s, muestras[s], calendario(s), cortes) for s in SIMBOLOS]
    ).to_csv(SALIDA / "descriptiva.csv", index=False)

    retornos = {s: retornos_de_entrenamiento(muestras[s], cortes) for s in SIMBOLOS}
    lm_antes = pd.DataFrame(
        [{"simbolo": s, **arch_lm_concatenado(retornos[s]["retorno"].to_numpy())} for s in SIMBOLOS]
    )
    lm_despues = pd.DataFrame([{"simbolo": s, **arch_lm_intrasesion(retornos[s])} for s in SIMBOLOS])
    lm_despues.to_csv(SALIDA / "arch_lm.csv", index=False)
    lm_antes.merge(lm_despues, on=["simbolo", "rezagos"], suffixes=("_antes", "_despues")).to_csv(
        SALIDA / "comparacion_arch_lm.csv", index=False
    )

    autocorrelacion = pd.DataFrame({"rezago": np.arange(1, REZAGOS_ACF + 1)})
    comparacion_acf = []
    bandas = {}
    for s in SIMBOLOS:
        despues, pares = acf_intrasesion(retornos[s])
        antes = acf(retornos[s]["retorno"].to_numpy() ** 2, nlags=REZAGOS_ACF, fft=True)[1:]
        autocorrelacion[s] = despues
        bandas[s] = 1.96 / np.sqrt(pares.min())
        comparacion_acf.append(
            pd.DataFrame(
                {
                    "simbolo": s,
                    "rezago": autocorrelacion["rezago"],
                    "pares_despues": pares,
                    "acf_antes": antes,
                    "acf_despues": despues,
                    "diferencia": despues - antes,
                }
            )
        )
    autocorrelacion.to_csv(SALIDA / "acf_retornos_cuadrado.csv", index=False)
    pd.concat(comparacion_acf).to_csv(SALIDA / "comparacion_acf.csv", index=False)
    figura_acf(autocorrelacion, bandas)

    por_horizonte = {}
    proporciones = []
    for h in HORIZONTES:
        por_simbolo = {
            s: retorno_a_horizonte(tramo(muestras[s], cortes, "entrenamiento"), h).dropna().to_numpy()
            for s in SIMBOLOS
        }
        por_horizonte[h] = np.concatenate(list(por_simbolo.values()))
        proporciones += [
            {"horizonte": h, "simbolo": s, **proporcion_sobre_umbral(por_simbolo[s])} for s in SIMBOLOS
        ]
        proporciones.append({"horizonte": h, "simbolo": "TODAS", **proporcion_sobre_umbral(por_horizonte[h])})
    pd.DataFrame(proporciones).to_csv(SALIDA / "proporcion_umbral.csv", index=False)
    figura_umbral(por_horizonte)
    figura_colas(retornos[SIMBOLO_SEMANA]["retorno"].to_numpy())

    fechas = primera_semana_completa(tramo(muestras[SIMBOLO_SEMANA], cortes, "entrenamiento"))
    serie = retornos[SIMBOLO_SEMANA]
    semana = serie[serie["sesion"].isin(fechas)].assign(
        simbolo=SIMBOLO_SEMANA, retorno_cuadrado=lambda d: d["retorno"] ** 2
    )
    semana.to_csv(SALIDA / "semana_retornos_cuadrado.csv", index=False)
    figura_semana(semana)
    print(f"Salidas en {SALIDA}")


if __name__ == "__main__":
    main()
