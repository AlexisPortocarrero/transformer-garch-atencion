"""Agregados, prueba de hipótesis y análisis complementario desde las salidas de src.eval.evaluar.

Uso: python -m src.eval.analisis [--salida CARPETA]

No corre ningún modelo. Lee results/eval/metricas.csv y las predicciones guardadas, y exige el LOCK completo.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.etiquetas import HORIZONTES
from src.eda.analisis import configurar_estilo
from src.eda.datos import RAIZ, SIMBOLOS
from src.eval.evaluar import RutasEvaluacion
from src.eval.hipotesis import LINEAS_BASE, PROPUESTA, holm, probar, significativa

INDICADORES = {
    "f1": "F1",
    "precision": "Precisión",
    "recall": "Recall",
    "accuracy": "Accuracy",
    "sharpe": "Sharpe neto",
    "retorno_acumulado": "Retorno acumulado neto",
}
HIPOTESIS_GENERAL = ("f1", "sharpe")
TODAS = "TODAS"
FRACCIONES_SUPERIORES = (0.10, 0.05)
MINUTOS_FRANJA = 30


def leer_metricas(rutas: RutasEvaluacion) -> pd.DataFrame:
    lock = json.loads(rutas.lock.read_text(encoding="utf-8"))
    if lock["estado"] != "completa":
        raise ValueError(f"{rutas.lock} no está completo. La evaluación se cayó y no se relanza.")
    return pd.read_csv(rutas.metricas, keep_default_na=False, na_values=[""], dtype={"sharpe_cero": str}).fillna({"sharpe_cero": ""})


def resumir(m: pd.DataFrame) -> pd.DataFrame:
    """Media y desviación estándar muestral sobre las semillas, y sobre los 15 pares en la fila TODAS."""
    filas = []
    for indicador in INDICADORES:
        for (version, h), parte in m.groupby(["version", "horizonte"]):
            grupos = [(s, parte[parte["simbolo"] == s]) for s in SIMBOLOS] + [(TODAS, parte)]
            for simbolo, g in grupos:
                filas.append(
                    {
                        "indicador": indicador,
                        "version": version,
                        "horizonte": h,
                        "simbolo": simbolo,
                        "media": g[indicador].mean(),
                        "desviacion": g[indicador].std(ddof=1),
                        "n": len(g),
                    }
                )
    return pd.DataFrame(filas)


def pares(m: pd.DataFrame, indicador: str, h: int) -> pd.DataFrame:
    """Columnas por versión, filas por acción y semilla, en el mismo orden para las tres versiones."""
    tabla = m[m["horizonte"] == h].pivot(index=["simbolo", "semilla"], columns="version", values=indicador)
    if tabla.isna().any().any() or len(tabla) != len(SIMBOLOS) * 3:
        raise ValueError(f"{indicador}, h = {h}: pares incompletos")
    return tabla


def probar_hipotesis(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pruebas, por_accion, decisiones = [], [], []
    for indicador in INDICADORES:
        for h in HORIZONTES:
            tabla = pares(m, indicador, h)
            resultados = [probar(tabla[PROPUESTA].to_numpy(), tabla[b].to_numpy()) for b in LINEAS_BASE]
            corregidos = holm([r.p for r in resultados])
            for base, r, p_holm in zip(LINEAS_BASE, resultados, corregidos):
                diferencia = tabla[PROPUESTA] - tabla[base]
                pruebas.append(
                    {
                        "indicador": indicador,
                        "horizonte": h,
                        "base": base,
                        "n": r.n,
                        "n_efectivo": r.n_efectivo,
                        "estadistico": r.estadistico,
                        "p": r.p,
                        "p_holm": p_holm,
                        "metodo": r.metodo,
                        "mediana_diferencia": diferencia.median(),
                        "todas_diferencias_cero": bool((diferencia == 0).all()),
                    }
                )
                medianas = diferencia.groupby(level="simbolo").median().reindex(SIMBOLOS)
                por_accion += [
                    {"indicador": indicador, "horizonte": h, "base": base, "simbolo": s, "mediana_diferencia": v, "gana": bool(v > 0)}
                    for s, v in medianas.items()
                ]
            decisiones.append({"indicador": indicador, "horizonte": h, "significativa": significativa(corregidos)})
    return pd.DataFrame(pruebas), pd.DataFrame(por_accion), pd.DataFrame(decisiones)


def decidir(decisiones: pd.DataFrame) -> pd.DataFrame:
    """Hipótesis específica aceptada si es significativa en los tres horizontes. La general, si se aceptan F1 y Sharpe."""
    tabla = decisiones.pivot(index="indicador", columns="horizonte", values="significativa").reindex(list(INDICADORES))
    tabla.columns = [f"significativa_h{h}" for h in tabla.columns]
    tabla["aceptada"] = tabla.all(axis=1)
    tabla = tabla.reset_index()
    general = {"indicador": "general", **{f"significativa_h{h}": None for h in HORIZONTES}}
    general["aceptada"] = bool(tabla.set_index("indicador").loc[list(HIPOTESIS_GENERAL), "aceptada"].all())
    return pd.concat([tabla, pd.DataFrame([general])], ignore_index=True)


def alarmas(m: pd.DataFrame, pruebas: pd.DataFrame) -> pd.DataFrame:
    """Solo se reportan. Después del LOCK no se corrige nada del modelo."""
    casos = [
        ("F1 mayor que 0,9", m[m["f1"] > 0.9]["id"].tolist()),
        ("Sharpe mayor que 3", m[m["sharpe"] > 3]["id"].tolist()),
        ("F1 igual a 0", m[m["f1"] == 0]["id"].tolist()),
        (
            "Diferencias exactamente 0 en todos los pares",
            [f"{p.indicador} h{p.horizonte} frente a V{p.base}" for p in pruebas[pruebas["todas_diferencias_cero"]].itertuples()],
        ),
    ]
    return pd.DataFrame([{"alarma": a, "casos": len(c), "detalle": "; ".join(c)} for a, c in casos])


def leer_predicciones(fila: pd.Series) -> pd.DataFrame:
    return pd.read_parquet(RAIZ / fila["archivo_predicciones"])


def triviales(m: pd.DataFrame) -> pd.DataFrame:
    """Predecir siempre 1 o siempre 0 en el tramo evaluado. Las etiquetas son las mismas para las tres versiones."""
    filas = []
    for h in HORIZONTES:
        todas = []
        for s in SIMBOLOS:
            modelos = m[(m["simbolo"] == s) & (m["horizonte"] == h)]
            etiquetas = [leer_predicciones(f)["etiqueta"].to_numpy() for _, f in modelos.iterrows()]
            if any(not np.array_equal(etiquetas[0], e) for e in etiquetas[1:]):
                raise ValueError(f"{s}, h = {h}: los modelos no comparten etiquetas")
            todas.append(etiquetas[0])
            filas.append(fila_trivial(s, h, etiquetas[0]))
        filas.append(fila_trivial(TODAS, h, np.concatenate(todas)))
    return pd.DataFrame(filas)


def fila_trivial(simbolo: str, h: int, y: np.ndarray) -> dict:
    pi = float(y.mean())
    return {
        "simbolo": simbolo,
        "horizonte": h,
        "muestras": len(y),
        "proporcion_1": pi,
        "f1_siempre_1": 2 * pi / (1 + pi),
        "accuracy_siempre_1": pi,
        "accuracy_siempre_0": 1 - pi,
    }


def superiores(predicciones: pd.DataFrame, fraccion: float) -> pd.DataFrame:
    """Las ceil(fraccion · n) muestras de mayor logit. Un empate en el borde lo gana la muestra anterior."""
    orden = np.argsort(-predicciones["logit"].to_numpy(), kind="stable")
    return predicciones.iloc[orden[: math.ceil(fraccion * len(predicciones))]]


def complementario(m: pd.DataFrame) -> dict[str, pd.DataFrame]:
    top, franjas = [], []
    for _, fila in m.iterrows():
        p = leer_predicciones(fila)
        clave = {k: fila[k] for k in ("id", "version", "simbolo", "horizonte", "semilla")}
        base = p["etiqueta"].mean()
        for fraccion in FRACCIONES_SUPERIORES:
            elegidas = superiores(p, fraccion)
            top.append({**clave, "fraccion": fraccion, "muestras": len(elegidas), "precision": elegidas["etiqueta"].mean(), "proporcion_base": base})
        franja_todas = (p["minuto"] // MINUTOS_FRANJA).value_counts(normalize=True)
        franja_top = (superiores(p, FRACCIONES_SUPERIORES[0])["minuto"] // MINUTOS_FRANJA).value_counts(normalize=True)
        for franja in sorted(franja_todas.index):
            franjas.append({**clave, "franja": int(franja), "proporcion_todas": franja_todas[franja], "proporcion_top10": franja_top.get(franja, 0.0)})
    top, franjas = pd.DataFrame(top), pd.DataFrame(franjas)

    lambdas = []
    for _, fila in m[m["version"] == PROPUESTA].iterrows():
        for nombre, valores in json.loads(fila["lambdas"]).items():
            capa = int(nombre.split(".")[1])
            lambdas += [
                {**{k: fila[k] for k in ("id", "simbolo", "horizonte", "semilla")}, "capa": capa, "cabeza": cabeza, "lambda": v}
                for cabeza, v in enumerate(valores)
            ]
    lambdas = pd.DataFrame(lambdas)
    return {
        "auc": m.groupby(["version", "horizonte"])["auc"].agg(media="mean", desviacion="std", minimo="min", maximo="max").reset_index(),
        "top": top,
        "top_resumen": top.groupby(["version", "horizonte", "fraccion"])[["precision", "proporcion_base"]].mean().reset_index(),
        "franjas": franjas.groupby(["version", "horizonte", "franja"])[["proporcion_todas", "proporcion_top10"]].mean().reset_index(),
        "lambdas": lambdas,
        "lambdas_resumen": lambdas.assign(absoluto=lambdas["lambda"].abs())
        .groupby(["horizonte"])
        .agg(modelos=("id", "nunique"), lambdas=("lambda", "size"), absoluto_medio=("absoluto", "mean"), absoluto_maximo=("absoluto", "max"), minimo=("lambda", "min"), maximo=("lambda", "max"))
        .reset_index(),
    }


def figura_por_version(m: pd.DataFrame, indicador: str, ruta: Path) -> None:
    configurar_estilo()
    figura, ejes = plt.subplots(1, len(HORIZONTES), figsize=(9, 3.2), sharey=True)
    for eje, h in zip(ejes, HORIZONTES):
        tabla = pares(m, indicador, h)
        for _, valores in tabla.iterrows():
            eje.plot(tabla.columns, valores.to_numpy(), color="0.75", linewidth=0.6, zorder=1)
        eje.scatter(np.repeat(tabla.columns, len(tabla)), tabla.T.to_numpy().ravel(), s=9, color="0.35", zorder=2)
        eje.scatter(tabla.columns, tabla.mean(), marker="_", s=300, color="black", zorder=3)
        eje.set_xticks(list(tabla.columns), [f"V{v}" for v in tabla.columns])
        eje.set_title(f"h = {h}")
    ejes[0].set_ylabel(INDICADORES[indicador])
    figura.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta)
    plt.close(figura)


def escribir(tabla: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(ruta, index=False, lineterminator="\n")


def analizar(rutas: RutasEvaluacion) -> pd.DataFrame:
    m = leer_metricas(rutas)
    pruebas, por_accion, decisiones = probar_hipotesis(m)
    hipotesis = decidir(decisiones)
    cero = m[m["sharpe_cero"] != ""][["id", "version", "simbolo", "horizonte", "semilla", "operaciones", "sharpe_cero"]]
    salidas = {
        "resumen": resumir(m),
        "wilcoxon": pruebas,
        "diferencias_accion": por_accion,
        "acciones_gana": por_accion.groupby(["indicador", "horizonte", "base"])["gana"].sum().rename("acciones_gana").reset_index(),
        "decision_horizonte": decisiones,
        "hipotesis": hipotesis,
        "sharpe_cero": cero,
        "sharpe_cero_resumen": m.assign(cero=m["sharpe_cero"] != "").groupby(["version", "horizonte"])["cero"].sum().rename("casos").reset_index(),
        "alarmas": alarmas(m, pruebas),
    }
    for nombre, tabla in salidas.items():
        escribir(tabla, rutas.resultados / f"{nombre}.csv")
    escribir(triviales(m), rutas.resultados / "complementario/triviales.csv")
    for nombre, tabla in complementario(m).items():
        escribir(tabla, rutas.resultados / f"complementario/{nombre}.csv")
    for indicador in HIPOTESIS_GENERAL:
        figura_por_version(m, indicador, rutas.resultados / f"figuras/figura_{indicador}_prueba.png")
    print(hipotesis.to_string(index=False))
    print(salidas["alarmas"].to_string(index=False))
    return hipotesis


def main(lista: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path)
    argumentos = parser.parse_args(lista)
    analizar(RutasEvaluacion.bajo(argumentos.salida) if argumentos.salida else RutasEvaluacion())


if __name__ == "__main__":
    main()
