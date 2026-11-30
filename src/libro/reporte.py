"""Resumen de V-a de la receta en markdown, desde los CSV de resultados.

Uso: python -m src.libro.reporte

Escribe results/libro/va_resumen.md. No ajusta ni evalúa modelos.
"""

import json
import sys

import pandas as pd

from src.libro.analisis import MINIMO_OPERACIONES_TOMADAS
from src.libro.evaluar import RESULTADOS, leer_va
from src.eda.datos import SIMBOLOS


def f(x, d=4):
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


def main() -> None:
    v = leer_va()
    r = pd.read_csv(RESULTADOS / "va_resumen.csv")
    info = json.loads((RESULTADOS / "va_info.json").read_text(encoding="utf-8"))
    v["cubre"] = (v["operaciones"] >= MINIMO_OPERACIONES_TOMADAS) & (v["precision"] > v["p_estrella"])
    lineas = ["# Resumen de V-a de la receta del libro", "",
              "Generado por `python -m src.libro.reporte` desde `results/libro/va_metricas_*.csv`, `va_resumen.csv` y `va_info.json`.", ""]
    lineas += ["## Conteos", "",
               f"* Filas (combinación por acción): {info['filas']}, evaluables {info['evaluables']}. Combinaciones: {info['combinaciones']}.",
               f"* Filas con al menos {MINIMO_OPERACIONES_TOMADAS} operaciones y precisión mayor que p*: {info['filas_que_cubren']} de {info['filas']}.",
               f"* Filas con retorno medio neto positivo: {info['filas_retorno_positivo']}. Con las dos cosas: {int(((v['retorno_medio_neto'] > 0) & v['cubre']).sum())}.",
               f"* Filas sin operaciones: {int((v['operaciones'] == 0).sum())}. Con menos de {MINIMO_OPERACIONES_TOMADAS}: {int((v['operaciones'] < MINIMO_OPERACIONES_TOMADAS).sum())}.",
               f"* Filas con PSR[0] mayor que 0,95: {int((v['psr0'] > 0.95).sum())}.",
               f"* Filas con log loss menor que la constante: {int((v['log_loss'] < v['log_loss_constante']).sum())} de {len(v)}.",
               f"* Combinaciones que cubren p* en 0, 1, 2, 3, 4 y 5 acciones: " + ", ".join(str(int((r['acciones_cubre'] == n).sum())) for n in range(6)) + ".",
               f"* Preseleccionadas: {info['preseleccionadas']}.",
               f"* Ensayos de esta prueba: {info['ensayos_esta_prueba']}. N total: {info['ensayos_totales']}. Varianza de SR̂ por sesión en V-a: {f(info['varianza_sr_va'])}. SR* del DSR por sesión: {f(info['sr_referencia_dsr'])}.",
               ""]
    lineas += ["## Combinaciones con más acciones que cubren p*", "",
               "| Combinación | Acciones que cubren | Precisión − p* media | Retorno medio neto | Operaciones medias | Precisión media | p* media | Sharpe anual medio |",
               "|---|---|---|---|---|---|---|---|"]
    for _, x in r.sort_values(["acciones_cubre", "ventaja_media"], ascending=False).head(10).iterrows():
        lineas.append(f"| {x['combinacion']} | {int(x['acciones_cubre'])} | {f(x['ventaja_media'])} | {f(100 * x['retorno_medio_neto'], 4)} % | "
                      f"{f(x['operaciones_media'], 1)} | {f(x['precision_media'])} | {f(x['p_estrella_media'])} | {f(x['sharpe_anual_medio'], 2)} |")
    lineas += ["", "Combinación = muestreo, regla, h, k, entradas, modelo.", ""]
    lineas += ["## Filas que cubren p* por componente", ""]
    for c in ("muestreo", "regla", "horizonte", "k", "entradas", "modelo"):
        partes = ", ".join(f"{k} {int(n)}" for k, n in v.groupby(c)["cubre"].sum().items())
        lineas.append(f"* {c}: {partes} (de {len(v) // v[c].nunique()} filas cada uno).")
    lineas += ["", "## p* y proporción de meta-etiquetas 1 en entrenamiento, media por muestreo y regla", "",
               "| Muestreo | Regla | p* | Proporción de 1 | Operaciones propuestas en V-a |", "|---|---|---|---|---|"]
    g = v.groupby(["muestreo", "regla"]).agg(pe=("p_estrella", "mean"), base=("base_train", "mean"), prop=("propuestas_va", "mean"))
    for (m, rg), x in g.iterrows():
        lineas.append(f"| {m} | {rg} | {f(x['pe'])} | {f(x['base'])} | {f(x['prop'], 0)} |")
    lineas += ["", "## Parámetros fijados con entrenamiento", "", "| Acción | d* | Ancho FFD | Tamaño de barra de dólar | c del CUSUM | Eventos S2 por minuto | Eventos S3 por minuto |",
               "|---|---|---|---|---|---|---|"]
    for s in SIMBOLOS:
        p = json.loads((RESULTADOS / f"parametros_{s}.json").read_text(encoding="utf-8"))
        lineas.append(f"| {s} | {f(p['d'], 1)} | {p['ancho_ffd']} | {p['tamano_dolar']:,.0f} | {f(p['c_cusum'], 1)} | "
                      f"{f(p['tasa_eventos_entrenamiento']['S2'], 3)} | {f(p['tasa_eventos_entrenamiento']['S3'], 3)} |")
    texto = "\n".join(lineas) + "\n"
    (RESULTADOS / "va_resumen.md").write_text(texto, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
