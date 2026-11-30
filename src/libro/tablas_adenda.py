"""Tablas de la adenda del informe, generadas desde los archivos de resultados.

Uso: python -m src.libro.tablas_adenda

Escribe results/libro/tablas_adenda.md con las Tablas 21 a 24 en markdown y decimales con coma. No corre modelos.
Lee results/lab/registro_corridas.csv, results/lab/finalistas_candidata.csv (si existe), results/info/*.csv,
docs/libro/precision_implicita.csv y results/libro/logloss_prueba*.csv.
"""

import pandas as pd

from src.eda.datos import RAIZ

SALIDA = RAIZ / "results/libro/tablas_adenda.md"


def f(x: float, d: int = 4, signo: bool = False) -> str:
    s = f"{x:+.{d}f}" if signo else f"{x:.{d}f}"
    return s.replace("-", "−").replace(".", ",")


def tabla_md(cabecera: list[str], filas: list[list[str]]) -> str:
    out = ["| " + " | ".join(cabecera) + " |", "|" + "---|" * len(cabecera)]
    out += ["| " + " | ".join(r) + " |" for r in filas]
    return "\n".join(out)


def tabla_laboratorio() -> str:
    r = pd.read_csv(RAIZ / "results/lab/registro_corridas.csv")
    orden = ["d0", "r1", "r2", "r2_exploratoria", "r2_sensibilidad", "r3", "reproduccion"]
    nombres = {
        "d0": "Diagnóstico del techo",
        "r1": "Ronda 1",
        "r2": "Ronda 2",
        "r2_exploratoria": "Ronda 2, exploratoria",
        "r2_sensibilidad": "Ronda 2, sensibilidad",
        "r3": "Ronda 3",
        "reproduccion": "Reproducción de un modelo final",
    }
    filas = []
    for ronda in orden:
        g = r[r["ronda"] == ronda]
        acciones = ", ".join(sorted(g["simbolo"].unique()))
        hs = ", ".join(str(int(h)) for h in sorted(g["horizonte"].unique()))
        filas.append([nombres[ronda], str(len(g)), str(g["variante"].nunique()), acciones, hs])
    filas.append(["Total", str(len(r)), str(r["variante"].nunique()), "", ""])
    return tabla_md(["Etapa", "Corridas", "Variantes", "Acciones", "Horizontes"], filas)


def tabla_informacion() -> str:
    """Mejor combinación en V-a de cada etiqueta entre las evaluadas en V-b (preselección principal y secundaria)."""
    conf = pd.read_csv(RAIZ / "results/info/confirmacion.csv").assign(origen="principal")
    sec = pd.read_csv(RAIZ / "results/info/confirmacion_secundaria.csv").assign(origen="secundaria")
    todo = pd.concat([conf, sec], ignore_index=True)
    filas = []
    for etiqueta in ["E0", "E1", "E2", "E3k1", "E3k2"]:
        g = todo[todo["etiqueta"] == etiqueta].sort_values("habilidad_va", ascending=False)
        x = g.iloc[0]
        filas.append([
            etiqueta, str(int(x["horizonte"])), x["muestreo"], x["entradas"], x["modelo"], x["origen"],
            f(x["habilidad_va"], 3), f(x["habilidad_media"], 3, signo=True), f"{int(x['acciones_positivas'])} de 5",
            f(100 * x["umbral_retorno_medio"], 3, signo=True) + " %", "sí" if bool(x["senal_clara"]) else "no",
        ])
    n = len(todo)
    return tabla_md(["Etiqueta", "h", "Muestreo", "Entradas", "Modelo", "Preselección", "Habilidad V-a",
                     "Habilidad V-b", "Acciones con habilidad positiva en V-b", "Retorno neto por operación en V-b",
                     "Señal clara"], filas) + f"\n\nCombinaciones evaluadas en V-b: {n}. Con señal clara: {int(todo['senal_clara'].sum())}."


def tabla_precision() -> str:
    p = pd.read_csv(RAIZ / "docs/libro/precision_implicita.csv")
    filas = []
    for _, x in p.iterrows():
        filas.append([
            str(x["simbolo"]), str(int(x["horizonte"])), f(x["pi_train"]), f(x["p_implicita"]),
            f(x["precision_v1"]), f(x["precision_v2"]), f(x["precision_v3"]), f(x["precision_max"]),
            f(x["brecha_media"], signo=True), str(x["modelos_que_cubren"]),
        ])
    return tabla_md(["Acción", "h", "π_train", "p*", "Precisión V1", "Precisión V2", "Precisión V3",
                     "Máxima de 9", "Brecha media", "Modelos ≥ p*"], filas)


def tabla_logloss() -> str:
    h = pd.read_csv(RAIZ / "results/libro/logloss_prueba_horizonte.csv")
    v = pd.read_csv(RAIZ / "results/libro/logloss_prueba_version.csv")
    filas = []
    for _, x in h.iterrows():
        filas.append([str(int(x["horizonte"])), f"V{int(x['version'])}", f(x["log_loss"], 5), f(x["constante"], 5),
                      f(x["diferencia"], 5, signo=True), f"{int(x['mejores'])} de {int(x['modelos'])}"])
    for _, x in v.iterrows():
        filas.append(["Todos", f"V{int(x['version'])}", f(x["log_loss"], 5), f(x["constante"], 5),
                      f(x["diferencia"], 5, signo=True), f"{int(x['mejores'])} de {int(x['modelos'])}"])
    return tabla_md(["h", "Versión", "Log loss del modelo", "Log loss constante π_train", "Diferencia",
                     "Modelos con menor log loss"], filas)


def main() -> None:
    partes = [
        "# Tablas de la adenda (generadas)\n",
        "## Tabla 21. Corridas del laboratorio por etapa\n", tabla_laboratorio(), "",
        "## Insumo para la Tabla 22\n", tabla_informacion(), "",
        "## Tabla 23. Precisión implícita frente a precisión obtenida\n", tabla_precision(), "",
        "## Tabla 24. Log loss en la prueba frente al predictor constante\n", tabla_logloss(), "",
    ]
    SALIDA.write_text("\n".join(partes) + "\n", encoding="utf-8")
    print(SALIDA.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
