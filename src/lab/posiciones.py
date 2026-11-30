"""Tabla de posiciones y reglas de ascenso del preregistro (docs/lab/PREREGISTRO.md, sección 6).

Uso: python -m src.lab.posiciones   escribe results/lab/posiciones.md y results/lab/posiciones_*.csv
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.datos import RAIZ
from src.lab.cola import REGISTRO, RESULTADOS

PISO_DESVIACION = 0.0005
MAXIMO_POR_EQUIPO = 4
NOMBRES_EQUIPO = {0: "referencia", 1: "equipo 1, datos", 2: "equipo 2, entrenamiento", 3: "equipo 3, atención", 9: "combinadas"}
CLAVE = ["simbolo", "horizonte", "semilla"]


def leer(ruta: Path = REGISTRO) -> pd.DataFrame:
    with sqlite3.connect(ruta) as c:
        return pd.read_sql("SELECT * FROM corridas", c)


def comparar(corridas: pd.DataFrame, base: tuple[str, int], max_epocas: int, paciencia_base: int) -> pd.DataFrame:
    """Diferencias pareadas por acción, horizonte y semilla frente a la corrida base (variante, versión)."""
    filtro = corridas[corridas.max_epocas == max_epocas]
    ref = filtro[(filtro.variante == base[0]) & (filtro.version == base[1]) & (filtro.paciencia == paciencia_base)]
    ref = ref.set_index(CLAVE)
    filas = []
    for (variante, version, paciencia), grupo in filtro.groupby(["variante", "version", "paciencia"]):
        if (variante, version) == base and paciencia == paciencia_base:
            continue
        g = grupo.set_index(CLAVE)
        comunes = g.index.intersection(ref.index)
        if comunes.empty:
            continue
        g, r = g.loc[comunes], ref.loc[comunes]
        filas.append({
            "variante": variante, "version": version, "paciencia": paciencia, "equipo": int(g.equipo.iloc[0]),
            "compite": int(g.compite.iloc[0]), "pares": len(comunes),
            "d_auc_va": (g.auc_va - r.auc_va).mean(), "d_perdida_va": (g.perdida_va - r.perdida_va).mean(),
            "d_auc_vb": (g.auc_vb - r.auc_vb).mean(), "d_perdida_vb": (g.perdida_vb - r.perdida_vb).mean(),
            "pares_auc_va_mejor": int((g.auc_va > r.auc_va).sum()),
            "pares_auc_vb_mejor": int((g.auc_vb > r.auc_vb).sum()),
            "auc_va": g.auc_va.mean(), "de_auc_va": g.auc_va.std(ddof=1) if len(g) > 1 else np.nan,
            "auc_vb": g.auc_vb.mean(), "f1_va": g.f1_va.mean(), "positivos_va": g.proporcion_positivos_va.mean(),
            "epoca_elegida": g.epoca_elegida.mean(), "tiempo_epoca_s": g.tiempo_entrenamiento_epoca_s.mean(),
            "parametros": int(g.numero_parametros.iloc[0]),
        })
    return pd.DataFrame(filas)


def ronda1(corridas: pd.DataFrame) -> tuple[pd.DataFrame, float, pd.DataFrame]:
    r1 = corridas[(corridas.simbolo == "META") & (corridas.horizonte == 20) & corridas.semilla.isin([0, 1])
                  & (corridas.paciencia == 3)]
    base = r1[(r1.variante == "ref") & (r1.version == 1) & (r1.max_epocas == 8)]
    desviacion = base.auc_va.std(ddof=1)
    umbral = 2 * max(desviacion, PISO_DESVIACION)
    tabla = comparar(r1, ("ref", 1), 8, 3)
    tabla = tabla[tabla.pares == 2].copy()
    tabla["asciende_regla"] = (tabla.d_auc_va > umbral) & (tabla.d_perdida_va <= 0) & (tabla.compite == 1) & tabla.equipo.isin([1, 2, 3])
    tabla["asciende"] = False
    for equipo, grupo in tabla[tabla.asciende_regla].groupby("equipo"):
        elegidas = grupo.sort_values("d_auc_va", ascending=False).head(MAXIMO_POR_EQUIPO).index
        tabla.loc[elegidas, "asciende"] = True
    return tabla.sort_values(["equipo", "d_auc_va"], ascending=[True, False]), umbral, base


def formato(tabla: pd.DataFrame, columnas: list[str]) -> str:
    def celda(v):
        if isinstance(v, (bool, np.bool_)):
            return "sí" if v else "no"
        if isinstance(v, float):
            if v != 0 and abs(v) < 0.0001:
                return f"{v:+.2e}"
            return f"{v:+.5f}" if abs(v) < 0.1 else f"{v:.4f}"
        return str(v)
    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    lineas += ["| " + " | ".join(celda(f[c]) for c in columnas) + " |" for _, f in tabla.iterrows()]
    return "\n".join(lineas)


COLUMNAS_R1 = ["variante", "version", "d_auc_va", "d_perdida_va", "d_auc_vb", "d_perdida_vb", "auc_va",
               "de_auc_va", "f1_va", "positivos_va", "epoca_elegida", "tiempo_epoca_s", "asciende"]
COLUMNAS_R2 = ["variante", "version", "pares", "d_auc_va", "d_perdida_va", "pares_auc_va_mejor", "d_auc_vb",
               "d_perdida_vb", "pares_auc_vb_mejor", "auc_va", "auc_vb", "f1_va", "epoca_elegida", "tiempo_epoca_s", "sigue"]


RONDAS_COMPLETAS = (("r2", ["META", "NVDA", "MSFT"], 27), ("r3", ["META", "AMZN", "GOOGL", "NVDA", "MSFT"], 45))
TITULOS = {"r2": "Ronda 2 (META, NVDA, MSFT, h = 10, 20, 30, semillas 0 a 2, 50 épocas, paciencia 5)",
           "r3": "Ronda 3 (cinco acciones, h = 10, 20, 30, semillas 0 a 2, 50 épocas, paciencia 5)"}


def ronda_completa(corridas: pd.DataFrame, simbolos: list[str], base: str, pares: int, version_base: int = 1) -> pd.DataFrame:
    sub = corridas[corridas.simbolo.isin(simbolos) & (corridas.max_epocas == 50)]
    tabla = comparar(sub, (base, version_base), 50, 5)
    tabla = tabla[tabla.pares == pares].copy()
    tabla["sigue"] = (tabla.d_auc_va > 0) & (tabla.d_perdida_va <= 0) & (tabla.d_auc_vb > 0) & (tabla.compite == 1)
    return tabla.sort_values("d_auc_va", ascending=False)


def escribir(salida: Path = RESULTADOS / "posiciones.md", extra: str = "") -> None:
    corridas = leer()
    partes = ["# Posiciones del laboratorio", "",
              "Generado por `python -m src.lab.posiciones` desde `results/lab/registro.sqlite`. Δ = variante menos V1 de referencia "
              "con la misma acción, horizonte, semilla y máximo de épocas. AUC y pérdida en V-a (criterio) y V-b (confirmación). "
              "La V-b no interviene en la ronda 1.", ""]
    if not corridas.empty:
        tabla, umbral, base = ronda1(corridas)
        tabla.to_csv(RESULTADOS / "posiciones_r1.csv", index=False, lineterminator="\n")
        partes += ["## Ronda 1 (META, h = 20, semillas 0 y 1, 8 épocas, paciencia 3)", "",
                   f"V1 de referencia, AUC en V-a {', '.join(f'{x:.5f}' for x in base.sort_values('semilla').auc_va)}, "
                   f"desviación {base.auc_va.std(ddof=1):.5f}. Umbral de ascenso Δ AUC > {umbral:.5f} y Δ pérdida ≤ 0.", ""]
        for equipo, grupo in tabla.groupby("equipo"):
            partes += [f"### {NOMBRES_EQUIPO.get(equipo, equipo)}", "", formato(grupo, COLUMNAS_R1), ""]
        for nombre, simbolos, pares in RONDAS_COMPLETAS:
            for base_version in (1, 2):
                t = ronda_completa(corridas, simbolos, "c_base", pares, base_version)
                if t.empty:
                    continue
                t.to_csv(RESULTADOS / f"posiciones_{nombre}_v{base_version}.csv", index=False, lineterminator="\n")
                partes += [f"## {TITULOS[nombre]}, frente a V{base_version} de la base mejorada", "",
                           f"Pares acción, horizonte y semilla: {pares}. `sigue` aplica la regla de la ronda 2 del preregistro "
                           "(Δ AUC V-a > 0, Δ pérdida V-a ≤ 0, Δ AUC V-b > 0, compite). Las filas `ref` y `c_sens_multi` son "
                           "referencia y sensibilidad, y las `c_base_e3_*` exploratorias. Ninguna de ellas compite.", "",
                           formato(t, COLUMNAS_R2), ""]
    partes.append(extra)
    salida.write_text("\n".join(partes) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    escribir()
