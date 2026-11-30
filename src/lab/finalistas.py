"""Finalistas según el preregistro (sección 6) y todo lo descartado con su motivo.

Uso: python -m src.lab.finalistas   escribe results/lab/finalistas.md y results/lab/finalistas_*.csv
"""

import pandas as pd

from src.lab.cola import RESULTADOS
from src.lab.posiciones import CLAVE, formato, leer, ronda1

CINCO = ["META", "AMZN", "GOOGL", "NVDA", "MSFT"]
TRES = ["META", "NVDA", "MSFT"]
BASE = "c_base"


def pares(corridas: pd.DataFrame, a: tuple[str, int], b: tuple[str, int], simbolos: list[str]) -> pd.DataFrame:
    sub = corridas[(corridas.max_epocas == 50) & (corridas.paciencia == 5) & corridas.simbolo.isin(simbolos)]
    x = sub[(sub.variante == a[0]) & (sub.version == a[1])].set_index(CLAVE)
    y = sub[(sub.variante == b[0]) & (sub.version == b[1])].set_index(CLAVE)
    comunes = x.index.intersection(y.index)
    return pd.DataFrame({
        "d_auc_va": x.loc[comunes, "auc_va"] - y.loc[comunes, "auc_va"],
        "d_perdida_va": x.loc[comunes, "perdida_va"] - y.loc[comunes, "perdida_va"],
        "d_auc_vb": x.loc[comunes, "auc_vb"] - y.loc[comunes, "auc_vb"],
        "d_perdida_vb": x.loc[comunes, "perdida_vb"] - y.loc[comunes, "perdida_vb"],
        "d_f1_va": x.loc[comunes, "f1_va"] - y.loc[comunes, "f1_va"],
        "d_f1_vb": x.loc[comunes, "f1_vb"] - y.loc[comunes, "f1_vb"],
    })


def resumen(d: pd.DataFrame, nombre: str, frente: str) -> dict:
    return {
        "comparacion": nombre, "frente_a": frente, "pares": len(d),
        **{c: d[c].mean() for c in d.columns},
        "pares_auc_va_mejor": int((d.d_auc_va > 0).sum()), "pares_auc_vb_mejor": int((d.d_auc_vb > 0).sum()),
    }


def cumple(fila: dict) -> bool:
    return fila["d_auc_va"] > 0 and fila["d_auc_vb"] > 0 and fila["d_perdida_va"] <= 0


COLS = ["comparacion", "frente_a", "pares", "d_auc_va", "d_perdida_va", "pares_auc_va_mejor", "d_auc_vb",
        "d_perdida_vb", "pares_auc_vb_mejor", "d_f1_va", "d_f1_vb"]


def escribir() -> None:
    c = leer()
    filas_base = [resumen(pares(c, (BASE, v), ("ref", v), TRES), f"{BASE} V{v}", f"ref V{v}") for v in (1, 2, 3)]
    filas_base += [resumen(pares(c, ("c_sens_multi", v), (BASE, v), TRES), f"c_sens_multi V{v}", f"{BASE} V{v}") for v in (1, 2, 3)]
    candidata = [resumen(pares(c, (BASE, 3), (BASE, v), CINCO), f"{BASE} V3", f"{BASE} V{v}") for v in (1, 2)]
    por_accion = []
    for s in CINCO:
        for v in (1, 2):
            por_accion.append(resumen(pares(c, (BASE, 3), (BASE, v), [s]), f"{BASE} V3, {s}", f"{BASE} V{v}"))
    exploratorias = [resumen(pares(c, (n, 3), (BASE, v), TRES), f"{n} V3", f"{BASE} V{v}")
                     for n in ("c_base_e3_aditiva_t100", "c_base_e3_red_g") for v in (1, 2)]
    tablas = {"base": filas_base, "candidata": candidata, "por_accion": por_accion, "exploratorias": exploratorias}
    for nombre, filas in tablas.items():
        pd.DataFrame(filas).to_csv(RESULTADOS / f"finalistas_{nombre}.csv", index=False, lineterminator="\n")

    finalistas = [f for f in candidata[:1] if cumple(f)]
    r1, umbral, _ = ronda1(c)
    descartadas = r1[r1.equipo.isin([1, 2, 3])].copy()
    descartadas["motivo"] = descartadas.apply(
        lambda f: "ascendió, base mejorada" if f.variante == "e1_r5_r15" else
        ("ascendió, excluida por volatilidad realizada en V1 (desviación 1)" if f.asciende and "l240" not in f.variante else
         ("ascendió, excluida por costo de 240 barras (desviación 2)" if f.asciende else
          ("cumplió la regla, fuera del máximo de 4 (desviación 5)" if f.asciende_regla else
           (f"Δ AUC {f.d_auc_va:+.5f} no supera {umbral:.5f}" if f.d_auc_va <= umbral else "Δ pérdida mayor que 0")))), axis=1)

    md = [
        "# Finalistas del laboratorio", "",
        "Generado por `python -m src.lab.finalistas` desde `results/lab/registro.sqlite`. Reglas de `docs/lab/PREREGISTRO.md`, "
        "sección 6, con las desviaciones de la sección 8. Δ = primera menos segunda, pareadas por acción, horizonte y semilla, "
        "50 épocas y paciencia 5. V-a elige, V-b confirma. V-b es el tramo de prueba de la primera iteración, ya evaluado "
        "una vez, y aquí es validación reutilizada (pregunta 1 de `docs/lab/PREGUNTAS.md`).", "",
        "## Resultado", "",
        (f"Finalistas que cumplen la regla: {len(finalistas)}." if finalistas else
         "Ninguna variante cumple la regla de finalista. Según el preregistro, no hay finalistas. Ninguna variante de "
         "atención del equipo 3 ascendió en la ronda 1, y la única candidata, la V3 de la base mejorada con la atención "
         "aditiva actual, no mejora a V1 en V-a."), "",
        "## Base mejorada", "",
        f"`{BASE}` es `e1_r5_r15`, la base de la primera iteración más los retornos a 5 y 15 minutos sumados dentro de la sesión "
        "(hipótesis y fuente en `docs/lab/equipos/equipo1/hipotesis.md`). Mismas configuraciones que V1 en la primera iteración. "
        "La tabla compara la base mejorada con la referencia de la primera iteración en META, NVDA y MSFT, y la sensibilidad "
        "`c_sens_multi` (con volatilidad realizada) con la base mejorada.", "",
        formato(pd.DataFrame(filas_base), COLS), "",
        "## Candidata de V3 frente a V1 y V2 (ronda 3, cinco acciones)", "",
        formato(pd.DataFrame(candidata), COLS), "",
        "Por acción:", "", formato(pd.DataFrame(por_accion), COLS), "",
        "## Exploratorias (no compiten)", "",
        "Las dos variantes de atención más cercanas al umbral de la ronda 1, sobre la base mejorada, en META, NVDA y MSFT.", "",
        formato(pd.DataFrame(exploratorias), COLS), "",
        "## Descartadas en la ronda 1", "",
        formato(descartadas, ["variante", "version", "d_auc_va", "d_perdida_va", "motivo"]), "",
    ]
    (RESULTADOS / "finalistas.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    escribir()
