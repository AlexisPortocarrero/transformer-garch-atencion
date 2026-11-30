"""Reporte de la trayectoria de λ. Lee la salida de scripts.lambda_trayectoria, sin volver a entrenar.

Uso: python -m scripts.lambda_reporte
Salida: results/train/lambda/lambda.md
"""

import numpy as np
import pandas as pd

from src.eda.datos import RAIZ

CARPETA = RAIZ / "results/train/lambda"


def num(valor: float, decimales: int = 3) -> str:
    return f"{valor:.{decimales}f}".replace(".", ",").replace("-", "−")


def tabla(encabezados: list[str], filas: list[list[str]]) -> str:
    lineas = ["| " + " | ".join(encabezados) + " |", "|" + " --- |" * len(encabezados)]
    return "\n".join(lineas + ["| " + " | ".join(f) + " |" for f in filas])


def preparar(c: pd.DataFrame) -> pd.DataFrame:
    return c.assign(
        delta_validacion=c["perdida_validacion_sin_lambda"] - c["perdida_validacion"],
        delta_entrenamiento=c["perdida_entrenamiento_sin_lambda"] - c["perdida_entrenamiento"],
        delta_auc_validacion=c["auc_validacion"] - c["auc_validacion_sin_lambda"],
        referencia_ruido=np.sqrt(2 / (np.pi * c["pasos_hasta_elegida"])),
    )


COLUMNAS = [
    ("lambda_absoluto_medio", "|λ| medio", 4),
    ("lambda_absoluto_maximo", "|λ| máximo", 4),
    ("cota_tasa_por_pasos", "Cota tasa × pasos", 3),
    ("fraccion_cota_neta_media", "|λ| / cota", 3),
    ("fraccion_cota_recorrido_media", "Recorrido / cota", 3),
    ("fraccion_cota_resto_media", "Resto / cota", 3),
    ("cambios_signo_medio", "Cambios de signo", 3),
    ("coherencia_media", "Coherencia", 3),
    ("referencia_ruido", "Coherencia si fuera ruido", 3),
    ("delta_validacion", "Δ pérdida val. sin λ", 7),
    ("delta_entrenamiento", "Δ pérdida ent. sin λ", 7),
]


def resumen(c: pd.DataFrame, grupo: str | None) -> str:
    partes = c.groupby(grupo) if grupo else [("Todas", c)]
    filas = [
        [str(clave).replace(".", ","), str(len(d))] + [num(d[col].median(), dec) for col, _, dec in COLUMNAS] for clave, d in partes
    ]
    return tabla([grupo.capitalize() if grupo else "Grupo", "Corridas"] + [n for _, n, _ in COLUMNAS], filas)


def por_epoca(p: pd.DataFrame) -> str:
    por_corrida = p.groupby(["id", "epoca"]).agg(
        lam=("lambda", lambda s: s.abs().mean()), coherencia=("coherencia", "mean"), cambios=("cambios_signo", "mean")
    )
    d = por_corrida.groupby("epoca").agg(
        corridas=("lam", "size"), lam=("lam", "median"), coherencia=("coherencia", "median"), cambios=("cambios", "median")
    )
    filas = [[str(e), str(int(f.corridas)), num(f.lam, 4), num(f.coherencia), num(f.cambios)] for e, f in d.iterrows()]
    return tabla(["Época", "Corridas que la corrieron", "|λ| medio al final", "Coherencia", "Cambios de signo"], filas)


def construir() -> str:
    c = preparar(pd.read_csv(CARPETA / "lambda_corridas.csv"))
    e = pd.read_csv(CARPETA / "lambda_elementos.csv")
    p = pd.read_csv(CARPETA / "lambda_epocas.csv")
    iguales = int(c["hash_igual_al_registro"].sum())
    supera_resto = int((c["fraccion_cota_neta_media"] > c["fraccion_cota_resto_media"]).sum())
    coherentes = int((e["coherencia"] > 0.5).sum())
    sube_val = int((c["delta_validacion"] > 0).sum())
    filas = [
        [r.id, str(r.config), num(r.tasa, 4), str(r.epoca_elegida), str(r.pasos_hasta_elegida)]
        + [num(getattr(r, col), dec) for col, _, dec in COLUMNAS]
        for r in c.sort_values(["simbolo", "horizonte", "semilla"]).itertuples()
    ]
    return f"""# Trayectoria de λ en la versión 3

Las 45 corridas de semillas de la versión 3 se repitieron con su semilla y su configuración, guardando λ y su gradiente en cada paso del optimizador. Solo se usó entrenamiento y validación. La prueba no se abrió. Generado por `python -m scripts.lambda_trayectoria` y `python -m scripts.lambda_reporte`.

Réplica exacta. Los pesos de la época elegida tienen el mismo hash que el registro en {iguales} de {len(c)} corridas.

## Medidas

- λ empieza en 0 y no tiene decaimiento (decisión 12). Cada medida se calcula hasta la época elegida y se promedia sobre los λ_{{l,h}} de la corrida, salvo el máximo. Son {len(e)} λ_{{l,h}} en las {len(c)} corridas.
- Cota tasa × pasos. AdamW mueve cada parámetro cerca de la tasa por paso cuando su gradiente mantiene el signo. Es lo más que λ podía alejarse de 0 en la época elegida.
- |λ| / cota y recorrido / cota. Distancia neta a 0 y camino total recorrido, como fracción de la cota.
- Resto / cota. Movimiento medio absoluto de todos los demás parámetros desde su inicio, con la misma cota. Esos parámetros sí tienen decaimiento de 0,01.
- Cambios de signo. Fracción de pasos consecutivos en que el gradiente de λ cambia de signo. 0,5 es lo que daría un signo al azar.
- Coherencia. |Σ g| / Σ |g| sobre los pasos. 1 si el gradiente nunca cambia de signo. La columna de ruido es √(2 / (π n)), lo que daría un signo al azar con magnitudes iguales en n pasos.
- Δ pérdida sin λ. Pérdida con todos los λ puestos en 0 menos la pérdida con los λ aprendidos, en los pesos de la época elegida. Positiva si λ ayuda.

## Resumen, medianas

{resumen(c, None)}

{resumen(c, 'horizonte')}

{resumen(c, 'simbolo')}

{resumen(c, 'tasa')}

- λ se movió más que el resto de los parámetros, en fracción de la cota, en {supera_resto} de {len(c)} corridas.
- {coherentes} de {len(e)} λ_{{l,h}} tienen coherencia mayor que 0,5.
- Poner λ en 0 sube la pérdida de validación en {sube_val} de {len(c)} corridas. La mayor subida es {num(c['delta_validacion'].max(), 7)} y la mayor bajada {num(c['delta_validacion'].min(), 7)}, frente a una pérdida de validación de {num(c['perdida_validacion'].min(), 4)} a {num(c['perdida_validacion'].max(), 4)}. Δ de AUC en validación entre {num(c['delta_auc_validacion'].min(), 4)} y {num(c['delta_auc_validacion'].max(), 4)}.

## Por época, medianas sobre las corridas

{por_epoca(p)}

## Por corrida

{tabla(['Corrida', 'Config.', 'Tasa', 'Época elegida', 'Pasos'] + [n for _, n, _ in COLUMNAS], filas)}
"""


if __name__ == "__main__":
    (CARPETA / "lambda.md").write_text(construir(), encoding="utf-8", newline="\n")
