"""Evaluación única de los 135 modelos finales en el conjunto de prueba (iteración 9).

Uso: python -m src.eval.evaluar
     python -m src.eval.evaluar --ensayo-validacion --salida CARPETA

El orden es fijo. Precondiciones, hashes y carga de los datos con las comprobaciones del hallazgo F10, sin
ningún modelo. Después se crea results/eval/LOCK y recién entonces corren los modelos. Con LOCK presente el
script se niega a correr, también si una corrida anterior se cayó a la mitad. El ensayo corre todo el camino
sobre validación, con su propio LOCK en otra carpeta, sin abrir la prueba ni escribir en el registro.
"""

import argparse
import json
import os
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.train import determinismo  # antes de la primera llamada a CUDA

import numpy as np
import pandas as pd
import torch

from src.data.salida import sha256
from src.eda.datos import RAIZ, SIMBOLOS
from src.eval.datos import TramoEvaluado, cargar_tramo, verificar_hashes_tramo
from src.eval.indicadores import cargar_dtb3, simular, tasa_libre_diaria
from src.models.alarma import predecir, proporcion_positivos
from src.models.arquitectura import EncoderClasificador
from src.train import registro
from src.train.bucle import LOTE_EVALUACION, calcular_auc, calcular_confusion, hash_pesos
from src.train.configs import SEMILLAS_FINALES, Rutas, cargar_configuraciones
from src.train.run import commit_actual, dispositivo, verificar_insumos
from src.train.select import corridas_finales

CORRIDAS_ESPERADAS = 1035
FINALES_ESPERADOS = 135
AUDITORIA = RAIZ / "docs/auditoria_fuga.md"
HIPERPARAMETROS = ("capas", "cabezas", "dimension", "tasa", "lote", "dropout")


@dataclass(frozen=True)
class RutasEvaluacion:
    resultados: Path = RAIZ / "results/eval"
    datos: Path = RAIZ / "data/eval"

    @classmethod
    def bajo(cls, raiz: Path) -> "RutasEvaluacion":
        return cls(raiz / "results", raiz / "datos")

    @property
    def lock(self) -> Path:
        return self.resultados / "LOCK"

    @property
    def metricas(self) -> Path:
        return self.resultados / "metricas.csv"


def leer_registro(ruta: Path) -> pd.DataFrame:
    with closing(registro.abrir(ruta)) as conexion:
        return pd.read_sql("SELECT * FROM corridas", conexion)


def auditoria_sin_hallazgos_graves(ruta: Path = AUDITORIA) -> None:
    severidades = [
        linea.split("|")[3].strip()
        for linea in ruta.read_text(encoding="utf-8").splitlines()
        if linea.startswith("| F") and linea.count("|") >= 5
    ]
    if not severidades or any(s.startswith(("CRÍTICO", "MEDIO")) for s in severidades):
        raise ValueError(f"{ruta.name} tiene hallazgos críticos o medios, o no tiene tabla resumen")


def comprobar_precondiciones(rutas: Rutas) -> tuple[pd.DataFrame, list]:
    corridas = leer_registro(rutas.registro)
    if len(corridas) != CORRIDAS_ESPERADAS or (corridas["estado"] != "completa").any():
        raise ValueError(f"El registro tiene {len(corridas)} corridas, no {CORRIDAS_ESPERADAS} completas")
    if not rutas.seleccion.exists():
        raise FileNotFoundError(rutas.seleccion)
    finales = corridas_finales(pd.read_csv(rutas.seleccion), SEMILLAS_FINALES)
    faltan = {c.identificador for c in finales} - set(corridas["id"])
    if len(finales) != FINALES_ESPERADOS or faltan:
        raise ValueError(f"{len(finales)} modelos finales, faltan en el registro {sorted(faltan)}")
    auditoria_sin_hallazgos_graves()
    return corridas.set_index("id"), finales


def comprobar_umbral(fila: pd.Series) -> float:
    """π_train del registro contra results/prep/etiquetas.csv (decisión 26)."""
    etiquetas = pd.read_csv(RAIZ / "results/prep/etiquetas.csv")
    prep = etiquetas[
        (etiquetas["simbolo"] == fila["simbolo"])
        & (etiquetas["horizonte"] == fila["horizonte"])
        & (etiquetas["tramo"] == "entrenamiento")
    ]["proporcion_1"].item()
    if abs(fila["umbral"] - prep) > 1e-9:
        raise ValueError(f"{fila.name}: umbral {fila['umbral']} distinto de π_train {prep}")
    return float(fila["umbral"])


def cargar_modelo(fila: pd.Series, configuraciones: list, en: torch.device) -> EncoderClasificador:
    hp = configuraciones[int(fila["config"])]
    if any(getattr(hp, c) != fila[c] for c in HIPERPARAMETROS):
        raise ValueError(f"{fila.name}: los hiperparámetros del registro no son los de la configuración {fila['config']}")
    pesos = torch.load(RAIZ / fila["archivo_pesos"], map_location="cpu", weights_only=True)
    if hash_pesos(pesos) != fila["hash_pesos"]:
        raise ValueError(f"{fila.name}: hash de pesos distinto del registro")
    modelo = EncoderClasificador(int(fila["version"]), hp.arquitectura())
    modelo.load_state_dict(pesos)
    return modelo.to(en).eval()


@torch.no_grad()
def calcular_logits(modelo: EncoderClasificador, tramo: TramoEvaluado, horizonte: int) -> torch.Tensor:
    muestras = tramo.barras.validas[horizonte]
    return torch.cat([modelo(*tramo.barras.ventanas(filas)) for filas in muestras.split(LOTE_EVALUACION)])


def escribir_parquet(tabla: pd.DataFrame, ruta: Path) -> str:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(ruta, index=False)
    return sha256(ruta)


def relativa(ruta: Path) -> str:
    return ruta.relative_to(RAIZ).as_posix() if ruta.is_relative_to(RAIZ) else ruta.as_posix()


def evaluar_modelo(
    identificador: str,
    fila: pd.Series,
    modelo: EncoderClasificador,
    tramo: TramoEvaluado,
    sesiones: np.ndarray,
    tasa: np.ndarray,
    rutas: RutasEvaluacion,
) -> dict:
    h = int(fila["horizonte"])
    umbral = comprobar_umbral(fila)
    logits = calcular_logits(modelo, tramo, h)
    filas = tramo.barras.validas[h].cpu().numpy()
    y = tramo.barras.etiquetas[h][tramo.barras.validas[h]]
    c = calcular_confusion(logits, y, umbral)
    prediccion = predecir(logits, umbral).cpu().numpy()
    estrategia, netos = simular(prediccion, tramo.retornos[h][filas], tramo.sesion[filas], sesiones, tasa, h)

    ruta_predicciones = rutas.datos / "predicciones" / f"{identificador}.parquet"
    ruta_operaciones = rutas.datos / "operaciones" / f"{identificador}.parquet"
    hash_predicciones = escribir_parquet(
        pd.DataFrame(
            {
                "fila": filas,
                "timestamp": tramo.timestamp[filas],
                "sesion": tramo.sesion[filas],
                "minuto": tramo.minuto[filas],
                "etiqueta": y.cpu().numpy().astype(np.int8),
                "retorno": tramo.retornos[h][filas],
                "logit": logits.double().cpu().numpy(),
                "prediccion": prediccion,
            }
        ),
        ruta_predicciones,
    )
    hash_operaciones = escribir_parquet(
        pd.DataFrame(
            {
                "timestamp": tramo.timestamp[filas][prediccion],
                "sesion": tramo.sesion[filas][prediccion],
                "retorno_bruto": tramo.retornos[h][filas][prediccion],
                "retorno_neto": netos,
            }
        ),
        ruta_operaciones,
    )
    return {
        "id": identificador,
        **{k: fila[k] for k in ("version", "simbolo", "horizonte", "config", "semilla")},
        "umbral": umbral,
        "muestras": len(filas),
        "vp": c.vp,
        "vn": c.vn,
        "fp": c.fp,
        "fn": c.fn,
        "precision": c.precision,
        "recall": c.recall,
        "f1": c.f1,
        "accuracy": c.accuracy,
        "auc": calcular_auc(logits, y),
        "proporcion_positivos": proporcion_positivos(logits, umbral),
        "operaciones": estrategia.operaciones,
        "sharpe": estrategia.sharpe,
        "retorno_acumulado": estrategia.retorno_acumulado,
        "sharpe_cero": estrategia.sharpe_cero,
        "lambdas": fila["lambdas"],
        "archivo_predicciones": relativa(ruta_predicciones),
        "sha256_predicciones": hash_predicciones,
        "archivo_operaciones": relativa(ruta_operaciones),
        "sha256_operaciones": hash_operaciones,
    }


def campos_registro(m: dict) -> dict:
    return {
        "vp_prueba": m["vp"],
        "vn_prueba": m["vn"],
        "fp_prueba": m["fp"],
        "fn_prueba": m["fn"],
        "precision_prueba": m["precision"],
        "recall_prueba": m["recall"],
        "f1_prueba": m["f1"],
        "accuracy_prueba": m["accuracy"],
        "operaciones_simuladas": m["operaciones"],
        "sharpe_neto": m["sharpe"],
        "retorno_acumulado_neto": m["retorno_acumulado"],
        "archivo_retornos": m["archivo_operaciones"],
    }


def escribir_lock(ruta: Path, contenido: dict, nuevo: bool) -> None:
    """El primer escrito usa modo exclusivo, de modo que dos procesos no pueden crear el mismo LOCK."""
    texto = json.dumps(contenido, indent=2, ensure_ascii=False) + "\n"
    if nuevo:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, "x", encoding="utf-8", newline="\n") as archivo:
            archivo.write(texto)
        return
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(texto, encoding="utf-8", newline="\n")
    os.replace(temporal, ruta)


def huella_codigo() -> dict[str, str]:
    return {relativa(p): sha256(p) for p in sorted((RAIZ / "src/eval").glob("*.py"))}


def main(lista: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensayo-validacion", action="store_true", help="Corre todo sobre validación. Exige --salida.")
    parser.add_argument("--salida", type=Path)
    argumentos = parser.parse_args(lista)
    if argumentos.ensayo_validacion != (argumentos.salida is not None):
        parser.error("--ensayo-validacion y --salida van juntos")
    tramo = "validacion" if argumentos.ensayo_validacion else "prueba"
    rutas = RutasEvaluacion.bajo(argumentos.salida) if argumentos.salida else RutasEvaluacion()

    if rutas.lock.exists():
        print(f"Existe {rutas.lock}. La evaluación ya empezó una vez y no se repite.")
        return 1
    entrenamiento = Rutas()
    corridas, finales = comprobar_precondiciones(entrenamiento)
    verificar_insumos()
    verificar_hashes_tramo(tramo)
    dtb3 = cargar_dtb3()
    en = dispositivo()
    tramos = {s: cargar_tramo(tramo, s, en) for s in SIMBOLOS}
    sesiones = {s: np.unique(t.sesion) for s, t in tramos.items()}
    tasas = {s: tasa_libre_diaria(sesiones[s], dtb3) for s in SIMBOLOS}
    print(f"Precondiciones y comprobaciones F10 superadas en {tramo}. Se crea {rutas.lock}.")

    lock = {
        "inicio": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tramo": tramo,
        "commit": commit_actual(),
        "codigo_eval": huella_codigo(),
        "dtb3": pd.read_csv(RAIZ / "data/fred/manifest.csv").iloc[0].to_dict(),
        "modelos": len(finales),
        "estado": "en_curso",
    }
    escribir_lock(rutas.lock, lock, nuevo=True)

    configuraciones = cargar_configuraciones(entrenamiento.configs)
    filas = []
    for i, corrida in enumerate(finales, 1):
        fila = corridas.loc[corrida.identificador]
        determinismo.fijar_determinismo(corrida.semilla)
        modelo = cargar_modelo(fila, configuraciones, en)
        s = corrida.simbolo
        filas.append(evaluar_modelo(corrida.identificador, fila, modelo, tramos[s], sesiones[s], tasas[s], rutas))
        print(f"{i}/{len(finales)} {corrida.identificador}", flush=True)

    metricas = pd.DataFrame(filas)
    rutas.resultados.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(rutas.metricas, index=False, lineterminator="\n")
    if not argumentos.ensayo_validacion:
        for m in filas:
            registro.completar_prueba(entrenamiento.registro, m["id"], campos_registro(m))
        registro.exportar_csv(entrenamiento.registro, entrenamiento.resultados)
    escribir_lock(
        rutas.lock,
        {**lock, "estado": "completa", "fin": datetime.now().astimezone().isoformat(timespec="seconds"), "metricas_sha256": sha256(rutas.metricas)},
        nuevo=False,
    )

    from src.eval.analisis import analizar

    analizar(rutas)
    return 0


if __name__ == "__main__":
    sys.exit(main())
