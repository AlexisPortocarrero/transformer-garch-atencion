"""Cola y registro del laboratorio. Un solo ejecutor usa la GPU, en llamadas con límite de tiempo.

Uso:
  python -m src.lab.cola encolar --ronda r1 --variantes ref,e1_x --versiones 1 --simbolos META --h 20 --semillas 0,1 --max-epocas 8 --paciencia 3
  python -m src.lab.cola ejecutar --limite 500     # sale con 0 si la cola quedó vacía, 3 si falta
  python -m src.lab.cola estado
  python -m src.lab.cola exportar

Una corrida cortada por el límite sigue desde su checkpoint en la llamada siguiente. El identificador
no depende de la ronda, así que una corrida igual pedida por dos rondas se entrena una sola vez.
"""

import argparse
import json
import sqlite3
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from src.train import determinismo  # antes de la primera llamada a CUDA

import pandas as pd
import torch

from src.eda.datos import RAIZ, verificar_hashes
from src.lab import bucle
from src.lab.datos import a_dispositivo, calcular_entradas, cargar_tabla
from src.lab.modelo import ModeloLab
from src.lab.variante import Variante, buscar
from src.models.arquitectura import contar_parametros
from src.train.bucle import hash_pesos
from src.train.configs import Hiperparametros, cargar_configuraciones

REGISTRO = RAIZ / "results/lab/registro.sqlite"
RESULTADOS = RAIZ / "results/lab"
CHECKPOINTS = RAIZ / "data/lab/checkpoints"
LOGS = RAIZ / "data/lab/logs"
SALIDA_PENDIENTE = 3

ESQUEMA = """
CREATE TABLE IF NOT EXISTS cola (
  id TEXT PRIMARY KEY, ronda TEXT, variante TEXT, version INTEGER, simbolo TEXT, horizonte INTEGER,
  semilla INTEGER, max_epocas INTEGER, paciencia INTEGER, prioridad INTEGER, estado TEXT, error TEXT,
  creada TEXT
);
CREATE TABLE IF NOT EXISTS corridas (
  id TEXT PRIMARY KEY, ronda TEXT, variante TEXT, equipo INTEGER, compite INTEGER, version INTEGER,
  simbolo TEXT, horizonte INTEGER, semilla INTEGER, max_epocas INTEGER, paciencia INTEGER,
  firma TEXT, commit_hash TEXT, gpu TEXT, fecha_hora TEXT,
  longitud INTEGER, entradas INTEGER, capas INTEGER, cabezas INTEGER, dimension INTEGER, tasa REAL,
  lote INTEGER, dropout REAL, numero_parametros INTEGER, umbral REAL,
  epocas_corridas INTEGER, epoca_elegida INTEGER, muestras_entrenamiento INTEGER,
  perdida_va REAL, auc_va REAL, f1_va REAL, proporcion_positivos_va REAL, proporcion_1_va REAL,
  perdida_vb REAL, auc_vb REAL, f1_vb REAL, proporcion_positivos_vb REAL, proporcion_1_vb REAL,
  vp_va INTEGER, vn_va INTEGER, fp_va INTEGER, fn_va INTEGER,
  vp_vb INTEGER, vn_vb INTEGER, fp_vb INTEGER, fn_vb INTEGER,
  tiempo_entrenamiento_epoca_s REAL, tiempo_inferencia_ms REAL, duracion_s REAL, hash_pesos TEXT,
  parametros_volatilidad TEXT, detalles TEXT
);
CREATE TABLE IF NOT EXISTS epocas (
  id TEXT, epoca INTEGER, perdida_entrenamiento REAL, perdida_va REAL, auc_va REAL, f1_va REAL,
  proporcion_positivos_va REAL, duracion_entrenamiento_s REAL, duracion_validacion_s REAL,
  PRIMARY KEY (id, epoca)
);
"""


def abrir(ruta: Path = REGISTRO) -> sqlite3.Connection:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    conexion = sqlite3.connect(ruta, timeout=60)
    conexion.row_factory = sqlite3.Row
    conexion.executescript(ESQUEMA)
    return conexion


def identificador(variante: str, version: int, simbolo: str, h: int, semilla: int, max_epocas: int, paciencia: int) -> str:
    return f"{variante}__v{version}_{simbolo}_h{h}_s{semilla}_e{max_epocas}_p{paciencia}"


def encolar(ronda: str, variantes: list[str], versiones: list[int], simbolos: list[str], horizontes: list[int],
            semillas: list[int], max_epocas: int, paciencia: int, prioridad: int = 0, ruta: Path = REGISTRO) -> int:
    nuevas = 0
    with abrir(ruta) as c:
        for nombre in variantes:
            v = buscar(nombre)
            for version in versiones:
                if not v.admite(version):
                    continue
                pac = v.paciencia or paciencia
                for s in simbolos:
                    for h in horizontes:
                        for semilla in semillas:
                            clave = identificador(nombre, version, s, h, semilla, max_epocas, pac)
                            cursor = c.execute(
                                "INSERT OR IGNORE INTO cola VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (clave, ronda, nombre, version, s, h, semilla, max_epocas, pac, prioridad,
                                 "pendiente", None, datetime.now().isoformat(timespec="seconds")),
                            )
                            nuevas += cursor.rowcount
    return nuevas


def hiperparametros(simbolo: str, h: int, variante: Variante) -> Hiperparametros:
    """Configuración de V1 en la primera iteración para la acción y el horizonte, con los cambios de la variante."""
    seleccion = pd.read_csv(RAIZ / "results/train/seleccion.csv")
    fila = seleccion[(seleccion.alcance == "version_accion_horizonte") & (seleccion.version == 1)
                     & (seleccion.simbolo == simbolo) & (seleccion.horizonte == h)]
    base = cargar_configuraciones(RAIZ / "results/train/configs.json")[int(fila.config.iloc[0])]
    cambios = {k: getattr(variante, k) for k in ("capas", "cabezas", "dimension", "tasa", "lote", "dropout")
               if getattr(variante, k) is not None}
    hp = replace(base, **cambios)
    if hp.dimension % hp.cabezas:
        raise ValueError(f"{variante.nombre}: dimensión {hp.dimension} no divisible entre {hp.cabezas} cabezas")
    return hp


def commit_actual() -> str:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()

    return git("rev-parse", "HEAD") + ("+cambios" if git("status", "--porcelain", "--", "src") else "")


def siguiente(c: sqlite3.Connection):
    return c.execute(
        "SELECT * FROM cola WHERE estado IN ('en_curso','pendiente') "
        "ORDER BY estado = 'pendiente', prioridad, simbolo, variante, id LIMIT 1"
    ).fetchone()


class Cache:
    """Tabla y datos en GPU de la última acción, para no recargar entre corridas."""

    def __init__(self, dispositivo: torch.device):
        self.dispositivo = dispositivo
        self.simbolo = None
        self.tabla = None
        self.datos: dict = {}

    def obtener(self, simbolo: str, variante: Variante):
        if simbolo != self.simbolo:
            self.simbolo, self.tabla, self.datos = simbolo, cargar_tabla(simbolo), {}
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        clave = (Variante.firma(replace(Variante("x", 0), entradas=variante.entradas)), variante.longitud)
        if clave not in self.datos:
            entradas = calcular_entradas(self.tabla, variante.entradas)
            self.datos[clave] = a_dispositivo(simbolo, self.tabla, entradas, variante.longitud, self.dispositivo)
        return recortar_entrenamiento(self.datos[clave], variante)


def recortar_entrenamiento(datos, variante: Variante):
    """Diagnósticos del equipo 0. Solo tocan filas o etiquetas de entrenamiento, nunca V-a ni V-b."""
    if variante.fraccion_entrenamiento == 1.0 and variante.muestras_entrenamiento is None and not variante.barajar_etiquetas:
        return datos
    filas, etiquetas = dict(datos.filas), dict(datos.etiquetas)
    for (tramo, h), f in datos.filas.items():
        if tramo != "entrenamiento":
            continue
        if variante.fraccion_entrenamiento < 1.0:
            f = f[len(f) - int(round(len(f) * variante.fraccion_entrenamiento)):]
        if variante.muestras_entrenamiento is not None:
            f = f[: variante.muestras_entrenamiento]
        filas[(tramo, h)] = f
        if variante.barajar_etiquetas:
            y = etiquetas[h].clone()
            orden = torch.randperm(len(f), generator=torch.Generator().manual_seed(12345)).to(f.device)
            y[f] = y[f[orden]]
            etiquetas[h] = y
    return replace(datos, filas=filas, etiquetas=etiquetas)


def valores_volatilidad(pesos: dict, variante: Variante) -> str:
    salida = {}
    for nombre, tensor in pesos.items():
        if any(nombre.endswith(n) or f".{n}." in f".{nombre}." for n in variante.nombres_volatilidad):
            salida[nombre] = [round(float(x), 6) for x in tensor.flatten()[:64]]
    return json.dumps(salida)


def correr(fila, cache: Cache, fin: float, commit: str, gpu: str, c: sqlite3.Connection) -> bool:
    """Devuelve True si la corrida terminó."""
    variante = buscar(fila["variante"])
    firma = variante.firma()
    hp = hiperparametros(fila["simbolo"], fila["horizonte"], variante)
    datos = cache.obtener(fila["simbolo"], variante)
    carpeta = CHECKPOINTS / fila["id"]
    carpeta.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    archivo_log = LOGS / f"{fila['id']}.txt"

    def log(texto: str) -> None:
        with archivo_log.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {texto}\n")

    c.execute("UPDATE cola SET estado='en_curso' WHERE id=?", (fila["id"],))
    c.commit()
    log(f"Inicio {fila['id']} con {hp}, firma {firma}")
    determinismo.fijar_determinismo(fila["semilla"])
    modelo = ModeloLab(fila["version"], hp.arquitectura(), variante.longitud, datos.entradas, variante.atencion)
    modelo = modelo.to(datos.x.device)
    estado = bucle.entrenar(modelo, hp, variante, datos, fila["horizonte"], fila["semilla"], carpeta / "ultimo.pt",
                            firma, fila["max_epocas"], fila["paciencia"], fin, log)
    if not estado.terminado:
        log("Pausa por límite de tiempo")
        return False

    modelo.load_state_dict(estado.mejores_pesos)
    vb = bucle.evaluar_tramo(modelo, datos, "vb", fila["horizonte"], estado.umbral, hp)
    va = estado.mejor_va
    latencia = bucle.medir_inferencia_ms(modelo, datos, fila["horizonte"])
    torch.save(estado.mejores_pesos, carpeta / "mejor.pt")
    duraciones = [e["duracion_entrenamiento_s"] for e in estado.historial]
    registro = {
        "id": fila["id"], "ronda": fila["ronda"], "variante": variante.nombre, "equipo": variante.equipo,
        "compite": int(variante.compite), "version": fila["version"], "simbolo": fila["simbolo"],
        "horizonte": fila["horizonte"], "semilla": fila["semilla"], "max_epocas": fila["max_epocas"],
        "paciencia": fila["paciencia"], "firma": firma, "commit_hash": commit, "gpu": gpu,
        "fecha_hora": datetime.now().astimezone().isoformat(timespec="seconds"),
        "longitud": variante.longitud, "entradas": datos.entradas, **{k: getattr(hp, k) for k in
        ("capas", "cabezas", "dimension", "tasa", "lote", "dropout")},
        "numero_parametros": contar_parametros(modelo), "umbral": estado.umbral,
        "epocas_corridas": len(estado.historial), "epoca_elegida": estado.mejor_epoca,
        "muestras_entrenamiento": len(datos.filas[("entrenamiento", fila["horizonte"])]),
        **{f"{k}_{t}": m[k] for t, m in (("va", va), ("vb", vb)) for k in
           ("perdida", "auc", "f1", "proporcion_positivos", "proporcion_1", "vp", "vn", "fp", "fn")},
        "tiempo_entrenamiento_epoca_s": sum(duraciones) / len(duraciones), "tiempo_inferencia_ms": latencia,
        "duracion_s": sum(duraciones) + sum(e["duracion_validacion_s"] for e in estado.historial),
        "hash_pesos": hash_pesos(estado.mejores_pesos),
        "parametros_volatilidad": valores_volatilidad(estado.mejores_pesos, variante),
        "detalles": json.dumps({k: v for k, v in asdict(variante).items() if not callable(v)}, default=str),
    }
    columnas = ",".join(registro)
    c.execute(f"INSERT OR REPLACE INTO corridas ({columnas}) VALUES ({','.join('?' * len(registro))})",
              tuple(registro.values()))
    c.execute("DELETE FROM epocas WHERE id=?", (fila["id"],))
    c.executemany("INSERT INTO epocas VALUES (?,?,?,?,?,?,?,?,?)",
                  [(fila["id"], e["epoca"], e["perdida_entrenamiento"], e["perdida_va"], e["auc_va"], e["f1_va"],
                    e["proporcion_positivos_va"], e["duracion_entrenamiento_s"], e["duracion_validacion_s"])
                   for e in estado.historial])
    c.execute("UPDATE cola SET estado='completa', error=NULL WHERE id=?", (fila["id"],))
    c.commit()
    (carpeta / "ultimo.pt").unlink(missing_ok=True)
    log(f"Fin. Época {estado.mejor_epoca}. V-a AUC {va['auc']:.4f} pérdida {va['perdida']:.5f}. "
        f"V-b AUC {vb['auc']:.4f} pérdida {vb['perdida']:.5f}")
    return True


def ejecutar(limite_s: float, ruta: Path = REGISTRO) -> int:
    fin = time.monotonic() + limite_s
    verificar_hashes()
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    commit = commit_actual()
    cache = Cache(dispositivo)
    hechas = 0
    with abrir(ruta) as c:
        while True:
            fila = siguiente(c)
            if fila is None:
                print(f"Cola vacía. {hechas} corridas terminadas en esta llamada.")
                return 0
            if time.monotonic() > fin:
                print(f"Límite de tiempo. {hechas} corridas terminadas en esta llamada.")
                return SALIDA_PENDIENTE
            try:
                if correr(fila, cache, fin, commit, gpu, c):
                    hechas += 1
                    print(f"ok {fila['id']}", flush=True)
                else:
                    print(f"pausa {fila['id']}", flush=True)
                    return SALIDA_PENDIENTE
            except Exception as error:  # una corrida rota no detiene la cola
                c.execute("UPDATE cola SET estado='fallida', error=? WHERE id=?",
                          (f"{error!r}\n{traceback.format_exc()[-1500:]}", fila["id"]))
                c.commit()
                print(f"FALLA {fila['id']}: {error!r}", flush=True)


def estado(ruta: Path = REGISTRO) -> None:
    with abrir(ruta) as c:
        for fila in c.execute("SELECT ronda, estado, COUNT(*) n FROM cola GROUP BY ronda, estado ORDER BY ronda"):
            print(dict(fila))
        for fila in c.execute("SELECT id, error FROM cola WHERE estado='fallida'"):
            print("fallida", fila["id"], (fila["error"] or "").splitlines()[0])


def exportar(ruta: Path = REGISTRO, carpeta: Path = RESULTADOS) -> None:
    with abrir(ruta) as c:
        for tabla in ("corridas", "epocas", "cola"):
            pd.read_sql(f"SELECT * FROM {tabla}", c).to_csv(carpeta / f"registro_{tabla}.csv", index=False, lineterminator="\n")


def lista(texto: str, tipo=str) -> list:
    return [tipo(x) for x in texto.split(",") if x]


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="orden", required=True)
    e = sub.add_parser("encolar")
    e.add_argument("--ronda", required=True)
    e.add_argument("--variantes", required=True)
    e.add_argument("--versiones", default="1")
    e.add_argument("--simbolos", default="META")
    e.add_argument("--h", default="20")
    e.add_argument("--semillas", default="0,1")
    e.add_argument("--max-epocas", type=int, default=8)
    e.add_argument("--paciencia", type=int, default=3)
    e.add_argument("--prioridad", type=int, default=0)
    x = sub.add_parser("ejecutar")
    x.add_argument("--limite", type=float, default=500)
    sub.add_parser("estado")
    sub.add_parser("exportar")
    a = parser.parse_args(argumentos)
    if a.orden == "encolar":
        n = encolar(a.ronda, lista(a.variantes), lista(a.versiones, int), lista(a.simbolos), lista(a.h, int),
                    lista(a.semillas, int), a.max_epocas, a.paciencia, a.prioridad)
        print(f"{n} corridas nuevas en la cola")
        return 0
    if a.orden == "ejecutar":
        codigo = ejecutar(a.limite)
        exportar()
        return codigo
    if a.orden == "estado":
        estado()
        return 0
    exportar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
