"""Registro de experimentos (instrumento 2) en SQLite, una fila por corrida.

Los campos de prueba quedan vacíos. Solo los llena la iteración 9 para los modelos seleccionados.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

CLAVE = ("id", "version", "simbolo", "horizonte", "config", "semilla")
CAMPOS_ENTRENAMIENTO = (
    "hash_conjunto",
    "proporciones_particion",
    "costo",
    "proporcion_1_entrenamiento",
    "proporcion_1_validacion",
    "proporcion_1_prueba",
    "normalizacion",
    "commit_hash",
    "python",
    "pytorch",
    "arch",
    "cuda",
    "gpu",
    "garch",
    "longitud_secuencia",
    "capas",
    "cabezas",
    "dimension",
    "dropout",
    "tasa",
    "lote",
    "optimizador",
    "weight_decay",
    "perdida",
    "epocas_maximas",
    "paciencia",
    "umbral",
    "numero_parametros",
    "epocas_corridas",
    "epoca_elegida",
    "duracion_s",
    "archivo_pesos",
    "hash_pesos",
    "vp_validacion",
    "vn_validacion",
    "fp_validacion",
    "fn_validacion",
    "precision_validacion",
    "recall_validacion",
    "f1_validacion",
    "accuracy_validacion",
    "proporcion_positivos_validacion",
    "perdida_validacion",
    "auc_validacion",
    "epoca_trivial",
    "lambdas",
    "tiempo_entrenamiento_epoca_s",
    "tiempo_inferencia_barra_ms",
    "memoria_gpu_asignada_mb",
    "memoria_gpu_reservada_mb",
)
SOLO_VERSION_3 = ("lambdas",)
CAMPOS_PRUEBA = (
    "vp_prueba",
    "vn_prueba",
    "fp_prueba",
    "fn_prueba",
    "precision_prueba",
    "recall_prueba",
    "f1_prueba",
    "accuracy_prueba",
    "operaciones_simuladas",
    "sharpe_neto",
    "retorno_acumulado_neto",
    "archivo_retornos",
)
CAMPOS_EPOCA = (
    "epoca",
    "perdida_entrenamiento",
    "perdida_validacion",
    "auc_validacion",
    "f1_validacion",
    "proporcion_positivos_validacion",
    "duracion_entrenamiento_s",
    "duracion_validacion_s",
)


def abrir(ruta: Path) -> sqlite3.Connection:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    conexion = sqlite3.connect(ruta)
    conexion.row_factory = sqlite3.Row
    columnas = ", ".join((*CLAVE[1:], "fecha_hora", "estado", *CAMPOS_ENTRENAMIENTO, *CAMPOS_PRUEBA))
    conexion.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS corridas (id TEXT PRIMARY KEY, {columnas});
        CREATE TABLE IF NOT EXISTS epocas (id TEXT, {", ".join(CAMPOS_EPOCA)}, PRIMARY KEY (id, epoca));
        """
    )
    return conexion


def marcar_en_curso(ruta: Path, clave: dict, fecha_hora: str) -> None:
    """Una corrida cortada conserva su fecha de inicio."""
    columnas = (*clave, "fecha_hora", "estado")
    marcas = ", ".join("?" for _ in columnas)
    with closing(abrir(ruta)) as conexion, conexion:
        conexion.execute(
            f"INSERT OR IGNORE INTO corridas ({', '.join(columnas)}) VALUES ({marcas})",
            (*clave.values(), fecha_hora, "en_curso"),
        )


def completar(ruta: Path, identificador: str, campos: dict, epocas: list[dict]) -> None:
    faltan = [c for c in CAMPOS_ENTRENAMIENTO if campos.get(c) is None and c not in SOLO_VERSION_3]
    ajenos = sorted(set(campos) - set(CAMPOS_ENTRENAMIENTO))
    if faltan or ajenos:
        raise ValueError(f"{identificador}: faltan {faltan} y sobran {ajenos}")
    asignaciones = ", ".join(f"{c} = ?" for c in CAMPOS_ENTRENAMIENTO)
    marcas = ", ".join("?" for _ in range(len(CAMPOS_EPOCA) + 1))
    with closing(abrir(ruta)) as conexion, conexion:
        conexion.execute(
            f"UPDATE corridas SET estado = 'completa', {asignaciones} WHERE id = ?",
            (*(campos.get(c) for c in CAMPOS_ENTRENAMIENTO), identificador),
        )
        conexion.executemany(
            f"INSERT OR REPLACE INTO epocas (id, {', '.join(CAMPOS_EPOCA)}) VALUES ({marcas})",
            [(identificador, *(e[c] for c in CAMPOS_EPOCA)) for e in epocas],
        )


def completar_prueba(ruta: Path, identificador: str, campos: dict) -> None:
    """Iteración 9. Solo una corrida completa con los campos de prueba vacíos, y nunca dos veces."""
    if set(campos) != set(CAMPOS_PRUEBA):
        raise ValueError(f"{identificador}: se esperaban exactamente {CAMPOS_PRUEBA}")
    fila = leer(ruta, identificador)
    if fila is None or fila["estado"] != "completa":
        raise ValueError(f"{identificador}: la corrida no está completa")
    if any(fila[c] is not None for c in CAMPOS_PRUEBA):
        raise ValueError(f"{identificador}: los campos de prueba ya están llenos")
    asignaciones = ", ".join(f"{c} = ?" for c in CAMPOS_PRUEBA)
    with closing(abrir(ruta)) as conexion, conexion:
        conexion.execute(f"UPDATE corridas SET {asignaciones} WHERE id = ?", (*(campos[c] for c in CAMPOS_PRUEBA), identificador))


def leer(ruta: Path, identificador: str) -> dict | None:
    with closing(abrir(ruta)) as conexion:
        fila = conexion.execute("SELECT * FROM corridas WHERE id = ?", (identificador,)).fetchone()
    return dict(fila) if fila else None


def esta_completa(ruta: Path, identificador: str) -> bool:
    fila = leer(ruta, identificador)
    return fila is not None and fila["estado"] == "completa"


def completas_con_semilla(ruta: Path, semilla: int) -> list[dict]:
    with closing(abrir(ruta)) as conexion:
        filas = conexion.execute("SELECT * FROM corridas WHERE estado = 'completa' AND semilla = ?", (semilla,)).fetchall()
    return [dict(f) for f in filas]


def exportar_csv(ruta: Path, carpeta: Path) -> None:
    """El SQLite no se versiona. Estos CSV son la copia versionada del registro."""
    carpeta.mkdir(parents=True, exist_ok=True)
    with closing(abrir(ruta)) as conexion:
        for tabla, orden in (("corridas", "id"), ("epocas", "id, epoca")):
            filas = pd.read_sql(f"SELECT * FROM {tabla} ORDER BY {orden}", conexion)
            filas.to_csv(carpeta / f"registro_{tabla}.csv", index=False, lineterminator="\n")
