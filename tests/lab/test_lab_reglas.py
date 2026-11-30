"""Reglas de ascenso del preregistro y reanudación desde checkpoint (pruebas pedidas por la auditoría, B9)."""

import math
import time

import numpy as np
import pandas as pd
import torch

from src.lab import bucle
from src.lab.datos import DatosAccion
from src.lab.modelo import ModeloLab
from src.lab.posiciones import PISO_DESVIACION, ronda1
from src.lab.variante import REFERENCIA
from src.models.arquitectura import Configuracion
from src.train.bucle import hash_pesos
from src.train.configs import Hiperparametros
from src.train.determinismo import fijar_determinismo


def fila(variante, version, semilla, auc, perdida, equipo, compite=1):
    return {"variante": variante, "version": version, "simbolo": "META", "horizonte": 20, "semilla": semilla,
            "max_epocas": 8, "paciencia": 3, "equipo": equipo, "compite": compite, "auc_va": auc, "perdida_va": perdida,
            "auc_vb": auc, "perdida_vb": perdida, "f1_va": 0.5, "proporcion_positivos_va": 0.5, "epoca_elegida": 3,
            "tiempo_entrenamiento_epoca_s": 1.0, "numero_parametros": 10}


def tabla_sintetica(desviacion_ref: float) -> pd.DataFrame:
    base = 0.55
    filas = [fila("ref", 1, 0, base - desviacion_ref / math.sqrt(2), 0.6750, 0),
             fila("ref", 1, 1, base + desviacion_ref / math.sqrt(2), 0.6750, 0)]
    # equipo 1: seis variantes que cumplen, con Δ AUC distintos, y una que empeora la pérdida
    for i, delta in enumerate([0.010, 0.009, 0.008, 0.007, 0.006]):
        filas += [fila(f"e1_v{i}", 1, s, base + delta, 0.6740, 1) for s in (0, 1)]
    filas += [fila("e1_perdida", 1, s, base + 0.02, 0.6760, 1) for s in (0, 1)]
    filas += [fila("e3_bajo", 3, s, base + 0.0001, 0.6749, 3) for s in (0, 1)]
    filas += [fila("e3_fuera", 3, s, base + 0.02, 0.6740, 3, compite=0) for s in (0, 1)]
    return pd.DataFrame(filas)


def test_umbral_y_maximo_por_equipo():
    tabla, umbral, _ = ronda1(tabla_sintetica(0.002))
    assert umbral == np.float64(2) * pd.Series([0.55 - 0.002 / math.sqrt(2), 0.55 + 0.002 / math.sqrt(2)]).std(ddof=1)
    t = tabla.set_index("variante")
    assert t.loc[[f"e1_v{i}" for i in range(5)], "asciende_regla"].all()
    assert t.loc[[f"e1_v{i}" for i in range(4)], "asciende"].all()  # máximo 4, los de mayor Δ AUC
    assert not t.loc["e1_v4", "asciende"]
    assert not t.loc["e1_perdida", "asciende_regla"]  # Δ pérdida > 0
    assert not t.loc["e3_bajo", "asciende_regla"]  # Δ AUC bajo el umbral
    assert not t.loc["e3_fuera", "asciende_regla"]  # no compite


def test_piso_de_la_desviacion():
    _, umbral, _ = ronda1(tabla_sintetica(1e-6))
    assert umbral == 2 * PISO_DESVIACION


def datos_sinteticos(n: int = 600, longitud: int = 8) -> DatosAccion:
    generador = torch.Generator().manual_seed(7)
    x = torch.randn(n, 4, generator=generador)
    g = torch.randn(n, generator=generador)
    y = (x[:, 0] + 0.5 * torch.randn(n, generator=generador) > 0).float()
    filas = {("entrenamiento", 20): torch.arange(longitud - 1, 400), ("va", 20): torch.arange(400, 500),
             ("vb", 20): torch.arange(500, n)}
    return DatosAccion("SINT", longitud, x, g, {20: y}, filas)


HP = Hiperparametros(capas=1, cabezas=2, dimension=8, tasa=1e-3, lote=64, dropout=0.1)


def entrenar(datos, ruta, max_epocas, version=3):
    fijar_determinismo(0)
    modelo = ModeloLab(version, Configuracion(HP.capas, HP.cabezas, HP.dimension, HP.dropout), datos.longitud, 4)
    return bucle.entrenar(modelo, HP, REFERENCIA, datos, 20, 0, ruta, "firma", max_epocas, 99,
                          time.monotonic() + 600, lambda _: None)


def test_reanudar_da_el_mismo_resultado(tmp_path):
    datos = datos_sinteticos()
    seguido = entrenar(datos, tmp_path / "seguido.pt", 3)
    entrenar(datos, tmp_path / "cortado.pt", 1)
    reanudado = entrenar(datos, tmp_path / "cortado.pt", 3)
    assert reanudado.epoca == seguido.epoca == 3
    assert hash_pesos(reanudado.mejores_pesos) == hash_pesos(seguido.mejores_pesos)
    assert [e["perdida_va"] for e in reanudado.historial] == [e["perdida_va"] for e in seguido.historial]


def test_vb_no_interviene_en_el_entrenamiento(tmp_path):
    """Cambiar las etiquetas de V-b no cambia ni la época elegida ni los pesos."""
    datos = datos_sinteticos()
    otro = DatosAccion(datos.simbolo, datos.longitud, datos.x, datos.g, {20: datos.etiquetas[20].clone()}, datos.filas)
    otro.etiquetas[20][500:] = 1 - otro.etiquetas[20][500:]
    a = entrenar(datos, tmp_path / "a.pt", 3)
    b = entrenar(otro, tmp_path / "b.pt", 3)
    assert a.mejor_epoca == b.mejor_epoca
    assert hash_pesos(a.mejores_pesos) == hash_pesos(b.mejores_pesos)
