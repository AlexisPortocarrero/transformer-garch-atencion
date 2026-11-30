"""Pruebas de la iteración 9 con ejemplos hechos a mano. Ninguna abre el conjunto de prueba."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.train import determinismo  # noqa: F401, antes de la primera llamada a CUDA

import torch

from src.eda.datos import RAIZ
from src.eval import evaluar
from src.eval.analisis import decidir, fila_trivial, superiores
from src.eval.datos import cargar_tramo, comprobar_orden_y_contiguidad
from src.eval.evaluar import auditoria_sin_hallazgos_graves, escribir_lock
from src.eval.hipotesis import holm, probar, significativa
from src.eval.indicadores import simular, tasa_libre_diaria
from src.train import registro
from src.train.bucle import Confusion, calcular_confusion


# Indicadores predictivos


def test_f1_precision_recall_y_accuracy_a_mano():
    c = Confusion(vp=3, vn=4, fp=1, fn=2)
    assert c.precision == pytest.approx(3 / 4)
    assert c.recall == pytest.approx(3 / 5)
    assert c.f1 == pytest.approx(2 * (3 / 4) * (3 / 5) / (3 / 4 + 3 / 5))
    assert c.f1 == pytest.approx(6 / 9)
    assert c.accuracy == pytest.approx(7 / 10)


def test_confusion_con_umbral_pi_train_a_mano():
    probabilidades = torch.tensor([0.9, 0.45, 0.41, 0.39, 0.2, 0.6])
    logits = torch.log(probabilidades / (1 - probabilidades))
    y = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    # con umbral 0,4 son positivas 0,9, 0,45, 0,41 y 0,6
    assert calcular_confusion(logits, y, 0.4) == Confusion(vp=2, vn=1, fp=2, fn=1)


def test_f1_es_cero_sin_positivos_predichos_y_no_nan():
    c = Confusion(vp=0, vn=5, fp=0, fn=3)
    assert (c.precision, c.recall, c.f1) == (0.0, 0.0, 0.0)


# Estrategia y Sharpe


def test_sharpe_y_retorno_acumulado_a_mano():
    # tres sesiones, h = 2, costo 0,0005 por operación
    prediccion = np.array([True, True, False, True])
    retorno = np.array([0.003, 0.001, 0.009, -0.001])
    sesion = np.array(["s1", "s1", "s2", "s2"])
    sesiones = np.array(["s1", "s2", "s3"])
    tasa = np.array([0.0001, 0.0001, 0.0001])
    resultado, netos = simular(prediccion, retorno, sesion, sesiones, tasa, horizonte=2)

    np.testing.assert_allclose(netos, [0.0025, 0.0005, -0.0015])
    # por sesión, suma de netos entre h: 0,0015, -0,00075 y 0. En exceso de 0,0001: 0,0014, -0,00085, -0,0001
    media = (0.0014 - 0.00085 - 0.0001) / 3
    varianza = ((0.0014 - media) ** 2 + (-0.00085 - media) ** 2 + (-0.0001 - media) ** 2) / 2
    assert media == pytest.approx(0.00015)
    assert varianza == pytest.approx(1.3125e-6)
    assert resultado.sharpe == pytest.approx(0.00015 / math.sqrt(1.3125e-6) * math.sqrt(252))
    assert resultado.retorno_acumulado == pytest.approx(0.0015)
    assert resultado.operaciones == 3
    assert resultado.sharpe_cero == ""


def test_sin_operaciones_el_sharpe_vale_cero_y_se_marca():
    resultado, netos = simular(
        np.zeros(3, dtype=bool), np.array([0.01, 0.02, 0.03]), np.array(["s1", "s1", "s2"]), np.array(["s1", "s2"]), np.array([1e-4, 2e-4]), 10
    )
    assert (resultado.sharpe, resultado.retorno_acumulado, resultado.operaciones, resultado.sharpe_cero) == (0.0, 0.0, 0, "sin operaciones")
    assert len(netos) == 0


def test_desviacion_cero_da_sharpe_cero_y_no_infinito():
    resultado, _ = simular(
        np.array([True, True]), np.array([0.0015, 0.0015]), np.array(["s1", "s2"]), np.array(["s1", "s2"]), np.zeros(2), 10
    )
    assert resultado.sharpe == 0.0
    assert resultado.sharpe_cero == "desviación 0"
    assert resultado.retorno_acumulado == pytest.approx(0.002)


def test_tasa_libre_usa_el_ultimo_valor_publicado():
    dtb3 = pd.DataFrame({"fecha": pd.to_datetime(["2026-05-01", "2026-05-04"]), "DTB3": [3.6, 3.8]})
    tasa = tasa_libre_diaria(np.array(["2026-05-01", "2026-05-02", "2026-05-04", "2026-05-05"]), dtb3)
    np.testing.assert_allclose(tasa, np.array([3.6, 3.6, 3.8, 3.8]) / 100 / 252)


def test_tasa_libre_falla_antes_del_primer_dato():
    dtb3 = pd.DataFrame({"fecha": pd.to_datetime(["2026-05-04"]), "DTB3": [3.8]})
    with pytest.raises(ValueError, match="DTB3"):
        tasa_libre_diaria(np.array(["2026-05-01"]), dtb3)


# Wilcoxon y Holm


def test_wilcoxon_exacto_a_mano_con_cinco_diferencias_positivas():
    # W+ = 15 es el máximo, solo 1 de los 2^5 signos lo alcanza
    r = probar(np.array([1.0, 2, 3, 4, 5]), np.zeros(5))
    assert (r.n, r.n_efectivo, r.estadistico, r.metodo) == (5, 5, 15.0, "exacto")
    assert r.p == pytest.approx(1 / 32)


def test_wilcoxon_exacto_a_mano_con_una_diferencia_negativa():
    # diferencias 1, -2, 3, 4, 5: W+ = 13. W+ ≥ 13 si los rangos negativos suman ≤ 2: {}, {1}, {2}
    r = probar(np.array([1.0, -2, 3, 4, 5]), np.zeros(5))
    assert r.estadistico == 13.0
    assert r.p == pytest.approx(3 / 32)


def test_wilcoxon_con_quince_pares_positivos():
    r = probar(np.arange(1.0, 16.0), np.zeros(15))
    assert r.p == pytest.approx(1 / 2**15)
    assert r.metodo == "exacto"


def test_wilcoxon_descarta_ceros_y_registra_el_metodo_normal():
    propuesta = np.concatenate([[0.0], np.arange(1.0, 15.0)])
    r = probar(propuesta, np.zeros(15))
    assert (r.n, r.n_efectivo) == (15, 14)
    assert r.metodo == "normal con corrección de continuidad"


def test_wilcoxon_sin_diferencias_da_p_uno():
    r = probar(np.ones(15), np.ones(15))
    assert (r.n_efectivo, r.p) == (0, 1.0)


def test_holm_a_mano():
    assert holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    # 0,02 · 2 = 0,04 y 0,03 · 1 = 0,03, que sube a 0,04 por monotonía
    assert holm([0.03, 0.02]) == pytest.approx([0.04, 0.04])
    assert holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])


def test_significativa_exige_las_dos_lineas_base():
    assert significativa([0.02, 0.04])
    assert not significativa([0.001, 0.05])


def test_hipotesis_aceptada_solo_con_los_tres_horizontes_y_general_con_f1_y_sharpe():
    filas = []
    for indicador in ("f1", "precision", "recall", "accuracy", "sharpe", "retorno_acumulado"):
        for h in (10, 20, 30):
            filas.append({"indicador": indicador, "horizonte": h, "significativa": indicador in ("f1", "sharpe") or h != 30})
    tabla = decidir(pd.DataFrame(filas)).set_index("indicador")
    assert tabla.loc["f1", "aceptada"] and tabla.loc["sharpe", "aceptada"]
    assert not tabla.loc["recall", "aceptada"]
    assert tabla.loc["general", "aceptada"]

    filas = [{**f, "significativa": f["significativa"] and f["indicador"] != "sharpe"} for f in filas]
    assert not decidir(pd.DataFrame(filas)).set_index("indicador").loc["general", "aceptada"]


# Análisis complementario


def test_referencias_triviales_a_mano():
    fila = fila_trivial("X", 10, np.array([1, 0, 0, 1, 0]))
    assert fila["f1_siempre_1"] == pytest.approx(2 * 0.4 / 1.4)
    assert (fila["accuracy_siempre_1"], fila["accuracy_siempre_0"]) == pytest.approx((0.4, 0.6))


def test_superiores_toma_ceil_y_desempata_por_orden():
    p = pd.DataFrame({"logit": [0.1, 0.9, 0.5, 0.9, -1.0], "etiqueta": [0, 1, 0, 0, 1]})
    assert superiores(p, 0.10).index.tolist() == [1]
    assert superiores(p, 0.5).index.tolist() == [1, 3, 2]


# Comprobaciones del hallazgo F10


def tabla_contigua(n: int = 80) -> tuple[pd.DataFrame, np.ndarray]:
    tabla = pd.DataFrame({"timestamp": pd.date_range("2026-05-01 09:30", periods=n, freq="min")})
    for h in (10, 20, 30):
        tabla[f"valida_h{h}"] = False
        tabla.loc[59 : n - 1 - h, f"valida_h{h}"] = True
    return tabla, np.arange(n)


def test_tramo_contiguo_pasa_las_comprobaciones():
    comprobar_orden_y_contiguidad(*tabla_contigua(), "X")


def test_marcas_de_tiempo_desordenadas_fallan():
    tabla, grilla = tabla_contigua()
    tabla.loc[[3, 4], "timestamp"] = tabla.loc[[4, 3], "timestamp"].to_numpy()
    with pytest.raises(ValueError, match="aumento"):
        comprobar_orden_y_contiguidad(tabla, grilla, "X")


def test_ventana_con_minuto_saltado_falla():
    tabla, grilla = tabla_contigua()
    grilla = grilla.copy()
    grilla[30:] += 1  # falta un minuto entre las filas 29 y 30
    with pytest.raises(ValueError, match="ventana válida con minutos no seguidos"):
        comprobar_orden_y_contiguidad(tabla, grilla, "X")


def test_cargar_tramo_no_admite_entrenamiento():
    with pytest.raises(ValueError, match="entrenamiento"):
        cargar_tramo("entrenamiento", "META", torch.device("cpu"))


# LOCK, auditoría y registro


def test_con_lock_presente_la_evaluacion_se_niega_sin_cargar_nada(tmp_path, monkeypatch):
    lock = evaluar.RutasEvaluacion.bajo(tmp_path).lock
    lock.parent.mkdir(parents=True)
    lock.write_text("{}", encoding="utf-8")

    def no_debe_correr(*_):
        raise AssertionError("no debía comprobar precondiciones")

    monkeypatch.setattr(evaluar, "comprobar_precondiciones", no_debe_correr)
    assert evaluar.main(["--ensayo-validacion", "--salida", str(tmp_path)]) == 1


def test_el_lock_no_se_crea_dos_veces(tmp_path):
    ruta = tmp_path / "LOCK"
    escribir_lock(ruta, {"estado": "en_curso"}, nuevo=True)
    with pytest.raises(FileExistsError):
        escribir_lock(ruta, {"estado": "en_curso"}, nuevo=True)
    escribir_lock(ruta, {"estado": "completa"}, nuevo=False)
    assert json.loads(ruta.read_text(encoding="utf-8"))["estado"] == "completa"


def test_auditoria_con_hallazgo_medio_detiene(tmp_path):
    ruta = tmp_path / "auditoria.md"
    ruta.write_text("| ID | Punto | Severidad | Archivo |\n|---|---|---|---|\n| F01 | a | OK | x |\n| F02 | b | MEDIO | y |\n", encoding="utf-8")
    with pytest.raises(ValueError, match="críticos o medios"):
        auditoria_sin_hallazgos_graves(ruta)
    ruta.write_text("| F01 | a | OK | x |\n| F02 | b | BAJO | y |\n", encoding="utf-8")
    auditoria_sin_hallazgos_graves(ruta)


def test_ensayo_de_validacion_reproduce_el_registro():
    comparacion = pd.read_csv(RAIZ / "results/eval/ensayo_validacion/comparacion.csv")
    assert len(comparacion) == 135
    assert comparacion["confusion_igual"].all()
    assert (comparacion[["diferencia_f1", "diferencia_auc", "diferencia_umbral"]] == 0).all().all()


def test_auditoria_del_repositorio_no_tiene_hallazgos_graves():
    auditoria_sin_hallazgos_graves()


def test_campos_de_prueba_se_llenan_una_sola_vez_y_solo_en_corridas_completas(tmp_path):
    ruta = tmp_path / "r.sqlite"
    clave = {"id": "v1_X_h10_c00_s0", "version": 1, "simbolo": "X", "horizonte": 10, "config": 0, "semilla": 0}
    registro.marcar_en_curso(ruta, clave, "2026-11-02T00:00:00")
    campos = {c: 1 for c in registro.CAMPOS_PRUEBA}
    with pytest.raises(ValueError, match="no está completa"):
        registro.completar_prueba(ruta, clave["id"], campos)
    registro.completar(ruta, clave["id"], {c: 1 for c in registro.CAMPOS_ENTRENAMIENTO}, [])
    with pytest.raises(ValueError, match="exactamente"):
        registro.completar_prueba(ruta, clave["id"], {"f1_prueba": 0.5})
    registro.completar_prueba(ruta, clave["id"], campos)
    assert registro.leer(ruta, clave["id"])["f1_prueba"] == 1
    with pytest.raises(ValueError, match="ya están llenos"):
        registro.completar_prueba(ruta, clave["id"], campos)
