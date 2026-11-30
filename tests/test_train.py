import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train import determinismo  # antes de la primera llamada a CUDA

import torch

from src.data.particion import cargar_cortes
from src.eda.datos import RAIZ
from src.models.arquitectura import Configuracion, EncoderClasificador
from src.train import bucle, registro, run, sweep
from src.train.bucle import (
    MEDIDAS_INFERENCIA,
    Confusion,
    Evaluacion,
    calcular_auc,
    calcular_confusion,
    crear_optimizador,
    entrenar,
    proporcion_entrenamiento,
)
from src.train.configs import (
    ALCANCES,
    NUMERO_CONFIGURACIONES,
    SEMILLA_BUSQUEDA,
    TODAS,
    Corrida,
    Hiperparametros,
    Rutas,
    cargar_configuraciones,
    plan_busqueda,
    sortear,
)
from src.train.datos import Accion, Barras, TramoProhibido, cargar_barras, comprobar_ventanas, exigir_sin_prueba
from src.train.run import Contexto, dispositivo, ejecutar_corrida, predice_siempre_cero, verificar_insumos
from src.train.select import corridas_finales, seleccionar

HP = Hiperparametros(capas=1, cabezas=2, dimension=8, tasa=1e-3, lote=64, dropout=0.1)
H = 10
CONTEXTO = Contexto("hash", "commit", "3.13", "torch", "arch", "cuda", "gpu", "{}")
LOG = logging.getLogger("prueba")


def barras_sinteticas(tramo: str, ultima_sesion: str, semilla: int) -> Barras:
    generador = torch.Generator().manual_seed(semilla)
    n = 400
    x = torch.randn(n, 4, generator=generador)
    g = torch.randn(n, generator=generador)
    y = (x[:, 0] + 0.5 * torch.randn(n, generator=generador) > 0).float()
    d = dispositivo()
    return Barras(tramo, ultima_sesion, x.to(d), g.to(d), {H: y.to(d)}, {H: torch.arange(59, n, device=d)})


def accion_sintetica() -> Accion:
    return Accion(
        "META",
        barras_sinteticas("entrenamiento", "2025-11-12", 0),
        barras_sinteticas("validacion", "2026-04-27", 1),
    )


def correr(raiz: Path, version: int = 3, semilla: int = 0, max_epocas: int = 3) -> dict:
    corrida = Corrida(version, "META", H, 0, semilla)
    return ejecutar_corrida(corrida, accion_sintetica(), HP, CONTEXTO, Rutas.bajo(raiz), max_epocas)


def test_dos_corridas_con_la_misma_semilla_dan_el_mismo_f1_y_los_mismos_pesos(tmp_path):
    a, b = correr(tmp_path / "a"), correr(tmp_path / "b")
    assert a["f1_validacion"] == b["f1_validacion"]
    assert a["hash_pesos"] == b["hash_pesos"]


def test_semillas_distintas_dan_pesos_distintos(tmp_path):
    assert correr(tmp_path / "a", semilla=0)["hash_pesos"] != correr(tmp_path / "b", semilla=1)["hash_pesos"]


def test_determinismo_activo_durante_la_corrida(tmp_path):
    correr(tmp_path)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.benchmark is False
    assert determinismo.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_registro_tiene_llenos_entrenamiento_y_validacion_y_vacios_los_de_prueba(tmp_path):
    fila = correr(tmp_path, version=3)
    assert fila["estado"] == "completa"
    assert fila["fecha_hora"] is not None
    assert [c for c in registro.CAMPOS_ENTRENAMIENTO if fila[c] is None] == []
    assert [c for c in registro.CAMPOS_PRUEBA if fila[c] is not None] == []


def test_lambda_queda_vacio_solo_en_las_versiones_sin_lambda(tmp_path):
    fila = correr(tmp_path, version=1)
    assert [c for c in registro.CAMPOS_ENTRENAMIENTO if fila[c] is None] == ["lambdas"]


def test_lambda_registrado_tiene_un_valor_por_capa_y_cabeza_y_se_movio(tmp_path):
    valores = json.loads(correr(tmp_path, version=3)["lambdas"])
    assert list(valores) == ["bloques.0.atencion.lambdas"]
    assert len(valores["bloques.0.atencion.lambdas"]) == HP.cabezas
    assert any(v != 0 for v in valores["bloques.0.atencion.lambdas"])


def test_registro_rechaza_campos_de_prueba(tmp_path):
    campos = {c: 1 for c in registro.CAMPOS_ENTRENAMIENTO} | {"f1_prueba": 0.5}
    with pytest.raises(ValueError, match="f1_prueba"):
        registro.completar(tmp_path / "r.sqlite", "x", campos, [])


def test_registro_guarda_una_fila_por_epoca_con_proporcion_de_positivos(tmp_path):
    correr(tmp_path, max_epocas=3)
    conexion = registro.abrir(tmp_path / "results/registro/registro.sqlite")
    filas = conexion.execute("SELECT epoca, proporcion_positivos_validacion FROM epocas ORDER BY epoca").fetchall()
    conexion.close()
    assert [f["epoca"] for f in filas] == [1, 2, 3]
    assert all(0 <= f["proporcion_positivos_validacion"] <= 1 for f in filas)


def test_tiempos_se_miden_y_son_positivos(tmp_path):
    fila = correr(tmp_path)
    assert fila["tiempo_entrenamiento_epoca_s"] > 0
    assert fila["tiempo_inferencia_barra_ms"] > 0
    assert MEDIDAS_INFERENCIA == 1000


def test_memoria_gpu_registrada(tmp_path):
    fila = correr(tmp_path)
    if torch.cuda.is_available():
        assert 0 < fila["memoria_gpu_asignada_mb"] <= fila["memoria_gpu_reservada_mb"]
    else:
        assert fila["memoria_gpu_asignada_mb"] == fila["memoria_gpu_reservada_mb"] == 0


def test_proporciones_de_etiquetas_se_copian_de_prep_incluida_prueba(tmp_path):
    fila = correr(tmp_path)
    prep = pd.read_csv(RAIZ / "results/prep/etiquetas.csv")
    prep = prep[(prep["simbolo"] == "META") & (prep["horizonte"] == H)].set_index("tramo")["proporcion_1"]
    assert fila["proporcion_1_prueba"] == prep["prueba"]
    assert fila["proporcion_1_entrenamiento"] == prep["entrenamiento"]


def test_la_corrida_cortada_reanuda_y_llega_a_los_mismos_pesos(tmp_path, monkeypatch):
    original = bucle.guardar_checkpoint
    llamadas = []

    def cortar_tras_la_primera(ruta, contenido):
        original(ruta, contenido)
        llamadas.append(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(bucle, "guardar_checkpoint", cortar_tras_la_primera)
    with pytest.raises(KeyboardInterrupt):
        correr(tmp_path / "cortada")
    monkeypatch.setattr(bucle, "guardar_checkpoint", original)

    registro_cortado = tmp_path / "cortada/results/registro/registro.sqlite"
    assert registro.leer(registro_cortado, "v3_META_h10_c00_s0")["estado"] == "en_curso"

    reanudada = correr(tmp_path / "cortada")
    seguida = correr(tmp_path / "seguida")
    assert llamadas == [1]
    assert reanudada["epocas_corridas"] == 3
    assert reanudada["f1_validacion"] == seguida["f1_validacion"]
    assert reanudada["hash_pesos"] == seguida["hash_pesos"]


def test_corrida_completa_no_se_repite_y_borra_su_checkpoint(tmp_path, monkeypatch):
    primera = correr(tmp_path)
    assert not (tmp_path / "checkpoints/v3_META_h10_c00_s0/ultimo.pt").exists()
    assert (tmp_path / "checkpoints/v3_META_h10_c00_s0/mejor.pt").exists()

    def no_debe_llamarse(*_):
        raise AssertionError("La corrida completa se repitió")

    monkeypatch.setattr("src.train.run.entrenar", no_debe_llamarse)
    assert correr(tmp_path)["hash_pesos"] == primera["hash_pesos"]


def test_checkpoint_de_otro_commit_no_se_reanuda(tmp_path):
    ruta = tmp_path / "ultimo.pt"
    torch.save({"commit": "otro"}, ruta)
    accion = accion_sintetica()
    modelo = EncoderClasificador(3, HP.arquitectura()).to(accion.entrenamiento.x.device)
    with pytest.raises(ValueError, match="otro"):
        entrenar(modelo, HP, accion.entrenamiento, accion.validacion, H, 0, ruta, "actual", 1, LOG)


@pytest.mark.parametrize("nombre", ["prueba", "test", "cualquiera"])
def test_cargar_un_tramo_que_no_es_de_entrenamiento_falla_sin_abrir_archivos(nombre, tmp_path):
    with pytest.raises(TramoProhibido):
        cargar_barras(nombre, "META", dispositivo(), datos=tmp_path / "no_existe")


def test_cargar_archivo_de_validacion_con_sesiones_de_prueba_falla(tmp_path):
    primera = cargar_cortes().set_index("tramo").loc["prueba", "primera_sesion"]
    n = 100
    comunes = {"symbol": ["META"] * n, "timestamp": pd.date_range("2026-05-01 09:30", periods=n, freq="min", tz="America/New_York")}
    columnas = {c: np.zeros(n) for c in ("retorno_z", "rango_z", "log_volumen_z", "minuto_z")}
    mascaras = {f"{p}_h{h}": np.zeros(n, dtype=bool) for h in (10, 20, 30) for p in ("etiqueta", "valida")}
    pd.DataFrame({**comunes, "sesion": [primera] * n, **columnas, **mascaras}).to_parquet(tmp_path / "val.parquet")
    pd.DataFrame({**comunes, "g_varianza": np.zeros(n)}).to_parquet(tmp_path / "garch_val.parquet")
    with pytest.raises(TramoProhibido, match="periodo de prueba"):
        cargar_barras("validacion", "META", dispositivo(), datos=tmp_path)


@pytest.mark.parametrize(
    "tramo, ultima_sesion",
    [("validacion", "2026-04-28"), ("prueba", "2026-10-06")],
)
def test_entrenar_con_datos_de_prueba_falla(tramo, ultima_sesion, tmp_path):
    accion = accion_sintetica()
    prueba = barras_sinteticas(tramo, ultima_sesion, 2)
    modelo = EncoderClasificador(1, HP.arquitectura()).to(prueba.x.device)
    with pytest.raises(TramoProhibido):
        entrenar(modelo, HP, accion.entrenamiento, prueba, H, 0, tmp_path / "c.pt", "c", 1, LOG)


def test_ultima_sesion_de_validacion_es_aceptada():
    cortes = cargar_cortes().set_index("tramo")
    exigir_sin_prueba("validacion", cortes.loc["validacion", "ultima_sesion"])


def test_ningun_modulo_de_entrenamiento_nombra_el_archivo_de_prueba():
    for archivo in (RAIZ / "src/train").glob("*.py"):
        assert "test.parquet" not in archivo.read_text(encoding="utf-8"), archivo


def test_verificar_insumos_no_lee_los_archivos_de_prueba(monkeypatch):
    leidos = []
    original = run.sha256
    monkeypatch.setattr(run, "sha256", lambda ruta: leidos.append(Path(ruta).name) or original(ruta))
    monkeypatch.setattr(run, "verificar_hashes", lambda: 0)
    assert len(verificar_insumos()) == 128
    assert "train.parquet" in leidos and "garch_val.parquet" in leidos
    assert "test.parquet" not in leidos and "garch_test.parquet" not in leidos


def test_lambda_no_recibe_decaimiento_y_los_demas_pesos_si():
    modelo = EncoderClasificador(3, Configuracion(capas=2, cabezas=2, dimension=8))
    con_decaimiento, sin_decaimiento = crear_optimizador(modelo, 1e-3).param_groups
    assert con_decaimiento["weight_decay"] == 0.01
    assert sin_decaimiento["weight_decay"] == 0.0

    lambdas = {id(b.atencion.lambdas) for b in modelo.bloques}
    assert {id(p) for p in sin_decaimiento["params"]} == lambdas
    resto = {id(p) for p in modelo.parameters()} - lambdas
    assert {id(p) for p in con_decaimiento["params"]} == resto
    assert len(resto) > 0


def test_el_optimizador_no_decae_lambda_con_gradiente_cero():
    modelo = EncoderClasificador(3, Configuracion(capas=1, cabezas=2, dimension=8))
    with torch.no_grad():
        modelo.bloques[0].atencion.lambdas.fill_(1.0)
        modelo.cabeza.weight.fill_(1.0)
    optimizador = crear_optimizador(modelo, 0.1)
    for p in modelo.parameters():
        p.grad = torch.zeros_like(p)
    optimizador.step()
    assert (modelo.bloques[0].atencion.lambdas == 1.0).all()
    assert (modelo.cabeza.weight < 1.0).all()


def test_fase_semillas_falla_sin_seleccion(tmp_path):
    with pytest.raises(FileNotFoundError, match="seleccion.csv"):
        sweep.main(["--fase", "semillas", "--salida", str(tmp_path)])


def test_fase_semillas_rechaza_otro_alcance(tmp_path):
    rutas = Rutas.bajo(tmp_path)
    rutas.seleccion.parent.mkdir(parents=True)
    pd.DataFrame(
        [{"alcance": "version", "version": 1, "simbolo": TODAS, "horizonte": TODAS, "config": 0}]
    ).to_csv(rutas.seleccion, index=False)
    with pytest.raises(ValueError, match="alcance"):
        sweep.main(["--fase", "semillas", "--alcance", "version_horizonte", "--salida", str(tmp_path)])


def test_max_epocas_distinto_exige_salida_aparte():
    with pytest.raises(SystemExit):
        sweep.main(["--fase", "busqueda", "--max-epocas", "2"])


def test_alcance_compartido_no_admite_recortar_lo_que_promedia(tmp_path):
    with pytest.raises(SystemExit):
        sweep.main(["--fase", "busqueda", "--alcance", "version", "--symbol", "META", "--salida", str(tmp_path)])


def test_sorteo_da_veinte_configuraciones_distintas_y_es_estable(tmp_path):
    configuraciones = sortear()
    assert len(set(configuraciones)) == NUMERO_CONFIGURACIONES
    assert sortear() == configuraciones

    ruta = tmp_path / "configs.json"
    assert cargar_configuraciones(ruta) == configuraciones
    ruta.write_text(ruta.read_text().replace(str(configuraciones[0].lote), "7", 1))
    assert cargar_configuraciones(ruta) != configuraciones  # el archivo manda, no se sortea de nuevo


def test_configs_del_repositorio_son_las_del_sorteo():
    assert cargar_configuraciones(RAIZ / "results/train/configs.json") == sortear()


def test_plan_de_busqueda_da_900_corridas_con_identificador_unico():
    plan = plan_busqueda()
    assert len(plan) == 900
    assert len({c.identificador for c in plan}) == 900
    assert {c.semilla for c in plan} == {SEMILLA_BUSQUEDA}


def poblar(ruta: Path, perdida_por_config: dict[int, float], simbolos=("META", "AMZN", "GOOGL", "NVDA", "MSFT"), horizontes=(10, 20, 30)):
    for s, h, c in ((s, h, c) for s in simbolos for h in horizontes for c in perdida_por_config):
        corrida = Corrida(1, s, h, c, SEMILLA_BUSQUEDA)
        registro.marcar_en_curso(ruta, {"id": corrida.identificador, **vars(corrida)}, "fecha")
        conexion = registro.abrir(ruta)
        with conexion:
            conexion.execute(
                "UPDATE corridas SET estado = 'completa', perdida_validacion = ? WHERE id = ?",
                (perdida_por_config[c] - (0.3 if (s, h, c) == ("META", 10, 1) else 0), corrida.identificador),
            )
        conexion.close()


def test_seleccion_por_accion_y_horizonte_elige_en_cada_grupo(tmp_path):
    rutas = Rutas.bajo(tmp_path)
    poblar(rutas.registro, {c: 0.6 if c == 0 else 0.7 for c in range(20)})
    tabla = seleccionar("version_accion_horizonte", rutas)
    assert len(tabla) == 15
    elegida = tabla.set_index(["simbolo", "horizonte"])["config"]
    assert elegida[("META", 10)] == 1  # 0,4 solo en este grupo
    assert elegida[("AMZN", 30)] == 0


def test_seleccion_compartida_usa_el_promedio_de_validacion(tmp_path):
    rutas = Rutas.bajo(tmp_path)
    poblar(rutas.registro, {c: 0.6 if c == 0 else 0.7 for c in range(20)})
    tabla = seleccionar("version", rutas)
    assert tabla[["simbolo", "horizonte", "config"]].values.tolist() == [[TODAS, TODAS, 0]]
    assert tabla["perdida_validacion_promedio"].iloc[0] == pytest.approx(0.6)
    assert tabla["corridas_promediadas"].iloc[0] == 15

    tabla = seleccionar("version_horizonte", rutas)
    assert tabla["horizonte"].tolist() == [10, 20, 30]
    assert tabla["config"].tolist() == [0, 0, 0]  # 0,7 - 0,3/5 sigue por encima de 0,6


def test_seleccion_compartida_falla_si_falta_una_accion(tmp_path):
    rutas = Rutas.bajo(tmp_path)
    poblar(rutas.registro, {c: 0.5 for c in range(20)}, simbolos=("META",))
    with pytest.raises(ValueError, match="Falta terminar"):
        seleccionar("version_horizonte", rutas)
    assert len(seleccionar("version_accion_horizonte", rutas)) == 3


def test_seleccion_falla_con_grupo_incompleto(tmp_path):
    rutas = Rutas.bajo(tmp_path)
    poblar(rutas.registro, {c: 0.5 for c in range(19)}, simbolos=("META",), horizontes=(10,))
    with pytest.raises(ValueError, match="19 corridas de 20"):
        seleccionar("version_accion_horizonte", rutas)


def test_empate_de_seleccion_elige_la_configuracion_menor(tmp_path):
    rutas = Rutas.bajo(tmp_path)
    poblar(rutas.registro, {c: 0.5 for c in range(20)}, simbolos=("AMZN",), horizontes=(10,))
    assert seleccionar("version_accion_horizonte", rutas)["config"].tolist() == [0]


@pytest.mark.parametrize("alcance, filas, total", [("version_accion_horizonte", 45, 135), ("version_horizonte", 9, 135), ("version", 3, 135)])
def test_cualquier_alcance_da_135_entrenamientos_finales(alcance, filas, total):
    claves = ALCANCES[alcance]
    simbolos = ("META", "AMZN", "GOOGL", "NVDA", "MSFT") if "simbolo" in claves else (TODAS,)
    horizontes = (10, 20, 30) if "horizonte" in claves else (TODAS,)
    seleccion = pd.DataFrame(
        [{"version": v, "simbolo": s, "horizonte": h, "config": 3} for v in (1, 2, 3) for s in simbolos for h in horizontes]
    )
    assert len(seleccion) == filas
    corridas = corridas_finales(seleccion, (0, 1, 2))
    assert len({c.identificador for c in corridas}) == total


def test_confusion_y_metricas_a_mano():
    logits = torch.tensor([1.0, 1.0, -1.0, -1.0, 2.0, 0.0])
    y = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    c = calcular_confusion(logits, y, 0.5)
    assert c == Confusion(vp=2, vn=1, fp=1, fn=2)
    assert c.precision == pytest.approx(2 / 3)
    assert c.recall == pytest.approx(1 / 2)
    assert c.f1 == pytest.approx(4 / 7)
    assert c.accuracy == pytest.approx(1 / 2)


def test_modelo_sin_positivos_da_f1_cero_y_se_detecta_decision_11():
    c = calcular_confusion(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 0.0]), 0.5)
    assert (c.f1, c.precision, c.recall) == (0.0, 0.0, 0.0)
    assert predice_siempre_cero({"proporcion_positivos_validacion": 0.0})
    assert not predice_siempre_cero({"proporcion_positivos_validacion": 0.01})


@pytest.fixture
def plan_sin_positivos(monkeypatch):
    """Sustituye el entrenamiento. Las configuraciones 3 y 7 predicen siempre 0."""

    def corrida_falsa(corrida, _accion, _hp, _contexto, rutas, _max_epocas):
        registro.marcar_en_curso(
            rutas.registro,
            {
                "id": corrida.identificador,
                "version": corrida.version,
                "simbolo": corrida.simbolo,
                "horizonte": corrida.horizonte,
                "config": corrida.config,
                "semilla": corrida.semilla,
            },
            "fecha",
        )
        proporcion = 0.0 if corrida.config in (3, 7) else 0.4
        campos = {c: 1 for c in registro.CAMPOS_ENTRENAMIENTO} | {"proporcion_positivos_validacion": proporcion}
        registro.completar(rutas.registro, corrida.identificador, campos, [])
        return registro.leer(rutas.registro, corrida.identificador)

    monkeypatch.setattr(sweep, "ejecutar_corrida", corrida_falsa)
    monkeypatch.setattr(sweep, "construir_contexto", lambda: CONTEXTO)
    monkeypatch.setattr(sweep, "cargar_accion", lambda simbolo, _d: accion_sintetica())
    return ["--fase", "busqueda", "--version", "1", "--symbol", "META", "--h", "20"]


def test_por_defecto_la_decision_11_detiene_el_orquestador(tmp_path, plan_sin_positivos):
    assert sweep.main([*plan_sin_positivos, "--salida", str(tmp_path)]) == run.CODIGO_DECISION_11
    rutas = Rutas.bajo(tmp_path)
    assert registro.esta_completa(rutas.registro, "v1_META_h20_c03_s42")
    assert registro.leer(rutas.registro, "v1_META_h20_c04_s42") is None


def test_sin_detener_completa_el_plan_y_lista_los_casos(tmp_path, plan_sin_positivos, capsys):
    assert sweep.main([*plan_sin_positivos, "--sin-detener", "--salida", str(tmp_path)]) == 0
    assert registro.esta_completa(Rutas.bajo(tmp_path).registro, "v1_META_h20_c19_s42")
    salida = capsys.readouterr().out
    assert "2 corridas predicen siempre 0 en validación: ['v1_META_h20_c03_s42', 'v1_META_h20_c07_s42']" in salida


def test_sin_detener_lista_tambien_lo_completado_antes_de_relanzar(tmp_path, plan_sin_positivos, capsys):
    assert sweep.main([*plan_sin_positivos, "--salida", str(tmp_path)]) == run.CODIGO_DECISION_11
    capsys.readouterr()
    assert sweep.main([*plan_sin_positivos, "--sin-detener", "--salida", str(tmp_path)]) == 0
    assert "['v1_META_h20_c03_s42', 'v1_META_h20_c07_s42']" in capsys.readouterr().out


def secuencia_de_evaluaciones(monkeypatch, perdidas: list[float], f1: list[float]) -> None:
    """Sustituye evaluar. El F1 va al revés de la pérdida para separar los dos criterios."""
    valores = iter(zip(perdidas, f1))

    def evaluar_falso(_modelo, _barras, _horizonte, _umbral):
        perdida, valor = next(valores)
        vp = round(valor * 100)
        return Evaluacion(Confusion(vp=vp, vn=0, fp=100 - vp, fn=0), 0.5, perdida, 0.5)

    monkeypatch.setattr(bucle, "evaluar", evaluar_falso)


def entrenar_sintetico(ruta: Path, max_epocas: int = 50, accion: Accion | None = None):
    accion = accion or accion_sintetica()
    modelo = EncoderClasificador(1, HP.arquitectura()).to(accion.entrenamiento.x.device)
    return entrenar(modelo, HP, accion.entrenamiento, accion.validacion, H, 0, ruta, "c", max_epocas, LOG)


def test_parada_temprana_y_epoca_elegida_usan_la_perdida_y_no_el_f1(tmp_path, monkeypatch):
    perdidas = [0.70, 0.60, 0.65, 0.66, 0.67, 0.68, 0.69]
    secuencia_de_evaluaciones(monkeypatch, perdidas, [0.10, 0.20, 0.90, 0.91, 0.92, 0.93, 0.94])
    estado = entrenar_sintetico(tmp_path / "c.pt")
    assert estado.mejor_epoca == 2
    assert estado.mejor_perdida == 0.60
    assert estado.epoca == 7  # cinco épocas sin mejora después de la 2, aunque el F1 sube


def test_empate_de_perdida_no_cuenta_como_mejora(tmp_path, monkeypatch):
    secuencia_de_evaluaciones(monkeypatch, [0.60] * 6, [0.5] * 6)
    estado = entrenar_sintetico(tmp_path / "c.pt")
    assert estado.mejor_epoca == 1
    assert estado.epoca == 6


def test_seleccion_elige_la_menor_perdida_y_no_mira_el_f1(tmp_path):
    rutas = Rutas.bajo(tmp_path)
    poblar(rutas.registro, {c: 0.7 for c in range(20)}, simbolos=("AMZN",), horizontes=(10,))
    conexion = registro.abrir(rutas.registro)
    with conexion:
        conexion.execute("UPDATE corridas SET f1_validacion = config")  # la configuración 7 no tiene el mejor F1
        conexion.execute("UPDATE corridas SET perdida_validacion = 0.1 WHERE config = 7")
    conexion.close()
    assert seleccionar("version_accion_horizonte", rutas)["config"].tolist() == [7]


def test_pi_train_usa_solo_las_muestras_validas_de_entrenamiento():
    y = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 1.0], device=dispositivo())
    validas = torch.tensor([0, 2, 3, 4], device=dispositivo())
    x = torch.zeros(6, 4, device=dispositivo())
    barras = Barras("entrenamiento", "2025-11-12", x, x[:, 0], {H: y}, {H: validas})
    assert proporcion_entrenamiento(barras, H) == 0.25  # con las filas 1 y 5 serían 0,5


def test_pi_train_rechaza_otro_tramo():
    with pytest.raises(ValueError, match="validacion"):
        proporcion_entrenamiento(barras_sinteticas("validacion", "2026-04-27", 1), H)


def test_pi_train_no_cambia_con_las_etiquetas_de_validacion(tmp_path):
    base = accion_sintetica()
    invertidas = Barras(
        "validacion",
        base.validacion.ultima_sesion,
        base.validacion.x,
        base.validacion.g,
        {H: 1 - base.validacion.etiquetas[H]},
        base.validacion.validas,
    )
    a = entrenar_sintetico(tmp_path / "a.pt", 1, base)
    b = entrenar_sintetico(tmp_path / "b.pt", 1, Accion("META", base.entrenamiento, invertidas))
    esperado = base.entrenamiento.etiquetas[H][base.entrenamiento.validas[H]].double().mean().item()
    assert a.umbral == b.umbral == esperado


def test_registro_guarda_umbral_pi_y_los_campos_por_epoca(tmp_path):
    fila = correr(tmp_path, max_epocas=2)
    assert fila["umbral"] == proporcion_entrenamiento(accion_sintetica().entrenamiento, H)
    conexion = registro.abrir(tmp_path / "results/registro/registro.sqlite")
    filas = conexion.execute("SELECT * FROM epocas ORDER BY epoca").fetchall()
    conexion.close()
    assert len(filas) == 2
    for f in filas:
        assert f["perdida_validacion"] > 0
        assert 0 <= f["auc_validacion"] <= 1
        assert 0 <= f["f1_validacion"] <= 1
        assert 0 <= f["proporcion_positivos_validacion"] <= 1
    mejor = min(filas, key=lambda f: f["perdida_validacion"])
    assert fila["epoca_elegida"] == mejor["epoca"]
    assert fila["perdida_validacion"] == mejor["perdida_validacion"]
    assert fila["auc_validacion"] == mejor["auc_validacion"]


def test_umbral_pi_cambia_la_confusion_a_mano():
    logits = torch.tensor([-2.0, -1.0, 0.5, 2.0])
    y = torch.tensor([0.0, 1.0, 1.0, 0.0])
    assert calcular_confusion(logits, y, 0.5) == Confusion(vp=1, vn=1, fp=1, fn=1)
    assert calcular_confusion(logits, y, 0.25) == Confusion(vp=2, vn=1, fp=1, fn=0)  # logit de 0,25 es -1,0986


def test_auc_a_mano():
    y = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert calcular_auc(torch.tensor([1.0, 2.0, 3.0, 4.0]), y) == 1.0
    assert calcular_auc(torch.tensor([4.0, 3.0, 2.0, 1.0]), y) == 0.0
    assert calcular_auc(torch.tensor([1.0, 1.0, 1.0, 1.0]), y) == 0.5


def test_cada_fase_exporta_el_registro_a_csv(tmp_path, plan_sin_positivos):
    assert sweep.main([*plan_sin_positivos, "--sin-detener", "--salida", str(tmp_path)]) == 0
    corridas = pd.read_csv(tmp_path / "results/registro_corridas.csv")
    assert corridas["id"].tolist() == [f"v1_META_h20_c{c:02d}_s42" for c in range(20)]
    assert (tmp_path / "results/registro_epocas.csv").exists()


def test_la_parada_por_decision_11_tambien_exporta(tmp_path, plan_sin_positivos):
    assert sweep.main([*plan_sin_positivos, "--salida", str(tmp_path)]) == run.CODIGO_DECISION_11
    assert len(pd.read_csv(tmp_path / "results/registro_corridas.csv")) == 4


def test_comprobar_ventanas_rechaza_muestra_con_barra_vacia():
    vacias = np.zeros(100, dtype=bool)
    vacias[70] = True
    comprobar_ventanas(vacias, np.array([69]), "X")
    with pytest.raises(ValueError, match="ventana incompleta"):
        comprobar_ventanas(vacias, np.array([80]), "X")
    with pytest.raises(ValueError, match="ventana incompleta"):
        comprobar_ventanas(vacias, np.array([10]), "X")


def test_ventanas_reales_de_la_fila_i_son_las_filas_i_59_a_i():
    barras = barras_sinteticas("entrenamiento", "2025-11-12", 0)
    x, g = barras.ventanas(barras.validas[H][:2])
    assert x.shape == (2, 60, 4) and g.shape == (2, 60)
    assert torch.equal(x[1], barras.x[1:61])
    assert torch.equal(g[0], barras.g[:60])


@pytest.mark.skipif(not (RAIZ / "data/processed/val.parquet").exists(), reason="sin datos procesados")
@pytest.mark.parametrize("simbolo", ["META", "NVDA"])
def test_barras_reales_alineadas_y_sin_vacios_en_ventanas(simbolo):
    barras = cargar_barras("validacion", simbolo, dispositivo())
    prep = pd.read_csv(RAIZ / "results/prep/etiquetas.csv")
    fila = prep[(prep["simbolo"] == simbolo) & (prep["horizonte"] == H) & (prep["tramo"] == "validacion")].iloc[0]
    muestras = barras.validas[H]
    assert len(muestras) == fila["muestras_validas"]
    assert barras.etiquetas[H][muestras].sum().item() == fila["etiquetas_1"]
    x, g = barras.ventanas(muestras[-100:])
    assert x.isfinite().all() and g.isfinite().all()
    assert barras.x.dtype == torch.float32
