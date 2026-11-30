"""Regenera docs/informe/ desde results/, docs/DECISIONES.md y docs/criterios_exito.md.

Uso: python -m src.paquete.build
"""

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.eda.datos import RAIZ, SIMBOLOS
from src.models.espacio import ESPACIO_BUSQUEDA
from src.paquete.registro import (
    ANEXOS,
    CONTENIDO_MANUAL,
    ESTADOS,
    ETIQUETAS,
    ITEMS,
    PENDIENTES_MANUAL,
    PRIMERA_FIGURA,
    PRIMERA_TABLA,
    REFERENCIAS_EXISTENTES,
    REFERENCIAS_NUEVAS,
    SECCIONES,
)
from src.train.bucle import CALENTAMIENTO_INFERENCIA, MAX_EPOCAS, MEDIDAS_INFERENCIA, PACIENCIA, WEIGHT_DECAY
from src.train.configs import SEMILLA_BUSQUEDA, SEMILLA_SORTEO, SEMILLAS_FINALES

DESTINO = RAIZ / "docs/informe"
RESULTADOS = RAIZ / "results/eda"
PREPARACION = RAIZ / "results/prep"
RESULTADOS_GARCH = RAIZ / "results/garch"
RESULTADOS_MODELOS = RAIZ / "results/models"
RESULTADOS_ENTRENAMIENTO = RAIZ / "results/train"
RESULTADOS_EVALUACION = RAIZ / "results/eval"

INICIO_GENERADA = "<!-- INICIO PARTE GENERADA. No editar, python -m src.paquete.build la reescribe. -->"
FIN_GENERADA = "<!-- FIN PARTE GENERADA -->"
INICIO_MANUAL = "<!-- INICIO PARTE MANUAL. El build conserva este bloque tal como esté. -->"
FIN_MANUAL = "<!-- FIN PARTE MANUAL -->"

PRUEBA_EDA = "`tests/test_eda.py::{}`"
PRUEBA_DATOS = "`tests/test_data.py::{}`"
PRUEBA_GARCH = "`tests/test_garch.py::{}`"
PRUEBA_MODELOS = "`tests/test_models.py::{}`"
PRUEBA_ENTRENAMIENTO = "`tests/test_train.py::{}`"
PRUEBA_EVALUACION = "`tests/test_eval.py::{}`"


MESES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def es(valor: float, decimales: int = 0) -> str:
    if round(valor, decimales) == 0:
        valor = 0.0  # sin "−0,000" en un cero redondeado
    texto = f"{valor:,.{decimales}f}".replace(",", " ").replace(".", ",")
    return texto.replace("-", "−")


def fecha(iso: str) -> str:
    return pd.Timestamp(iso).strftime("%d/%m/%Y")


def fecha_larga(iso: str) -> str:
    dia = pd.Timestamp(iso)
    return f"{dia.day} de {MESES[dia.month - 1]} de {dia.year}"


def valor_p(p: float) -> str:
    return "< 0,001" if p < 0.001 else es(p, 3)


def rango(tabla: pd.DataFrame, columna: str, decimales: int, factor: float = 1, clave: str = "simbolo") -> str:
    menor, mayor = tabla.loc[tabla[columna].idxmin()], tabla.loc[tabla[columna].idxmax()]
    return (
        f"{es(menor[columna] * factor, decimales)} ({menor[clave]}) a "
        f"{es(mayor[columna] * factor, decimales)} ({mayor[clave]})"
    )


def numeros() -> dict[str, str]:
    contadores = {"tabla": PRIMERA_TABLA, "figura": PRIMERA_FIGURA}
    asignados = {}
    for item in ITEMS:
        asignados[item.identificador] = f"{ETIQUETAS[item.tipo]} {contadores[item.tipo]}"
        contadores[item.tipo] += 1
    return asignados


def ref(identificador: str) -> str:
    return f"{numeros()[identificador]} ({identificador})"


def cargar_resultados() -> dict[str, pd.DataFrame]:
    nombres = (
        "acf_retornos_cuadrado",
        "arch_lm",
        "comparacion_acf",
        "comparacion_arch_lm",
        "cortes",
        "descriptiva",
        "picos_acf",
        "proporcion_umbral",
        "semana_retornos_cuadrado",
        "sensibilidad_periodicidad",
    )
    preparacion = ("etiquetas", "limpieza", "manifiesto_processed", "muestra", "normalizacion", "particion")
    garch = ("comparacion_especificacion", "manifiesto_garch", "parametros")
    return {
        **{n: pd.read_csv(RESULTADOS / f"{n}.csv") for n in nombres},
        **{n: pd.read_csv(PREPARACION / f"{n}.csv") for n in preparacion},
        **{n: pd.read_csv(RESULTADOS_GARCH / f"{n}.csv") for n in garch},
        "parametros_modelos": pd.read_csv(RESULTADOS_MODELOS / "parametros.csv"),
        "seleccion": pd.read_csv(RESULTADOS_ENTRENAMIENTO / "seleccion.csv"),
        "lambda_corridas": pd.read_csv(RESULTADOS_ENTRENAMIENTO / "lambda/lambda_corridas.csv"),
        "corridas": pd.read_csv(RESULTADOS_ENTRENAMIENTO / "registro_corridas.csv"),
        "configuraciones": pd.DataFrame(
            json.loads((RESULTADOS_ENTRENAMIENTO / "configs.json").read_text(encoding="utf-8"))["configuraciones"]
        ),
        **{
            f"eval_{clave}": pd.read_csv(RESULTADOS_EVALUACION / archivo, keep_default_na=False, na_values=[""])
            for clave, archivo in (
                ("metricas", "metricas.csv"),
                ("resumen", "resumen.csv"),
                ("wilcoxon", "wilcoxon.csv"),
                ("diferencias", "diferencias_accion.csv"),
                ("acciones", "acciones_gana.csv"),
                ("hipotesis", "hipotesis.csv"),
                ("sharpe_cero_resumen", "sharpe_cero_resumen.csv"),
                ("alarmas", "alarmas.csv"),
                ("triviales", "complementario/triviales.csv"),
                ("auc", "complementario/auc.csv"),
                ("top_resumen", "complementario/top_resumen.csv"),
                ("franjas", "complementario/franjas.csv"),
                ("lambdas_resumen", "complementario/lambdas_resumen.csv"),
            )
        },
        "precision_implicita": pd.read_csv(RAIZ / "docs/libro/precision_implicita.csv"),
        "eval_lock": json.loads((RESULTADOS_EVALUACION / "LOCK").read_text(encoding="utf-8")),
    }


def leer_validacion() -> pd.DataFrame:
    texto = (RAIZ / "data/reports/resumen_validacion.md").read_text(encoding="utf-8")
    patron = (
        r"^\| (\w+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| [\d.]+ \| \d+ \| \d+ \| (\d+) \| \S+ \| ([\d.]+) \| ([\d.]+) \|"
    )
    columnas = ["simbolo", "sesiones", "cortas", "esperadas", "barras", "fuera_de_sesion", "dif_media", "dif_maxima"]
    tabla = pd.DataFrame(re.findall(patron, texto, flags=re.M), columns=columnas)
    return tabla.astype({c: float for c in columnas[1:]})


# Tablas de Word: texto ya redondeado, un CSV por tabla.


def t_descriptiva(r: dict) -> pd.DataFrame:
    d = r["descriptiva"]
    return pd.DataFrame(
        {
            "Acción": d["simbolo"],
            "Sesiones": d["sesiones"].map(es),
            "Barras": d["barras"].map(es),
            "Barras faltantes": d["barras_faltantes"].map(es),
            "Retorno medio (%)": (d["retorno_medio"] * 100).map(lambda v: es(v, 5)),
            "Desviación estándar (%)": (d["desviacion_estandar"] * 100).map(lambda v: es(v, 4)),
            "Asimetría": d["asimetria"].map(lambda v: es(v, 3)),
            "Curtosis en exceso": d["curtosis_exceso"].map(lambda v: es(v, 2)),
            "Volatilidad realizada diaria media (%)": (d["volatilidad_realizada_diaria_media"] * 100).map(
                lambda v: es(v, 3)
            ),
        }
    )


def t_arch_lm(r: dict) -> pd.DataFrame:
    """ARCH-LM de la EDA con la sensibilidad a la periodicidad intradía, una fila por acción."""
    ajuste = r["sensibilidad_periodicidad"][["simbolo", "lm_crudo", "lm_ajustado", "p_ajustado", "acf1_crudo", "acf1_ajustado"]]
    d = r["arch_lm"].merge(ajuste, on="simbolo", validate="one_to_one")
    if not np.allclose(d["estadistico_lm"], d["lm_crudo"]):
        raise ValueError("El LM crudo de la sensibilidad no coincide con el ARCH-LM de la EDA")
    return pd.DataFrame(
        {
            "Acción": d["simbolo"],
            "Observaciones": d["observaciones"].map(es),
            "LM crudo": d["estadistico_lm"].map(lambda v: es(v, 1)),
            "Valor p crudo": d["p_valor"].map(valor_p),
            "LM ajustado": d["lm_ajustado"].map(lambda v: es(v, 1)),
            "Valor p ajustado": d["p_ajustado"].map(valor_p),
            "Autocorrelación rezago 1 cruda": d["acf1_crudo"].map(lambda v: es(v, 3)),
            "Autocorrelación rezago 1 ajustada": d["acf1_ajustado"].map(lambda v: es(v, 3)),
        }
    )


def t_cortes(r: dict) -> pd.DataFrame:
    d = r["cortes"]
    nombres = {"entrenamiento": "Entrenamiento", "validacion": "Validación", "prueba": "Prueba"}
    tabla = pd.DataFrame(
        {
            "Tramo": d["tramo"].map(nombres),
            "Primera sesión": d["primera_sesion"].map(fecha),
            "Última sesión": d["ultima_sesion"].map(fecha),
            "Sesiones": d["sesiones"].map(es),
            "Proporción (%)": (d["proporcion_sesiones"] * 100).map(lambda v: es(v, 2)),
        }
    )
    for s in SIMBOLOS:
        tabla[f"Barras {s}"] = d[f"barras_{s}"].map(es)
    return tabla


def t_etiquetas(r: dict) -> pd.DataFrame:
    nombres = {"entrenamiento": "Entrenamiento", "validacion": "Validación", "prueba": "Prueba"}
    filas = []
    for (h, tramo), parte in r["etiquetas"].groupby(["horizonte", "tramo"], sort=False):
        parte = parte.set_index("simbolo")
        otras = parte.drop(index="META")["muestras_validas"]
        if otras.nunique() != 1:
            raise ValueError(f"Muestras válidas distintas entre acciones en h = {h}, {tramo}")
        filas.append(
            {
                "Horizonte (min)": es(h),
                "Tramo": nombres[tramo],
                **{f"Etiquetas 1 {s} (%)": es(parte.loc[s, "proporcion_1"] * 100, 2) for s in SIMBOLOS},
                "Muestras válidas META": es(parte.loc["META", "muestras_validas"]),
                "Muestras válidas otras acciones": es(otras.iloc[0]),
            }
        )
    return pd.DataFrame(filas)


def t_garch(r: dict) -> pd.DataFrame:
    d = r["parametros"]

    def con_error(valor: str, error: str) -> pd.Series:
        return d.apply(lambda f: f"{es(f[valor], 4)} ({es(f[error], 4)})", axis=1)

    return pd.DataFrame(
        {
            "Acción": d["simbolo"],
            "Observaciones": d["observaciones"].map(es),
            "ω": con_error("omega", "ee_omega"),
            "α": con_error("alpha", "ee_alpha"),
            "β": con_error("beta", "ee_beta"),
            "α + β": d["persistencia"].map(lambda v: es(v, 4)),
            "Log-verosimilitud": d["log_verosimilitud"].map(lambda v: es(v, 1)),
            "Convergió": d["convergio"].map({True: "Sí", False: "No"}),
        }
    )


def t_elegida(r: dict) -> pd.DataFrame:
    """Configuración elegida en la búsqueda y parámetros entrenables, una fila por acción y horizonte."""
    s = r["seleccion"]
    s = s[s["alcance"] == "version_accion_horizonte"].set_index(["simbolo", "horizonte", "version"])["config"]
    c = r["configuraciones"]
    p = r["parametros_modelos"].set_index(["capas", "cabezas", "dimension"])
    filas = []
    for simbolo in SIMBOLOS:
        for h in HORIZONTES_EVALUACION:
            elegidas = {v: int(s.loc[(simbolo, h, v)]) for v in VERSIONES_EVALUACION}
            if elegidas[1] != elegidas[3]:
                raise ValueError(f"V1 y V3 eligieron configuraciones distintas en {simbolo}, h = {h}")
            fila = {
                "Acción": simbolo,
                "Horizonte (min)": es(h),
                "Configuración V1 y V3": es(elegidas[1]),
                "Configuración V2": es(elegidas[2]),
            }
            for v in VERSIONES_EVALUACION:
                k = c.loc[elegidas[v]]
                fila[f"Parámetros V{v}"] = es(p.loc[(k["capas"], k["cabezas"], k["dimension"]), f"version_{v}"])
            filas.append(fila)
    return pd.DataFrame(filas)


def t_configuraciones(r: dict) -> pd.DataFrame:
    d = r["configuraciones"]
    return pd.DataFrame(
        {
            "Configuración": d.index.map(es),
            "Capas": d["capas"].map(es),
            "Cabezas": d["cabezas"].map(es),
            "Dimensión": d["dimension"].map(es),
            "Tasa de aprendizaje": d["tasa"].map(lambda v: es(v, 4)),
            "Tamaño de lote": d["lote"].map(es),
            "Dropout": d["dropout"].map(lambda v: es(v, 1)),
        }
    )


INDICADORES = {
    "f1": ("F1", 3),
    "precision": ("Precisión", 3),
    "recall": ("Recall", 3),
    "accuracy": ("Accuracy", 3),
    "sharpe": ("Sharpe neto", 2),
    "retorno_acumulado": ("Retorno acumulado neto", 3),
}
HORIZONTES_EVALUACION = (10, 20, 30)
VERSIONES_EVALUACION = (1, 2, 3)


def t_indicador(indicador: str):
    def construir_tabla(r: dict) -> pd.DataFrame:
        d = r["eval_resumen"]
        d = d[d["indicador"] == indicador].set_index(["simbolo", "horizonte", "version"])
        decimales = INDICADORES[indicador][1]
        filas = []
        for simbolo in (*SIMBOLOS, "TODAS"):
            fila = {"Acción": "Media de las cinco" if simbolo == "TODAS" else simbolo}
            for h in HORIZONTES_EVALUACION:
                for v in VERSIONES_EVALUACION:
                    x = d.loc[(simbolo, h, v)]
                    fila[f"h = {h}, V{v}"] = f"{es(x['media'], decimales)} ({es(x['desviacion'], decimales)})"
            filas.append(fila)
        return pd.DataFrame(filas)

    return construir_tabla


def t_wilcoxon(r: dict) -> pd.DataFrame:
    d = r["eval_wilcoxon"]
    return pd.DataFrame(
        {
            "Indicador": d["indicador"].map(lambda i: INDICADORES[i][0]),
            "Horizonte (min)": d["horizonte"].map(es),
            "Comparación": d["base"].map(lambda b: f"V3 frente a V{b}"),
            "n efectivo": d["n_efectivo"].map(es),
            "W+": d["estadistico"].map(lambda w: es(w, 1)),
            "p": d["p"].map(valor_p),
            "p Holm": d["p_holm"].map(valor_p),
            "Método": d["metodo"],
        }
    )


def t_diferencias(r: dict) -> pd.DataFrame:
    d = r["eval_diferencias"].set_index(["indicador", "horizonte", "base", "simbolo"])["mediana_diferencia"]
    gana = r["eval_acciones"].set_index(["indicador", "horizonte", "base"])["acciones_gana"]
    filas = []
    for indicador, (nombre, decimales) in INDICADORES.items():
        for h in HORIZONTES_EVALUACION:
            for b in (1, 2):
                filas.append(
                    {
                        "Indicador": nombre,
                        "Horizonte (min)": es(h),
                        "Comparación": f"V3 − V{b}",
                        **{s: es(d.loc[(indicador, h, b, s)], decimales + 1) for s in SIMBOLOS},
                        "Acciones en que gana V3": f"{es(gana.loc[(indicador, h, b)])} de {len(SIMBOLOS)}",
                    }
                )
    return pd.DataFrame(filas)


def t_hipotesis(r: dict) -> pd.DataFrame:
    filas = []
    for f in r["eval_hipotesis"].itertuples():
        general = f.indicador == "general"
        filas.append(
            {
                "Hipótesis": "General (F1 y Sharpe)" if general else f"Específica, {INDICADORES[f.indicador][0]}",
                **{
                    f"h = {h}": "No aplica" if general else ("Significativa" if getattr(f, f"significativa_h{h}") else "No significativa")
                    for h in HORIZONTES_EVALUACION
                },
                "Decisión": "Aceptada" if f.aceptada else "No aceptada",
            }
        )
    return pd.DataFrame(filas)


def t_precision_costo(r: dict) -> pd.DataFrame:
    acciones = r["eval_triviales"].query("simbolo != 'TODAS'")[["simbolo", "horizonte"]]
    d = acciones.merge(r["precision_implicita"], on=["simbolo", "horizonte"], validate="one_to_one")
    return pd.DataFrame(
        {
            "Acción": d["simbolo"],
            "Horizonte (min)": d["horizonte"].map(es),
            "p*": d["p_implicita"].map(lambda v: es(v, 3)),
            **{f"Precisión V{v}": d[f"precision_v{v}"].map(lambda x: es(x, 3)) for v in VERSIONES_EVALUACION},
            "Brecha media": d["brecha_media"].map(lambda v: es(v, 3)),
            "Modelos que alcanzan p*": d["modelos_que_cubren"].map(es),
        }
    )


def t_triviales(r: dict) -> pd.DataFrame:
    d = r["eval_triviales"]
    return pd.DataFrame(
        {
            "Acción": d["simbolo"].replace({"TODAS": "Cinco acciones"}),
            "Horizonte (min)": d["horizonte"].map(es),
            "Muestras": d["muestras"].map(es),
            "Etiquetas 1 (%)": d["proporcion_1"].map(lambda v: es(v * 100, 2)),
            "F1 siempre 1": d["f1_siempre_1"].map(lambda v: es(v, 3)),
            "Accuracy siempre 1": d["accuracy_siempre_1"].map(lambda v: es(v, 3)),
            "Accuracy siempre 0": d["accuracy_siempre_0"].map(lambda v: es(v, 3)),
        }
    )


def t_auc(r: dict) -> pd.DataFrame:
    d = r["eval_auc"]
    return pd.DataFrame(
        {
            "Versión": d["version"].map(lambda v: f"V{v}"),
            "Horizonte (min)": d["horizonte"].map(es),
            **{n: d[c].map(lambda v: es(v, 3)) for n, c in (("Media", "media"), ("Desviación", "desviacion"), ("Mínimo", "minimo"), ("Máximo", "maximo"))},
        }
    )


def t_top(r: dict) -> pd.DataFrame:
    d = r["eval_top_resumen"]
    return pd.DataFrame(
        {
            "Versión": d["version"].map(lambda v: f"V{v}"),
            "Horizonte (min)": d["horizonte"].map(es),
            "Fracción superior (%)": d["fraccion"].map(lambda v: es(v * 100)),
            "Precisión (%)": d["precision"].map(lambda v: es(v * 100, 2)),
            "Proporción base (%)": d["proporcion_base"].map(lambda v: es(v * 100, 2)),
        }
    )


def t_franjas(r: dict) -> pd.DataFrame:
    d = r["eval_franjas"].set_index(["horizonte", "franja", "version"])
    filas = []
    for h in HORIZONTES_EVALUACION:
        for franja in sorted(d.loc[h].index.get_level_values("franja").unique()):
            inicio = 9 * 60 + 30 + 30 * franja
            filas.append(
                {
                    "Horizonte (min)": es(h),
                    "Franja": f"{inicio // 60}:{inicio % 60:02d}",
                    "Todas las muestras (%)": es(d.loc[(h, franja, 1), "proporcion_todas"] * 100, 2),
                    **{f"10 % superior V{v} (%)": es(d.loc[(h, franja, v), "proporcion_top10"] * 100, 2) for v in VERSIONES_EVALUACION},
                }
            )
    return pd.DataFrame(filas)


def t_lambda(r: dict) -> pd.DataFrame:
    d = r["eval_lambdas_resumen"]
    return pd.DataFrame(
        {
            "Horizonte (min)": d["horizonte"].map(es),
            "Modelos": d["modelos"].map(es),
            "Valores de λ": d["lambdas"].map(es),
            "|λ| medio": d["absoluto_medio"].map(lambda v: es(v, 4)),
            "|λ| máximo": d["absoluto_maximo"].map(lambda v: es(v, 4)),
            "Mínimo": d["minimo"].map(lambda v: es(v, 4)),
            "Máximo": d["maximo"].map(lambda v: es(v, 4)),
        }
    )


CONSTRUCTORES_TABLA = {
    **{f"t_{'retorno' if i == 'retorno_acumulado' else i}.csv": t_indicador(i) for i in INDICADORES},
    "t_precision_costo.csv": t_precision_costo,
    "t_wilcoxon.csv": t_wilcoxon,
    "t_diferencias.csv": t_diferencias,
    "t_hipotesis.csv": t_hipotesis,
    "t_triviales.csv": t_triviales,
    "t_auc.csv": t_auc,
    "t_top.csv": t_top,
    "t_franjas.csv": t_franjas,
    "t_lambda.csv": t_lambda,
    "t_configuraciones.csv": t_configuraciones,
    "t_elegida.csv": t_elegida,
    "t_garch.csv": t_garch,
    "t_descriptiva.csv": t_descriptiva,
    "t_arch_lm.csv": t_arch_lm,
    "t_cortes.csv": t_cortes,
    "t_etiquetas.csv": t_etiquetas,
}


# Puntos de CONTENIDO.md, en el orden del texto.


@dataclass(frozen=True)
class Punto:
    hecho: str
    cifra: str
    fuente: str
    decision: tuple[int, ...] = ()
    control: str = "no aplica"


def rango_umbral(r: dict, h: int) -> str:
    d = r["proporcion_umbral"]
    return rango(d[(d["horizonte"] == h) & (d["simbolo"] != "TODAS")], "porcentaje_sobre_umbral", 1)


def fila_todas(r: dict, h: int) -> float:
    d = r["proporcion_umbral"]
    return d[(d["horizonte"] == h) & (d["simbolo"] == "TODAS")]["porcentaje_sobre_umbral"].iloc[0]


def proporcion_entrenamiento(r: dict, h: int) -> float:
    d = r["etiquetas"]
    parte = d[(d["horizonte"] == h) & (d["tramo"] == "entrenamiento")]
    return parte["etiquetas_1"].sum() / parte["muestras_validas"].sum()


def diferencia_umbral(r: dict) -> float:
    """Mayor distancia, en puntos porcentuales, entre la EDA y las muestras válidas de entrenamiento."""
    prep = r["etiquetas"][r["etiquetas"]["tramo"] == "entrenamiento"]
    unidas = r["proporcion_umbral"].merge(prep, on=["horizonte", "simbolo"])
    return (unidas["porcentaje_sobre_umbral"] - unidas["proporcion_1"] * 100).abs().max()


def puntos_43(r: dict, v: pd.DataFrame) -> list[Punto]:
    des, arch, sen, antes = r["descriptiva"], r["arch_lm"], r["sensibilidad_periodicidad"], r["comparacion_arch_lm"]
    acf = r["comparacion_acf"]
    pico_semana = r["semana_retornos_cuadrado"].nlargest(1, "retorno_cuadrado").iloc[0]
    semana = r["semana_retornos_cuadrado"]["sesion"]
    meta = des[des["simbolo"] == "META"].iloc[0]
    extremos_1 = acf[acf["rezago"] == 1]
    extremos_60 = acf[acf["rezago"] == 60]
    return [
        Punto(
            "Criterios de éxito tomados de las hipótesis, sin umbrales nuevos. Texto completo al final de este bloque.",
            "6 indicadores, Wilcoxon unilateral, 15 pares por horizonte, Holm, p corregido < 0,05, 3 horizontes",
            "`docs/criterios_exito.md`",
            (16,),
        ),
        Punto(
            "Descarga y validación de los datos crudos.",
            f"{es(pd.read_csv(RAIZ / 'data/raw/manifest.csv').shape[0])} Parquet con hash SHA-256. "
            f"{es(v['sesiones'].iloc[0])} sesiones, {es(v['cortas'].iloc[0])} cortas, "
            f"{es(v['esperadas'].iloc[0])} barras esperadas por acción, META con {es(v.set_index('simbolo').loc['META', 'barras'])}. "
            f"Contraste con yfinance, diferencia media {rango(v, 'dif_media', 2)} %, máxima {es(v['dif_maxima'].max(), 2)} %",
            "`data/raw/manifest.csv`, `data/reports/resumen_validacion.md`, columnas Sesiones, Barras obtenidas, Dif. yfinance",
            (),
            PRUEBA_EDA.format("test_conteo_de_poblacion_coincide_con_resumen_validacion")
            + " y verificación de hashes en cada corrida de `src/eda/analisis.py`",
        ),
        Punto(
            f"{ref('T_DESCRIPTIVA')}. Retorno medio casi nulo y desviación distinta entre acciones.",
            f"Desviación estándar {rango(des, 'desviacion_estandar', 4, 100)} %. "
            f"Volatilidad realizada diaria media {rango(des, 'volatilidad_realizada_diaria_media', 3, 100)} %. "
            f"Asimetría {rango(des, 'asimetria', 3)}. Retorno medio {rango(des, 'retorno_medio', 5, 100)} %",
            "`results/eda/descriptiva.csv`, columnas `desviacion_estandar`, `volatilidad_realizada_diaria_media`, `asimetria`, `retorno_medio`",
            (1, 2, 3, 4, 5),
            PRUEBA_EDA.format("test_descriptiva_no_usa_validacion_ni_prueba") + " y " + PRUEBA_EDA.format("test_describir_a_mano"),
        ),
        Punto(
            f"{ref('F_COLAS')}. Colas pesadas en las cinco acciones.",
            f"Curtosis en exceso {rango(des, 'curtosis_exceso', 2)}. META {es(meta['curtosis_exceso'], 2)}",
            "`results/eda/descriptiva.csv`, columna `curtosis_exceso`",
            (),
            "Revisión visual de la figura",
        ),
        Punto(
            f"{ref('T_ARCH_LM')}. ARCH-LM con 10 rezagos, solo filas dentro de la sesión, rechaza homocedasticidad en las cinco acciones.",
            f"LM {rango(arch, 'estadistico_lm', 1)}. Valor p < 0,001 en todas. Observaciones {rango(arch, 'observaciones', 0)}",
            "`results/eda/arch_lm.csv`, columnas `estadistico_lm`, `p_valor`, `observaciones`",
            (4, 5),
            PRUEBA_EDA.format("test_arch_lm_intrasesion_descarta_filas_entre_sesiones")
            + ", "
            + PRUEBA_EDA.format("test_arch_lm_iguala_t_por_r_cuadrado")
            + " y "
            + PRUEBA_EDA.format("test_arch_lm_separa_ruido_iid_de_garch"),
        ),
        Punto(
            f"{ref('F_ACF')}. Autocorrelación de los retornos al cuadrado positiva en los 60 rezagos, con tendencia a decaer y picos aislados.",
            f"Rezago 1 {rango(extremos_1, 'acf_despues', 3)}. Rezago 60 {rango(extremos_60, 'acf_despues', 3)}. "
            f"Mínimo global {es(acf['acf_despues'].min(), 3)}. Pares por rezago, desde {es(acf['pares_despues'].min())}. "
            f"Banda de 95 %, ±{es(1.96 / acf['pares_despues'].min() ** 0.5, 3)}",
            "`results/eda/comparacion_acf.csv`, columnas `rezago`, `acf_despues`, `pares_despues`",
            (4, 5),
            PRUEBA_EDA.format("test_acf_intrasesion_a_mano_no_usa_pares_entre_sesiones")
            + " y "
            + PRUEBA_EDA.format("test_acf_intrasesion_no_salta_minuto_ausente"),
        ),
        Punto(
            "Quitar los pares que cruzan de una sesión a otra cambia poco los valores y no cambia la conclusión.",
            f"LM antes {rango(antes, 'estadistico_lm_antes', 1)}, después {rango(antes, 'estadistico_lm_despues', 1)}. "
            f"Diferencia de ACF entre {es(acf['diferencia'].min(), 4)} y {es(acf['diferencia'].max(), 4)}",
            "`results/eda/comparacion_arch_lm.csv`, `results/eda/comparacion_acf.csv`, columnas `estadistico_lm_antes`, `estadistico_lm_despues`, `diferencia`",
            (5,),
            PRUEBA_EDA.format("test_arch_lm_intrasesion_iguala_concatenado_en_una_sesion"),
        ),
        Punto(
            f"{ref('T_ARCH_LM')}, columnas ajustadas. La heterocedasticidad permanece al dividir cada retorno por la desviación de su minuto de sesión.",
            f"LM ajustado {rango(sen, 'lm_ajustado', 1)}. Valor p < 0,001 en todas. "
            f"Rezago 1 ajustado {rango(sen, 'acf1_ajustado', 3)}, crudo {rango(sen, 'acf1_crudo', 3)}",
            "`results/eda/sensibilidad_periodicidad.csv`, columnas `lm_ajustado`, `p_ajustado`, `acf1_ajustado`, `acf1_crudo`",
            (),
            PRUEBA_EDA.format("test_ajuste_de_periodicidad_a_mano"),
        ),
        Punto(
            f"{ref('F_SEMANA')}. Primera semana de lunes a viernes con cinco sesiones de 390 barras, para la primera acción de la lista del estudio.",
            f"{fecha(semana.min())} a {fecha(semana.max())}, META. "
            f"Retorno al cuadrado máximo {es(pico_semana['retorno_cuadrado'] * 1e6, 1)} × 10⁻⁶ en {pico_semana['timestamp'][:16]}",
            "`results/eda/semana_retornos_cuadrado.csv`, columnas `sesion`, `timestamp`, `retorno_cuadrado`",
            (),
            PRUEBA_EDA.format("test_semana_salta_semana_incompleta"),
        ),
        Punto(
            f"{ref('F_UMBRAL')}. Porcentaje de barras de entrenamiento sobre el costo de 0,05 %, antes de aplicar la máscara de muestra válida. Las proporciones definitivas están en {ref('T_ETIQUETAS')}.",
            "; ".join(
                f"h = {h}, cinco acciones {es(fila_todas(r, h), 1)} %, por acción {rango_umbral(r, h)} %" for h in (10, 20, 30)
            )
            + f". Diferencia máxima con las muestras válidas, {es(diferencia_umbral(r), 3)} puntos porcentuales",
            "`results/eda/proporcion_umbral.csv`, columnas `horizonte`, `simbolo`, `porcentaje_sobre_umbral`, y `results/prep/etiquetas.csv`, columna `proporcion_1`",
            (3, 4),
            PRUEBA_EDA.format("test_retorno_a_horizonte_no_cruza_cierre_ni_hueco") + " y " + PRUEBA_EDA.format("test_umbral_es_estricto"),
        ),
    ]


def puntos_44(r: dict, v: pd.DataFrame) -> list[Punto]:
    des, cortes, limpieza = r["descriptiva"], r["cortes"], r["limpieza"]
    meta = des[des["simbolo"] == "META"].iloc[0]
    otra = des[des["simbolo"] == "AMZN"].iloc[0]
    etiquetas = r["etiquetas"]
    validas = etiquetas[etiquetas["simbolo"] == "AMZN"]
    validas_meta = etiquetas[(etiquetas["simbolo"] == "META") & (etiquetas["tramo"] == "entrenamiento")]
    normalizacion = r["normalizacion"]
    return [
        Punto(
            "Limpieza. Orden por marca de tiempo, eliminación de duplicados y de las barras de posmercado de las 7 sesiones cortas.",
            f"Duplicadas {es(limpieza['duplicadas_eliminadas'].sum())}. Barras fuera de sesión por acción {rango(limpieza, 'fuera_de_sesion_eliminadas', 0)}",
            "`results/prep/limpieza.csv`, columnas `duplicadas_eliminadas`, `fuera_de_sesion_eliminadas`",
            (2,),
            PRUEBA_DATOS.format("test_limpieza_ordena_quita_duplicados_y_posmercado")
            + " y "
            + PRUEBA_EDA.format("test_posmercado_de_sesion_corta_descartado"),
        ),
        Punto(
            "La barra faltante de META no se rellena. La barra siguiente queda sin retorno de un minuto.",
            f"1 barra faltante, 2025-09-12. Retornos de entrenamiento de META {es(meta['retornos_entrenamiento'])}, otras acciones {es(otra['retornos_entrenamiento'])}",
            "`results/eda/descriptiva.csv`, columnas `barras_faltantes`, `retornos_entrenamiento`",
            (3,),
            PRUEBA_EDA.format("test_barra_faltante_de_meta_no_se_rellena") + " y " + PRUEBA_EDA.format("test_retornos_a_mano"),
        ),
        Punto(
            f"Muestra final. Se excluyen las primeras 7 sesiones. La cifra exacta es {es(100 * otra['barras'] / v['esperadas'].iloc[0], 2)} % de la población, y es la misma muestra que el capítulo III redondea a 99 %.",
            f"{es(otra['sesiones'])} sesiones desde {fecha(cortes['primera_sesion'].iloc[0])}. "
            f"{es(otra['barras'])} barras por acción, META {es(meta['barras'])}. "
            f"{es(100 * otra['barras'] / v['esperadas'].iloc[0], 2)} % de la población",
            "`results/eda/descriptiva.csv`, columnas `sesiones`, `barras`, y `data/reports/resumen_validacion.md`, columna Barras esperadas",
            (1,),
            PRUEBA_EDA.format("test_muestra_de_decision_1"),
        ),
        Punto(
            "Retorno de un minuto. La primera barra de cada sesión usa ln(cierre/apertura) de esa barra, sin salto nocturno.",
            "Sin cifra",
            "`src/eda/datos.py`, función `calcular_retornos`",
            (4, 5),
            PRUEBA_EDA.format("test_retornos_a_mano"),
        ),
        Punto(
            f"{ref('T_CORTES')}. Partición cronológica por sesiones, con los límites acumulados de 70 % y 85 % truncados.",
            "; ".join(
                f"{f['tramo']} {fecha(f['primera_sesion'])} a {fecha(f['ultima_sesion'])}, {es(f['sesiones'])} sesiones"
                for _, f in cortes.iterrows()
            ),
            "`results/eda/cortes.csv`, columnas `tramo`, `primera_sesion`, `ultima_sesion`, `sesiones`",
            (1, 18),
            PRUEBA_EDA.format("test_cortes_son_contiguos_y_cronologicos")
            + " y "
            + PRUEBA_DATOS.format("test_cada_archivo_solo_tiene_sesiones_de_su_tramo"),
        ),
        Punto(
            "Características de entrada. Retorno logarítmico, rango alto-bajo dividido entre el cierre, logaritmo natural del volumen y minutos desde la apertura.",
            "4 características por barra",
            "`src/data/caracteristicas.py`, y `results/prep/normalizacion.csv`, columna `caracteristica`",
            (4, 6),
            PRUEBA_EDA.format("test_retornos_a_mano"),
        ),
        Punto(
            "Etiquetado. Etiqueta 1 si ln(cierre en t+h / cierre en t) es estrictamente mayor que 0,0005. El cierre en t+h se busca por marca de tiempo. Sin barra en t+h la etiqueta queda vacía, y por eso no cruza el cierre.",
            "h = 10, 20 y 30 minutos, costo de 0,05 % de ida y vuelta",
            "`src/data/etiquetas.py`, función `etiquetar`",
            (3, 4),
            PRUEBA_DATOS.format("test_etiqueta_a_mano")
            + ", "
            + PRUEBA_DATOS.format("test_etiqueta_no_cruza_el_cierre_de_sesion")
            + " y "
            + PRUEBA_DATOS.format("test_etiqueta_usa_marca_de_tiempo_y_no_posicion_con_hueco"),
        ),
        Punto(
            "Máscara de muestra válida. La ventana de 60 barras y la etiqueta quedan en el mismo tramo, sin minutos ausentes y con entradas completas. La ventana puede cruzar sesiones dentro del tramo.",
            "; ".join(
                f"h = {f['horizonte']}, {f['tramo']} {es(f['muestras_validas'])}" for _, f in validas.iterrows()
            )
            + ". META en entrenamiento, "
            + ", ".join(f"h = {f['horizonte']} {es(f['muestras_validas'])}" for _, f in validas_meta.iterrows()),
            "`results/prep/etiquetas.csv`, columnas `horizonte`, `tramo`, `muestras_validas`, filas AMZN y META",
            (1, 3, 4),
            PRUEBA_DATOS.format("test_muestras_validas_contadas_a_mano")
            + ", "
            + PRUEBA_DATOS.format("test_mascara_real_de_meta_excluye_el_hueco")
            + " y "
            + PRUEBA_DATOS.format("test_ventana_y_etiqueta_de_cada_muestra_caben_en_su_archivo"),
        ),
        Punto(
            f"{ref('T_ETIQUETAS')}. Proporción de etiquetas 1 sobre las muestras válidas. El desbalance se reporta y no se corrige.",
            f"Mínimo y máximo {rango(etiquetas, 'proporcion_1', 2, 100)} %",
            "`results/prep/etiquetas.csv`, columna `proporcion_1`",
            (),
            PRUEBA_DATOS.format("test_etiquetas_validas_coinciden_con_retorno_de_la_eda"),
        ),
        Punto(
            "Normalización. Media y desviación estándar muestral por acción, solo con las barras de entrenamiento, aplicadas a los tres tramos.",
            f"{es(len(normalizacion))} pares de estadísticos, 4 por acción",
            "`results/prep/normalizacion.csv`, columnas `media`, `desviacion`, `observaciones`",
            (),
            PRUEBA_DATOS.format("test_alterar_validacion_y_prueba_no_cambia_estadisticos"),
        ),
        Punto(
            "Control de fuga en las dos direcciones. Al alterar los precios de los otros dos tramos, las entradas, etiquetas y máscara de cada tramo no cambian.",
            f"{es(len(r['manifiesto_processed']))} archivos con hash SHA-256, iguales en dos corridas",
            "`results/prep/manifiesto_processed.csv`, columna `sha256`",
            (),
            PRUEBA_DATOS.format("test_alterar_otros_tramos_no_cambia_entradas_etiquetas_ni_mascara")
            + " y "
            + PRUEBA_DATOS.format("test_dos_corridas_dan_los_mismos_hashes"),
        ),
    ]


def puntos_45(r: dict, v: pd.DataFrame) -> list[Punto]:
    lineas = (RAIZ / "docs/PROGRESO.md").read_text(encoding="utf-8").splitlines()
    entorno = next(l for l in lineas if l.startswith("- Entorno en"))[2:]
    gpu = next(l for l in lineas if l.startswith("- GPU:"))[2:]
    return [
        Punto(
            "Entorno de ejecución.",
            f"{entorno} {gpu}",
            "`docs/PROGRESO.md`, iteración 1, y `requirements.txt`",
            (0,),
            "Prueba en GPU de la iteración 1, registrada en `docs/PROGRESO.md`",
        ),
        *puntos_garch(r),
        *puntos_modelos(r),
        *puntos_entrenamiento(r),
    ]


def puntos_42(r: dict, v: pd.DataFrame) -> list[Punto]:
    return [
        Punto(
            f"{ref('F_MODULOS')}. Cinco módulos, ingesta, preparación, estimación GARCH, las tres versiones de la arquitectura y evaluación. La varianza condicional transformada g(σ²) solo llega a las versiones 2 y 3.",
            "5 módulos, 3 versiones",
            "`src/models/figuras.py`, función `figura_modulos`, y `src/models/arquitectura.py`, tabla `VERSIONES`",
            (7,),
            PRUEBA_MODELOS.format("test_g_solo_llega_por_su_punto_de_entrada")
            + " y "
            + PRUEBA_MODELOS.format("test_version_2_recibe_cinco_entradas_y_las_otras_cuatro"),
        ),
        Punto(
            f"{ref('F_ATENCION')}. En la cabeza h de la capa l, logit_ij = q_i·k_j/√d + λ_{{l,h}}·g(σ²_j), antes del softmax. d es la dimensión de las claves de cada cabeza, igual a la dimensión del modelo dividida entre las cabezas. El término depende solo de la barra atendida j.",
            "Un λ por cabeza y por capa, inicializado en 0",
            "`src/models/arquitectura.py`, función `atencion_producto_punto` y método `sesgo`",
            (7, 12),
            PRUEBA_MODELOS.format("test_atencion_a_mano_suma_el_sesgo_antes_del_softmax")
            + ", "
            + PRUEBA_MODELOS.format("test_sesgo_de_la_version_3_depende_de_la_barra_atendida_y_de_la_cabeza")
            + " y "
            + PRUEBA_MODELOS.format("test_cada_capa_tiene_sus_propios_lambda"),
        ),
        Punto(
            "Las tres versiones usan la misma atención explícita y siempre reciben un sesgo float. En las versiones 1 y 2 es de ceros. Con λ = 0 y los mismos pesos, la versión 3 da exactamente la salida de la versión 1, en CPU y en GPU, en float32 y sin autocast.",
            "Diferencia exacta de 0 con `torch.equal`",
            "`tests/test_models.py`",
            (12,),
            PRUEBA_MODELOS.format("test_lambda_cero_da_exactamente_la_salida_de_la_version_1")
            + " y "
            + PRUEBA_MODELOS.format("test_sesgo_es_de_ceros_float_en_las_versiones_1_y_2"),
        ),
        Punto(
            "El término no cambia las dimensiones de las matrices de atención. Son iguales en las tres versiones, con forma lote, cabezas, longitud y longitud.",
            "Longitud de secuencia de 60 barras",
            "`src/models/arquitectura.py`, constante `LONGITUD_SECUENCIA`",
            (),
            PRUEBA_MODELOS.format("test_dimensiones_de_las_matrices_de_atencion_iguales_en_las_tres_versiones"),
        ),
    ]


def puntos_modelos(r: dict) -> list[Punto]:
    p = r["parametros_modelos"]
    combinaciones = np.prod([len(valores) for valores in ESPACIO_BUSQUEDA.values()])
    return [
        Punto(
            "Encoder único con proyección lineal de la entrada, codificación posicional sinusoidal fija, bloques pre-norm, red densa de 4·d con GELU, `LayerNorm` final y una capa lineal que devuelve un logit desde el último token, sin máscara causal. Ejecución en float32 sin autocast.",
            "4 características de entrada en las versiones 1 y 3, 5 en la versión 2",
            "`src/models/arquitectura.py`, clases `EncoderClasificador` y `BloqueEncoder`",
            (6, 12),
            PRUEBA_MODELOS.format("test_paso_adelante_y_atras_en_gpu_con_lote_real")
            + " y "
            + PRUEBA_MODELOS.format("test_misma_semilla_misma_salida"),
        ),
        Punto(
            "Con λ distinto de 0 la salida cambia, y el gradiente de λ no es cero en ninguna capa cuando parte de 0.",
            "Sin cifra",
            "`tests/test_models.py`",
            (12,),
            PRUEBA_MODELOS.format("test_lambda_distinto_de_cero_cambia_la_salida")
            + " y "
            + PRUEBA_MODELOS.format("test_gradiente_de_lambda_no_es_cero_en_ninguna_capa_partiendo_de_cero"),
        ),
        Punto(
            "Espacio de búsqueda, en prosa y sin tabla, fijado como elección del investigador, acotada por el cómputo disponible. La búsqueda aleatoria se respalda con Bergstra y Bengio (2012), cuyo resumen afirma que los ensayos aleatorios son más eficientes que los de una grilla.",
            f"{es(combinaciones)} combinaciones, 20 sorteadas con semilla 42",
            "`src/models/espacio.py`, constante `ESPACIO_BUSQUEDA`",
            (12, 13, 15),
            PRUEBA_MODELOS.format("test_todas_las_dimensiones_del_espacio_son_divisibles_por_las_cabezas"),
        ),
        Punto(
            "Número de parámetros entrenables en cada combinación de capas, cabezas y dimensión del espacio. La versión 2 suma d pesos en la proyección de entrada y la versión 3 suma un λ por capa y cabeza.",
            f"{es(len(p))} combinaciones. Versión 1 de {es(p['version_1'].min())} a {es(p['version_1'].max())}. Versión 2 de {es(p['version_2'].min())} a {es(p['version_2'].max())}. "
            f"Versión 3 de {es(p['version_3'].min())} a {es(p['version_3'].max())}. "
            f"Diferencia con la versión 1, versión 2 de {es((p['version_2'] - p['version_1']).min())} a {es((p['version_2'] - p['version_1']).max())}, "
            f"versión 3 de {es((p['version_3'] - p['version_1']).min())} a {es((p['version_3'] - p['version_1']).max())}",
            "`results/models/parametros.csv`",
            (12,),
            PRUEBA_MODELOS.format("test_conteo_de_parametros_a_mano") + " y " + PRUEBA_MODELOS.format("test_tabla_de_parametros_cubre_el_espacio"),
        ),
        Punto(
            "Alarma de época trivial, sin cambio de protocolo. Por época se registra la proporción de positivos en validación, y cada corrida marca si la época elegida predice más del 95 % o menos del 5 %.",
            "Límites de 95 % y 5 %",
            "`src/models/alarma.py`",
            (12,),
            PRUEBA_MODELOS.format("test_alarma_de_epoca_trivial_es_estricta_en_sus_limites")
            + " y "
            + PRUEBA_MODELOS.format("test_proporcion_de_positivos_usa_el_umbral_de_decision"),
        ),
    ]


def puntos_entrenamiento(r: dict) -> list[Punto]:
    c = r["configuraciones"]
    semillas = ", ".join(es(n) for n in SEMILLAS_FINALES)
    elegida = t_elegida(r)
    iguales = len(elegida)  # t_elegida falla si V1 y V3 difieren en algún grupo
    iguales_v2 = (elegida["Configuración V1 y V3"] == elegida["Configuración V2"]).sum()

    def rango_elegida(columna: str) -> str:
        valores = elegida[columna].str.replace(" ", "").astype(int)
        return f"de {es(valores.min())} a {es(valores.max())}"

    finales = r["corridas"][r["corridas"]["semilla"].isin(SEMILLAS_FINALES)]
    columnas_tiempo = {"tiempo_entrenamiento_epoca_s": ("entrenamiento por época", "s"), "tiempo_inferencia_barra_ms": ("inferencia por barra", "ms")}
    medias = finales.groupby("version")[list(columnas_tiempo)].mean()
    # V1 y V3 comparten configuración en cada acción y horizonte, así que el cociente aísla el término de volatilidad.
    pares_tiempo = finales.pivot_table(index=["simbolo", "horizonte", "semilla"], columns="version", values=list(columnas_tiempo))
    tiempos = ". ".join(
        f"{nombre.capitalize()}, media V1 {es(medias.loc[1, c], 2)}, V2 {es(medias.loc[2, c], 2)}, V3 {es(medias.loc[3, c], 2)} {unidad}, "
        f"entre modelos {rango(finales, c, 2, clave='id')} {unidad}, mediana del cociente V3/V1 {es((pares_tiempo[c][3] / pares_tiempo[c][1]).median(), 2)}"
        for c, (nombre, unidad) in columnas_tiempo.items()
    )
    lam = r["eval_lambdas_resumen"]

    return [
        Punto(
            f"{ref('T_CONFIGURACIONES')}. Las configuraciones se sortean una sola vez y se guardan. Las tres versiones usan las mismas.",
            f"{es(len(c))} configuraciones, sorteo con semilla {es(SEMILLA_SORTEO)}. Entrenamiento de la búsqueda con semilla {es(SEMILLA_BUSQUEDA)} y entrenamientos finales con semillas {semillas}",
            "`results/train/configs.json`",
            (13, 15),
            PRUEBA_ENTRENAMIENTO.format("test_sorteo_da_veinte_configuraciones_distintas_y_es_estable")
            + " y "
            + PRUEBA_ENTRENAMIENTO.format("test_configs_del_repositorio_son_las_del_sorteo"),
        ),
        Punto(
            "Entrenamiento igual para las tres versiones. `BCEWithLogitsLoss` sin `pos_weight`, AdamW con λ como único parámetro sin decaimiento, parada temprana sobre la pérdida de entropía cruzada de validación y pesos de la mejor época. Los indicadores usan como umbral π_train, la proporción de etiquetas 1 del tramo de entrenamiento de cada acción y horizonte.",
            f"`weight_decay` {es(WEIGHT_DECAY, 2)}. Máximo de {es(MAX_EPOCAS)} épocas. Paciencia de {es(PACIENCIA)}. Umbral de decisión π_train",

            "`src/train/bucle.py`, función `entrenar`",
            (11, 12, 23, 26),
            PRUEBA_ENTRENAMIENTO.format("test_lambda_no_recibe_decaimiento_y_los_demas_pesos_si")
            + ", "
            + PRUEBA_ENTRENAMIENTO.format("test_parada_temprana_y_epoca_elegida_usan_la_perdida_y_no_el_f1")
            + " y "
            + PRUEBA_ENTRENAMIENTO.format("test_pi_train_no_cambia_con_las_etiquetas_de_validacion"),
        ),
        Punto(
            "Determinismo. Semillas de Python, NumPy y PyTorch, algoritmos deterministas de PyTorch, sin `benchmark` de cuDNN y con `CUBLAS_WORKSPACE_CONFIG` antes de la primera llamada a CUDA. Ninguna operación lanzó error de no determinismo. Dos corridas con la misma semilla dan el mismo F1 de validación y los mismos pesos.",
            "Sin cifra",
            "`src/train/determinismo.py`",
            (),
            PRUEBA_ENTRENAMIENTO.format("test_dos_corridas_con_la_misma_semilla_dan_el_mismo_f1_y_los_mismos_pesos"),
        ),
        Punto(
            "Reanudación. Cada corrida se identifica por versión, acción, horizonte, configuración y semilla, guarda un checkpoint por época con el estado de los generadores aleatorios y no se repite si ya está completa. Una corrida cortada termina con los mismos pesos que una sin cortar.",
            "Sin cifra",
            "`src/train/run.py`, función `ejecutar_corrida`",
            (14,),
            PRUEBA_ENTRENAMIENTO.format("test_la_corrida_cortada_reanuda_y_llega_a_los_mismos_pesos")
            + " y "
            + PRUEBA_ENTRENAMIENTO.format("test_corrida_completa_no_se_repite_y_borra_su_checkpoint"),
        ),
        Punto(
            "Selección de la configuración con la menor pérdida de entropía cruzada de validación, separada de los entrenamientos finales, que no corren sin ella. El alcance es por versión, acción y horizonte, con 900 corridas. El F1 sigue siendo indicador del estudio, pero no es criterio de selección.",
            "900 corridas de búsqueda y 135 entrenamientos finales",

            "`src/train/select.py`, función `seleccionar`, y `src/train/sweep.py`",
            (8, 23, 26),
            PRUEBA_ENTRENAMIENTO.format("test_seleccion_elige_la_menor_perdida_y_no_mira_el_f1")
            + " y "
            + PRUEBA_ENTRENAMIENTO.format("test_fase_semillas_falla_sin_seleccion"),
        ),
        Punto(
            f"{ref('T_ELEGIDA')}. Configuración elegida y parámetros entrenables por acción y horizonte. V1 y V3 eligieron la misma configuración en los 15 grupos.",
            f"V1 y V3 iguales en {es(iguales)} de 15 grupos, V2 igual a V1 en {es(iguales_v2)} de 15. "
            f"Parámetros de los modelos elegidos, V1 {rango_elegida('Parámetros V1')}, V2 {rango_elegida('Parámetros V2')}, V3 {rango_elegida('Parámetros V3')}",
            "`results/train/seleccion.csv`, columna `config`, y `results/models/parametros.csv`",
            (8, 13, 26),
            PRUEBA_ENTRENAMIENTO.format("test_seleccion_elige_la_menor_perdida_y_no_mira_el_f1"),
        ),
        Punto(
            "El código de entrenamiento no abre el tramo de prueba. Se detiene si recibe ese tramo por nombre o sesiones de su periodo. Los hashes de prueba no se recalculan antes de cada corrida, y la proporción de etiquetas de ese tramo se copia de `results/prep/`.",
            "Sin cifra",
            "`src/train/datos.py`, función `exigir_sin_prueba`, y `src/train/run.py`, función `verificar_insumos`",
            (),
            PRUEBA_ENTRENAMIENTO.format("test_entrenar_con_datos_de_prueba_falla")
            + ", "
            + PRUEBA_ENTRENAMIENTO.format("test_cargar_archivo_de_validacion_con_sesiones_de_prueba_falla")
            + " y "
            + PRUEBA_ENTRENAMIENTO.format("test_verificar_insumos_no_lee_los_archivos_de_prueba"),
        ),
        Punto(
            "Registro de experimentos en SQLite, una fila por corrida y una por época. Los campos de prueba quedan vacíos hasta la iteración 9. El tiempo de entrenamiento por época solo cuenta la pasada de entrenamiento, y el de inferencia se mide una vez por corrida con los pesos de la época elegida, con sincronización de la GPU.",
            f"Inferencia, mediana de {es(MEDIDAS_INFERENCIA)} pasadas con lote 1 tras {es(CALENTAMIENTO_INFERENCIA)} de calentamiento",
            "`src/train/registro.py`, y `results/train/registro/registro.sqlite` cuando existan corridas",
            (12, 23),
            PRUEBA_ENTRENAMIENTO.format("test_registro_tiene_llenos_entrenamiento_y_validacion_y_vacios_los_de_prueba")
            + " y "
            + PRUEBA_ENTRENAMIENTO.format("test_tiempos_se_miden_y_son_positivos"),
        ),
        Punto(
            "Tiempos de los 135 modelos finales, medidos durante el experimento con la GPU compartida con otros programas. El uso de fondo solo se midió antes del piloto.",
            f"{tiempos}. Uso de fondo antes del piloto, 6 410 MiB de 12 227 MiB y 22 a 30 %",
            "`results/train/registro_corridas.csv`, columnas `tiempo_entrenamiento_epoca_s`, `tiempo_inferencia_barra_ms`, semillas finales, y `docs/DECISIONES.md`, decisión 25",
            (12, 25),
            PRUEBA_ENTRENAMIENTO.format("test_tiempos_se_miden_y_son_positivos"),
        ),
        Punto(
            "Valores de λ aprendidos por la versión 3 en los modelos finales. El análisis va a los insumos del capítulo VI.",
            f"|λ| medio por horizonte {', '.join(f'h = {es(int(f.horizonte))}, {es(f.absoluto_medio, 4)}' for f in lam.itertuples())}. |λ| máximo {es(lam['absoluto_maximo'].max(), 4)}, de {es(lam['modelos'].sum())} modelos",
            "`results/eval/complementario/lambdas_resumen.csv`, columnas `absoluto_medio`, `absoluto_maximo`",
            (),
        ),
    ]


def perdida_factor(c: pd.DataFrame, factor: int) -> pd.DataFrame:
    """Log-verosimilitud que se pierde con un factor frente al adoptado, por acción, en la escala original."""
    ceros = c[c["media"] == "Zero"].pivot(index="simbolo", columns="factor", values="log_verosimilitud_original")
    return (ceros[10_000] - ceros[factor]).rename("perdida").reset_index()


def puntos_garch(r: dict) -> list[Punto]:
    p, c = r["parametros"], r["comparacion_especificacion"]
    pequenos = c[(c["media"] == "Zero") & c["factor"].isin([100, 1_000])]
    constante = c[c["media"] == "Constant"].merge(p, on="simbolo", suffixes=("", "_cero"))
    distancia = max((constante["alpha"] - constante["alpha_cero"]).abs().max(), (constante["beta"] - constante["beta_cero"]).abs().max())
    return [
        Punto(
            "GARCH(1,1) de media cero y distribución normal, uno por acción, estimado por máxima verosimilitud con arch sobre los retornos de un minuto del tramo de entrenamiento. Errores estándar robustos de arch.",
            f"{es(len(p))} modelos. Observaciones {rango(p, 'observaciones', 0)}",
            "`results/garch/parametros.csv`, columnas `media`, `distribucion`, `observaciones`, y `src/garch/modelo.py`, función `estimar`",
            (5, 20),
            PRUEBA_GARCH.format("test_cambiar_validacion_y_prueba_no_cambia_parametros_ni_estadisticos")
            + " y "
            + PRUEBA_GARCH.format("test_cambiar_validacion_y_prueba_reales_no_cambia_parametros"),
        ),
        Punto(
            "La serie del GARCH es la columna de retorno de las características. La primera barra de cada sesión usa ln(cierre/apertura), sin salto nocturno.",
            "Sin cifra",
            "`src/garch/build.py`, función `leer_tramos`, columna `retorno`",
            (4, 5),
            PRUEBA_GARCH.format("test_serie_del_garch_es_la_misma_de_las_caracteristicas"),
        ),
        Punto(
            "Reescalado manual fijo, sin el reescalado automático de arch, al estimar y al filtrar. Con factores menores el optimizador devuelve código 0 sin alcanzar el máximo. La convergencia exige además que dos reinicios no superen la log-verosimilitud.",
            f"Factor {es(p['factor'].iloc[0])}. Con ×100 y ×1000, {es(pequenos['igual_al_inicio'].sum())} de {es(len(pequenos))} ajustes quedan en el punto inicial. "
            f"Pérdida de log-verosimilitud frente a ×10 000, con ×100 {rango(perdida_factor(c, 100), 'perdida', 1)}, con ×1000 {rango(perdida_factor(c, 1_000), 'perdida', 1)}, con ×100 000 {rango(perdida_factor(c, 100_000), 'perdida', 3)}",
            "`results/garch/comparacion_especificacion.csv`, columnas `factor`, `igual_al_inicio`, `log_verosimilitud_original`",
            (19,),
            PRUEBA_GARCH.format("test_convergencia_real_no_se_queda_en_el_inicio")
            + " y "
            + PRUEBA_GARCH.format("test_factor_declarado_es_puntos_basicos_y_sin_reescalado_de_arch"),
        ),
        Punto(
            f"{ref('T_GARCH')}. Parámetros por acción, con ω en puntos básicos al cuadrado. Las cinco acciones convergen y su persistencia es menor que 1.",
            f"α {rango(p, 'alpha', 4)}. β {rango(p, 'beta', 4)}. α + β {rango(p, 'persistencia', 4)}. ω {rango(p, 'omega', 4)}. "
            f"Convergen {es(p['convergio'].sum())} de {es(len(p))}",
            "`results/garch/parametros.csv`, columnas `omega`, `alpha`, `beta`, `persistencia`, `log_verosimilitud`, `ee_omega`, `ee_alpha`, `ee_beta`, `convergio`",
            (19,),
            PRUEBA_GARCH.format("test_persistencia_menor_que_uno_en_las_cinco_acciones")
            + " y "
            + PRUEBA_GARCH.format("test_csv_de_parametros_coincide_con_una_estimacion_nueva"),
        ),
        Punto(
            "La barra de META posterior al minuto ausente se omite de la recursión, que continúa con la observación siguiente. Esa barra queda sin varianza y ninguna muestra válida la contiene.",
            f"{es(p['filas_omitidas'].sum())} fila omitida, en META, 2025-09-12",
            "`results/garch/parametros.csv`, columna `filas_omitidas`",
            (3, 21),
            PRUEBA_GARCH.format("test_fila_sin_retorno_se_omite_y_la_recursion_continua")
            + " y "
            + PRUEBA_GARCH.format("test_solo_la_barra_de_meta_tras_el_minuto_ausente_queda_sin_varianza"),
        ),
        Punto(
            "Varianza condicional filtrada de los tres tramos con los parámetros de entrenamiento, sin reestimar, desde el inicio del entrenamiento. Desde la barra 76 cada σ²_t depende solo de retornos hasta t-1. El resultado de arch se contrasta en cada corrida con la recursión sin cotas.",
            f"Backcast inicial, en puntos básicos al cuadrado, {rango(p, 'backcast', 1)}. Se calcula con los primeros 75 retornos de entrenamiento",
            "`results/garch/parametros.csv`, columna `backcast`, y `src/garch/modelo.py`, función `filtrar`",
            (22,),
            PRUEBA_GARCH.format("test_sigma_t_no_mira_el_presente_ni_el_futuro")
            + ", "
            + PRUEBA_GARCH.format("test_filtrar_a_mano")
            + " y "
            + PRUEBA_GARCH.format("test_backcast_solo_usa_las_primeras_75_observaciones_de_entrenamiento"),
        ),
        Punto(
            "Transformación g(σ²). Logaritmo natural de la varianza condicional, estandarizado por acción con media y desviación muestral de entrenamiento. Se guarda en un archivo por tramo, fila a fila con los Parquet de la iteración 3.",
            f"Media de ln σ² {rango(p, 'media_log_varianza', 3)}. Desviación {rango(p, 'desviacion_log_varianza', 3)}. "
            f"{es(len(r['manifiesto_garch']))} archivos con hash SHA-256, iguales en dos corridas",
            "`results/garch/parametros.csv`, columnas `media_log_varianza`, `desviacion_log_varianza`, y `results/garch/manifiesto_garch.csv`, columna `sha256`",
            (7,),
            PRUEBA_GARCH.format("test_g_tiene_media_0_y_desviacion_1_en_entrenamiento")
            + " y "
            + PRUEBA_GARCH.format("test_salida_alineada_con_cada_tramo_y_hash_en_el_manifiesto"),
        ),
        Punto(
            "Sensibilidad a la media constante. Los coeficientes casi no cambian.",
            f"Mayor diferencia en α o β, {es(distancia, 5)}. Estadístico t de la media {rango(constante, 't_mu', 2)}",
            "`results/garch/comparacion_especificacion.csv`, filas con `media` Constant, y `results/garch/parametros.csv`",
            (20,),
        ),
    ]


def puntos_cap6(r: dict, v: pd.DataFrame) -> list[Punto]:
    picos, sen, arch = r["picos_acf"], r["sensibilidad_periodicidad"], r["arch_lm"]
    base = [(h, proporcion_entrenamiento(r, h)) for h in (10, 20, 30)]
    fuente_umbral = "`results/prep/etiquetas.csv`, columnas `etiquetas_1`, `muestras_validas`, tramo de entrenamiento, cinco acciones juntas"
    realce = {k: picos[picos["rezago"] == k] for k in (9, 24, 40, 56)}
    lam = r["lambda_corridas"]
    delta = lam["perdida_validacion_sin_lambda"] - lam["perdida_validacion"]
    return [
        Punto(
            "Referencia de accuracy en entrenamiento al predecir siempre 0, igual a 1 menos la proporción de la clase positiva. Un accuracy cercano no indica capacidad predictiva.",
            "; ".join(f"h = {h}, {es((1 - p) * 100, 1)} %" for h, p in base),
            fuente_umbral,
            (11,),
            PRUEBA_DATOS.format("test_etiqueta_es_estricta_con_el_costo"),
        ),
        Punto(
            "Referencia de F1 en entrenamiento al predecir siempre 1, igual a 2π/(1+π) con π la proporción de la clase positiva. Un F1 de un modelo debe leerse contra este valor.",
            "; ".join(f"h = {h}, {es(2 * p / (1 + p), 3)}" for h, p in base),
            fuente_umbral,
            (11,),
            PRUEBA_DATOS.format("test_etiqueta_es_estricta_con_el_costo"),
        ),
        Punto(
            "Con cerca de 197 000 observaciones, ARCH-LM rechaza incluso efectos pequeños. La evidencia debe apoyarse también en la magnitud de la autocorrelación. El valor p calculado es 0 por subdesbordamiento y se reporta como < 0,001.",
            f"Observaciones {rango(arch, 'observaciones', 0)}. p_valor máximo {es(arch['p_valor'].max(), 1)}",
            "`results/eda/arch_lm.csv`, columnas `observaciones`, `p_valor`",
        ),
        Punto(
            "Objeción de periodicidad intradía. El patrón diario de volatilidad podría generar autocorrelación sin dependencia condicional. El efecto permanece después del ajuste por minuto de sesión. La periodicidad no se modela en el GARCH y es un límite declarado.",
            f"LM crudo {rango(sen, 'lm_crudo', 1)}, ajustado {rango(sen, 'lm_ajustado', 1)}. "
            f"Rezago 1 crudo {rango(sen, 'acf1_crudo', 3)}, ajustado {rango(sen, 'acf1_ajustado', 3)}",
            "`results/eda/sensibilidad_periodicidad.csv`",
            (),
            PRUEBA_EDA.format("test_ajuste_de_periodicidad_a_mano"),
        ),
        Punto(
            "Picos de la ACF en los rezagos 9, 24, 40 y 56. El realce es la altura del rezago sobre el promedio de sus dos vecinos. El ajuste no los elimina. El del rezago 24 casi no cambia. El del rezago 9 cae en cuatro acciones y sube en NVDA. Causa no investigada.",
            "; ".join(
                f"rezago {k}, crudo {rango(t, 'realce_crudo', 3)}, ajustado {rango(t, 'realce_ajustado', 3)}"
                for k, t in realce.items()
            ),
            "`results/eda/picos_acf.csv`, columnas `rezago`, `realce_crudo`, `realce_ajustado`",
        ),
        Punto(
            "Objeción de persistencia. El α + β queda muy cerca de 1 en las cinco acciones, lo que un jurado puede leer como un GARCH integrado o como efecto de la periodicidad intradía y de quiebres no modelados. La semivida es ln(0,5) / ln(α + β), en minutos de sesión.",
            f"α + β {rango(r['parametros'], 'persistencia', 4)}. "
            f"Semivida {rango(r['parametros'].assign(semivida=np.log(0.5) / np.log(r['parametros']['persistencia'])), 'semivida', 0)} minutos",
            "`results/garch/parametros.csv`, columna `persistencia`",
            (20,),
            PRUEBA_GARCH.format("test_persistencia_menor_que_uno_en_las_cinco_acciones"),
        ),
        Punto(
            "Objeción de media cero. Con media constante, la media resulta significativa en algunas acciones, aunque α y β casi no cambian.",
            f"Estadístico t de la media {rango(r['comparacion_especificacion'].dropna(subset=['t_mu']), 't_mu', 2)}",
            "`results/garch/comparacion_especificacion.csv`, columna `t_mu`",
            (20,),
        ),
        Punto(
            "Diagnóstico de λ en la versión 3, solo con entrenamiento y validación. Las 45 corridas de semillas se repitieron con su semilla y su configuración. "
            "Se midió cuánto se alejó λ de 0 frente a la cota tasa × pasos hasta la época elegida, cuánto se movió el resto de los parámetros con la misma cota, "
            "con qué frecuencia cambia de signo su gradiente y cuánto cambia la pérdida al poner λ en 0. Medianas sobre las corridas.",
            f"Hash de pesos igual al registro en {es(lam['hash_igual_al_registro'].sum())} de {es(len(lam))}. "
            f"|λ| medio {es(lam['lambda_absoluto_medio'].median(), 4)}, máximo {es(lam['lambda_absoluto_maximo'].max(), 4)}. "
            f"|λ| / cota {es(lam['fraccion_cota_neta_media'].median(), 3)}, resto / cota {es(lam['fraccion_cota_resto_media'].median(), 3)}. "
            f"Cambios de signo del gradiente {es(lam['cambios_signo_medio'].median(), 3)}. Coherencia {es(lam['coherencia_media'].median(), 3)}. "
            f"Δ pérdida de validación sin λ entre {es(delta.min(), 6)} y {es(delta.max(), 6)}",
            "`results/train/lambda/lambda_corridas.csv` y `results/train/lambda/lambda.md`",
            (12, 26),
        ),
    ]


FUENTE_LOCK = "`results/eval/LOCK`"
FUENTE_RESUMEN = "`results/eval/resumen.csv`, fila `TODAS`"
FUENTE_WILCOXON = "`results/eval/wilcoxon.csv`, columna `p_holm`"


def medias_todas(r: dict, indicador: str, decimales: int) -> str:
    d = r["eval_resumen"]
    d = d[(d["indicador"] == indicador) & (d["simbolo"] == "TODAS")].set_index(["horizonte", "version"])["media"]
    return "; ".join(
        f"h = {h}, " + ", ".join(f"V{v} {es(d.loc[(h, v)], decimales)}" for v in VERSIONES_EVALUACION) for h in HORIZONTES_EVALUACION
    )


def p_holm_texto(r: dict, indicador: str) -> str:
    d = r["eval_wilcoxon"]
    d = d[d["indicador"] == indicador].set_index(["horizonte", "base"])["p_holm"]
    return "; ".join(f"h = {h}, frente a V1 {valor_p(d.loc[(h, 1)])}, frente a V2 {valor_p(d.loc[(h, 2)])}" for h in HORIZONTES_EVALUACION)


def puntos_46(r: dict, v: pd.DataFrame) -> list[Punto]:
    lock, m = r["eval_lock"], r["eval_metricas"]
    dtb3 = lock["dtb3"]
    ensayo = pd.read_csv(RESULTADOS_EVALUACION / "ensayo_validacion/comparacion.csv")
    return [
        Punto(
            "Las comprobaciones previas corrieron sin ningún modelo. Registro con todas las corridas completas, selección, auditoría de fuga sin hallazgos críticos ni medios, hashes de los crudos y de los Parquet contra sus manifiestos, marcas de tiempo de prueba en aumento estricto, ventanas y etiquetas de minutos seguidos según la máscara (hallazgo F10) y etiqueta igual a su retorno frente al costo.",
            f"{es(len(m))} modelos finales",
            "`src/eval/evaluar.py`, función `comprobar_precondiciones`, y `src/eval/datos.py`, función `cargar_tramo`",
            (),
            PRUEBA_EVALUACION.format("test_marcas_de_tiempo_desordenadas_fallan")
            + ", "
            + PRUEBA_EVALUACION.format("test_ventana_con_minuto_saltado_falla")
            + " y "
            + PRUEBA_EVALUACION.format("test_auditoria_con_hallazgo_medio_detiene"),
        ),
        Punto(
            "Antes de abrir la prueba, el mismo código corrió completo sobre validación, en otra carpeta y sin escribir en el registro. Reprodujo la matriz de confusión, el F1 y el AUC de validación que guardó el entrenamiento, lo que comprueba la carga de pesos, las ventanas y el umbral.",
            f"Coinciden VP, VN, FP y FN en {es(ensayo['confusion_igual'].sum())} de {es(len(ensayo))} modelos. Diferencia máxima de AUC {es(ensayo['diferencia_auc'].max(), 6)} y de F1 {es(ensayo['diferencia_f1'].max(), 6)}",
            "`results/eval/ensayo_validacion/comparacion.csv`",
            (),
            PRUEBA_EVALUACION.format("test_ensayo_de_validacion_reproduce_el_registro"),
        ),
        Punto(
            "La prueba se evaluó una sola vez. El script crea `results/eval/LOCK` antes de correr el primer modelo y se niega a correr si existe. Los modelos corrieron una vez, y sus probabilidades y operaciones quedaron guardadas. Los agregados, la prueba de hipótesis y el análisis complementario se calculan después desde esos archivos sin correr ningún modelo.",
            f"Inicio {lock['inicio']}, fin {lock['fin']}, estado {lock['estado']}. Commit {lock['commit']}, con el hash SHA-256 de cada archivo de `src/eval/` en el LOCK",
            FUENTE_LOCK,
            (27,),
            PRUEBA_EVALUACION.format("test_con_lock_presente_la_evaluacion_se_niega_sin_cargar_nada")
            + " y "
            + PRUEBA_EVALUACION.format("test_el_lock_no_se_crea_dos_veces"),
        ),
        Punto(
            "Indicadores predictivos con la clase positiva como oportunidad de compra y el umbral π_train de cada acción y horizonte. Una muestra es positiva si su probabilidad supera el umbral. Precisión, recall y F1 valen 0 cuando su denominador es 0.",
            "Umbral comprobado contra `results/prep/etiquetas.csv` con tolerancia de 1e-9",
            "`src/train/bucle.py`, clase `Confusion`, y `src/eval/evaluar.py`, función `comprobar_umbral`",
            (26,),
            PRUEBA_EVALUACION.format("test_f1_precision_recall_y_accuracy_a_mano")
            + " y "
            + PRUEBA_EVALUACION.format("test_confusion_con_umbral_pi_train_a_mano"),
        ),
        Punto(
            "Estrategia simulada. Cada muestra clasificada como oportunidad abre una posición larga de 1/h del capital al cierre de su barra y la cierra h minutos después. El retorno neto de una operación es su retorno logarítmico menos el costo. El retorno de una sesión es la suma de sus retornos netos dividida entre h, y una sesión sin operaciones rinde 0. El Sharpe neto es la media del exceso sobre la tasa libre entre su desviación estándar muestral, por √252. El retorno acumulado neto suma los retornos netos de todas las operaciones sin dividir entre h.",
            f"Costo {es(0.05, 2)} % por operación. {es(r['cortes'].set_index('tramo').loc['prueba', 'sesiones'])} sesiones de prueba por modelo",
            "`src/eval/indicadores.py`, función `simular`",
            (10, 27),
            PRUEBA_EVALUACION.format("test_sharpe_y_retorno_acumulado_a_mano")
            + ", "
            + PRUEBA_EVALUACION.format("test_sin_operaciones_el_sharpe_vale_cero_y_se_marca")
            + " y "
            + PRUEBA_EVALUACION.format("test_desviacion_cero_da_sharpe_cero_y_no_infinito"),
        ),
        Punto(
            "Tasa libre de riesgo. Serie DTB3 de FRED, en porcentaje anual, convertida a (DTB3/100)/252 con el último valor publicado en o antes de cada sesión.",
            f"Archivo {dtb3['archivo']}, descargado el {fecha(dtb3['fecha_descarga'])} de {dtb3['url']}, SHA-256 {dtb3['sha256']}",
            FUENTE_LOCK + " y `data/fred/manifest.csv`",
            (9,),
            PRUEBA_EVALUACION.format("test_tasa_libre_usa_el_ultimo_valor_publicado"),
        ),
        Punto(
            "Prueba de Wilcoxon de rangos con signo, unilateral con la versión 3 mayor, sobre los 15 pares de acción y semilla de cada horizonte, frente a V1 y frente a V2. `scipy.stats.wilcoxon` con `zero_method=\"wilcox\"` descarta los pares con diferencia 0. Con el método automático, scipy usa la distribución exacta si no hay ceros ni empates, y si los hay, con n mayor que 13, la aproximación normal con corrección de continuidad. Si todas las diferencias son 0, p vale 1. Holm corrige las dos comparaciones de cada indicador y horizonte. Un horizonte es significativo si los dos p corregidos son menores que 0,05.",
            "SciPy 1.18.1. Alfa de 0,05",
            "`src/eval/hipotesis.py`",
            (16, 27),
            PRUEBA_EVALUACION.format("test_wilcoxon_exacto_a_mano_con_cinco_diferencias_positivas")
            + ", "
            + PRUEBA_EVALUACION.format("test_wilcoxon_descarta_ceros_y_registra_el_metodo_normal")
            + ", "
            + PRUEBA_EVALUACION.format("test_holm_a_mano")
            + " y "
            + PRUEBA_EVALUACION.format("test_hipotesis_aceptada_solo_con_los_tres_horizontes_y_general_con_f1_y_sharpe"),
        ),
        Punto(
            "Mediana de la diferencia pareada por acción, sobre sus tres semillas. La versión 3 gana en una acción si esa mediana es mayor que 0.",
            "Sin cifra",
            "`src/eval/analisis.py`, función `probar_hipotesis`",
            (27,),
        ),
    ]


def puntos_cap5(r: dict, v: pd.DataFrame) -> list[Punto]:
    m, hip = r["eval_metricas"], r["eval_hipotesis"].set_index("indicador")
    puntos = []
    for indicador, (nombre, decimales) in INDICADORES.items():
        tabla = f"T_{'RETORNO' if indicador == 'retorno_acumulado' else indicador.upper()}"
        puntos.append(
            Punto(
                f"{ref(tabla)}. {nombre}, media sobre las cinco acciones y valor p de Holm de la versión 3 frente a cada línea base, de {ref('T_WILCOXON')}.",
                f"Medias {medias_todas(r, indicador, decimales)}. p Holm {p_holm_texto(r, indicador)}",
                f"{FUENTE_RESUMEN} y {FUENTE_WILCOXON}",
                (16,),
            )
        )
    aceptadas = [INDICADORES[i][0] for i in INDICADORES if hip.loc[i, "aceptada"]]
    w = r["eval_wilcoxon"]
    alarmas = r["eval_alarmas"]
    return [
        *puntos,
        Punto(
            f"{ref('T_HIPOTESIS')}. Decisión sobre las seis hipótesis específicas y la general.",
            f"Hipótesis específicas aceptadas {es(len(aceptadas))} de {es(len(INDICADORES))}"
            + (f" ({', '.join(aceptadas)})" if aceptadas else "")
            + f". Horizontes significativos {es(r['eval_hipotesis']['significativa_h10'].fillna(False).sum() + r['eval_hipotesis']['significativa_h20'].fillna(False).sum() + r['eval_hipotesis']['significativa_h30'].fillna(False).sum())} de 18. Hipótesis general {'aceptada' if hip.loc['general', 'aceptada'] else 'no aceptada'}",
            "`results/eval/hipotesis.csv`",
            (16,),
        ),
        Punto(
            f"{ref('T_WILCOXON')}. Pares con diferencia exactamente 0, que Wilcoxon descarta. Aparecen sobre todo frente a V1.",
            f"n efectivo frente a V1 {es(w[w['base'] == 1]['n_efectivo'].min())} a {es(w[w['base'] == 1]['n_efectivo'].max())} de 15, frente a V2 {es(w[w['base'] == 2]['n_efectivo'].min())} a {es(w[w['base'] == 2]['n_efectivo'].max())} de 15",
            "`results/eval/wilcoxon.csv`, columna `n_efectivo`",
        ),
        Punto(
            f"{ref('T_DIFERENCIAS')}. Mediana de la diferencia pareada por acción y número de acciones en que gana la versión 3.",
            f"Acciones en que gana V3, entre {es(r['eval_acciones']['acciones_gana'].min())} y {es(r['eval_acciones']['acciones_gana'].max())} de 5 según indicador, horizonte y línea base",
            "`results/eval/acciones_gana.csv` y `results/eval/diferencias_accion.csv`",
        ),
        Punto(
            "Casos de Sharpe igual a 0 por falta de operaciones o desviación 0, en una oración y sin tabla.",
            f"{es(r['eval_sharpe_cero_resumen']['casos'].sum())} de {es(len(m))} modelos",
            "`results/eval/sharpe_cero_resumen.csv`",
            (10, 28),
        ),
        Punto(
            "Operaciones simuladas por modelo en el conjunto de prueba y proporción de muestras clasificadas como oportunidad.",
            f"Operaciones {es(m['operaciones'].min())} a {es(m['operaciones'].max())}, mediana {es(m['operaciones'].median())}. Proporción de positivos {es(m['proporcion_positivos'].min() * 100, 1)} % a {es(m['proporcion_positivos'].max() * 100, 1)} %",
            "`results/eval/metricas.csv`, columnas `operaciones` y `proporcion_positivos`",
        ),
        Punto(
            f"{ref('F_F1_PRUEBA')} y {ref('F_SHARPE_PRUEBA')}. F1 y Sharpe neto de cada par de acción y semilla por versión y horizonte.",
            f"F1 de {es(m['f1'].min(), 3)} a {es(m['f1'].max(), 3)}. Sharpe neto de {es(m['sharpe'].min(), 2)} a {es(m['sharpe'].max(), 2)}",
            "`results/eval/metricas.csv`",
        ),
        Punto(
            "Alarmas que solo se reportan, sin corregir nada del modelo. F1 mayor que 0,9, Sharpe mayor que 3, F1 igual a 0 y diferencias exactamente 0 en todos los pares.",
            "; ".join(f"{a.alarma}, {es(a.casos)} casos" for a in alarmas.itertuples()),
            "`results/eval/alarmas.csv`",
        ),
    ]


def puntos_cap6_evaluacion(r: dict) -> list[Punto]:
    t = r["eval_triviales"].set_index(["simbolo", "horizonte"])
    resumen = r["eval_resumen"]
    f1 = resumen[(resumen["indicador"] == "f1") & (resumen["simbolo"] == "TODAS")].set_index(["horizonte", "version"])["media"]
    auc, top, franjas, lam = r["eval_auc"], r["eval_top_resumen"], r["eval_franjas"], r["eval_lambdas_resumen"]
    primera = franjas[franjas["franja"] == 0]
    diez = top[top["fraccion"] == 0.10]
    return [
        Punto(
            f"{ref('T_TRIVIALES')}. Referencias triviales recalculadas con las etiquetas de prueba. El F1 medio de cada versión queda por debajo del F1 de predecir siempre 1 en los tres horizontes.",
            "; ".join(
                f"h = {h}, etiquetas 1 {es(t.loc[('TODAS', h), 'proporcion_1'] * 100, 2)} %, F1 siempre 1 {es(t.loc[('TODAS', h), 'f1_siempre_1'], 3)}, accuracy siempre 0 {es(t.loc[('TODAS', h), 'accuracy_siempre_0'], 3)}, F1 medio de las versiones {es(f1.loc[h].min(), 3)} a {es(f1.loc[h].max(), 3)}"
                for h in HORIZONTES_EVALUACION
            ),
            "`results/eval/complementario/triviales.csv`, fila `TODAS`, y `results/eval/resumen.csv`",
            (11,),
            PRUEBA_EVALUACION.format("test_referencias_triviales_a_mano"),
        ),
        Punto(
            f"{ref('T_AUC')}. AUC de prueba, solo diagnóstico.",
            f"Media por versión y horizonte de {es(auc['media'].min(), 3)} a {es(auc['media'].max(), 3)}. Mínimo {es(auc['minimo'].min(), 3)}, máximo {es(auc['maximo'].max(), 3)}",
            "`results/eval/complementario/auc.csv`",
        ),
        Punto(
            f"{ref('T_TOP')}. Precisión del 10 % y del 5 % de muestras con mayor probabilidad frente a la proporción base. No se elige ningún umbral.",
            "; ".join(
                f"h = {f.horizonte}, V{f.version}, 10 % superior {es(f.precision * 100, 2)} % frente a {es(f.proporcion_base * 100, 2)} %"
                for f in diez.itertuples()
            ),
            "`results/eval/complementario/top_resumen.csv`",
            (27,),
            PRUEBA_EVALUACION.format("test_superiores_toma_ceil_y_desempata_por_orden"),
        ),
        Punto(
            f"{ref('T_FRANJAS')}. Peso de la primera franja, de 9:30 a 9:59, en todas las muestras y en el 10 % superior.",
            "; ".join(
                f"h = {f.horizonte}, V{f.version}, {es(f.proporcion_todas * 100, 2)} % de todas y {es(f.proporcion_top10 * 100, 2)} % del 10 % superior"
                for f in primera.itertuples()
            ),
            "`results/eval/complementario/franjas.csv`, franja 0",
        ),
        Punto(
            f"{ref('T_LAMBDA')}. Valores de λ de la versión 3 en los 45 modelos finales. Con todos los λ en 0 la versión 3 es igual a la versión 1. Frente a V1 hay pares con diferencia exactamente 0, que Wilcoxon descarta.",
            "; ".join(f"h = {f.horizonte}, |λ| medio {es(f.absoluto_medio, 4)}, máximo {es(f.absoluto_maximo, 4)}" for f in lam.itertuples())
            + f". n efectivo frente a V1 de {es(r['eval_wilcoxon'].query('base == 1')['n_efectivo'].min())} a {es(r['eval_wilcoxon'].query('base == 1')['n_efectivo'].max())} de 15",
            "`results/eval/complementario/lambdas_resumen.csv` y `results/eval/wilcoxon.csv`, columna `n_efectivo`",
            (12,),
        ),
    ]


PUNTOS = {
    "4.2": puntos_42,
    "4.3": puntos_43,
    "4.4": puntos_44,
    "4.5": puntos_45,
    "4.6": puntos_46,
    "cap5": puntos_cap5,
    "cap6": lambda r, v: [*puntos_cap6(r, v), *puntos_cap6_evaluacion(r)],
}


# Correcciones al Word. Solo comas y puntos en lo que se pega.


def correcciones(r: dict) -> list[dict]:
    des = r["descriptiva"]
    meta = des[des["simbolo"] == "META"].iloc[0]
    otra = des[des["simbolo"] == "AMZN"].iloc[0]
    barras, barras_meta = es(otra["barras"]), es(meta["barras"])
    return [
        {
            "motivo": "Muestra, párrafo de la subsección Muestra. Decisión 1.",
            "borrar": "La muestra se fija en el 99% de la población, 291 892 barras de un minuto por empresa.",
            "pegar": f"La muestra se fija en el 99 % de la población, redondeado a sesiones completas, y comprende las {es(otra['sesiones'])} sesiones desde el {fecha_larga(r['cortes']['primera_sesion'].iloc[0])}, con {barras} barras de un minuto por empresa y {barras_meta} en META.",
        },
        {
            "motivo": "Muestra, segundo paso del procedimiento, párrafo de instrumentos de recolección. Decisión 1.",
            "borrar": "y de las barras limpias se toma la muestra del 99 %, 291 892 barras por empresa.",
            "pegar": f"y de las barras limpias se toma la muestra del 99 %, {barras} barras por empresa y {barras_meta} en META.",
        },
        {
            "motivo": "Secciones de la ficha de Gebru et al. (2021), párrafo de instrumentos de recolección. La fuente tiene siete y el párrafo omite distribución.",
            "borrar": "preprocesamiento, usos y mantenimiento",
            "pegar": "preprocesamiento, usos, distribución y mantenimiento",
        },
        {
            "motivo": "Criterio de Holm frente a las dos líneas base, párrafo de la prueba de hipótesis. Decisión 16.",
            "borrar": "La mejora se declara significativa cuando el p valor corregido es menor que 0,05.",
            "pegar": "En cada horizonte, la mejora se declara significativa cuando el p valor corregido es menor que 0,05 frente a las dos líneas base.",
        },
        {
            "motivo": "Entorno, sin nombrar matplotlib. Decisiones 0 y 17.",
            "borrar": "SciPy 1.18.1 para las pruebas y CUDA 12.8 para el cómputo en GPU",
            "pegar": "SciPy 1.18.1 para las pruebas y CUDA 13.0 para el cómputo en GPU",
        },
        {
            "motivo": "Capítulo II, párrafo que introduce la forma aditiva. Cada capa tiene sus propios λ, notación λ_{l,h} (decisión 12). El Word no contiene la fórmula con λ_h. Este párrafo la describe con palabras.",
            "borrar": "con un parámetro de escala aprendible por cabeza.",
            "pegar": "con un parámetro de escala aprendible por cabeza en cada capa.",
        },
        {
            "motivo": "Capítulo IV, Tabla 4, fila de la fase de modelado. Es la única aparición del símbolo λ en el Word. Decisión 12.",
            "borrar": "la versión 3 con λ igual a cero",
            "pegar": "la versión 3 con todos los λ iguales a cero",
        },
        {
            "motivo": "Capítulo III, párrafo de las condiciones comunes a las tres versiones. Selección, parada temprana y umbral. Decisión 26.",
            "borrar": "evaluadas con el F1 en validación, la parada temprana con paciencia de 5 épocas sobre el F1 en validación y el umbral de decisión de 0,5.",
            "pegar": "evaluadas con la pérdida de entropía cruzada en validación, la parada temprana con paciencia de 5 épocas sobre la pérdida de entropía cruzada en validación y el umbral de decisión igual a la proporción de etiquetas 1 del tramo de entrenamiento de cada acción y horizonte.",
        },
        {
            "motivo": "Definición de parada temprana. La pérdida no es uno de los indicadores del estudio. Decisión 26.",
            "borrar": "cuando el indicador en validación deja de mejorar",
            "pegar": "cuando la pérdida en validación deja de mejorar",
        },
        {
            "motivo": "Capítulo II, párrafo de la evaluación, enumeración de lo que usa este estudio. π_train no cambia el entrenamiento y sí la decisión. Decisión 26.",
            "borrar": "reporta el desbalance de clases sin corregirlo si aparece,",
            "pegar": "reporta el desbalance de clases y no lo corrige en el entrenamiento, lo toma en cuenta al decidir mediante el umbral igual a la proporción de etiquetas 1 del tramo de entrenamiento,",
        },
        {
            "motivo": "Capítulo II, definición de retorno. La primera barra de cada sesión usa su apertura y su cierre, sin el salto nocturno, como se declara en 4.4. Decisión 4.",
            "borrar": "Variación logarítmica del precio de cierre entre dos barras consecutivas.",
            "pegar": "Variación logarítmica del precio de cierre entre dos barras consecutivas. En la primera barra de cada sesión, variación logarítmica entre su apertura y su cierre.",
        },
        {
            "motivo": "Capítulo III, segundo paso del procedimiento, párrafo de instrumentos de recolección. La limpieza descarta el posmercado de las 7 sesiones cortas, como se declara en 4.4. Decisión 2.",
            "borrar": "elimina las barras duplicadas, ordena por marca de tiempo",
            "pegar": "elimina las barras duplicadas y las de fuera de la sesión regular, ordena por marca de tiempo",
        },
    ]


# Escritura.


def bloque(generada: str, manual: str) -> str:
    return (
        f"{INICIO_GENERADA}\n{generada.rstrip()}\n{FIN_GENERADA}\n\n"
        f"{INICIO_MANUAL}\n{manual.rstrip()}\n{FIN_MANUAL}\n"
    )


def leer_manual(ruta: Path, inicial: str) -> str:
    """Devuelve el bloque manual existente. Rechaza un archivo con marcadores dañados."""
    if not ruta.exists():
        return inicial
    texto = ruta.read_text(encoding="utf-8")
    if any(texto.count(m) != 1 for m in (INICIO_GENERADA, FIN_GENERADA, INICIO_MANUAL, FIN_MANUAL)):
        raise ValueError(f"Marcadores dañados en {ruta}. Se corrige a mano antes de regenerar.")
    return texto.split(INICIO_MANUAL)[1].split(FIN_MANUAL)[0].strip("\n") + "\n"


def escribir(ruta: Path, texto: str) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(texto, encoding="utf-8", newline="\n")


def escribir_con_manual(ruta: Path, generada: str, inicial: str) -> None:
    escribir(ruta, bloque(generada, leer_manual(ruta, inicial)))


def texto_decisiones(numeros_decision: list[int]) -> str:
    lineas = (RAIZ / "docs/DECISIONES.md").read_text(encoding="utf-8").splitlines()
    salida = []
    for n in numeros_decision:
        coincidencias = [l for l in lineas if l.startswith(f"- **{n}. ")]
        if len(coincidencias) != 1:
            raise ValueError(f"Decisión {n} no encontrada en docs/DECISIONES.md")
        salida.append(coincidencias[0])
    return "\n".join(salida)


def criterios_incrustados() -> str:
    texto = (RAIZ / "docs/criterios_exito.md").read_text(encoding="utf-8")
    return re.sub(r"^(#+) ", r"\1## ", texto, flags=re.M).strip()


def contenido_generado(seccion, puntos: list[Punto]) -> str:
    partes = [f"# {seccion.nombre}\n", "## Puntos, en el orden del texto\n"]
    if not puntos:
        partes.append("Sin puntos generados todavía.\n")
    for i, p in enumerate(puntos, 1):
        decision = ", ".join(str(d) for d in p.decision) or "no aplica"
        partes.append(
            f"{i}. {p.hecho}\n"
            f"   - Cifra: {p.cifra}\n"
            f"   - Fuente: {p.fuente}\n"
            f"   - Decisión: {decision}\n"
            f"   - Control: {p.control}\n"
        )
    citadas = sorted({d for p in puntos for d in p.decision})
    if citadas:
        partes.append(f"\n## Decisiones citadas, texto literal de docs/DECISIONES.md\n\n{texto_decisiones(citadas)}\n")
    if seccion.clave == "4.3":
        partes.append(f"\n## Criterios de éxito, texto literal de docs/criterios_exito.md\n\n{criterios_incrustados()}\n")
    return "\n".join(partes)


def sincronizar_carpeta(carpeta: Path, esperados: set[str]) -> None:
    """figuras/ y tablas/ son generadas por completo. Quita lo que ya no está registrado."""
    carpeta.mkdir(parents=True, exist_ok=True)
    for archivo in carpeta.iterdir():
        if archivo.name not in esperados:
            archivo.unlink()


def construir_figuras(seccion, destino: Path) -> None:
    carpeta = destino / seccion.carpeta / "figuras"
    items = [i for i in ITEMS if i.seccion == seccion.clave and i.tipo == "figura"]
    existentes = [i for i in items if i.archivo]
    sincronizar_carpeta(carpeta, {i.archivo for i in existentes} | {"figuras.md"})
    for item in existentes:
        shutil.copyfile(RAIZ / item.origen / item.archivo, carpeta / item.archivo)
    partes = [f"# Figuras de {seccion.nombre}\n"]
    if not items:
        partes.append("Sin figuras registradas.\n")
    for item in items:
        if item.archivo:
            partes.append(
                f"## {ref(item.identificador)}\n\n- Archivo: `{item.archivo}`\n- Título propuesto: {item.titulo}\n"
                f"- Nota propuesta: {item.nota}\n- Qué muestra: {item.muestra}\n- Script: `{item.script}`\n"
            )
        else:
            partes.append(f"## {ref(item.identificador)}\n\n- Estado: planeada, sin archivo\n- Título propuesto: {item.titulo}\n")
    escribir(carpeta / "figuras.md", "\n".join(partes))


def construir_tablas(seccion, destino: Path, r: dict) -> None:
    carpeta = destino / seccion.carpeta / "tablas"
    items = [i for i in ITEMS if i.seccion == seccion.clave and i.tipo == "tabla"]
    existentes = [i for i in items if i.archivo]
    sincronizar_carpeta(carpeta, {i.archivo for i in existentes} | {"tablas.md"})
    for item in existentes:
        CONSTRUCTORES_TABLA[item.archivo](r).to_csv(
            carpeta / item.archivo, sep=";", index=False, encoding="utf-8-sig", lineterminator="\n"
        )
    partes = [f"# Tablas de {seccion.nombre}\n"]
    if not items:
        partes.append("Sin tablas registradas.\n")
    for item in items:
        if item.archivo:
            partes.append(
                f"## {ref(item.identificador)}\n\n- Archivo: `{item.archivo}`\n- Título: {item.titulo}\n"
                f"- Nota: {item.nota}\n- Qué muestra: {item.muestra}\n- Script: `{item.script}`\n"
            )
        else:
            partes.append(f"## {ref(item.identificador)}\n\n- Estado: planeada, sin archivo\n- Título: {item.titulo}\n")
    escribir(carpeta / "tablas.md", "\n".join(partes))


def construir_pendientes(seccion, destino: Path) -> None:
    planeadas = [i for i in ITEMS if i.seccion == seccion.clave and not i.archivo]
    lista = "\n".join(f"- {ref(i.identificador)}, {i.titulo}" for i in planeadas) or "- Ninguna."
    generada = f"# Pendientes de {seccion.nombre}\n\n## Tablas y figuras planeadas sin archivo\n\n{lista}\n\n## Dudas abiertas"
    escribir_con_manual(destino / seccion.carpeta / "pendientes.md", generada, PENDIENTES_MANUAL[seccion.clave])


def construir_correcciones(seccion, destino: Path, r: dict) -> None:
    partes = [
        "# Correcciones pendientes a los capítulos II, III y IV\n",
        "Texto exacto de `Informe de tesis.docx`. Cada bloque se busca y se reemplaza una vez.\n",
    ]
    for i, c in enumerate(correcciones(r), 1):
        partes.append(f"## Corrección {i}\n\n{c['motivo']}\n\nBorrar:\n\n> {c['borrar']}\n\nPegar:\n\n> {c['pegar']}\n")
    escribir_con_manual(destino / seccion.carpeta / "CORRECCIONES.md", "\n".join(partes), "- Sin notas.\n")


def construir_referencias(seccion, destino: Path) -> None:
    def lista(referencias):
        return "\n".join(f"- {x.apa}\n  - Estado: {x.verificacion}\n  - Uso: {x.uso}" for x in referencias)

    generada = (
        "# Referencias\n\n## Nuevas, en APA 7\n\n"
        f"{lista(REFERENCIAS_NUEVAS)}\n\n## Ya en la lista del informe, usadas por este paquete\n\n{lista(REFERENCIAS_EXISTENTES)}\n"
    )
    escribir_con_manual(destino / seccion.carpeta / "REFERENCIAS.md", generada, "- Sin notas.\n")


def texto_indice() -> str:
    filas = "\n".join(f"| {s.nombre} | `{s.carpeta}/` | {s.estado} | {s.iteracion} |" for s in SECCIONES)
    return (
        "# Índice del paquete del informe\n\n"
        "| Sección del informe | Carpeta | Estado | Iteración que la alimenta |\n|---|---|---|---|\n"
        f"{filas}\n\nEstados posibles: {', '.join(ESTADOS)}.\n"
    )


def texto_numeracion() -> str:
    asignados = numeros()
    filas = "\n".join(
        f"| {i.identificador} | {asignados[i.identificador]} | {i.seccion} | "
        f"{'`' + i.archivo + '`' if i.archivo else 'planeada, sin archivo'} | {i.titulo} |"
        for i in ITEMS
    )
    primera = PRIMERA_TABLA + sum(i.tipo == "tabla" for i in ITEMS)
    filas += "".join(
        f"\n| {clave} | Tabla {primera + n} | anexos | `{fuente}` | {titulo} |"
        for n, (clave, titulo, fuente) in enumerate(ANEXOS)
    )
    return (
        "# Numeración de tablas y figuras\n\n"
        "El informe ya tiene las Tablas 1 a 4 y la Figura 1. El número final sale del orden de `ITEMS` en "
        "`src/paquete/registro.py`, de modo que una entrada nueva en medio desplaza a las siguientes.\n\n"
        "| Identificador provisional | Número final | Sección | Archivo | Título propuesto |\n|---|---|---|---|---|\n"
        f"{filas}\n"
    )


README = f"""# Paquete del informe

Cada carpeta contiene lo necesario para redactar su sección sin leer el resto del repositorio.

## Organización

- `INDICE.md`, estado de cada sección.
- `numeracion.md`, registro único de tablas y figuras.
- Carpetas de sección (4.2 a 4.6, capítulos V y VI), con `CONTENIDO.md`, `figuras/`, `tablas/` y `pendientes.md`.
- `cap3_correcciones/CORRECCIONES.md`, texto exacto a borrar y a pegar en los capítulos II, III y IV.
- `referencias/REFERENCIAS.md`, referencias nuevas con su estado de verificación.

## Cómo se regenera

Desde la raíz del repositorio, después de correr `python -m src.eda.analisis`, `python -m src.eda.sensibilidad`, `python -m src.data.build`, `python -m src.garch.build` y `python -m src.models.build`, y con `results/train/configs.json` ya sorteado:

```bash
python -m src.paquete.build
```

Lee `results/eda/`, `results/prep/`, `results/garch/`, `results/models/`, `results/train/configs.json`, `docs/DECISIONES.md`, `docs/criterios_exito.md`, `docs/PROGRESO.md`, `data/raw/manifest.csv` y `data/reports/resumen_validacion.md`.

## Qué se edita a mano

- El bloque entre `{INICIO_MANUAL}` y `{FIN_MANUAL}`. El build lo conserva. Si los marcadores se dañan, el build se detiene sin escribir ese archivo.
- `src/paquete/registro.py`, para registrar tablas y figuras nuevas y cambiar estados. `INDICE.md`, `numeracion.md`, `figuras/` y `tablas/` se reescriben enteros, así que editarlos directamente no dura.

## Formato de las tablas

CSV separado por punto y coma, UTF-8 con BOM, decimales con coma y espacio como separador de miles. Valor p menor que 0,001 se escribe `< 0,001`. Redondeo. Retorno medio a 5 decimales en porcentaje, desviación a 4, volatilidad realizada a 3, asimetría a 3, curtosis a 2, estadístico LM a 1, autocorrelación a 3, proporciones a 2.
"""


def construir(destino: Path = DESTINO) -> None:
    r = cargar_resultados()
    v = leer_validacion()
    destino.mkdir(parents=True, exist_ok=True)
    escribir(destino / "README.md", README)
    escribir(destino / "INDICE.md", texto_indice())
    escribir(destino / "numeracion.md", texto_numeracion())
    for seccion in SECCIONES:
        construir_pendientes(seccion, destino)
        if seccion.clave == "cap3":
            construir_correcciones(seccion, destino, r)
            continue
        if seccion.clave == "ref":
            construir_referencias(seccion, destino)
            continue
        puntos = PUNTOS[seccion.clave](r, v) if seccion.clave in PUNTOS else []
        escribir_con_manual(
            destino / seccion.carpeta / "CONTENIDO.md",
            contenido_generado(seccion, puntos),
            CONTENIDO_MANUAL[seccion.clave],
        )
        construir_figuras(seccion, destino)
        construir_tablas(seccion, destino, r)


if __name__ == "__main__":
    construir()
    print(f"Paquete regenerado en {DESTINO}")
