"""Diagnóstico del techo (equipo 0). Modelos simples, etiquetas barajadas y revisión de alineación.

Uso: python -m src.lab.diagnostico [--simbolos META,NVDA] [--solo-consolidar] [--solo-volatilidad]

Solo usa las filas de entrenamiento y de V-a con h = 20. Nunca toca filas de V-b. Corre en CPU, sin
la GPU del laboratorio. Escribe results/lab/diagnostico/*.csv.

Modelos
* Constante. Predice π_train en toda fila, referencia de la pérdida sin información.
* Logística con L2, en PyTorch (float64, L-BFGS de lote completo), con estandarización con estadísticos
  de entrenamiento. La penalización se elige en una grilla por pérdida en V-a, como el Transformer elige
  su época por pérdida en V-a.
* Gradient boosting por histogramas en numpy. Árboles de profundidad 3, tasa 0,05, 32 cortes por
  cuantiles de entrenamiento, L2 = 1 en las hojas, hessiano mínimo 10 por hoja. El número de árboles se
  elige por pérdida logística en V-a (máximo 1500, se detiene tras 100 árboles sin mejora).

Entradas, siempre las mismas cuatro de la primera iteración en la ventana de 60 barras que termina en t
* plana. Las 60 x 4 entradas estandarizadas (240 columnas). plana_g agrega las 60 g(σ²) (300 columnas).
* resumen. Estadísticos simples de la ventana (ver resumenes). resumen_g agrega g en t y su media.

Etiquetas barajadas. Permutación de las etiquetas de entrenamiento con cinco semillas (12345 a 12349) en
resumen y con la primera en plana. V-a conserva sus etiquetas reales.
"""

import argparse
import math
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from src.eda.datos import RAIZ, leer_crudas
from src.lab.datos import BASE_Z, calcular_entradas, cargar_tabla, filas_por_tramo

SALIDA = RAIZ / "results/lab/diagnostico"
H = 20
LONGITUD = 60
COSTO = 0.0005
SIMBOLOS = ("META", "NVDA")
SEMILLAS_BARAJADO = (12345, 12346, 12347, 12348, 12349)
GRILLA_L2 = (1e-5, 1e-3, 1e-1, 1.0, 10.0)


# ---------------------------------------------------------------- datos

def preparar(simbolo: str, tabla: pd.DataFrame | None = None) -> dict:
    """Ventanas de entrenamiento y de V-a. Las filas de V-b no salen de aquí."""
    tabla = cargar_tabla(simbolo) if tabla is None else tabla
    entradas = calcular_entradas(tabla)
    filas = filas_por_tramo(tabla, entradas, LONGITUD)
    x = entradas[list(BASE_Z)].to_numpy(dtype=np.float32)
    g = tabla["g_varianza"].to_numpy(dtype=np.float32)
    y = tabla[f"etiqueta_h{H}"].to_numpy(dtype=np.float64, na_value=np.nan)
    tramo = tabla["tramo"].to_numpy()
    salida = {"simbolo": simbolo, "tabla": tabla, "x": x, "g": g}
    for nombre in ("entrenamiento", "va"):
        f = filas[(nombre, H)]
        if not (tramo[f] == nombre).all() or np.isnan(y[f]).any():
            raise ValueError(f"{simbolo}: filas de {nombre} fuera de su tramo o sin etiqueta")
        salida[nombre] = {"filas": f, "y": y[f]}
    return salida


def indices_ventana(filas: np.ndarray, longitud: int = LONGITUD) -> np.ndarray:
    """La misma fórmula que DatosAccion.ventanas, filas i-L+1..i."""
    return filas[:, None] + np.arange(1 - longitud, 1)


def plana(x: np.ndarray, g: np.ndarray, filas: np.ndarray, con_g: bool) -> np.ndarray:
    indices = indices_ventana(filas)
    partes = [x[indices].reshape(len(filas), -1)]
    if con_g:
        partes.append(g[indices])
    return np.concatenate(partes, axis=1)


def resumenes(x: np.ndarray, g: np.ndarray, filas: np.ndarray, con_g: bool) -> pd.DataFrame:
    """Último valor, medias, desviación y extremos de la ventana. Solo barras <= t."""
    w = x[indices_ventana(filas)].astype(np.float64)  # (n, 60, 4)
    r, rango, vol, minuto = (w[:, :, k] for k in range(4))
    columnas = {
        "retorno_1": r[:, -1],
        "retorno_5": r[:, -5:].sum(1),
        "retorno_15": r[:, -15:].sum(1),
        "retorno_60": r.sum(1),
        "retorno_desv_15": r[:, -15:].std(1),
        "retorno_desv_60": r.std(1),
        "retorno_max_60": r.max(1),
        "retorno_min_60": r.min(1),
        "rango_1": rango[:, -1],
        "rango_media_5": rango[:, -5:].mean(1),
        "rango_media_60": rango.mean(1),
        "rango_desv_60": rango.std(1),
        "volumen_1": vol[:, -1],
        "volumen_media_5": vol[:, -5:].mean(1),
        "volumen_media_60": vol.mean(1),
        "volumen_desv_60": vol.std(1),
        "minuto_1": minuto[:, -1],
        "minuto_1_cuadrado": minuto[:, -1] ** 2,
    }
    if con_g:
        gw = g[indices_ventana(filas)].astype(np.float64)
        columnas["g_1"] = gw[:, -1]
        columnas["g_media_60"] = gw.mean(1)
    return pd.DataFrame(columnas)


def matrices(datos: dict, entradas: str) -> tuple[np.ndarray, np.ndarray]:
    con_g = entradas.endswith("_g")
    funcion = plana if entradas.startswith("plana") else resumenes
    tr, va = (np.asarray(funcion(datos["x"], datos["g"], datos[t]["filas"], con_g), dtype=np.float64)
              for t in ("entrenamiento", "va"))
    if not (np.isfinite(tr).all() and np.isfinite(va).all()):
        raise ValueError("Hay entradas no finitas")
    return tr, va


# ---------------------------------------------------------------- métricas

def perdida_logistica(logits: np.ndarray, y: np.ndarray) -> float:
    """Entropía cruzada binaria media desde logits, estable."""
    logits = np.asarray(logits, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))


def auc(puntaje: np.ndarray, y: np.ndarray) -> float:
    """Misma fórmula que src.train.bucle.calcular_auc, empates con rango promedio."""
    real = np.asarray(y) == 1
    positivos, negativos = real.sum(), (~real).sum()
    return float((rankdata(np.asarray(puntaje, dtype=np.float64))[real].sum() - positivos * (positivos + 1) / 2)
                 / (positivos * negativos))


def logit(p: float) -> float:
    return math.log(p / (1 - p))


# ---------------------------------------------------------------- logística

def estandarizar(entrenamiento: np.ndarray, *otros: np.ndarray) -> list[np.ndarray]:
    media = entrenamiento.mean(0)
    desviacion = entrenamiento.std(0, ddof=1)
    desviacion[~(desviacion > 0)] = 1.0
    return [(m - media) / desviacion for m in (entrenamiento, *otros)]


def ajustar_logistica(x: np.ndarray, y: np.ndarray, l2: float, iteraciones: int = 500) -> tuple[np.ndarray, float]:
    """Minimiza BCE media + l2/2 ||w||² (sin penalizar el sesgo) con L-BFGS de lote completo en CPU."""
    xt = torch.as_tensor(x, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([logit(float(np.clip(y.mean(), 1e-6, 1 - 1e-6)))], dtype=torch.float64, requires_grad=True)
    optimizador = torch.optim.LBFGS([w, b], lr=1.0, max_iter=iteraciones, history_size=20,
                                    tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def cierre():
        optimizador.zero_grad()
        perdida = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + 0.5 * l2 * (w @ w)
        perdida.backward()
        return perdida

    optimizador.step(cierre)
    return w.detach().numpy().copy(), float(b.detach().item())


def logistica(x_tr, y_tr, x_va, y_va, grilla=GRILLA_L2) -> list[dict]:
    """Una fila por penalización. La elegida es la de menor pérdida en V-a."""
    x_tr, x_va = estandarizar(x_tr, x_va)
    filas = []
    for l2 in grilla:
        w, b = ajustar_logistica(x_tr, y_tr, l2)
        z_tr, z_va = x_tr @ w + b, x_va @ w + b
        filas.append({"hiperparametro": f"l2={l2:g}", "perdida_entrenamiento": perdida_logistica(z_tr, y_tr),
                      "perdida_va": perdida_logistica(z_va, y_va), "auc_va": auc(z_va, y_va)})
    mejor = min(range(len(filas)), key=lambda i: filas[i]["perdida_va"])
    for i, f in enumerate(filas):
        f["elegida"] = i == mejor
    return filas


# ---------------------------------------------------------------- boosting por histogramas

def cuantizar(entrenamiento: np.ndarray, *otros: np.ndarray, cortes: int = 32) -> list[np.ndarray]:
    """Bins por cuantiles de entrenamiento. Devuelve matrices uint8 en orden Fortran (columnas contiguas)."""
    salida = [np.empty(m.shape, dtype=np.uint8, order="F") for m in (entrenamiento, *otros)]
    cuantiles = np.linspace(0, 1, cortes + 1)[1:-1]
    for j in range(entrenamiento.shape[1]):
        bordes = np.unique(np.quantile(entrenamiento[:, j], cuantiles))
        for destino, m in zip(salida, (entrenamiento, *otros)):
            destino[:, j] = np.searchsorted(bordes, m[:, j], side="right")
    return salida


class Arbol:
    def __init__(self, profundidad: int):
        self.profundidad = profundidad
        self.variable = [np.full(2 ** n, -1, dtype=np.int64) for n in range(profundidad)]
        self.corte = [np.zeros(2 ** n, dtype=np.int64) for n in range(profundidad)]
        self.hojas = np.zeros(2 ** profundidad)

    def nodo_de(self, b: np.ndarray) -> np.ndarray:
        """Una fila va a la derecha si su bin es mayor que el corte. Sin división, va a la izquierda."""
        nodo = np.zeros(len(b), dtype=np.int64)
        filas = np.arange(len(b))
        for n in range(self.profundidad):
            variable = self.variable[n][nodo]
            valor = b[filas, np.maximum(variable, 0)]
            nodo = 2 * nodo + ((variable >= 0) & (valor > self.corte[n][nodo]))
        return nodo

    def predecir(self, b: np.ndarray) -> np.ndarray:
        return self.hojas[self.nodo_de(b)]


def construir_arbol(b: np.ndarray, gradiente: np.ndarray, hessiano: np.ndarray, profundidad: int, cortes: int,
                    l2: float, hessiano_minimo: float) -> tuple[Arbol, np.ndarray]:
    """Crece nivel por nivel con histogramas de gradiente y hessiano. Devuelve el árbol y la hoja de cada fila."""
    arbol = Arbol(profundidad)
    nodo = np.zeros(len(b), dtype=np.int64)
    for n in range(profundidad):
        nodos = 2 ** n
        base = nodo * cortes
        mejor_ganancia = np.zeros(nodos)
        G = np.bincount(nodo, weights=gradiente, minlength=nodos)
        Hs = np.bincount(nodo, weights=hessiano, minlength=nodos)
        padre = G ** 2 / (Hs + l2)
        for j in range(b.shape[1]):
            indice = base + b[:, j]
            hg = np.bincount(indice, weights=gradiente, minlength=nodos * cortes).reshape(nodos, cortes)
            hh = np.bincount(indice, weights=hessiano, minlength=nodos * cortes).reshape(nodos, cortes)
            gi, hi = hg.cumsum(1)[:, :-1], hh.cumsum(1)[:, :-1]  # izquierda: bin <= corte
            gd, hd = G[:, None] - gi, Hs[:, None] - hi
            ganancia = gi ** 2 / (hi + l2) + gd ** 2 / (hd + l2) - padre[:, None]
            ganancia[(hi < hessiano_minimo) | (hd < hessiano_minimo)] = -np.inf
            corte = ganancia.argmax(1)
            valor = ganancia[np.arange(nodos), corte]
            mejora = valor > mejor_ganancia + 1e-12
            mejor_ganancia[mejora] = valor[mejora]
            arbol.variable[n][mejora] = j
            arbol.corte[n][mejora] = corte[mejora]
        variable = arbol.variable[n][nodo]
        valor = b[np.arange(len(b)), np.maximum(variable, 0)]
        nodo = 2 * nodo + ((variable >= 0) & (valor > arbol.corte[n][nodo]))
    hojas = 2 ** profundidad
    G = np.bincount(nodo, weights=gradiente, minlength=hojas)
    Hs = np.bincount(nodo, weights=hessiano, minlength=hojas)
    arbol.hojas = -G / (Hs + l2)
    return arbol, nodo


def boosting(b_tr, y_tr, b_va, y_va, profundidad=3, tasa=0.05, max_arboles=1500, paciencia=100, cortes=32,
             l2=1.0, hessiano_minimo=10.0) -> dict:
    """Devuelve la curva de pérdida en V-a por número de árboles y las métricas del número elegido."""
    inicio = logit(float(np.clip(y_tr.mean(), 1e-6, 1 - 1e-6)))
    z_tr = np.full(len(y_tr), inicio)
    z_va = np.full(len(y_va), inicio)
    curva = [perdida_logistica(z_va, y_va)]
    mejor, mejor_z_va, mejor_perdida_tr = 0, z_va.copy(), perdida_logistica(z_tr, y_tr)
    for t in range(1, max_arboles + 1):
        p = 1 / (1 + np.exp(-z_tr))
        arbol, nodo = construir_arbol(b_tr, p - y_tr, p * (1 - p), profundidad, cortes, l2, hessiano_minimo)
        z_tr += tasa * arbol.hojas[nodo]
        z_va += tasa * arbol.predecir(b_va)
        curva.append(perdida_logistica(z_va, y_va))
        if curva[-1] < curva[mejor]:
            mejor, mejor_z_va, mejor_perdida_tr = t, z_va.copy(), perdida_logistica(z_tr, y_tr)
        elif t - mejor >= paciencia:
            break
    return {"arboles": mejor, "arboles_corridos": len(curva) - 1, "curva_va": curva,
            "perdida_entrenamiento": mejor_perdida_tr, "perdida_va": curva[mejor], "auc_va": auc(mejor_z_va, y_va)}


# ---------------------------------------------------------------- alineación

def futuro_por_marca(tabla: pd.DataFrame, filas: np.ndarray, h: int = H) -> tuple[np.ndarray, np.ndarray]:
    """Fila de t+h buscada por marca de tiempo, como src.data.etiquetas, y no por posición."""
    ts = tabla["timestamp"]
    posicion = pd.Series(np.arange(len(tabla)), index=ts)
    futuro = posicion.reindex(pd.DatetimeIndex(ts.iloc[filas]) + pd.Timedelta(minutes=h)).to_numpy()
    existe = ~np.isnan(futuro)
    return np.where(existe, futuro, 0).astype(np.int64), existe


def controles_alineacion(datos: dict, crudas: pd.DataFrame | None = None,
                         normalizacion: pd.DataFrame | None = None) -> pd.DataFrame:
    """En todas las filas de entrenamiento y V-a, la ventana termina en t, la entrada en t solo usa cierres
    hasta t, y la etiqueta es ln(close[t+h]/close[t]) > costo con t+h posterior a t y en la misma sesión."""
    tabla = datos["tabla"]
    sesion, close, tramo = tabla["sesion"].to_numpy(), tabla["close"].to_numpy(), tabla["tramo"].to_numpy()
    instante = tabla["timestamp"].astype("int64").to_numpy()
    grilla = tabla["grilla"].to_numpy()
    filas = np.concatenate([datos["entrenamiento"]["filas"], datos["va"]["filas"]])
    y = np.concatenate([datos["entrenamiento"]["y"], datos["va"]["y"]])
    n = len(filas)
    indices = indices_ventana(filas)
    futuro, existe = futuro_por_marca(tabla, filas)
    ln = np.log(close[futuro] / close[filas])
    controles = [
        ("ventana_termina_en_t", (indices[:, -1] == filas).sum(), n),
        ("ventana_de_60_contigua", (grilla[indices[:, -1]] - grilla[indices[:, 0]] == LONGITUD - 1).sum(), n),
        ("t_mas_h_existe", existe.sum(), n),
        ("t_mas_h_posterior_a_t", (existe & (instante[futuro] > instante[filas])).sum(), n),
        ("t_mas_h_misma_sesion", (existe & (sesion[futuro] == sesion[filas])).sum(), n),
        ("t_mas_h_mismo_tramo", (existe & (tramo[futuro] == tramo[filas])).sum(), n),
        ("t_mas_h_es_fila_t_mas_h", (existe & (futuro - filas == H)).sum(), n),
        ("etiqueta_igual_ln_cierres", (existe & ((ln > COSTO).astype(float) == y)).sum(), n),
        (f"retorno_h{H}_igual_ln_cierres",
         (existe & np.isclose(tabla[f"retorno_h{H}"].to_numpy()[filas], ln, rtol=0, atol=1e-12)).sum(), n),
    ]
    # La entrada retorno en t es ln(close[t]/close[t-1]), salvo la primera barra de la sesión (cierre/apertura)
    no_primera = filas[sesion[filas] == sesion[filas - 1]]
    retorno = tabla["retorno"].to_numpy()
    controles.append(("retorno_en_t_usa_close_t_y_t_menos_1",
                      np.isclose(retorno[no_primera], np.log(close[no_primera] / close[no_primera - 1]),
                                 rtol=0, atol=1e-12).sum(), len(no_primera)))
    if normalizacion is not None:
        stats = normalizacion.set_index(["simbolo", "caracteristica"]).loc[datos["simbolo"]]
        for columna in ("retorno", "rango", "log_volumen", "minuto"):
            z = (tabla[columna].to_numpy(dtype=np.float64)[filas] - stats.loc[columna, "media"]) / stats.loc[columna, "desviacion"]
            controles.append((f"{columna}_z_en_t_es_{columna}_en_t_normalizado",
                              np.isclose(tabla[f"{columna}_z"].to_numpy()[filas], z, rtol=0, atol=1e-9).sum(), n))
    if crudas is not None:
        cierre_crudo = crudas.set_index("timestamp")["close"]
        ts = tabla["timestamp"]
        c_t = cierre_crudo.reindex(pd.DatetimeIndex(ts.iloc[filas])).to_numpy()
        c_h = cierre_crudo.reindex(pd.DatetimeIndex(ts.iloc[futuro])).to_numpy()
        controles.append(("cierres_iguales_a_data_raw", (existe & (c_t == close[filas]) & (c_h == close[futuro])).sum(), n))
        controles.append(("etiqueta_igual_ln_cierres_data_raw", (existe & ((np.log(c_h / c_t) > COSTO).astype(float) == y)).sum(), n))
    return pd.DataFrame([{"simbolo": datos["simbolo"], "horizonte": H, "control": k, "filas_que_cumplen": int(v),
                          "filas_revisadas": int(m), "cumple_todo": int(v) == int(m)} for k, v, m in controles])


def ejemplos_alineacion(datos: dict) -> pd.DataFrame:
    """Tres ejemplos. Una sesión de entrenamiento al abrir, otra de entrenamiento en la última barra
    etiquetable antes del cierre, y una de V-a a mitad de sesión."""
    tabla = datos["tabla"]
    ts, sesion, close = tabla["timestamp"], tabla["sesion"].to_numpy(), tabla["close"].to_numpy()
    tramo, minuto = tabla["tramo"].to_numpy(), tabla["minuto"].to_numpy()
    entrenamiento, va = datos["entrenamiento"]["filas"], datos["va"]["filas"]
    sesiones_tr, sesiones_va = pd.unique(sesion[entrenamiento]), pd.unique(sesion[va])
    en_sesion = lambda filas, s: filas[sesion[filas] == s]
    apertura = en_sesion(entrenamiento, sesiones_tr[len(sesiones_tr) // 3])
    apertura = int(apertura[minuto[apertura] == 0][0])
    cierre = int(en_sesion(entrenamiento, sesiones_tr[2 * len(sesiones_tr) // 3])[-1])
    medio = en_sesion(va, sesiones_va[len(sesiones_va) // 2])
    medio = int(medio[len(medio) // 2])
    ejemplos = []
    for nombre, i in (("apertura", apertura), ("cierre", cierre), ("va_mitad", medio)):
        j = int(futuro_por_marca(tabla, np.array([i]))[0][0])
        ultimo = int(np.flatnonzero(sesion == sesion[i])[-1])
        ejemplos.append({
            "simbolo": datos["simbolo"], "ejemplo": nombre, "tramo": tramo[i], "fila_t": i,
            "inicio_ventana": ts.iloc[i - LONGITUD + 1].isoformat(), "sesion_inicio_ventana": sesion[i - LONGITUD + 1],
            "fin_ventana": ts.iloc[i].isoformat(), "t": ts.iloc[i].isoformat(), "sesion_t": sesion[i],
            "minuto_t": int(minuto[i]), "t_mas_h": ts.iloc[j].isoformat(), "sesion_t_mas_h": sesion[j],
            "ultima_barra_sesion": ts.iloc[ultimo].isoformat(), "close_t": close[i], "close_t_mas_h": close[j],
            "ln_cierres": float(np.log(close[j] / close[i])),
            "etiqueta_calculada": int(np.log(close[j] / close[i]) > COSTO),
            "etiqueta_tabla": int(tabla[f"etiqueta_h{H}"].iloc[i]),
            "fila_t_mas_1_valida": bool(tabla[f"valida_h{H}"].iloc[i + 1]),
        })
    return pd.DataFrame(ejemplos)


# ---------------------------------------------------------------- volatilidad y etiqueta

def analizar_volatilidad(datos: dict, deciles: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AUC en V-a de puntajes de magnitud del movimiento, sin entrenar nada, y proporción de etiquetas 1
    por decil de g_varianza en entrenamiento (cortes de entrenamiento). Explica el AUC de las etiquetas
    barajadas: con umbral fijo mayor que 0, la etiqueta 1 depende de la volatilidad."""
    tabla = datos["tabla"]
    retorno = tabla["retorno"].to_numpy(dtype=np.float64)
    puntajes = []
    for tramo in ("entrenamiento", "va"):
        filas, y = datos[tramo]["filas"], datos[tramo]["y"]
        indices = indices_ventana(filas)
        candidatos = {
            "g_varianza_en_t": datos["g"][filas],
            "rango_z_media_ventana": datos["x"][indices, 1].mean(1),
            "abs_retorno_media_ventana": np.abs(retorno[indices]).mean(1),
        }
        for nombre, puntaje in candidatos.items():
            puntajes.append({"simbolo": datos["simbolo"], "horizonte": H, "tramo": tramo, "puntaje": nombre,
                             "auc": auc(puntaje, y), "muestras": len(y)})
    filas, y = datos["entrenamiento"]["filas"], datos["entrenamiento"]["y"]
    g = datos["g"][filas].astype(np.float64)
    bordes = np.quantile(g, np.linspace(0, 1, deciles + 1)[1:-1])
    decil = np.searchsorted(bordes, g, side="right")
    proporciones = pd.DataFrame({"decil": decil + 1, "g": g, "y": y}).groupby("decil").agg(
        g_min=("g", "min"), g_max=("g", "max"), muestras=("y", "size"), proporcion_1=("y", "mean")).reset_index()
    proporciones.insert(0, "simbolo", datos["simbolo"])
    proporciones.insert(1, "tramo", "entrenamiento")
    return pd.DataFrame(puntajes), proporciones


# ---------------------------------------------------------------- referencias del Transformer

def referencias_v1() -> pd.DataFrame:
    filas = []
    lab = RAIZ / "results/lab/registro_corridas.csv"
    if lab.exists():
        r = pd.read_csv(lab)
        r = r[(r.variante == "ref") & (r.version == 1) & (r.horizonte == H) & (r.max_epocas == 8) & (r.paciencia == 3)]
        for _, f in r.iterrows():
            filas.append({"fuente": "laboratorio_ref_e8_p3", "simbolo": f.simbolo, "semilla": f.semilla,
                          "perdida_va": f.perdida_va, "auc_va": f.auc_va})
    p = pd.read_csv(RAIZ / "results/train/registro_corridas.csv")
    p = p[(p.version == 1) & (p.horizonte == H) & p.semilla.isin([0, 1, 2]) & p.simbolo.isin(SIMBOLOS)]
    for _, f in p.iterrows():
        filas.append({"fuente": "primera_iteracion_e50_p5", "simbolo": f.simbolo, "semilla": f.semilla,
                      "perdida_va": f.perdida_validacion, "auc_va": f.auc_validacion})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- principal

def diagnosticar(simbolo: str, log=partial(print, flush=True)) -> tuple[list[dict], dict, pd.DataFrame, pd.DataFrame]:
    datos = preparar(simbolo)
    global_ = controles_alineacion(datos, leer_crudas(simbolo), pd.read_csv(RAIZ / "data/processed/normalizacion.csv"))
    ejemplos = ejemplos_alineacion(datos)
    if not global_.cumple_todo.all():
        log(f"{simbolo}: falla la alineación. {global_.to_dict('records')}")
    y_tr, y_va = datos["entrenamiento"]["y"], datos["va"]["y"]
    comunes = {"simbolo": simbolo, "horizonte": H, "muestras_entrenamiento": len(y_tr), "muestras_va": len(y_va),
               "proporcion_1_entrenamiento": y_tr.mean(), "proporcion_1_va": y_va.mean()}
    filas = []
    z = np.full(len(y_va), logit(y_tr.mean()))
    filas.append({**comunes, "modelo": "constante", "entradas": "ninguna", "columnas": 0, "etiquetas": "reales",
                  "hiperparametro": "pi_train", "perdida_entrenamiento": perdida_logistica(np.full(len(y_tr), z[0]), y_tr),
                  "perdida_va": perdida_logistica(z, y_va), "auc_va": 0.5, "elegida": True})
    barajadas = {f"barajadas_s{s}": np.random.default_rng(s).permutation(y_tr) for s in SEMILLAS_BARAJADO}
    primera = next(iter(barajadas))
    curvas = {}
    for entradas in ("resumen", "resumen_g", "plana", "plana_g"):
        x_tr, x_va = matrices(datos, entradas)
        # Barajadas, todas las permutaciones en resumen y la primera en plana. Ninguna en las variantes con g.
        con_logistica = [("reales", y_tr)] + [(k, v) for k, v in barajadas.items()
                                              if entradas == "resumen" or (entradas == "plana" and k == primera)]
        for etiquetas, y in con_logistica:
            for f in logistica(x_tr, y, x_va, y_va):
                filas.append({**comunes, "modelo": "logistica", "entradas": entradas, "columnas": x_tr.shape[1],
                              "etiquetas": etiquetas, **f})
            log(f"{simbolo} logística {entradas} {etiquetas} lista")
        b_tr, b_va = cuantizar(x_tr, x_va)
        con_boosting = [("reales", y_tr)] + (list(barajadas.items()) if entradas == "resumen" else [])
        for etiquetas, y in con_boosting:
            r = boosting(b_tr, y, b_va, y_va)
            curvas[(entradas, etiquetas)] = r["curva_va"]
            filas.append({**comunes, "modelo": "boosting", "entradas": entradas, "columnas": x_tr.shape[1],
                          "etiquetas": etiquetas, "hiperparametro": f"arboles={r['arboles']} de {r['arboles_corridos']}",
                          "perdida_entrenamiento": r["perdida_entrenamiento"], "perdida_va": r["perdida_va"],
                          "auc_va": r["auc_va"], "elegida": True})
            log(f"{simbolo} boosting {entradas} {etiquetas}: {r['arboles']} árboles, AUC {r['auc_va']:.4f}")
    return filas, curvas, ejemplos, global_


def guardar(tabla: pd.DataFrame, nombre: str, carpeta: Path) -> None:
    tabla.to_csv(carpeta / nombre, index=False, lineterminator="\n")


def resumir(modelos: pd.DataFrame, referencias: pd.DataFrame) -> pd.DataFrame:
    """Mejor modelo simple elegido por entradas frente a la media de V1 por fuente."""
    elegidos = modelos[modelos.elegida & (modelos.etiquetas == "reales") & (modelos.modelo != "constante")]
    medias = referencias.groupby(["simbolo", "fuente"])[["auc_va", "perdida_va"]].mean().reset_index()
    filas = []
    for _, f in elegidos.iterrows():
        for _, r in medias[medias.simbolo == f.simbolo].iterrows():
            filas.append({"simbolo": f.simbolo, "modelo": f.modelo, "entradas": f.entradas, "auc_va": f.auc_va,
                          "perdida_va": f.perdida_va, "referencia": r.fuente, "auc_va_v1": r.auc_va,
                          "perdida_va_v1": r.perdida_va, "delta_auc": f.auc_va - r.auc_va,
                          "delta_perdida": f.perdida_va - r.perdida_va, "iguala_o_supera_auc": f.auc_va >= r.auc_va})
    return pd.DataFrame(filas)


def correr_simbolo(simbolo: str, carpeta: Path = SALIDA) -> None:
    """Escribe los CSV parciales de una acción en carpeta/parcial, para poder correr acciones en paralelo."""
    parcial = carpeta / "parcial"
    parcial.mkdir(parents=True, exist_ok=True)
    filas, c, e, g = diagnosticar(simbolo)
    curvas = [{"simbolo": simbolo, "entradas": entradas, "etiquetas": etiquetas, "arboles": t, "perdida_va": v}
              for (entradas, etiquetas), curva in c.items() for t, v in enumerate(curva)
              if t % 10 == 0 or t == len(curva) - 1]
    for nombre, tabla in (("modelos_simples", pd.DataFrame(filas)), ("alineacion_ejemplos", e),
                          ("alineacion_global", g), ("boosting_curva_va", pd.DataFrame(curvas))):
        guardar(tabla, f"{nombre}_{simbolo}.csv", parcial)


def escribir_volatilidad(simbolos, carpeta: Path = SALIDA) -> None:
    parcial = carpeta / "parcial"
    parcial.mkdir(parents=True, exist_ok=True)
    for simbolo in simbolos:
        puntajes, deciles = analizar_volatilidad(preparar(simbolo))
        guardar(puntajes, f"volatilidad_auc_{simbolo}.csv", parcial)
        guardar(deciles, f"etiquetas_por_decil_g_{simbolo}.csv", parcial)


def consolidar(carpeta: Path = SALIDA) -> None:
    """Junta los parciales de las acciones disponibles y compara con V1."""
    parcial = carpeta / "parcial"
    tablas = {}
    for nombre in ("modelos_simples", "alineacion_ejemplos", "alineacion_global", "boosting_curva_va",
                   "volatilidad_auc", "etiquetas_por_decil_g"):
        partes = [pd.read_csv(parcial / f"{nombre}_{s}.csv") for s in SIMBOLOS if (parcial / f"{nombre}_{s}.csv").exists()]
        if not partes:
            continue
        tablas[nombre] = pd.concat(partes, ignore_index=True)
        guardar(tablas[nombre], f"{nombre}.csv", carpeta)
    referencias = referencias_v1()
    guardar(referencias, "referencia_v1.csv", carpeta)
    guardar(resumir(tablas["modelos_simples"], referencias), "comparacion_v1.csv", carpeta)


def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simbolos", default=",".join(SIMBOLOS))
    parser.add_argument("--solo-consolidar", action="store_true")
    parser.add_argument("--solo-volatilidad", action="store_true")
    a = parser.parse_args(argumentos)
    SALIDA.mkdir(parents=True, exist_ok=True)
    if not (a.solo_consolidar or a.solo_volatilidad):
        for simbolo in a.simbolos.split(","):
            correr_simbolo(simbolo)
    if not a.solo_consolidar:
        escribir_volatilidad(a.simbolos.split(","))
    consolidar()
    print(f"Escrito en {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
