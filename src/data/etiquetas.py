"""Paso 4. Etiqueta 1 si ln(cierre en t+h / cierre en t) supera el costo de ida y vuelta."""

import numpy as np
import pandas as pd

HORIZONTES = (10, 20, 30)
COSTO = 0.0005


def etiquetar(barras: pd.DataFrame) -> pd.DataFrame:
    """Busca el cierre por marca de tiempo. Sin barra en t+h la etiqueta queda vacía, nunca se rellena.

    Las tablas de entrada solo tienen barras de sesión, y el minuto t+h después del cierre no existe.
    Por eso ninguna etiqueta cruza el cierre (decisión 4).
    """
    cierre = barras.set_index("timestamp")["close"]
    columnas = {}
    for h in HORIZONTES:
        futuro = cierre.reindex(barras["timestamp"] + pd.Timedelta(minutes=h)).to_numpy()
        retorno = pd.Series(np.log(futuro / barras["close"].to_numpy()), index=barras.index)
        columnas[f"retorno_h{h}"] = retorno
        columnas[f"etiqueta_h{h}"] = (retorno > COSTO).astype("Int8").where(retorno.notna())
    return barras.assign(**columnas)
