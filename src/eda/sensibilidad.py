"""Sensibilidad a la periodicidad intradía. Requiere results/eda/cortes.csv.

Uso: python -m src.eda.sensibilidad
"""

import pandas as pd

from src.eda.analisis import SALIDA, acf_intrasesion, arch_lm_intrasesion, retornos_de_entrenamiento
from src.eda.datos import SIMBOLOS, cargar_poblacion, recortar_muestra

REZAGOS_PICO = (9, 24, 40, 56)


def ajustar_periodicidad(retornos: pd.DataFrame) -> pd.DataFrame:
    """Divide cada retorno por la desviación estándar de su minuto de sesión."""
    minuto = retornos["timestamp"].dt.strftime("%H:%M")
    return retornos.assign(retorno=retornos["retorno"] / retornos["retorno"].groupby(minuto).transform("std"))


def realce(acf_valores, rezago: int) -> float:
    """Altura del rezago sobre el promedio de sus dos vecinos."""
    return acf_valores[rezago - 1] - (acf_valores[rezago - 2] + acf_valores[rezago]) / 2


def main() -> None:
    cortes = pd.read_csv(SALIDA / "cortes.csv")
    resumen, picos = [], []
    for s in SIMBOLOS:
        crudos = retornos_de_entrenamiento(recortar_muestra(cargar_poblacion(s)), cortes)
        ajustados = ajustar_periodicidad(crudos)
        lm_crudo, lm_ajustado = arch_lm_intrasesion(crudos), arch_lm_intrasesion(ajustados)
        acf_crudo, _ = acf_intrasesion(crudos)
        acf_ajustado, _ = acf_intrasesion(ajustados)
        resumen.append(
            {
                "simbolo": s,
                "observaciones": lm_ajustado["observaciones"],
                "lm_crudo": lm_crudo["estadistico_lm"],
                "p_crudo": lm_crudo["p_valor"],
                "lm_ajustado": lm_ajustado["estadistico_lm"],
                "p_ajustado": lm_ajustado["p_valor"],
                "acf1_crudo": acf_crudo[0],
                "acf1_ajustado": acf_ajustado[0],
            }
        )
        picos += [
            {
                "simbolo": s,
                "rezago": k,
                "acf_crudo": acf_crudo[k - 1],
                "acf_ajustado": acf_ajustado[k - 1],
                "realce_crudo": realce(acf_crudo, k),
                "realce_ajustado": realce(acf_ajustado, k),
            }
            for k in REZAGOS_PICO
        ]
    pd.DataFrame(resumen).to_csv(SALIDA / "sensibilidad_periodicidad.csv", index=False)
    pd.DataFrame(picos).to_csv(SALIDA / "picos_acf.csv", index=False)


if __name__ == "__main__":
    main()
