"""Base mejorada y combinaciones después de la ronda 1. Decisión y motivos en docs/lab/PREREGISTRO.md, sección 8.

* c_base. Base mejorada para V1, V2 y V3. Es e1_r5_r15 (retornos a 5 y 15 minutos dentro de la sesión).
  De las cuatro que ascendieron del equipo 1, las otras tres meten volatilidad realizada como entrada de
  V1, que la tesis define sin estructura de volatilidad, y e1_multi_l240 cuesta unas 11 veces más por época.
  Del equipo 2 no ascendió ninguna, así que no hay combinación entre equipos.
* c_base_<e3>. Variantes de atención cercanas al umbral aplicadas sobre la base. Exploratorias, no
  ascendieron en la ronda 1 y no compiten (compite=False).
* c_sens_multi. Sensibilidad de la decisión de base con e1_multi. No compite.
"""

from dataclasses import replace

from src.lab.variante import combinar
from src.lab.variantes.equipo1 import VARIANTES as E1
from src.lab.variantes.equipo3 import VARIANTES as E3

_e1 = {v.nombre: v for v in E1}
_e3 = {v.nombre: v for v in E3}

BASE = combinar("c_base", _e1["e1_r5_r15"], descripcion="Base mejorada, e1_r5_r15")

VARIANTES = [
    BASE,
    replace(combinar("c_base_e3_aditiva_t100", BASE, _e3["e3_aditiva_t100"]), compite=False,
            descripcion="Exploratoria, e3_aditiva_t100 sobre la base mejorada"),
    replace(combinar("c_base_e3_red_g", BASE, _e3["e3_red_g"]), compite=False,
            descripcion="Exploratoria, e3_red_g sobre la base mejorada"),
    replace(combinar("c_sens_multi", _e1["e1_multi"]), compite=False,
            descripcion="Sensibilidad, base con e1_multi (incluye volatilidad realizada)"),
]
