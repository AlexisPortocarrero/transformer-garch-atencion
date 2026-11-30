"""Variantes del equipo 0 (diagnóstico del techo). Ninguna compite. Se corren sobre V1.

* d0_frac25 y d0_frac50. Curva de aprendizaje con el 25 % y el 50 % final del entrenamiento (el tramo
  más reciente). El 100 % es la referencia "ref".
* d0_sobreajuste. Las primeras 2 000 muestras de entrenamiento, tasa 1e-3, sin dropout y lote 256 (8
  pasos por época en vez de 2 con el lote de 1 024 de la configuración 0), para que en 300 épocas haya
  pasos suficientes. Debe correrse con muchas épocas y paciencia grande. La pérdida de entrenamiento debe
  acercarse a 0 si el modelo tiene capacidad para memorizar.
* d0_barajadas. Etiquetas de entrenamiento permutadas con semilla fija. El AUC en V-a debe quedar
  cerca de 0,50.
"""

from src.lab.variante import Variante

VARIANTES = [
    Variante("d0_frac25", 0, "Curva de aprendizaje, 25 % final del entrenamiento", fraccion_entrenamiento=0.25,
             compite=False),
    Variante("d0_frac50", 0, "Curva de aprendizaje, 50 % final del entrenamiento", fraccion_entrenamiento=0.5,
             compite=False),
    Variante("d0_sobreajuste", 0, "Sobreajuste de 2 000 muestras, tasa 1e-3, sin dropout, lote 256",
             muestras_entrenamiento=2000, tasa=1e-3, dropout=0.0, lote=256, compite=False),
    Variante("d0_barajadas", 0, "Etiquetas de entrenamiento barajadas", barajar_etiquetas=True, compite=False),
]
