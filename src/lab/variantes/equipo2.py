"""Variantes del equipo 2, entrenamiento. Razones y fuentes en docs/lab/equipos/equipo2/hipotesis.md.

Solo cambian hiperparámetros y el bucle (dropout, weight decay, recorte, calentamiento, coseno, tamaño,
lote). No tocan entradas, longitud ni atención, que son de los equipos 1 y 3. Los campos capas,
cabezas, dimension, lote y dropout fijan un valor absoluto que reemplaza al de la configuración de V1
de cada acción y horizonte (src.lab.cola.hiperparametros).

VARIANTES está ordenada por prioridad. PACIENCIA_RONDA_2 queda fuera a propósito. En la ronda 1 la
paciencia está fijada en 3 con 8 épocas y la variante sería igual a la referencia, así que solo se
puede evaluar en la ronda 2 y no cuenta entre las 12.
"""

from src.lab.variante import Variante

VARIANTES = [
    Variante("e2_dropout_02", 2, "Dropout 0,2 en embedding, atención y red densa", dropout=0.2),
    Variante("e2_dropout_01", 2, "Dropout 0,1 en embedding, atención y red densa", dropout=0.1),
    Variante("e2_wd_01", 2, "Weight decay 0,1 en lugar de 0,01, λ sigue sin decaimiento", weight_decay=0.1),
    Variante("e2_wd_1", 2, "Weight decay 1,0 en lugar de 0,01, λ sigue sin decaimiento", weight_decay=1.0),
    Variante("e2_recorte_1", 2, "Recorte de la norma del gradiente en 1,0", recorte=1.0),
    Variante("e2_calentamiento", 2, "Calentamiento lineal de la tasa durante media época, luego constante",
             calentamiento_epocas=0.5),
    Variante("e2_calentamiento_coseno", 2, "Calentamiento de media época y decaimiento coseno hasta 0 en el máximo de épocas",
             calentamiento_epocas=0.5, coseno=True),
    Variante("e2_coseno", 2, "Decaimiento coseno de la tasa hasta 0 en el máximo de épocas", coseno=True),
    Variante("e2_capas_1", 2, "Una sola capa de encoder", capas=1),
    Variante("e2_cabezas_2", 2, "Dos cabezas de atención", cabezas=2),
    Variante("e2_lote_512", 2, "Lote de 512", lote=512),
    Variante("e2_dimension_64", 2, "Dimensión del modelo 64", dimension=64),
]

# Solo ronda 2 (máximo 50 épocas). Para encolarla hay que agregarla a VARIANTES, sin pasar de 12 en la ronda 1.
PACIENCIA_RONDA_2 = Variante("e2_paciencia_10", 2, "Paciencia 10 en lugar de la de la ronda. Solo ronda 2", paciencia=10)
