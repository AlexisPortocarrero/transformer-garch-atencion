"""Registro editable a mano del paquete del informe.

Aquí se agregan tablas y figuras nuevas y se cambia el estado de cada sección. numeracion.md e
INDICE.md se generan desde este archivo. El número final sale del orden de ITEMS.
"""

from dataclasses import dataclass

ESTADOS = ("sin datos", "con insumos", "listo para redactar", "redactado")
PRIMERA_TABLA = 5
PRIMERA_FIGURA = 2
ETIQUETAS = {"tabla": "Tabla", "figura": "Figura"}


@dataclass(frozen=True)
class Seccion:
    clave: str
    carpeta: str
    nombre: str
    estado: str
    iteracion: str


SECCIONES = (
    Seccion("cap3", "cap3_correcciones", "Correcciones a los capítulos II, III y IV", "redactado", "1, 2 y 5"),
    Seccion("4.2", "4.2_arquitectura", "4.2 Arquitectura del sistema", "redactado", "5"),
    Seccion("4.3", "4.3_comprension", "4.3 Fase 1, comprensión del negocio y de los datos", "redactado", "1, 2 y 3"),
    Seccion("4.4", "4.4_preparacion", "4.4 Fase 2, preparación de los datos", "redactado", "2 y 3"),
    Seccion("4.5", "4.5_modelado", "4.5 Fase 3, modelado", "redactado", "4 a 8 y 10"),
    Seccion("4.6", "4.6_evaluacion", "4.6 Fase 4, evaluación", "redactado", "9"),
    Seccion("cap5", "cap5_resultados", "Capítulo V, resultados", "redactado", "9 y 11"),
    Seccion("cap6", "cap6_insumos_discusion", "Capítulo VI, insumos para la discusión", "redactado", "2 a 9 y 11"),
    Seccion("ref", "referencias", "Referencias nuevas", "redactado", "todas"),
)


@dataclass(frozen=True)
class Item:
    identificador: str
    tipo: str
    seccion: str
    titulo: str
    archivo: str | None = None  # None mientras esté planeada
    nota: str = "Nota. Elaboración propia."
    muestra: str = ""
    script: str = ""
    origen: str = "results/eda"


ANALISIS = "src/eda/analisis.py"
SENSIBILIDAD = "src/eda/sensibilidad.py"
PREPARACION = "src/data/build.py"
GARCH = "src/garch/build.py"
FIGURAS_MODELOS = "src/models/figuras.py"
ORIGEN_MODELOS = "results/models/figuras"
EVALUACION = "src/eval/evaluar.py"
ANALISIS_EVALUACION = "src/eval/analisis.py"
ORIGEN_EVALUACION = "results/eval"
# Las figuras de src/eval/analisis.py llevan punto decimal y ese archivo no se toca por el LOCK.
FIGURAS_EVALUACION = "scripts/figuras_es.py"
ORIGEN_FIGURAS_EVALUACION = "results/eval/figuras_es"

# El orden de esta tupla es el orden de aparición en el informe.
ITEMS = (
    Item(
        "F_MODULOS",
        "figura",
        "4.2",
        "Módulos del sistema y flujo de la varianza condicional",
        "figura_modulos.png",
        "Nota. Elaboración propia. La línea discontinua es la varianza condicional transformada, que solo llega a las versiones 2 y 3.",
        "Cinco módulos y punto de entrada de g(σ²) en cada versión.",
        FIGURAS_MODELOS,
        ORIGEN_MODELOS,
    ),
    Item(
        "F_ATENCION",
        "figura",
        "4.2",
        "Bloque de atención de la versión 3",
        "figura_atencion.png",
        "Nota. Elaboración propia. λ_{l,h} es el parámetro aprendible de la cabeza h de la capa l, inicializado en cero. d es la dimensión de las claves de cada cabeza. En gris, lo que la versión 3 agrega a la atención de producto punto escalado.",
        "Suma del término de volatilidad a los logits antes del softmax.",
        FIGURAS_MODELOS,
        ORIGEN_MODELOS,
    ),
    Item(
        "T_DESCRIPTIVA",
        "tabla",
        "4.3",
        "Estadísticos descriptivos de los retornos de un minuto por acción",
        "t_descriptiva.csv",
        "Nota. Elaboración propia. Sesiones, barras y faltantes corresponden a toda la muestra. Los demás valores corresponden al tramo de entrenamiento. La curtosis se expresa en exceso.",
        "Conteos de la muestra y momentos de los retornos de entrenamiento.",
        ANALISIS,
    ),
    Item(
        "F_COLAS",
        "figura",
        "4.3",
        "Distribución del retorno de un minuto de META frente a una normal de igual media y desviación",
        "figura_colas_pesadas.png",
        "Nota. Elaboración propia. Tramo de entrenamiento. Eje vertical en escala logarítmica. La curva corresponde a la normal de igual media y desviación estándar.",
        "Colas de la distribución empírica por encima de la normal.",
        ANALISIS,
    ),
    Item(
        "T_ARCH_LM",
        "tabla",
        "4.3",
        "Prueba ARCH-LM de Engle con 10 rezagos y autocorrelación en el rezago 1 con retornos crudos y ajustados por periodicidad intradía",
        "t_arch_lm.csv",
        "Nota. Elaboración propia. Tramo de entrenamiento. La regresión usa solo filas cuyos rezagos pertenecen a la misma sesión. El ajuste divide cada retorno por la desviación estándar de su minuto de sesión.",
        "Rechazo de la homocedasticidad en las cinco acciones, antes y después del ajuste.",
        f"{ANALISIS} y {SENSIBILIDAD}",
    ),
    Item(
        "F_ACF",
        "figura",
        "4.3",
        "Autocorrelación de los retornos al cuadrado hasta 60 rezagos por acción",
        "figura_acf_retornos_cuadrado.png",
        "Nota. Elaboración propia. Tramo de entrenamiento, solo pares de la misma sesión. La banda gris es el intervalo de 95 % bajo ausencia de autocorrelación.",
        "Autocorrelación positiva que decae con lentitud en las cinco acciones.",
        ANALISIS,
    ),
    Item(
        "F_SEMANA",
        "figura",
        "4.3",
        "Retornos al cuadrado de META en la primera semana completa del tramo de entrenamiento",
        "figura_semana_retornos_cuadrado.png",
        "Nota. Elaboración propia. Primera semana de lunes a viernes con cinco sesiones de 390 barras. Las líneas discontinuas separan las sesiones.",
        "Agrupamiento de retornos grandes dentro de una semana.",
        ANALISIS,
    ),
    Item(
        "F_UMBRAL",
        "figura",
        "4.3",
        "Distribución del retorno logarítmico a 10, 20 y 30 minutos frente al umbral del costo",
        "figura_umbral_costo.png",
        "Nota. Elaboración propia. Cinco acciones juntas, tramo de entrenamiento. La línea discontinua marca el umbral de 0,05 %. El eje se recorta al percentil 99 del valor absoluto con h = 30 y los porcentajes usan todas las barras. Los porcentajes incluyen las barras que la máscara de muestra válida descarta.",
        "Porcentaje de barras que supera el costo en cada horizonte.",
        ANALISIS,
    ),
    Item(
        "T_CORTES",
        "tabla",
        "4.4",
        "Fechas de la partición cronológica y barras por tramo",
        "t_cortes.csv",
        "Nota. Elaboración propia. Los límites acumulados de 70 % y 85 % de las 745 sesiones se truncan al entero inferior.",
        "Fechas y tamaños de entrenamiento, validación y prueba.",
        ANALISIS,
    ),
    Item(
        "T_ETIQUETAS",
        "tabla",
        "4.4",
        "Proporción de etiquetas 1 y muestras válidas por horizonte, tramo y acción",
        "t_etiquetas.csv",
        "Nota. Elaboración propia. La proporción se calcula sobre las muestras válidas de cada tramo. META pierde muestras de entrenamiento por el minuto ausente del 12/09/2025.",
        "Desbalance de clases en cada tramo y tamaño de cada conjunto.",
        PREPARACION,
    ),
    Item(
        "T_GARCH",
        "tabla",
        "4.5",
        "Parámetros GARCH(1,1) estimados por acción",
        "t_garch.csv",
        "Nota. Elaboración propia. Tramo de entrenamiento, retornos multiplicados por 10 000. Media cero y distribución normal. Errores estándar robustos entre paréntesis. La log-verosimilitud corresponde a la serie reescalada.",
        "Constante, alfa, beta, persistencia, log-verosimilitud y convergencia por acción.",
        GARCH,
    ),
    Item(
        "T_CONFIGURACIONES",
        "tabla",
        "4.5",
        "Configuraciones sorteadas para la búsqueda",
        "t_configuraciones.csv",
        "Nota. Elaboración propia. Sorteo único con semilla 42 sobre el espacio de búsqueda. Las tres versiones usan las mismas configuraciones.",
        "Las 20 configuraciones que se evalúan con la pérdida de entropía cruzada de validación.",
        "src/train/configs.py",
    ),
    Item(
        "T_ELEGIDA",
        "tabla",
        "4.5",
        "Configuración elegida y número de parámetros entrenables por versión, acción y horizonte",
        "t_elegida.csv",
        "Nota. Elaboración propia. El número de configuración remite a la Tabla 10. La elección minimiza la pérdida de entropía cruzada de validación con la semilla 42.",
        "Configuración que entra a los entrenamientos finales y tamaño de cada modelo.",
        "src/paquete/build.py",
    ),
    *(
        Item(
            f"T_{clave.upper()}",
            "tabla",
            "cap5",
            f"{nombre} en el conjunto de prueba por versión, acción y horizonte",
            f"t_{clave}.csv",
            f"Nota. Elaboración propia. Media y, entre paréntesis, desviación estándar sobre las semillas 0, 1 y 2. La última fila da la media y la desviación estándar de los 15 pares de acción y semilla, que mezcla la variación entre acciones y entre semillas.{nota}",
            f"{nombre} de las tres versiones.",
            EVALUACION,
            ORIGEN_EVALUACION,
        )
        for clave, nombre, nota in (
            ("f1", "F1", " Umbral de decisión π_train de cada acción y horizonte."),
            ("precision", "Precisión", " Umbral de decisión π_train de cada acción y horizonte."),
            ("recall", "Recall", " Umbral de decisión π_train de cada acción y horizonte."),
            ("accuracy", "Accuracy", " Umbral de decisión π_train de cada acción y horizonte."),
            ("sharpe", "Ratio de Sharpe neto de costos", " El Sharpe usa los retornos por sesión en exceso de DTB3 y se anualiza con la raíz de 252. Costo de 0,05 % por operación."),
            ("retorno", "Retorno acumulado neto de costos", " Suma de los retornos logarítmicos netos de todas las operaciones del conjunto de prueba. Costo de 0,05 % por operación. La suma no divide entre h y no equivale al retorno del capital de la estrategia, que asigna 1/h del capital a cada posición."),
        )
    ),
    Item(
        "T_PRECISION_COSTO",
        "tabla",
        "cap5",
        "Precisión obtenida frente a la precisión que cubre el costo por acción y horizonte",
        "t_precision_costo.csv",
        "Nota. Elaboración propia. Análisis posterior a la evaluación, no es indicador del estudio. p* es la precisión con valor esperado neto igual a cero, con los pagos medios de las operaciones ganadoras y perdedoras del tramo de entrenamiento. La precisión de cada versión es la media de sus tres semillas. La última columna cuenta sobre los 9 modelos de cada fila.",
        "Distancia entre la precisión obtenida y la que cubre el costo.",
        "docs/libro/precision_implicita.py",
        "docs/libro",
    ),
    Item(
        "T_WILCOXON",
        "tabla",
        "cap5",
        "Prueba de Wilcoxon de rangos con signo de la versión 3 frente a cada línea base",
        "t_wilcoxon.csv",
        "Nota. Elaboración propia. Prueba unilateral, la versión 3 mayor que la línea base, sobre 15 pares de acción y semilla. Los pares con diferencia 0 se descartan. p Holm corrige las dos comparaciones de cada indicador y horizonte.",
        "Estadístico, valor p y valor p corregido por indicador, horizonte y línea base.",
        EVALUACION,
        ORIGEN_EVALUACION,
    ),
    Item(
        "T_DIFERENCIAS",
        "tabla",
        "cap5",
        "Mediana de la diferencia pareada por acción y número de acciones en que gana la versión 3",
        "t_diferencias.csv",
        "Nota. Elaboración propia. Diferencia de la versión 3 menos la línea base. Cada mediana usa las tres semillas de la acción. La versión 3 gana en una acción si esa mediana, sin redondear, es mayor que 0, de modo que un 0 redondeado puede contar como victoria.",
        "Tamaño y consistencia de la diferencia entre acciones.",
        EVALUACION,
        ORIGEN_EVALUACION,
    ),
    Item(
        "T_HIPOTESIS",
        "tabla",
        "cap5",
        "Decisión sobre las hipótesis específicas y la general",
        "t_hipotesis.csv",
        "Nota. Elaboración propia. Un horizonte es significativo si el valor p corregido por Holm es menor que 0,05 frente a las dos líneas base. Una hipótesis específica se acepta si su indicador es significativo en los tres horizontes. La general se acepta si se aceptan las del F1 y del Sharpe.",
        "Resultado de la prueba de hipótesis.",
        EVALUACION,
        ORIGEN_EVALUACION,
    ),
    Item(
        "F_F1_PRUEBA",
        "figura",
        "cap5",
        "F1 en el conjunto de prueba por versión y horizonte",
        "figura_f1_prueba.png",
        "Nota. Elaboración propia. Cada punto es un par de acción y semilla, y las líneas grises unen el mismo par entre versiones. La raya negra es la media de los 15 pares.",
        "Distribución pareada del F1.",
        FIGURAS_EVALUACION,
        ORIGEN_FIGURAS_EVALUACION,
    ),
    Item(
        "F_SHARPE_PRUEBA",
        "figura",
        "cap5",
        "Ratio de Sharpe neto de costos en el conjunto de prueba por versión y horizonte",
        "figura_sharpe_prueba.png",
        "Nota. Elaboración propia. Cada punto es un par de acción y semilla, y las líneas grises unen el mismo par entre versiones. La raya negra es la media de los 15 pares.",
        "Distribución pareada del Sharpe neto.",
        FIGURAS_EVALUACION,
        ORIGEN_FIGURAS_EVALUACION,
    ),
    Item(
        "T_TRIVIALES",
        "tabla",
        "cap6",
        "Referencias triviales en el conjunto de prueba",
        "t_triviales.csv",
        "Nota. Elaboración propia. Predecir siempre 1 da F1 igual a 2π/(1+π) y accuracy π, y predecir siempre 0 da accuracy 1 − π, con π la proporción de etiquetas 1 de las muestras válidas de prueba.",
        "Referencia contra la que se leen el F1 y el accuracy de los modelos.",
        ANALISIS_EVALUACION,
        ORIGEN_EVALUACION,
    ),
    Item(
        "T_AUC",
        "tabla",
        "cap6",
        "AUC en el conjunto de prueba por versión y horizonte",
        "t_auc.csv",
        "Nota. Elaboración propia. Análisis complementario, no es indicador del estudio. Media, desviación estándar, mínimo y máximo sobre los 15 pares de acción y semilla.",
        "Capacidad de ordenar las muestras, independiente del umbral.",
        ANALISIS_EVALUACION,
        ORIGEN_EVALUACION,
    ),
    Item(
        "T_TOP",
        "tabla",
        "cap6",
        "Precisión en el 10 % y el 5 % de muestras con mayor probabilidad frente a la proporción base",
        "t_top.csv",
        "Nota. Elaboración propia. Análisis complementario, no es indicador del estudio. Media sobre los 15 pares de acción y semilla. Las muestras superiores son las ceil(f · n) de mayor probabilidad predicha de cada modelo.",
        "Precisión de las muestras en que el modelo confía más.",
        ANALISIS_EVALUACION,
        ORIGEN_EVALUACION,
    ),
    Item(
        "T_LAMBDA",
        "tabla",
        "cap6",
        "Valores de λ de la versión 3 en los modelos finales",
        "t_lambda.csv",
        "Nota. Elaboración propia. Un valor por cabeza y capa de cada uno de los 15 modelos finales de cada horizonte, en la época elegida.",
        "Magnitud del término de volatilidad aprendido.",
        ANALISIS_EVALUACION,
        ORIGEN_EVALUACION,
    ),
    Item(
        "T_FRANJAS",
        "tabla",
        "cap6",
        "Distribución por franja de 30 minutos del 10 % de muestras con mayor probabilidad",
        "t_franjas.csv",
        "Nota. Elaboración propia. Análisis complementario. Franja 1 es de 9:30 a 9:59. Porcentaje de todas las muestras válidas y del 10 % superior de cada modelo, en media sobre los 15 pares de acción y semilla.",
        "Concentración de las muestras superiores en ciertos minutos de la sesión.",
        ANALISIS_EVALUACION,
        ORIGEN_EVALUACION,
    ),
)


# Tablas de los anexos del informe. Siguen la numeración de ITEMS y no tienen carpeta en el paquete.
ANEXOS = (
    ("A_MATRIZ", "Matriz de consistencia", "plan de investigación, Anexo 1"),
    ("A_LIMPIEZA", "Limpieza y muestra por acción", "docs/ficha_datos.md"),
    ("A_NORMALIZACION", "Estadísticos de normalización por acción y característica", "docs/ficha_datos.md"),
    ("A_HASHES", "Archivos del conjunto procesado y su hash SHA-256", "docs/ficha_datos.md"),
)


@dataclass(frozen=True)
class Referencia:
    apa: str
    verificacion: str
    uso: str


REFERENCIAS_NUEVAS = (
    Referencia(
        "Cont, R. (2001). Empirical properties of asset returns: Stylized facts and statistical issues. Quantitative Finance, 1(2), 223–236. https://doi.org/10.1080/713665670",
        "Metadatos verificados en Crossref y RePEc. Texto completo cerrado (Unpaywall, closed). Se leyó solo el resumen del editor en ideas.repec.org/a/taf/quantf/v1y2001i2p223-236.html, de modo que solo se le atribuye lo que dice el resumen.",
        "Sección 4.3. El resumen afirma que describe propiedades de los retornos comunes a muchos mercados, entre ellas las distribucionales, las de las colas y la dependencia lineal y no lineal en el tiempo. No se le atribuye el agrupamiento de la volatilidad, que el resumen no nombra. Se agrega a la lista.",
    ),
    Referencia(
        "Board of Governors of the Federal Reserve System (US). (2026). 3-Month Treasury Bill Secondary Market Rate, Discount Basis [DTB3] [Conjunto de datos]. FRED, Federal Reserve Bank of St. Louis. Recuperado el 2 de noviembre de 2026, de https://fred.stlouisfed.org/series/DTB3",
        "Título, fuente, unidades, frecuencia y cita sugerida leídos en fred.stlouisfed.org/series/DTB3 el 02/11/2026. Fecha de descarga y hash en `results/eval/LOCK`.",
        "Tasa libre de riesgo del Sharpe en la sección 4.6. Se agrega a la lista.",
    ),
    Referencia(
        "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.",
        "verificada, confirmada por el autor de la tesis. Sin DOI en Crossref, tampoco por la ficha de JSTOR.",
        "El capítulo III usa la corrección de Holm y la lista de referencias del informe no incluye esta fuente. Se agrega a la lista.",
    ),
    Referencia(
        "Bergstra, J., y Bengio, Y. (2012). Random search for hyper-parameter optimization. Journal of Machine Learning Research, 13(10), 281–305.",
        "Metadatos y resumen verificados en jmlr.org/papers/v13/bergstra12a.html (autores, año, título, volumen, páginas). La revista no publica DOI en esa página. El cuerpo del artículo no se leyó, de modo que solo se le atribuye lo que dice el resumen.",
        "Respaldo de la búsqueda aleatoria en la sección 4.5. El resumen afirma que los ensayos aleatorios son más eficientes que los de una grilla. No respalda el número de 20 configuraciones ni los valores del espacio, que son elección del investigador. Se agrega a la lista.",
    ),
    Referencia(
        "Chinco, A., Clark-Joseph, A. D., y Ye, M. (2019). Sparse signals in the cross-section of returns. The Journal of Finance, 74(1), 449–492. https://doi.org/10.1111/jofi.12733",
        "Metadatos verificados en Crossref el 22/11/2026. Texto completo no leído en esa verificación.",
        "Citada en las bases teóricas. Faltaba en la lista. Se agrega a la lista.",
    ),
    Referencia(
        "Chordia, T., Roll, R., y Subrahmanyam, A. (2005). Evidence on the speed of convergence to market efficiency. Journal of Financial Economics, 76(2), 271–292. https://doi.org/10.1016/j.jfineco.2004.06.004",
        "Metadatos verificados en Crossref el 22/11/2026. Texto completo no leído en esa verificación.",
        "Citada en las bases teóricas y en el capítulo VI. Faltaba en la lista. Se agrega a la lista.",
    ),
    Referencia(
        "Huth, N., y Abergel, F. (2014). High frequency lead/lag relationships: Empirical facts. Journal of Empirical Finance, 26, 41–58. https://doi.org/10.1016/j.jempfin.2014.01.003",
        "Metadatos verificados en Crossref el 22/11/2026. Texto completo no leído en esa verificación.",
        "Citada en las bases teóricas. Faltaba en la lista. Se agrega a la lista.",
    ),
    Referencia(
        "Leung, M. T., Daouk, H., y Chen, A.-S. (2000). Forecasting stock indices: A comparison of classification and level estimation models. International Journal of Forecasting, 16(2), 173–190. https://doi.org/10.1016/S0169-2070(99)00048-5",
        "Metadatos verificados en Crossref el 22/11/2026. Texto completo no leído en esa verificación.",
        "Citada en las bases teóricas. Faltaba en la lista. Se agrega a la lista.",
    ),
    Referencia(
        "Lipton, Z. C., Elkan, C., y Naryanaswamy, B. (2014). Optimal thresholding of classifiers to maximize F1 measure. En T. Calders, F. Esposito, E. Hüllermeier y R. Meo (Eds.), Machine learning and knowledge discovery in databases (Lecture Notes in Computer Science, Vol. 8725, pp. 225–239). Springer. https://doi.org/10.1007/978-3-662-44851-9_15",
        "Metadatos verificados en Crossref el 22/11/2026. Texto completo no leído en esa verificación.",
        "Citada en las bases teóricas y en el capítulo VI. Faltaba en la lista. Se agrega a la lista.",
    ),
    Referencia(
        "Marshall, B. R., Cahan, R. H., y Cahan, J. M. (2008). Does intraday technical analysis in the U.S. equity market have value? Journal of Empirical Finance, 15(2), 199–210. https://doi.org/10.1016/j.jempfin.2006.05.003",
        "Metadatos verificados en Crossref el 22/11/2026. Texto completo no leído en esa verificación.",
        "Citada en las bases teóricas y en el capítulo VI. Faltaba en la lista. Se agrega a la lista.",
    ),
)

REFERENCIAS_EXISTENTES = (
    Referencia(
        "Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., y Crawford, K. (2021). Datasheets for datasets. Communications of the ACM, 64(12), 86–92. https://doi.org/10.1145/3458723",
        "Metadatos verificados en Crossref. Secciones de la ficha verificadas en la versión de arXiv 1803.09010.",
        "Ficha del conjunto de datos, `docs/ficha_datos.md`.",
    ),
    Referencia(
        "Andersen, T. G., y Bollerslev, T. (1997). Intraday periodicity and volatility persistence in financial markets. Journal of Empirical Finance, 4(2-3), 115–158. https://doi.org/10.1016/S0927-5398(97)00004-2",
        "Metadatos verificados en Crossref y en scholars.duke.edu/publication/761297. Texto completo cerrado (Unpaywall, closed). Se leyó solo el resumen en esa página, de modo que solo se le atribuye lo que dice el resumen.",
        "Sección 4.3. El resumen afirma que la periodicidad intradía de la volatilidad tiene un efecto fuerte sobre las propiedades dinámicas de los retornos de alta frecuencia. No se le atribuye el ajuste por desviación del minuto de sesión, que es del investigador.",
    ),
    Referencia(
        "Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica, 50(4), 987–1007. https://doi.org/10.2307/1912773",
        "Metadatos verificados en Crossref y RePEc. Texto completo cerrado (Unpaywall, closed). Se leyó solo el resumen en econometricsociety.org. Esa página da las páginas 987–1008 y RePEc da 987–1007. La ficha de JSTOR (jstor.org/stable/1912773), leída el 03/11/2026, da pp. 987–1007 (21 páginas), igual que la lista del informe.",
        "Sección 4.3. El resumen afirma que introduce los procesos ARCH y que usa el multiplicador de Lagrange para probar si las perturbaciones siguen un proceso ARCH, con una prueba basada en la autocorrelación de los residuos de mínimos cuadrados al cuadrado.",
    ),
)


CONTENIDO_MANUAL = {
    "4.2": "- La fórmula entra en esta sección con la notación λ_{l,h}, porque el Word todavía no la contiene.\n",
    "4.3": (
        "- Orden propuesto. Criterios de éxito, descarga, tabla descriptiva, colas pesadas, ARCH-LM, autocorrelación, sensibilidad a la periodicidad, semana, umbral del costo. Las colas van junto a la tabla porque ilustran su curtosis.\n"
        "- La comparación antes y después de quitar los pares entre sesiones es evidencia de control de calidad. Basta una oración, sin tabla propia.\n"
        "- La figura del umbral incluye las barras que la máscara descarta. Las proporciones definitivas están en la tabla de etiquetas de 4.4.\n"
    ),
    "4.4": (
        "- La ficha del conjunto de datos está en `docs/ficha_datos.md`.\n"
        "- La regla de truncar los límites de la partición se declara en esta sección.\n"
    ),
    "4.5": "- El bucle de entrenamiento ya está descrito. Faltan los hiperparámetros elegidos, el número de parámetros de las configuraciones elegidas y los tiempos del piloto.\n",
    "4.6": "- Cómo se calcularon los indicadores y la prueba de hipótesis. Los números van al capítulo V.\n",
    "cap5": "- Sin interpretación ni discusión. Cada tabla y figura se menciona en el texto antes de aparecer. El capítulo termina con la prueba de hipótesis.\n",
    "cap6": (
        "- Las referencias triviales de accuracy y F1 usan la proporción de entrenamiento. En el capítulo V se recalculan con el conjunto de prueba.\n"
        "- No se investigó la causa de los picos. Si el jurado pregunta, se responde que persisten en parte después del ajuste y que su causa no se estudió.\n"
    ),
}

PENDIENTES_MANUAL = {
    "cap3": "- El capítulo III no menciona que se descarta el posmercado de las sesiones cortas ni la regla de truncar la partición. Se propone declararlo en 4.4 y no tocar el capítulo III.\n",
    "4.2": "- Sin dudas abiertas.\n",
    "4.3": (
        "- Confirmar si la tabla de sensibilidad entra al informe o queda solo como oración con cifras.\n"
    ),
    "4.4": (
        "- Declarar en 4.4 las 59 barras iniciales que pierde cada tramo, porque la ventana de 60 barras no cruza de un tramo a otro.\n"
    ),
    "4.5": (
        "- Objeciones que hay que declarar en 4.5. λ es el único parámetro sin decaimiento. El número de parámetros no es idéntico entre versiones. Los valores del espacio y las 20 configuraciones son elección del investigador.\n"
        "- Declarar en 4.5 la barra de META posterior al minuto ausente del 12/09/2025. Se omite de la recursión del GARCH, que continúa con la observación siguiente, y queda sin varianza (decisión 21).\n"
        "- Declarar en 4.5 que el backcast usa los primeros 75 retornos de entrenamiento (decisión 22).\n"
    ),
    "4.6": "- Sin dudas abiertas.\n",
    "cap5": "- Sin dudas abiertas.\n",
    "cap6": "- Confirmar qué observaciones entran a la discusión y cuáles quedan como preparación para la sustentación.\n",
    "ref": "- En la lista del informe, Lai et al. (2023) está al final, fuera del orden alfabético.\n",
}
