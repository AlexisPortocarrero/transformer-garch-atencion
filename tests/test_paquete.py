import hashlib
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.eda.datos import RAIZ
from src.paquete.build import (
    DESTINO,
    FIN_MANUAL,
    INICIO_GENERADA,
    INICIO_MANUAL,
    cargar_resultados,
    construir,
    correcciones,
    es,
    numeros,
)
from src.paquete.registro import ITEMS, SECCIONES

INFORME = RAIZ.parent / "Informe de tesis.docx"
CARPETA_43 = "4.3_comprension"


def huellas(carpeta: Path) -> dict[str, str]:
    return {
        str(a.relative_to(carpeta)): hashlib.sha256(a.read_bytes()).hexdigest()
        for a in sorted(carpeta.rglob("*"))
        if a.is_file()
    }


@pytest.fixture
def paquete(tmp_path):
    destino = tmp_path / "informe"
    construir(destino)
    return destino


def test_build_es_idempotente(paquete):
    antes = huellas(paquete)
    construir(paquete)
    assert huellas(paquete) == antes
    assert len(antes) > 20


def test_build_no_borra_la_parte_manual_y_repara_la_generada(paquete):
    ruta = paquete / CARPETA_43 / "CONTENIDO.md"
    texto = ruta.read_text(encoding="utf-8")
    con_nota = texto.replace(FIN_MANUAL, "- Nota escrita a mano por el autor.\n" + FIN_MANUAL)
    alterado = con_nota.replace(INICIO_GENERADA + "\n", INICIO_GENERADA + "\nBASURA EN LO GENERADO\n")
    ruta.write_text(alterado, encoding="utf-8", newline="\n")

    construir(paquete)

    final = ruta.read_text(encoding="utf-8")
    assert "- Nota escrita a mano por el autor." in final
    assert "BASURA EN LO GENERADO" not in final
    construir(paquete)
    assert ruta.read_text(encoding="utf-8") == final


def test_build_conserva_parte_manual_de_pendientes_y_correcciones(paquete):
    for relativo in ("cap3_correcciones/pendientes.md", "cap3_correcciones/CORRECCIONES.md"):
        ruta = paquete / relativo
        texto = ruta.read_text(encoding="utf-8").replace(FIN_MANUAL, "- A mano.\n" + FIN_MANUAL)
        ruta.write_text(texto, encoding="utf-8", newline="\n")
    construir(paquete)
    for relativo in ("cap3_correcciones/pendientes.md", "cap3_correcciones/CORRECCIONES.md"):
        assert "- A mano." in (paquete / relativo).read_text(encoding="utf-8")


def test_marcadores_danados_detienen_el_build_sin_tocar_el_archivo(paquete):
    ruta = paquete / CARPETA_43 / "CONTENIDO.md"
    danado = ruta.read_text(encoding="utf-8").replace(INICIO_MANUAL, "")
    ruta.write_text(danado, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="Marcadores"):
        construir(paquete)
    assert ruta.read_text(encoding="utf-8") == danado


def test_figura_o_tabla_retirada_del_registro_se_quita(paquete):
    sobrante = paquete / CARPETA_43 / "figuras" / "vieja.png"
    sobrante.write_bytes(b"x")
    construir(paquete)
    assert not sobrante.exists()


def test_paquete_del_repositorio_esta_al_dia(tmp_path):
    copia = tmp_path / "informe"
    shutil.copytree(DESTINO, copia)
    construir(copia)
    assert huellas(copia) == huellas(DESTINO)


def test_cada_seccion_tiene_su_molde(paquete):
    for seccion in SECCIONES:
        carpeta = paquete / seccion.carpeta
        assert (carpeta / "pendientes.md").exists()
        if seccion.clave in ("cap3", "ref"):
            continue
        assert (carpeta / "CONTENIDO.md").exists()
        assert (carpeta / "figuras" / "figuras.md").exists()
        assert (carpeta / "tablas" / "tablas.md").exists()


def test_numeracion_empieza_en_tabla_5_y_figura_2():
    asignados = numeros()
    assert asignados["F_MODULOS"] == "Figura 2"
    assert asignados["T_DESCRIPTIVA"] == "Tabla 5"
    assert asignados["F_ACF"] == "Figura 5"
    assert len(set(asignados.values())) == len(ITEMS)


def test_indice_lista_todas_las_carpetas(paquete):
    indice = (paquete / "INDICE.md").read_text(encoding="utf-8")
    for seccion in SECCIONES:
        assert f"`{seccion.carpeta}/`" in indice


def test_formato_numerico_espanol():
    assert es(289290) == "289 290"
    assert es(0.0123, 3) == "0,012"
    assert es(-1234.5, 1) == "−1 234,5"


def test_tabla_descriptiva_con_coma_y_punto_y_coma(paquete):
    tabla = pd.read_csv(
        paquete / CARPETA_43 / "tablas" / "t_descriptiva.csv", sep=";", encoding="utf-8-sig", dtype=str
    ).set_index("Acción")
    assert tabla.loc["META", "Barras"] == "289 289"
    assert tabla.loc["META", "Curtosis en exceso"] == "24,70"
    assert tabla.loc["MSFT", "Desviación estándar (%)"] == "0,0596"


def test_controles_citados_existen(paquete):
    for archivo in ("test_eda.py", "test_data.py", "test_models.py"):
        pruebas = (RAIZ / "tests" / archivo).read_text(encoding="utf-8")
        citados = set()
        for ruta in paquete.rglob("CONTENIDO.md"):
            citados |= set(re.findall(rf"tests/{re.escape(archivo)}::(\w+)", ruta.read_text(encoding="utf-8")))
        assert len(citados) >= 8
        for nombre in citados:
            assert f"def {nombre}(" in pruebas


def test_textos_de_correccion_coinciden_con_el_informe():
    if not INFORME.exists():
        pytest.skip("Informe de tesis.docx no disponible")
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    raiz = ET.fromstring(zipfile.ZipFile(INFORME).read("word/document.xml"))
    parrafos = ["".join(t.text or "" for t in p.iter(ns + "t")) for p in raiz.iter(ns + "p")]
    texto = "\n".join(parrafos)
    for c in correcciones(cargar_resultados()):
        # Una vez aplicada la corrección en Word, lo que se encuentra es el texto nuevo.
        assert texto.count(c["borrar"]) == 1 or c["pegar"] in texto, c["motivo"]


def test_4_4_declara_cifra_exacta_y_redondeo(paquete):
    contenido = (paquete / "4.4_preparacion/CONTENIDO.md").read_text(encoding="utf-8")
    assert "La cifra exacta es 99,07 % de la población, y es la misma muestra que el capítulo III redondea a 99 %." in contenido


def test_correcciones_usan_cifras_de_la_muestra():
    textos = correcciones(cargar_resultados())
    assert textos[0]["pegar"] == (
        "La muestra se fija en el 99 % de la población, redondeado a sesiones completas, y comprende las 745 sesiones "
        "desde el 17 de octubre de 2023, con 289 290 barras de un minuto por empresa y 289 289 en META."
    )
    otra_fecha = {**cargar_resultados(), "cortes": pd.DataFrame({"primera_sesion": ["2024-01-05"]})}
    assert "desde el 5 de enero de 2024," in correcciones(otra_fecha)[0]["pegar"]
    assert len(textos) == 12
    assert textos[1]["pegar"] == "y de las barras limpias se toma la muestra del 99 %, 289 290 barras por empresa y 289 289 en META."
    assert textos[2]["pegar"] == "preprocesamiento, usos, distribución y mantenimiento"
    assert "13.0" in textos[4]["pegar"]
    assert "matplotlib" not in textos[4]["pegar"]
    assert textos[5]["pegar"] == "con un parámetro de escala aprendible por cabeza en cada capa."
    assert textos[6]["pegar"] == "la versión 3 con todos los λ iguales a cero"


def test_figuras_de_4_2_vienen_de_results_models(paquete):
    carpeta = paquete / "4.2_arquitectura/figuras"
    for nombre in ("figura_modulos.png", "figura_atencion.png"):
        assert (carpeta / nombre).read_bytes() == (RAIZ / "results/models/figuras" / nombre).read_bytes()


def test_tabla_elegida_coincide_con_la_seleccion_y_los_parametros(paquete):
    tabla = pd.read_csv(paquete / "4.5_modelado/tablas/t_elegida.csv", sep=";", encoding="utf-8-sig", dtype=str)
    assert len(tabla) == 15
    fila = tabla[(tabla["Acción"] == "META") & (tabla["Horizonte (min)"] == "20")].iloc[0]
    # results/train/seleccion.csv, META h = 20: V1 y V3 eligen la 0 y V2 la 2.
    assert (fila["Configuración V1 y V3"], fila["Configuración V2"]) == ("0", "2")
    r = cargar_resultados()
    k = r["configuraciones"].loc[0]
    p = r["parametros_modelos"].set_index(["capas", "cabezas", "dimension"]).loc[(k["capas"], k["cabezas"], k["dimension"])]
    assert fila["Parámetros V1"] == es(p["version_1"])
    assert fila["Parámetros V3"] == es(p["version_3"])


def test_tabla_arch_lm_une_la_sensibilidad(paquete):
    tabla = pd.read_csv(paquete / CARPETA_43 / "tablas" / "t_arch_lm.csv", sep=";", encoding="utf-8-sig", dtype=str).set_index("Acción")
    assert tabla.loc["GOOGL", "LM crudo"] == "17 870,1"
    assert tabla.loc["AMZN", "LM ajustado"] == "48 183,6"
    assert tabla.loc["MSFT", "Autocorrelación rezago 1 ajustada"] == "0,334"
