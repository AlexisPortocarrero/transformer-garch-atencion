"""Verifica en Crossref los DOI de la lista de referencias del informe y marca las entradas sin DOI.

Uso: python -m scripts.doi_referencias
Salida: docs/informe/referencias/lista_informe_doi.md

Lee la lista desde "Informe de tesis.docx". Un DOI de la lista se contrasta con el título que devuelve Crossref,
o DataCite para los de arXiv (10.48550). Los DOI de ENCONTRADOS salieron de búsquedas en Crossref revisadas a mano,
y se contrastan igual.
"""

import json
import re
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import date

from src.eda.datos import RAIZ

INFORME = RAIZ.parent / "Informe de tesis.docx"
SALIDA = RAIZ / "docs/informe/referencias/lista_informe_doi.md"
CABECERA = {"User-Agent": "tesis-referencias (mailto:portocarrerohuancasebastian@gmail.com)"}
NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Clave: comienzo de la entrada en la lista. Valor: DOI hallado en Crossref para una entrada que no lo tiene.
ENCONTRADOS = {
    "Harris, L. (2003)": "10.1093/oso/9780195144703.001.0001",
    "Harris, L. (2015)": "10.2470/rf.v2015.n4.1",
}
# Entradas sin DOI en Crossref, con lo que se buscó.
SIN_DOI = {
    "Alpaca Securities.": "Página web, sin DOI.",
    "Demšar, J. (2006)": "Journal of Machine Learning Research no asigna DOI. Sin resultado en Crossref.",
    "Goodfellow, I.": "Libro de MIT Press. Sin resultado en Crossref por título ni por ISBN 9780262035613.",
    "Hernández-Sampieri, R.": "Libro de McGraw-Hill. Sin resultado en Crossref.",
    "Liu, F. (2021)": "Tesis doctoral en Scholarship@Western. Sin resultado en Crossref.",
    "López de Prado, M. (2018)": "Libro de Wiley. Sin resultado en Crossref por título ni por ISBN 9781119482086.",
    "Pineau, J.": "Journal of Machine Learning Research no asigna DOI. Sin resultado en Crossref.",
    "Project Management Institute. (2022)": "Guía de PMI. Sin resultado en Crossref.",
    "Project Management Institute. (2025)": "Guía de PMI. Sin resultado en Crossref.",
    "Vaswani, A.": "NeurIPS no asigna DOI. En Crossref solo aparecen reposiciones de 2025 de otro editor (prefijo 10.65215), que no son la fuente citada.",
    "World Federation of Exchanges.": "Informe en PDF. Sin resultado en Crossref.",
    "Zhang, A.": "Libro de Cambridge University Press. Sin resultado en Crossref por título ni por ISBN 9781009389433.",
}


def leer_lista() -> list[str]:
    raiz = ET.fromstring(zipfile.ZipFile(INFORME).read("word/document.xml"))
    parrafos = ["".join(t.text or "" for t in p.iter(NS + "t")).strip() for p in raiz.iter(NS + "p")]
    inicio = max(i for i, p in enumerate(parrafos) if p == "REFERENCIAS.")
    fin = next(i for i in range(inicio, len(parrafos)) if parrafos[i] == "ANEXOS.")
    return [p for p in parrafos[inicio + 1 : fin] if p]


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", "", texto)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", texto.lower())


def titulo_registrado(doi: str) -> tuple[str, str]:
    if doi.startswith("10.48550/"):
        url, fuente = f"https://api.datacite.org/dois/{urllib.parse.quote(doi)}", "DataCite"
        datos = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=CABECERA), timeout=60))
        return datos["data"]["attributes"]["titles"][0]["title"], fuente
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
    datos = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=CABECERA), timeout=60))["message"]
    return datos["title"][0], "Crossref"


def verificar(entrada: str, doi: str) -> str:
    try:
        titulo, fuente = titulo_registrado(doi)
    except Exception as error:  # un DOI que no resuelve se reporta, no detiene la lista
        return f"No resuelve ({error})"
    coincide = normalizar(titulo)[:40] in normalizar(entrada)
    return f"{fuente}, {'título coincide' if coincide else 'TÍTULO NO COINCIDE'}: {titulo}"


def main() -> None:
    filas = []
    for entrada in leer_lista():
        doi = re.search(r"https://doi\.org/(\S+)", entrada)
        clave_encontrado = next((k for k in ENCONTRADOS if entrada.startswith(k)), None)
        clave_sin = next((k for k in SIN_DOI if entrada.startswith(k)), None)
        if doi:
            filas.append((entrada, "Con DOI en la lista", verificar(entrada, doi.group(1))))
        elif clave_encontrado:
            nuevo = ENCONTRADOS[clave_encontrado]
            filas.append((entrada, f"DOI hallado, agregar https://doi.org/{nuevo}", verificar(entrada, nuevo)))
        elif clave_sin:
            filas.append((entrada, "**SIN DOI**", SIN_DOI[clave_sin]))
        else:
            raise ValueError(f"Entrada sin clasificar: {entrada[:60]}")
    lineas = [
        "# Lista de referencias del informe y sus DOI",
        "",
        f"Generada con `python -m scripts.doi_referencias` el {date.today():%d/%m/%Y} desde `Informe de tesis.docx`. "
        f"{len(filas)} entradas. Con DOI {sum(f[1].startswith('Con DOI') for f in filas)}, "
        f"DOI hallado {sum(f[1].startswith('DOI hallado') for f in filas)}, sin DOI {sum(f[1] == '**SIN DOI**' for f in filas)}.",
        "",
    ]
    for entrada, estado, detalle in filas:
        lineas += [f"- {entrada}", f"  - Estado: {estado}", f"  - Verificación: {detalle}"]
    SALIDA.write_text("\n".join(lineas) + "\n", encoding="utf-8", newline="\n")
    print(SALIDA)


if __name__ == "__main__":
    main()
