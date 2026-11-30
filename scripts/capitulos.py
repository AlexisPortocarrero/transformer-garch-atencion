"""Inserta las tablas y figuras del paquete en la redacción de los capítulos IV, V y VI y genera los Word de IV y V.

Cada tabla o figura se marca en el Markdown con una línea `<!-- TABLA T_X -->` o `<!-- FIGURA F_X -->` seguida de
`<!-- FIN -->`. Lo que hay entre las dos marcas se reescribe desde docs/informe/, con el número de numeracion.md, el
título y la nota del registro y el CSV o la imagen del paquete. Se detiene si una tabla o figura no se mencionó antes
en el texto con su número o si los números no van en orden.

Uso: python -m scripts.capitulos
Salida: docs/capitulo4/*.md, docs/capitulo5/capitulo5.md y docs/capitulo6/capitulo6.md actualizados, docs/capitulo4/capitulo4.docx y
docs/capitulo5/capitulo5.docx
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from src.eda.datos import RAIZ
from src.paquete.build import numeros
from src.paquete.registro import ITEMS, SECCIONES

PAQUETE = RAIZ / "docs/informe"
CAPITULO_4 = RAIZ / "docs/capitulo4"
CAPITULO_5 = RAIZ / "docs/capitulo5"
CAPITULO_6 = RAIZ / "docs/capitulo6"
ARCHIVOS_4 = ("4.2_arquitectura.md", "4.3_comprension.md", "4.4_preparacion.md", "4.5_modelado.md", "4.6_evaluacion.md")
MARCA = re.compile(r"<!-- (TABLA|FIGURA) (\w+) -->\n.*?<!-- FIN -->", re.S)
CARPETAS = {s.clave: s.carpeta for s in SECCIONES}
REGISTRO = {i.identificador: i for i in ITEMS}
ETIQUETA = {"TABLA": "tabla", "FIGURA": "figura"}


def nota(texto: str) -> str:
    # Subíndices del registro en la sintaxis de pandoc, para que Word no muestre el guion bajo.
    texto = texto.replace("π_train", "π~train~").replace("λ_{l,h}", "λ~l,h~")
    return "*Nota.*" + texto.removeprefix("Nota.")


def tabla_markdown(ruta: Path) -> str:
    d = pd.read_csv(ruta, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    filas = [list(d.columns), ["---"] * len(d.columns), *d.values.tolist()]
    # La barra de |λ| se escapa para que pandoc no la lea como separador de columna.
    return "\n".join("| " + " | ".join(c.replace("|", "\\|") for c in f) + " |" for f in filas)


def bloque(tipo: str, identificador: str, md: Path) -> str:
    item = REGISTRO[identificador]
    if ETIQUETA[tipo] != item.tipo or item.archivo is None:
        raise ValueError(f"{identificador} no es una {tipo.lower()} con archivo en el registro")
    carpeta = PAQUETE / CARPETAS[item.seccion] / ("tablas" if item.tipo == "tabla" else "figuras")
    if item.tipo == "tabla":
        cuerpo = tabla_markdown(carpeta / item.archivo)
    else:
        relativa = Path(os.path.relpath(carpeta / item.archivo, md.parent)).as_posix()
        cuerpo = f"![]({relativa}){{width=16cm}}"
    return (
        f"<!-- {tipo} {identificador} -->\n**{numeros()[identificador]}.**\n\n*{item.titulo}*\n\n"
        f"{cuerpo}\n\n{nota(item.nota)}\n<!-- FIN -->"
    )


def actualizar(md: Path, vistos: dict[str, int]) -> None:
    texto = md.read_text(encoding="utf-8")
    for m in MARCA.finditer(texto):
        numero = numeros()[m.group(2)]
        tipo, n = numero.split()
        if not re.search(rf"\b{numero}\b", texto[: m.start()]):
            raise ValueError(f"{numero} ({m.group(2)}) aparece en {md.name} sin mencionarse antes")
        if int(n) != vistos[tipo] + 1:
            raise ValueError(f"{numero} fuera de orden en {md.name}, se esperaba {tipo} {vistos[tipo] + 1}")
        vistos[tipo] = int(n)
    nuevo = MARCA.sub(lambda m: bloque(m.group(1), m.group(2), md), texto)
    md.write_text(nuevo, encoding="utf-8", newline="\n")


def pandoc() -> str:
    ruta = shutil.which("pandoc") or str(Path(os.environ["LOCALAPPDATA"]) / "Pandoc/pandoc.exe")
    if not Path(ruta).exists():
        raise FileNotFoundError("pandoc no está instalado")
    return ruta


def a_word(entradas: list[Path], salida: Path) -> None:
    subprocess.run(
        [pandoc(), *map(str, entradas), "-f", "markdown", "-t", "docx", "-o", str(salida), f"--resource-path={salida.parent}"],
        check=True,
    )


def main() -> None:
    # El informe ya tiene las Tablas 1 a 4 y la Figura 1.
    vistos = {"Tabla": 4, "Figura": 1}
    entradas_4 = [CAPITULO_4 / a for a in ARCHIVOS_4]
    for md in (*entradas_4, CAPITULO_5 / "capitulo5.md", CAPITULO_6 / "capitulo6.md"):
        actualizar(md, vistos)
    a_word(entradas_4, CAPITULO_4 / "capitulo4.docx")
    a_word([CAPITULO_5 / "capitulo5.md"], CAPITULO_5 / "capitulo5.docx")
    print(f"Última tabla {vistos['Tabla']}, última figura {vistos['Figura']}. Word en {CAPITULO_4} y {CAPITULO_5}")


if __name__ == "__main__":
    main()
