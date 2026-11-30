"""Figuras de la sección 4.2, a 300 dpi y con el estilo de la iteración 2."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from src.eda.analisis import configurar_estilo

BLANCO, GRIS, GRIS_CLARO = "white", "0.78", "0.93"
RADIO = 0.6


def caja(eje, izquierda, abajo, ancho, alto, texto="", relleno=BLANCO, tamano=10, zorder=2):
    eje.add_patch(
        FancyBboxPatch(
            (izquierda, abajo),
            ancho,
            alto,
            boxstyle=f"round,pad=0,rounding_size={RADIO}",
            facecolor=relleno,
            edgecolor="black",
            lw=0.9,
            zorder=zorder,
        )
    )
    if texto:
        eje.text(izquierda + ancho / 2, abajo + alto / 2, texto, ha="center", va="center", fontsize=tamano, zorder=zorder + 1)


def flecha(eje, desde, hasta, discontinua=False):
    eje.annotate(
        "",
        xy=hasta,
        xytext=desde,
        zorder=4,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "black",
            "lw": 1.1,
            "linestyle": (0, (4, 2)) if discontinua else "-",
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def lienzo(ancho: float, alto: float):
    figura, eje = plt.subplots(figsize=(ancho / 10, alto / 10))
    eje.set_xlim(0, ancho)
    eje.set_ylim(0, alto)
    eje.axis("off")
    figura.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return figura, eje


def figura_modulos(destino: Path) -> None:
    figura, eje = lienzo(63, 40)
    caja(eje, 0.5, 26, 10, 8, "Ingesta\nde datos")
    caja(eje, 14, 26, 10, 8, "Preparación\nde datos")
    caja(eje, 14, 5, 10, 9, "Estimación\nGARCH(1,1)")
    caja(eje, 33, 2, 17, 36, relleno=GRIS_CLARO, zorder=1)
    eje.text(41.5, 35.8, "Arquitectura Transformer", ha="center", va="center", fontsize=9.5)
    caja(eje, 35, 25, 13, 8, "Versión 1\nsin volatilidad", tamano=9.5)
    caja(eje, 35, 14.5, 13, 8, "Versión 2\ng(σ²) por entrada", tamano=9.5)
    caja(eje, 35, 4, 13, 8, "Versión 3\ng(σ²) en la atención", tamano=9.5)
    caja(eje, 53.5, 15, 9, 8, "Evaluación")

    flecha(eje, (10.5, 30), (14, 30))
    flecha(eje, (24, 30), (33, 30))
    eje.text(28.5, 30.7, "barras\nnormalizadas", ha="center", va="bottom", fontsize=8.5)
    flecha(eje, (19, 26), (19, 14))
    eje.text(19.6, 20, "retornos\nde un minuto", ha="left", va="center", fontsize=8.5)
    flecha(eje, (24, 11), (35, 18.5), discontinua=True)
    flecha(eje, (24, 8), (35, 8), discontinua=True)
    eje.text(29, 6.9, "g(σ²)", ha="center", va="top", fontsize=9.5)
    flecha(eje, (50, 19), (53.5, 19))
    eje.text(51.75, 19.6, "logit", ha="center", va="bottom", fontsize=8.5)

    figura.savefig(destino / "figura_modulos.png")
    plt.close(figura)


def figura_atencion(destino: Path) -> None:
    figura, eje = lienzo(63, 62)
    x_centro = 19
    ancho = 22
    izquierda = x_centro - ancho / 2

    caja(eje, 2, 2, 13, 6, "Consultas Q")
    caja(eje, 23, 2, 13, 6, "Claves K")
    caja(eje, 50, 2, 12, 6, "Valores V")
    caja(eje, izquierda, 13, ancho, 6, r"Producto $q_i \cdot k_j$")
    caja(eje, izquierda, 23, ancho, 6, r"División entre $\sqrt{d}$")
    eje.add_patch(Circle((x_centro, 35), 1.6, facecolor=GRIS, edgecolor="black", lw=0.9, zorder=2))
    eje.text(x_centro, 35, "+", ha="center", va="center", fontsize=13, zorder=3)
    caja(eje, izquierda, 41, ancho, 6, "Softmax")
    caja(eje, izquierda, 51, ancho, 6, "Producto de los pesos por V")
    caja(eje, 33, 32, 18, 6, r"$\lambda_{l,h}\, g(\sigma_j^2)$", relleno=GRIS, tamano=12)
    caja(eje, 32, 21, 9.5, 6, r"$\lambda_{l,h}$" + "\naprendible", tamano=9.5)
    caja(eje, 43, 21, 9.5, 6, r"$g(\sigma_j^2)$" + "\ndel GARCH", tamano=9.5)

    flecha(eje, (8.5, 8), (14, 13))
    flecha(eje, (29.5, 8), (24, 13))
    flecha(eje, (x_centro, 19), (x_centro, 23))
    flecha(eje, (x_centro, 29), (x_centro, 33.4))
    flecha(eje, (x_centro, 36.6), (x_centro, 41))
    flecha(eje, (x_centro, 47), (x_centro, 51))
    flecha(eje, (x_centro, 57), (x_centro, 61.5))
    flecha(eje, (33, 35), (x_centro + 1.6, 35))
    flecha(eje, (36.75, 27), (38.5, 32))
    flecha(eje, (47.75, 27), (45.5, 32))
    eje.plot([56, 56], [8, 54], color="black", lw=1.1, zorder=3)
    flecha(eje, (56, 54), (izquierda + ancho, 54))

    eje.text(x_centro + 0.7, 38.8, r"$\mathrm{logit}_{ij}$", ha="left", va="center", fontsize=10)
    eje.text(x_centro + 0.7, 60, "Salida de la cabeza h", ha="left", va="center", fontsize=9.5)
    eje.text(x_centro - 0.7, 31.2, r"$q_i \cdot k_j / \sqrt{d}$", ha="right", va="center", fontsize=10)

    figura.savefig(destino / "figura_atencion.png")
    plt.close(figura)


def generar_figuras(destino: Path) -> None:
    configurar_estilo()
    destino.mkdir(parents=True, exist_ok=True)
    figura_modulos(destino)
    figura_atencion(destino)
