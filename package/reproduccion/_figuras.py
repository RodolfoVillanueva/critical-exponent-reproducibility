# -*- coding: utf-8 -*-
"""Figuras principales y tablas principales de la candidata (oleadas 1–4).

Este módulo materializa **seis figuras numeradas** (1–3 y 6 de la oleada 3; 4 y 5 de
la oleada 4) y **dos tablas numeradas** a partir de los CSVs verificados de
``datos/``. No recalcula ningún cómputo pesado: toda cifra se lee de los artefactos
materializados o se recomputa con aritmética exacta ya auditada (``_widom``).
Ninguna cifra se escribe como constante manual.

La reparación de la oleada 4 (``inspeccion_cualitativa_no_medida`` del coordinador)
aplica, sin tocar ningún cálculo:

- las leyendas se desplazan fuera del área de datos (franja reservada inferior),
  para no cubrir letras de panel ni puntos;
- los códigos internos (``M010``, ``A0xx``, ``F1``, ``H``, ``S``) se sustituyen por
  Material + Autor (Año) o descriptivos verificables;
- las fórmulas químicas y matemáticas usan subíndices (``mathtext``);
- la figura 2(b) separa cada ventana de campo en ejes propios y prolonga las rectas
  ajustadas hasta su intersección con los ejes, distinguiendo el tramo extrapolado;
- las tablas LaTeX usan columnas de ancho fijo adaptativo y filas compactas, sin
  etiquetas ``V1``/``V2``.

Las figuras 4 y 5 (oleada 4) materializan el contraste global con \\(T_c\\) fija
frente a libre (γ̂, T̂c y D_γ por ventana, N = 0 y 1/3) y las distribuciones
emparejadas de D_γ de P1 (soporte exacto), E1 y E2 con la referencia experimental.

Uso (desde la raíz del paquete):

    python -B reproduccion/figuras_tablas.py
    python -B reproduccion/figuras_tablas.py --solo-figuras
"""
from __future__ import annotations

import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Salida por consola reproducible: los títulos/etiquetas contienen griego y
# subíndices mathtext que el terminal Windows (cp1252) no puede codificar.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")  # backend sin pantalla (determinista, reproducible)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ._comun import OUTPUT_DIR, _ols, sha256
from ._geometria import FACTOR_LECTURA2
from ._widom import (Ruta, TRIADA, UMBRAL, banda_impresa, frac, max_AB_exact,
                     min_abs_AB_exact)

# ---------------------------------------------------------------------------
# Rutas de trabajo
# ---------------------------------------------------------------------------

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
FIGURAS = CAND / "figuras"
TABLAS = CAND / "tablas"

# ---------------------------------------------------------------------------
# Estilo editorial común (accesible, legible en escala de grises y color)
# ---------------------------------------------------------------------------

# Paleta Okabe-Ito (segura para daltonismo) adaptada al significado científico.
COLOR = {
    "C": "#009E73",        # compatible (verde)
    "R": "#E69F00",        # requiere banda de redondeo (naranja)
    "X": "#D55E00",        # excluido (bermellón)
    "exp": "#0072B2",      # experimento (azul)
    "S1": "#CC79A7",       # control S1 (rosa)
    "S0": "#999999",       # control S0 (gris)
    "w20": "#0072B2",      # ventana 20–40 kOe (azul)
    "w30": "#E69F00",      # ventana 30–40 kOe (naranja)
    "ref": "#444444",      # referencia / eje neutro (gris oscuro)
    "frontera": "#333333",  # frontera convencional
    "banda": "#222222",     # banda impresa (negro)
    "alcanzable": "#666666",  # intervalo alcanzable (gris)
}

# Los marcadores/estilos de trazo distintos aseguran lectura en escala de grises.
MARKER = {"C": "o", "R": "s", "X": "^"}


def estilo() -> None:
    """Parámetros globales de estilo tipográfico y de trazo."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "lines.markersize": 4.0,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "grid.linestyle": ":",
        "savefig.dpi": 300,
        "savefig.bbox": "standard",
        "figure.constrained_layout.use": False,
        "mathtext.fontset": "dejavusans",
    })


def _verificar_solapes(fig, nombre: str) -> None:
    """Verifica solapes reales de leyendas, títulos, etiquetas de eje y textos
    flotantes contra las áreas de datos de los ejes y entre sí, una vez dibujado
    el lienzo (cajas delimitadoras en píxeles de pantalla). Informa por stdout y
    no modifica la figura ni detiene la generación."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()

    def _rect(bb):
        return (float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1))

    def _area_interseccion(a, b):
        ix = min(a[2], b[2]) - max(a[0], b[0])
        iy = min(a[3], b[3]) - max(a[1], b[1])
        return ix * iy if (ix > 0.0 and iy > 0.0) else 0.0

    def _nom_ax(ax):
        return (ax.get_title() or "untitled")[:22]

    datos = []
    flotantes = []
    for ax in fig.axes:
        datos.append((f"data[{_nom_ax(ax)}]", _rect(ax.get_window_extent(r))))
    for ax in fig.axes:
        if ax.title and ax.title.get_text():
            flotantes.append((f"title[{_nom_ax(ax)}]",
                              _rect(ax.title.get_window_extent(r))))
        for t in ax.texts:
            flotantes.append((f"text[{t.get_text()[:14]}]",
                              _rect(t.get_window_extent(r))))
        if ax.xaxis.label.get_text():
            flotantes.append((f"xlabel[{ax.xaxis.label.get_text()[:14]}]",
                              _rect(ax.xaxis.label.get_window_extent(r))))
        if ax.yaxis.label.get_text():
            flotantes.append((f"ylabel[{ax.yaxis.label.get_text()[:14]}]",
                              _rect(ax.yaxis.label.get_window_extent(r))))
        for tk in ax.get_xticklabels():
            if tk.get_text() and "$" not in tk.get_text():
                flotantes.append((f"xtick[{tk.get_text()[:10]}]",
                                  _rect(tk.get_window_extent(r))))
        for tk in ax.get_yticklabels():
            if tk.get_text() and "$" not in tk.get_text():
                flotantes.append((f"ytick[{tk.get_text()[:12]}]",
                                  _rect(tk.get_window_extent(r))))
    for leg in fig.legends:
        flotantes.append(("legend", _rect(leg.get_window_extent(r))))

    fig_rect = _rect(fig.get_window_extent(r))

    problemas = []
    umbral = 3.0  # px de lado mínimo de intersección para reportar
    for nf, bf in flotantes:
        for nd, bd in datos:
            a = _area_interseccion(bf, bd)
            if a > umbral * umbral:
                problemas.append(f"  {nf} overlaps {nd} ({a:.0f} px²)")
        # clipping: element extends outside canvas (standard bbox)
        fuera = (bf[0] < fig_rect[0] - 1.0 or bf[2] > fig_rect[2] + 1.0
                 or bf[1] < fig_rect[1] - 1.0 or bf[3] > fig_rect[3] + 1.0)
        if fuera:
            problemas.append(f"  {nf} outside canvas")
    for i in range(len(flotantes)):
        for j in range(i + 1, len(flotantes)):
            a = _area_interseccion(flotantes[i][1], flotantes[j][1])
            if a > umbral * umbral:
                problemas.append(f"  {flotantes[i][0]} overlaps {flotantes[j][0]} "
                                 f"({a:.0f} px²)")

    if problemas:
        print(f"[overlaps] {nombre}:")
        for p in sorted(set(problemas)):
            print(p)
    else:
        print(f"[overlaps] {nombre}: none")


def guardar(fig, nombre: str) -> None:
    """Guarda la figura como PDF vectorial y PNG de alta resolución.

    Antes de guardar comprueba que no haya solapes de textos/leyendas sobre
    áreas de datos ajenas ni entre sí."""
    _verificar_solapes(fig, nombre)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / f"{nombre}.pdf", format="pdf")
    fig.savefig(FIGURAS / f"{nombre}.png", format="png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Carga de artefactos verificados
# ---------------------------------------------------------------------------

def cargar_csv(rel: str) -> List[Dict[str, str]]:
    """Lee un CSV de ``datos/`` (rutas relativas a ``datos/``)."""
    with (DATOS / rel).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cargar_json(rel: str) -> Any:
    return json.loads((DATOS / rel).read_text(encoding="utf-8"))


def _f(x: str) -> float:
    return float(x)


def etiqueta_panel(ax, texto: str) -> None:
    """Letra de panel (a), (b), ... FUERA del área de datos, en la esquina
    superior izquierda, por encima del eje superior (no tapa datos ni el título
    centrado ni la etiqueta de tick superior)."""
    ax.text(-0.06, 1.13, texto, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom", ha="right", zorder=10)


def leyenda_figura(fig, handles, x: float, y: float, ncol: int = 3,
                   titulo: Optional[str] = None, fontsize: float = 7.0,
                   loc: str = "upper center") -> None:
    """Leyenda de figura en coordenadas de figura explícitas (franja reservada).

    ``loc`` con ``bbox_to_anchor=(x, y)`` ancla la leyenda en la fracción (x, y)
    de la figura; con ``loc="upper center"`` crece hacia abajo desde ``y`` y con
    ``loc="lower center"`` crece hacia arriba desde ``y``. Así cada franja se
    reserva con exactitud y no se superpone a paneles.
    """
    fig.legend(handles=handles, loc=loc, bbox_to_anchor=(x, y),
               ncol=ncol, title=titulo, framealpha=0.95, fontsize=fontsize,
               borderpad=0.5, handletextpad=0.6, columnspacing=1.0,
               borderaxespad=0.4)


# ---------------------------------------------------------------------------
# Correspondencia código interno -> Material + Autor (año) (verificable)
# ---------------------------------------------------------------------------

# Procedencia: ``widom_entradas_12_unidades_consolidadas_v0.2.csv`` (columna
# ``articulo_autor_anio`` y ``conjunto_u_orientacion``), auditado y referenciado en
# ``verificacion/procedencia.json``. La notación de material coincide con la Tabla
# II de la candidata v0.11 (p. ej. A019 = «CrVI₆»). Ningún nombre se inventa aquí.
MATERIALES: Dict[str, Tuple[str, str, str]] = {
    # unit -> (author, year, material in mathtext)
    "A001": ("Lin et al.", "2017", "CrGeTe$_3$"),
    "A002": ("Liu and Petrovic", "2017", "CrGeTe$_3$"),
    "A003": ("Liu, Ivanovski, and Petrovic", "2017", "Fe$_{3-x}$GeTe$_2$"),
    "A004": ("Liu et al.", "2017", "Fe$_3$GeTe$_2$"),
    "A005": ("Liu, Abeykoon, and Petrovic", "2020", "VI$_3$"),
    "A006": ("Li et al.", "2020", "Fe$_5$GeTe$_2$"),
    "A009": ("Liu and Petrovic", "2018", "CrI$_3$"),
    "A010": ("Liu et al.", "2019", "CrI$_3$"),
    "A018": ("Liu et al.", "2016", "CrSiTe$_3$"),
    "A019": ("Wang et al.", "2025", "CrVI$_6$"),
    "A012-013": ("Mondal et al.", "2021", "Fe$_4$GeTe$_2$"),
    "A015": ("Algaidi et al.", "2024", "Fe$_3$GaTe$_2$"),
}

# Fila censal (``row`` de resolucion_nominal.csv) -> unidad Widom. Solo M010 no
# resuelve y se anota en la figura 1(a); el resto del mapa es defensivo.
FILA_A_UNIDAD = {
    "M001": "A001", "M002": "A002", "M003": "A003", "M004": "A004",
    "M005": "A005", "M006": "A006", "M009": "A009", "M010": "A010",
    "M015": "A015", "M018": "A018", "M019": "A019",
}

# Descriptivo breve del método de la ruta (para hacer explícita la selección).
METODO_DESC = {
    "MAP-text": "MAP (text)",
    "MAP": "MAP",
    "reported-final (=MAP)": "MAP (reported)",
    "MAP-ab": "MAP, H∥ab",
    "MAP-c": "MAP, H∥c",
    "iMAP": "iMAP",
    "KF-text": "KF (text)",
    "KF": "KF",
    "KF-ab": "KF, H∥ab",
    "KF-c": "KF, H∥c",
    "KFP": "KFP",
    "MEC": "MEC",
}

# Regla explícita de selección de ruta: preferir la familia MAP (gráfica de Arrott
# modificada, determinación canónica), luego KF, y en empate el orden de esta lista.
_PREFERENCIA_RUTA = [
    "MAP", "MAP-text", "reported-final (=MAP)", "MAP-c", "MAP-ab", "iMAP",
    "KF", "KF-text", "KF-c", "KF-ab", "KFP", "MEC",
]


def _etiqueta_unidad(unidad: str) -> str:
    """«Autor (Año) · Material» con subíndices químicos (mathtext)."""
    autor, anio, mat = MATERIALES[unidad]
    return f"{autor} ({anio}) · {mat}"


def _etiqueta_unidad_ruta(unidad: str, metodo: str) -> str:
    """«Autor (Año) · Material — método» para hacer explícita la ruta mostrada."""
    autor, anio, mat = MATERIALES[unidad]
    return f"{autor} ({anio}) · {mat} — {METODO_DESC.get(metodo, metodo)}"


# Método aún más breve para las etiquetas de eje (yticklabels) de la figura 1(b):
# mantiene la familia (MAP/KF/…) y, cuando importa, la orientación, sin repetir
# el autor completo. Ningún código se inventa: proviene de ``widom_rutas.csv``.
METODO_BREVE = {
    "MAP-text": "MAP text",
    "MAP": "MAP",
    "reported-final (=MAP)": "MAP rep.",
    "MAP-ab": "MAP ab",
    "MAP-c": "MAP c",
    "iMAP": "iMAP",
    "KF-text": "KF text",
    "KF": "KF",
    "KF-ab": "KF ab",
    "KF-c": "KF c",
    "KFP": "KFP",
    "MEC": "MEC",
}


def _etiqueta_unidad_ruta_breve(unidad: str, metodo: str) -> str:
    """«Material · Autor (año) · método breve» para las etiquetas de eje."""
    autor, anio, mat = MATERIALES[unidad]
    return f"{mat} · {autor} ({anio}) · {METODO_BREVE.get(metodo, metodo)}"


def _etiqueta_fila(fila: str) -> str:
    """Etiqueta legible de una fila censal (``M0xx``) o respaldo descriptivo."""
    unidad = FILA_A_UNIDAD.get(fila)
    if unidad is not None:
        return _etiqueta_unidad(unidad)
    return f"census row {fila}"


# ---------------------------------------------------------------------------
# Utilidad: recuento de rutas/unidades de V1 desde los CSVs
# ---------------------------------------------------------------------------

def _contar(clase_rows: List[Dict[str, str]], col: str) -> Dict[str, int]:
    c = {"C": 0, "R": 0, "X": 0}
    for r in clase_rows:
        v = r[col]
        if v in c:
            c[v] += 1
    return c


# ---------------------------------------------------------------------------
# Figura 1 — Resolución nominal y consistencia documental
# ---------------------------------------------------------------------------

def _frontera_resolucion() -> Tuple[float, float]:
    """Umbrales de la frontera convencional en el plano (σ_β, σ_γ).

    La condición global es min_{ij} K_ij > 1 (estricta) con
    K_ij = max(|dβ|/σ_β, |dγ|/σ_γ)/√5.991. El par limitante (menor dβ y menor
    dγ) es XY–Heisenberg; su recinto domina la unión de los tres recintos.
    """
    pares = []
    for i in range(3):
        for j in range(i + 1, 3):
            dbeta = abs(TRIADA[i][1] - TRIADA[j][1])
            dgamma = abs(TRIADA[i][2] - TRIADA[j][2])
            pares.append((dbeta, dgamma))
    dbeta, dgamma = min(pares, key=lambda p: (p[0], p[1]))
    raiz = math.sqrt(float(UMBRAL))
    return float(dbeta) / raiz, float(dgamma) / raiz


def _ruta_representativa(unidad: str, clase: str,
                         rutas: List[Dict[str, str]]) -> Dict[str, str]:
    """Ruta representativa de una unidad bajo regla explícita.

    Se elige, entre las rutas cuya clase coincide con la clase consolidada de la
    unidad, la primera según ``_PREFERENCIA_RUTA`` (familia MAP antes que KF, y
    orden determinista de desempate). Si ninguna ruta lleva la clase consolidada
    se toma la primera por preferencia. Regla documentada en el pie de la figura.
    """
    preferencia = {nombre: i for i, nombre in enumerate(_PREFERENCIA_RUTA)}
    candidatas = [r for r in rutas if r["clase"] == clase] or rutas
    candidatas = sorted(candidatas, key=lambda r: preferencia.get(r["ruta"], 99))
    return candidatas[0]


def _intervalo_alcanzable(r: Ruta, convencion: str = "principal") -> Dict[str, Fraction]:
    """Intervalo de barra alcanzable sobre la caja de redondeo y banda impresa.

    Devuelve ``{m_AB, M_AB, s_lo, s_hi}`` con ``[m_AB, M_AB]`` el intervalo
    alcanzable de la barra propagada (mínimo/máximo exacto de |A−B| y A+B sobre
    la caja) y ``[s_lo, s_hi]`` la banda impresa (truncada en cero). Coincide con
    la construcción de ``clasificar_barra`` (§4.3), pero para cualquier clase.
    """
    beta = frac(r.beta)
    sbeta = frac(r.sbeta)
    gamma = frac(r.gamma)
    sgamma = frac(r.sgamma)
    h_b = r.half("beta")
    h_g = r.half("gamma")
    h_d = r.half("delta")
    if convencion == "principal":
        h_u, h_v, h_s = h_b, h_g, h_d
    elif convencion == "independiente":
        h_u, h_v, h_s = r.half("sbeta"), r.half("sgamma"), r.half("sdelta")
    else:
        raise ValueError(convencion)
    b_min, b_max = beta - h_b, beta + h_b
    g_min, g_max = gamma - h_g, gamma + h_g
    u_min = max(Fraction(0), sbeta - h_u)
    u_max = sbeta + h_u
    v_min = max(Fraction(0), sgamma - h_v)
    v_max = sgamma + h_v
    m_AB = min_abs_AB_exact(b_min, b_max, g_min, g_max, u_min, u_max, v_min, v_max)
    M_AB = max_AB_exact(b_min, g_max, u_max, v_max)
    s_lo, s_hi = banda_impresa(r.sdelta, h_s)
    return {"m_AB": m_AB, "M_AB": M_AB, "s_lo": s_lo, "s_hi": s_hi}


_FLOOR_BARRA = 1.5e-3  # piso de visualización para intervalos que alcanzan cero
ORDEN_FIG1C_METODOS: Tuple[str, ...] = ("KF", "Ms", "loglog")


def _handles_clase() -> List[Any]:
    """Handles for the shared class legend (C/R/X + printed/reachable band)."""
    handles = [
        Patch(color=COLOR["C"], label="Compatible (C)"),
        Patch(color=COLOR["R"], label="Rounding required (R)"),
        Patch(color=COLOR["X"], label="Excluded (X)"),
        Line2D([], [], color=COLOR["banda"], lw=3.5,
               label="Printed band $\\sigma_\\delta$"),
        Line2D([], [], color=COLOR["alcanzable"], lw=1.1, marker="|", ms=5.0,
               label="Reachable $[|A-B|,\\,A+B]$"),
    ]
    return handles


def _forest_barras(ax, filas: List[Dict[str, Any]]) -> None:
    """Forest plot de intervalos de barra (impresa vs alcanzable) en escala log.

    ``smin/smax`` es el intervalo alcanzable de la barra propagada
    ``[min_AB, max_AB]``; ``s_lo/s_hi`` es la banda impresa. Cuando el intervalo
    alcanzable llega a cero se recorta al piso de visualización y se dibuja una
    flecha izquierda. Las etiquetas (``etiqueta``) son Material · Autor (Año).
    """
    ys = []
    labels = []
    xmax = max(max(f["smax"], f["s_hi"]) for f in filas) * 1.4
    for idx, f in enumerate(filas):
        y = float(len(filas)) - idx
        ys.append(y)
        labels.append(f["etiqueta"])
        smin = max(f["smin"], _FLOOR_BARRA)
        smax = max(f["smax"], _FLOOR_BARRA)
        ax.plot([smin, smax], [y, y], color=COLOR[f["clase"]],
                lw=1.1, solid_capstyle="round", zorder=3)
        ax.plot([smin, smin], [y - 0.18, y + 0.18],
                color=COLOR[f["clase"]], lw=0.9, zorder=3)
        ax.plot([smax, smax], [y - 0.18, y + 0.18],
                color=COLOR[f["clase"]], lw=0.9, zorder=3)
        if f["smin"] < _FLOOR_BARRA:
            ax.plot([_FLOOR_BARRA], [y], marker="<", color=COLOR[f["clase"]],
                    ms=5.0, mec="none", zorder=4)
        ax.plot([f["s_lo"], f["s_hi"]], [y, y], color=COLOR["banda"], lw=4.0,
                alpha=0.85, solid_capstyle="butt", zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.set_xscale("log")
    ax.set_xlim(_FLOOR_BARRA / 2.0, xmax)
    ax.set_xlabel(r"$\sigma_\delta$")
    ax.grid(True, which="both", axis="x")


def figura_1() -> None:
    """Figura 1: (a) plano (σ_β, σ_γ); (b) Widom censal; (c) EuIn2P2 H∥c.

    Coordenadas explícitas ``fig.add_axes`` (sin ``tight_layout``): (a) y (c)
    en la fila superior y (b) ancho en la parte inferior, dejando mucho espacio
    a la izquierda de (b) para las etiquetas largas. Las leyendas ocupan dos
    franjas reservadas distintas (la de clase es compartida por (b) y (c), sin
    repetirse)."""
    estilo()
    # datos
    res = cargar_csv("v1/resolucion_nominal.csv")
    rutas = cargar_csv("v1/widom_rutas.csv")
    unidades = cargar_csv("v1/widom_unidades.csv")
    v2 = cargar_csv("v2/compatibilidad_simultanea.csv")

    rutas_pp = [r for r in rutas if r["procedencia"] == "primaria"
                and r["convencion"] == "principal"]
    unidades_pp = [u for u in unidades if u["procedencia"] == "primaria"
                   and u["convencion"] == "principal"]

    fig = plt.figure(figsize=(7.6, 7.8))

    # ---- panel (a): plano (σ_β, σ_γ) con la frontera REAL en L ----
    # Dirección §8.1: la región de fallo es la conjunción σβ ≥ b_β Y σγ ≥ b_γ;
    # su frontera está formada por las DOS SEMIRRECTAS (horizontal y vertical)
    # desde el vértice (b_β, b_γ), no por dos rectas completas. La segunda
    # lectura (barra dividida por 1.959964) está anidada: su frontera en L está
    # más alejada del origen y su región de fallo es un subconjunto de la primera.
    axa = fig.add_axes([0.10, 0.63, 0.33, 0.30])
    sb_crit, sg_crit = _frontera_resolucion()
    sb2_crit = sb_crit * float(FACTOR_LECTURA2)
    sg2_crit = sg_crit * float(FACTOR_LECTURA2)
    sbs = np.array([float(r["sigma_beta"]) for r in res])
    sgs = np.array([float(r["sigma_gamma"]) for r in res])
    ok = np.array([r["resuelve_ambas"] == "True" for r in res])
    xmin = np.min(sbs) / 1.8
    xmax = np.max(sbs) * 1.7
    ymin = np.min(sgs) / 1.8
    ymax = np.max(sgs) * 1.7
    # región de fallo de la lectura 1 (cuadrante cerrado superior-derecho)
    axa.fill_between([sb_crit, xmax], sg_crit, ymax, color="#DDDDDD",
                     alpha=0.6, zorder=0)
    # frontera en L de la lectura 1 (dos semirrectas + vértice)
    axa.plot([sb_crit, xmax], [sg_crit, sg_crit], "-", color=COLOR["frontera"],
             lw=1.2, zorder=1)
    axa.plot([sb_crit, sb_crit], [sg_crit, ymax], "-", color=COLOR["frontera"],
             lw=1.2, zorder=1)
    axa.plot([sb_crit], [sg_crit], marker="o", color=COLOR["frontera"],
             mfc=COLOR["frontera"], mec="white", mew=0.6, ms=4.5, zorder=5)
    # frontera en L de la lectura 2 (anidada, menos restrictiva)
    axa.plot([sb2_crit, xmax], [sg2_crit, sg2_crit], "--",
             color=COLOR["frontera"], lw=1.1, zorder=1)
    axa.plot([sb2_crit, sb2_crit], [sg2_crit, ymax], "--",
             color=COLOR["frontera"], lw=1.1, zorder=1)
    axa.plot([sb2_crit], [sg2_crit], marker="s", color=COLOR["frontera"],
             mfc=COLOR["frontera"], mec="white", mew=0.6, ms=4.5, zorder=5)
    axa.plot(sbs[ok], sgs[ok], "o", mfc=COLOR["exp"], mec="none", ms=5.5,
             zorder=3)
    axa.plot(sbs[~ok], sgs[~ok], "^", mfc=COLOR["X"], mec="none", ms=7.0,
             zorder=4)
    axa.set_xscale("log")
    axa.set_yscale("log")
    axa.set_xlim(xmin, xmax)
    axa.set_ylim(ymin, ymax)
    axa.set_xlabel(r"$\sigma_\beta$")
    axa.set_ylabel(r"$\sigma_\gamma$")
    axa.set_title(r"Nominal resolution: L-boundary (readings 1 & 2)",
                  fontsize=8.5)
    # compact boundary legend inside panel (upper-left empty log-log region)
    axa.legend(handles=[
        Line2D([], [], color=COLOR["frontera"], ls="-", lw=1.2,
               label="Boundary R1"),
        Line2D([], [], color=COLOR["frontera"], ls="--", lw=1.2,
               label="Boundary R2 (nested)"),
    ], loc="upper left", fontsize=6.8, framealpha=0.9, borderpad=0.5,
       handlelength=1.6, labelspacing=0.4)
    etiqueta_panel(axa, "(a)")

    # ---- panel (b): Widom censal (12 unidades, precisión primaria) ----
    axb = fig.add_axes([0.48, 0.12, 0.48, 0.38])
    filas_b = []
    for u in sorted(unidades_pp, key=lambda x: x["unidad"]):
        unidad = u["unidad"]
        clase = u["clase"]
        rutas_u = [r for r in rutas_pp if r["unidad"] == unidad]
        rep = _ruta_representativa(unidad, clase, rutas_u)
        ruta = Ruta(unidad, rep["ruta"], rep["beta"], rep["sigma_beta"],
                    rep["gamma"], rep["sigma_gamma"], rep["delta"],
                    rep["sigma_delta"])
        iv = _intervalo_alcanzable(ruta, "principal")
        filas_b.append({
            "etiqueta": _etiqueta_unidad_ruta_breve(unidad, rep["ruta"]),
            "clase": clase,
            "smin": float(iv["m_AB"]), "smax": float(iv["M_AB"]),
            "s_lo": float(iv["s_lo"]), "s_hi": float(iv["s_hi"]),
        })
    _forest_barras(axb, filas_b)
    axb.set_title("Widom census: 12 studies (primary precision)", fontsize=8.5)
    etiqueta_panel(axb, "(b)")

    # ---- panel (c): EuIn2P2 H∥c (3 celdas simultáneas) ----
    axc = fig.add_axes([0.65, 0.63, 0.31, 0.30])
    filas_c = []
    for c in v2:
        if c["compuesto"] == "EuIn2P2" and c["orientacion"] == "H||c":
            filas_c.append({
                "metodo": c["metodo"],
                "etiqueta": {"Ms": "magnetization curves (Ms)",
                             "KF": "Kouvel–Fisher",
                             "loglog": "log–log"}[c["metodo"]],
                "clase": c["clase"],
                "smin": float(frac(c["min_AB"])), "smax": float(frac(c["max_AB"])),
                "s_lo": float(frac(c["s_lo"])), "s_hi": float(frac(c["s_hi"])),
            })
    orden_c = {m: idx for idx, m in enumerate(ORDEN_FIG1C_METODOS)}
    filas_c.sort(key=lambda x: orden_c[x["metodo"]])
    _forest_barras(axc, filas_c)
    axc.set_title(r"EuIn$_2$P$_2$, $H\parallel c$ (simultaneous check)",
                  fontsize=8.5)
    etiqueta_panel(axc, "(c)")

    # ---- Strip 1 (between upper and lower rows): legend for (a) ----
    leyenda_figura(fig, [
        Line2D([], [], marker="o", ls="none", color=COLOR["exp"], ms=5.5,
               label="Resolves (R1 & R2)"),
        Line2D([], [], marker="^", ls="none", color=COLOR["X"], ms=6.0,
               label="Fails to resolve"),
        Patch(color="#DDDDDD", alpha=0.6, label="Failure region (R1)"),
    ], x=0.18, y=0.575, ncol=2)

    # ---- Franja 2 (inferior): leyenda de clase compartida por (b) y (c) ----
    leyenda_figura(fig, _handles_clase(), x=0.72, y=0.06, ncol=3)

    guardar(fig, "figura_1")


# ---------------------------------------------------------------------------
# Figura 2 — Cocientes de extrapolaciones e influencia condicionada vs completa
# ---------------------------------------------------------------------------

def _panel_cociente(ax, filas, color, zlabel, ylabel):
    """Panel de cocientes: ``d = ln(extrap_30/extrap_20)`` frente a ``z``, con la
    recta de regresión lineal (pendiente Δp) y la media de ``d`` (factor
    geométrico medio).

    Dirección §4.3: la media de ``d`` (ln del factor geométrico medio) se
    distingue del intercepto de la recta. Devuelve ``(Δp, media_geométrica)``
    para que el título los muestre.
    """
    z = np.array([float(r["z_ln"]) for r in filas], dtype=np.float64)
    d = np.array([float(r["d_ln"]) for r in filas], dtype=np.float64)
    fit = _ols(z, d)
    pendiente = float(fit["slope"])
    intercepto = float(fit["intercept"])
    media = float(np.mean(d))
    ax.plot(z, d, "o", color=color, ms=4.5, mec="none", zorder=3)
    zf = np.linspace(float(z.min()) - 0.10, float(z.max()) + 0.10, 40)
    ax.plot(zf, intercepto + pendiente * zf, "-", color=color, lw=1.6, zorder=4)
    ax.axhline(media, color=color, lw=1.1, ls=":", alpha=0.75, zorder=2)
    ax.set_xlim(float(z.min()) - 0.18, float(z.max()) + 0.18)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5])
    line_lo = intercepto + pendiente * (float(z.min()) - 0.10)
    line_hi = intercepto + pendiente * (float(z.max()) + 0.10)
    lo = min(float(d.min()), line_lo, media)
    hi = max(float(d.max()), line_hi, media)
    pad = 0.16 * (hi - lo) if (hi - lo) > 1e-12 else 0.01
    ax.set_ylim(lo - pad, hi + pad)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(4, prune="both"))
    ax.set_xlabel(zlabel)
    ax.set_ylabel(ylabel)
    return pendiente, float(math.exp(media))


# Colores/marcadores de los paneles de influencia (c)/(d) de la figura 2.
C_INFL_COND = "#333333"   # condicionada (regresión final)
C_INFL_INF = "#0072B2"    # reestimación completa, omisión de rama inferior
C_INFL_SUP = "#E69F00"    # reestimación completa, omisión de rama superior
C_INFL_26K = "#D55E00"    # isoterma de 26 K (superior más próxima a Tc)
T_26K = 26.000815000000003


def _panel_influencia(ax, omision, pareada, rama, param, simbolo) -> None:
    """Panel de influencia: cambio en Δp al omitir cada isoterma.

    - **Condicionada** (regresión final): sólo la rama pertinente (inferior para
      β, superior para γ); las omisiones de la otra rama no tocan esa regresión.
    - **Reestimación completa** (punto fijo congelado nominal): las 13 omisiones
      comparables, incluidas las cruzadas (una omisión de la rama opuesta también
      modifica β y γ al resolver de nuevo el operador completo).

    Los puntos se dibujan con marcadores separados y **sin unir** entre ramas (no
    se traza curva a través del salto de rama en ``Tc = 24 K``). La isoterma de
    26 K se marca con estrella en ambos paneles.
    """
    # Condicionada: sólo la rama pertinente.
    omi = sorted([r for r in omision if r["rama"] == rama],
                 key=lambda r: float(r["omitido_T_K"]))
    t_omi = np.array([float(r["omitido_T_K"]) for r in omi])
    c_omi = np.array([float(r["cambio_directo"]) for r in omi])

    # Reestimación completa: las 13 omisiones comparables (congelada nominal).
    campo = f"cambio_delta_{param}"
    comp = [r for r in pareada if r["modalidad"] == "congelada"
            and r["inicio"] == "nominal"
            and r["tipo_omision"] in ("inferior", "superior")
            and r["comparable"] == "True"]
    comp_inf = sorted([r for r in comp if r["tipo_omision"] == "inferior"],
                      key=lambda r: float(r["omision_T_K"]))
    comp_sup = sorted([r for r in comp if r["tipo_omision"] == "superior"],
                      key=lambda r: float(r["omision_T_K"]))
    t_inf = np.array([float(r["omision_T_K"]) for r in comp_inf])
    c_inf = np.array([float(r[campo]) for r in comp_inf])
    t_sup = np.array([float(r["omision_T_K"]) for r in comp_sup])
    c_sup = np.array([float(r[campo]) for r in comp_sup])

    ax.axhline(0.0, color="#AAAAAA", lw=0.8, zorder=0)
    ax.plot(t_omi, c_omi, "o", color=C_INFL_COND, ms=5.0, mec="none", zorder=3)
    ax.plot(t_inf, c_inf, "^", color=C_INFL_INF, ms=5.5, mec="none", zorder=4)
    ax.plot(t_sup, c_sup, "v", color=C_INFL_SUP, ms=5.5, mec="none", zorder=4)

    # Marca de la isoterma de 26 K sobre su punto de reestimación completa.
    for r in comp:
        if abs(float(r["omision_T_K"]) - T_26K) < 1e-6:
            ax.plot([float(r["omision_T_K"])], [float(r[campo])], "*",
                    color=C_INFL_26K, ms=13.0, mec="none", zorder=5)
            break

    ax.set_xlabel(r"omitted isotherm $T$ (K)")
    ax.set_ylabel(r"change in $\Delta %s$" % simbolo)
    ax.set_xlim(8.0, 38.0)
    ax.set_xticks([10.0, 20.0, 30.0])
    vals = np.concatenate([c_omi, c_inf, c_sup]) if (c_omi.size and c_inf.size
                                                     and c_sup.size) else c_omi
    ymax = float(np.max(np.abs(vals))) * 1.30 if vals.size else 0.01
    ax.set_ylim(-ymax, ymax)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(4, prune="both"))


def figura_2() -> None:
    """Figura 2: cocientes de extrapolaciones (β y γ) e influencia condicionada
    frente a reestimación completa. Ramas separadas; sin estimaciones fallidas.

    Dirección oleada 4: los paneles (c)/(d) grafican la reestimación completa
    nominal congelada contra las 13 omisiones comparables (incluidas las
    cruzadas) y la condicionada sólo en la rama pertinente; sin unir curvas a
    través del salto de rama; 26 K marcado en ambos; leyenda en castellano sin
    siglas sin definir. Los paneles (a)/(b) usan notación precisa (M_s y χ₀⁻¹) y
    z adimensional.
    """
    estilo()
    cocientes = cargar_csv("influencia/cocientes_termicos.csv")
    omision = cargar_csv("influencia/omision_condicionada.csv")
    pareada = cargar_csv("influencia/comparacion_pareada.csv")

    def _rama(rows, rama):
        return sorted([r for r in rows if r["rama"] == rama],
                      key=lambda r: float(r["T_K"]))

    coc_inf = _rama(cocientes, "inferior")
    coc_sup = _rama(cocientes, "superior")

    fig = plt.figure(figsize=(7.6, 8.8))

    # ---- (a) cocientes β (rama inferior) ----
    axa = fig.add_axes([0.12, 0.585, 0.37, 0.28])
    dp_a, amp_a = _panel_cociente(
        axa, coc_inf, COLOR["w20"],
        r"$z=\ln[(T_c-T)/1\,\mathrm{K}]$",
        r"$d=\ln(M_{s,30}/M_{s,20})$")
    axa.set_title(r"$\beta$ ratios: $\Delta\beta=%+.4f$, "
                  r"geom. mean=%.3f" % (dp_a, amp_a), fontsize=8.0)
    etiqueta_panel(axa, "(a)")

    # ---- (b) γ ratios (upper branch) ----
    axb = fig.add_axes([0.60, 0.585, 0.34, 0.28])
    dp_b, amp_b = _panel_cociente(
        axb, coc_sup, COLOR["w30"],
        r"$z=\ln[(T-T_c)/1\,\mathrm{K}]$",
        r"$d=\ln(\chi_{0,30}^{-1}/\chi_{0,20}^{-1})$")
    axb.set_title(r"$\gamma$ ratios: $\Delta\gamma=%+.4f$, "
                  r"geom. mean=%.3f" % (dp_b, amp_b), fontsize=8.0)
    etiqueta_panel(axb, "(b)")

    # ---- (c) β influence ----
    axc = fig.add_axes([0.12, 0.19, 0.37, 0.285])
    _panel_influencia(axc, omision, pareada, "inferior", "beta", r"\beta")
    axc.set_title("Influence on $\\Delta\\beta$", fontsize=8.5)
    etiqueta_panel(axc, "(c)")

    # ---- (d) γ influence ----
    axd = fig.add_axes([0.60, 0.19, 0.34, 0.285])
    _panel_influencia(axd, omision, pareada, "superior", "gamma", r"\gamma")
    axd.set_title("Influence on $\\Delta\\gamma$", fontsize=8.5)
    etiqueta_panel(axd, "(d)")

    # ---- Upper strip: legend for (a)/(b) ----
    leyenda_figura(fig, [
        Line2D([], [], color="#555555", ls="-", lw=1.5,
               label="linear regression (slope)"),
        Line2D([], [], color="#555555", ls=":", lw=1.3,
               label="mean of $d$ = ln(geometric mean factor)"),
    ], x=0.50, y=0.985, ncol=2)

    # ---- Lower strip: legend for (c)/(d) ----
    leyenda_figura(fig, [
        Line2D([], [], color=C_INFL_COND, marker="o", ls="none", ms=5.0,
               label="conditional deletion (final fit)"),
        Line2D([], [], color=C_INFL_INF, marker="^", ls="none", ms=5.5,
               label="full reestimation, lower deleted"),
        Line2D([], [], color=C_INFL_SUP, marker="v", ls="none", ms=5.5,
               label="full reestimation, upper deleted"),
        Line2D([], [], color=C_INFL_26K, marker="*", ls="none", ms=11.0,
               label="26 K isotherm"),
    ], x=0.50, y=0.135, ncol=2)

    # El pie de texto (definición del cambio y salto de rama) se traslada al pie
    # editorial de MANUSCRITO.md: un ``fig.text`` centrado cerca del borde
    # inferior se recortaba por ambos lados en el PDF. No se dibuja aquí.

    guardar(fig, "figura_2")


# ---------------------------------------------------------------------------
# Figura 3 — Sensibilidad de Δγ
# ---------------------------------------------------------------------------

def figura_3() -> None:
    """Figura 3: (a) barrido Δγ(T_c) con soporte fijo y multiplicidad a 23.75 K;
    (b) dependencia de Δγ respecto de N y la ventana térmica."""
    estilo()
    fijo = cargar_csv("map/soporte_fijo.csv")
    perfil = cargar_csv("v3/perfil_D_exp.csv")
    demag = cargar_csv("map/desmagnetizacion.csv")
    cmp2375 = cargar_json("map/comparaciones_2375.json")

    # ---- F1 (soporte congelado 7/6) ----
    f1 = {}
    for r in fijo:
        tc = float(r["Tc"])
        if r["protocolo"] in ("F1", "F1_anclaje_natural"):
            f1.setdefault(tc, {})
            f1[tc][r["ventana"]] = float(r["gamma"])
    tcs_f1 = sorted(f1.keys())
    dg_f1 = np.array([f1[t]["30-40"] - f1[t]["20-40"] for t in tcs_f1])

    # ---- adaptativo (Serie H) ----
    tcs_h = np.array([float(r["Tc"]) for r in perfil])
    dg_h = np.array([float(r["D_exp"]) for r in perfil])

    # multiplicidad a 23.75 K y situación a 24.25 K
    cmp = cmp2375["comparaciones"]
    dg_h_2375 = float(cmp["H_7_7_vs_7_7"]["Delta_gamma"])
    dg_s_2375 = float(cmp["S_7_7_vs_7_6"]["Delta_gamma"])
    dg_f1_2375 = float(cmp["F1_7_6_vs_7_6"]["Delta_gamma"])
    sit = cmp2375["situacion_2425"]
    dg_h_2425 = float(sit["adaptativo"]["Delta_gamma"])
    dg_f1_2425 = float(sit["F1"]["Delta_gamma"])

    fig = plt.figure(figsize=(7.6, 5.4))

    # ---- (a) barrido Δγ(T_c) ----
    axa = fig.add_axes([0.09, 0.40, 0.40, 0.50])
    axa.axhline(0.0, color="#AAAAAA", lw=0.8, zorder=0)
    axa.plot(tcs_h, dg_h, "-", color="#777777", lw=1.1,
             label="Adaptive series (free support)")
    axa.plot(tcs_f1, dg_f1, "-o", color=COLOR["exp"], lw=1.5, ms=3.5,
             label="Fixed support 7/6")
    # multiplicidad a 23.75 K (tres comparaciones, leyenda externa)
    axa.plot([23.75], [dg_h_2375], "v", color="#777777", ms=7.0)
    axa.plot([23.75], [dg_s_2375], "s", color=COLOR["R"], ms=7.0)
    axa.plot([23.75], [dg_f1_2375], "o", color=COLOR["exp"], ms=7.0)
    # situación 24.25 K (cambio de signo): marcadores huecos (mfc="none"),
    # coherentes con la leyenda que los describe.
    axa.plot([24.25], [dg_h_2425], "v", color="#777777", ms=7.0, mfc="none")
    axa.plot([24.25], [dg_f1_2425], "o", color=COLOR["exp"], ms=7.0, mfc="none")
    axa.set_xlabel(r"$T_c$ (K)")
    axa.set_ylabel(r"$\Delta\gamma=\gamma_{30-40}-\gamma_{20-40}$")
    axa.set_xlim(20.0, 25.0)
    axa.set_ylim(-0.3, 0.3)  # rango simétrico: mantiene todas las marcas dentro
    etiqueta_panel(axa, "(a)")

    # ---- (b) dependencia de N y ventana térmica ----
    axb = fig.add_axes([0.60, 0.40, 0.33, 0.50])
    for vt, color, ls in (("10-38", COLOR["w20"], "-"),
                          ("15.5-32.5", COLOR["w30"], "--")):
        filas = [r for r in demag if r["orientacion"] == "H||c"
                 and r["ventana_T"] == vt and abs(float(r["Tc"]) - 24.0) < 1e-9]
        dg30 = {float(r["N"]): float(r["gamma"]) for r in filas
                if r["ventana_H"] == "30-40"}
        dg20 = {float(r["N"]): float(r["gamma"]) for r in filas
                if r["ventana_H"] == "20-40"}
        orden = sorted(set(dg20) & set(dg30))
        xs = np.array(orden)
        ys = np.array([dg30[n] - dg20[n] for n in orden])
        axb.plot(xs, ys, ls + "o", color=color, ms=4.5,
                 label="thermal window " + vt + " K")
    axb.axhline(0.0, color="#AAAAAA", lw=0.8, zorder=0)
    axb.set_xlabel(r"$N$ (demagnetization)")
    axb.set_ylabel(r"$\Delta\gamma$ at $T_c=24$ K")
    axb.set_ylim(0.0, 0.10)  # keeps all markers inside the panel
    etiqueta_panel(axb, "(b)")

    # ---- Single bottom strip: both legends aligned ----
    leyenda_figura(fig, [
        Line2D([], [], color="#777777", lw=1.1,
               label="Adaptive"),
        Line2D([], [], color=COLOR["exp"], marker="o", lw=1.5, ms=3.5,
               label="Fixed support 7/6"),
        Line2D([], [], color="#777777", marker="v", ls="none", ms=6.0,
               label="23.75 K: adaptive (7/7 vs. 7/7)"),
        Line2D([], [], color=COLOR["R"], marker="s", ls="none", ms=6.0,
               label="23.75 K: multi-init (7/7 vs. 7/6)"),
        Line2D([], [], color=COLOR["exp"], marker="o", ls="none", ms=6.0,
               label="23.75 K: fixed support (7/6 vs. 7/6)"),
        Line2D([], [], color="#777777", marker="v", ls="none", ms=6.0,
               mfc="none", label="24.25 K: adaptive (8/6)"),
        Line2D([], [], color=COLOR["exp"], marker="o", ls="none", ms=6.0,
               mfc="none", label="24.25 K: fixed support (7/6)"),
    ], x=0.29, y=0.335, ncol=2)

    leyenda_figura(fig, [
        Line2D([], [], color=COLOR["w20"], marker="o", ms=4.0,
               label="10–38 K"),
        Line2D([], [], color=COLOR["w30"], marker="o", ls="--", ms=4.0,
               label="15.5–32.5 K"),
    ], x=0.765, y=0.335, ncol=2)

    guardar(fig, "figura_3")


# ---------------------------------------------------------------------------
# Figura 6 — Diagnósticos en magnetización física
# ---------------------------------------------------------------------------

def figura_6() -> None:
    """Figura 6 (nueva, §10.3): recorrido de los óptimos condicionados por T_c.

    Tres filas × dos columnas (N=0 y N=1/3), eje térmico común 19–31 K:
    - fila 1: γ̂(T_c) para ambas ventanas, con 24 K, mínimos discretos y óptimos
      continuos marcados con símbolos distintos;
    - fila 2: D_gamma(t) con línea cero, referencia a 24 K y sombreado estrecho
      del intervalo de cambio de signo (sin raíz interpolada);
    - fila 3: RSS relativo a su propio mínimo discreto, línea 1.10, óptimos
      discretos y continuos con símbolos distintos (mismo denominador), escala
      logarítmica.

    Lee los artefactos materializados por ``_diagnostico_termico``.
    """
    estilo()
    nodos = cargar_csv("v15_diagnostico_termico/nodos.csv")
    dif = cargar_csv("v15_diagnostico_termico/diferencias.csv")
    minimos = cargar_csv("v15_diagnostico_termico/minimos.csv")
    cruces = cargar_csv("v15_diagnostico_termico/cruces.csv")

    def _N(r):
        return 0.0 if abs(float(r["N"])) < 1e-9 else 1.0 / 3.0

    fig = plt.figure(figsize=(7.6, 9.0))
    row_b = [0.60, 0.375, 0.13]
    row_h = [0.27, 0.16, 0.17]
    col_l = [0.11, 0.57]
    col_w = 0.38

    def _ocultar_y(ax) -> None:
        ax.tick_params(axis="y", which="both", labelleft=False)
        ax.yaxis.set_major_formatter(mticker.NullFormatter())
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    axes_por_fila = ([], [], [])

    for j, (N, nlab) in enumerate(((0.0, r"$N=0$"), (1.0 / 3.0, r"$N=1/3$"))):
        filas = [r for r in nodos if _N(r) == N]
        w20 = sorted([r for r in filas if r["ventana"] == "20-40"],
                     key=lambda r: float(r["Tc"]))
        w30 = sorted([r for r in filas if r["ventana"] == "30-40"],
                     key=lambda r: float(r["Tc"]))
        t20 = np.array([float(r["Tc"]) for r in w20])
        t30 = np.array([float(r["Tc"]) for r in w30])
        g20 = np.array([float(r["gamma"]) for r in w20])
        g30 = np.array([float(r["gamma"]) for r in w30])
        rw20 = np.array([float(r["R_w"]) for r in w20])
        rw30 = np.array([float(r["R_w"]) for r in w30])

        dfil = sorted([r for r in dif if _N(r) == N], key=lambda r: float(r["Tc"]))
        dtc = np.array([float(r["Tc"]) for r in dfil])
        dg = np.array([float(r["D_gamma"]) for r in dfil])

        mmin = {(r["ventana"], r["tipo"]): r for r in minimos if _N(r) == N}
        cfin = [r for r in cruces if _N(r) == N and r["recorrido"] == "final"]

        # ---- fila 1: γ̂(T_c) ----
        ax1 = fig.add_axes([col_l[j], row_b[0], col_w, row_h[0]])
        ax1.plot(t20, g20, "-", color=COLOR["w20"], lw=1.4)
        ax1.plot(t30, g30, "-", color=COLOR["w30"], lw=1.4)
        ax1.axvline(24.0, color="#999999", lw=0.9, ls=":")
        for ventana, color in (("20-40", COLOR["w20"]), ("30-40", COLOR["w30"])):
            d = mmin.get((ventana, "discreto"))
            c = mmin.get((ventana, "continuo"))
            if d is not None:
                ax1.plot([float(d["Tc"])], [float(d["gamma"])], "o", color=color,
                         ms=5.5, mec="none", zorder=5)
            if c is not None:
                ax1.plot([float(c["Tc"])], [float(c["gamma"])], marker="D",
                         ls="none", ms=8.5, mfc="none", mec="#111111",
                         mew=1.35, zorder=6)
        ax1.set_title(nlab, fontsize=9.0)
        if j == 0:
            ax1.set_ylabel(r"$\widehat\gamma$")
        else:
            _ocultar_y(ax1)
        ax1.yaxis.set_major_locator(mticker.MaxNLocator(4, prune="both"))
        axes_por_fila[0].append(ax1)
        etiqueta_panel(ax1, "(a)" if j == 0 else "(b)")

        # ---- fila 2: D_gamma(t) ----
        ax2 = fig.add_axes([col_l[j], row_b[1], col_w, row_h[1]])
        ax2.axhline(0.0, color="#333333", lw=1.0, zorder=0)
        ax2.plot(dtc, dg, "-", color="#0072B2", lw=1.4, zorder=3)
        ax2.axvline(24.0, color="#999999", lw=0.9, ls=":")
        for c in cfin:
            if c.get("cero_exacto") in ("True", "true", "1"):
                continue
            ax2.axvspan(float(c["Tc_izq"]), float(c["Tc_der"]), color="#0072B2",
                        alpha=0.18, lw=0, zorder=1)
        if j == 0:
            ax2.set_ylabel(r"$D_\gamma(t)$")
        else:
            _ocultar_y(ax2)
        ax2.yaxis.set_major_locator(mticker.MaxNLocator(4, prune="both"))
        axes_por_fila[1].append(ax2)
        etiqueta_panel(ax2, "(c)" if j == 0 else "(d)")

        # ---- fila 3: R_w(t) ----
        ax3 = fig.add_axes([col_l[j], row_b[2], col_w, row_h[2]])
        ax3.semilogy(t20, rw20, "-", color=COLOR["w20"], lw=1.4)
        ax3.semilogy(t30, rw30, "-", color=COLOR["w30"], lw=1.4)
        ax3.axhline(1.10, color="#999999", lw=0.9, ls=":")
        for ventana, color in (("20-40", COLOR["w20"]), ("30-40", COLOR["w30"])):
            d = mmin.get((ventana, "discreto"))
            c = mmin.get((ventana, "continuo"))
            if d is not None:
                ax3.plot([float(d["Tc"])], [1.0], "o", color=color, ms=5.5,
                         mec="none", zorder=5)
            if c is not None and d is not None:
                rwc = float(c["rss"]) / float(d["rss"])
                ax3.plot([float(c["Tc"])], [rwc], marker="D", ls="none", ms=8.5,
                         mfc="none", mec="#111111", mew=1.35, zorder=6)
        ax3.set_xlabel(r"$T_c$ (K)")
        if j == 0:
            ax3.set_ylabel(r"$R_w(t)$")
        else:
            _ocultar_y(ax3)
        axes_por_fila[2].append(ax3)
        etiqueta_panel(ax3, "(e)" if j == 0 else "(f)")

    # ---- eje Y común por fila: misma escala en N=0 y N=1/3 ----
    for fila in axes_por_fila:
        lo = min(ax.get_ylim()[0] for ax in fila)
        hi = max(ax.get_ylim()[1] for ax in fila)
        for ax in fila:
            ax.set_ylim(lo, hi)

    # ---- leyenda compartida inferior ----
    leyenda_figura(fig, [
        Line2D([], [], color=COLOR["w20"], ls="-", label="20–40 kOe"),
        Line2D([], [], color=COLOR["w30"], ls="-", label="30–40 kOe"),
        Line2D([], [], color="#999999", ls=":", label=r"$T_c=24$ K / $R_w=1.10$"),
        Line2D([], [], color="#0072B2", ls="-", label=r"$D_\gamma(t)$"),
        Line2D([], [], color="#333333", marker="o", ls="none", ms=5.5,
               mec="none", label="discrete optimum"),
        Line2D([], [], color="#333333", marker="D", ls="none", ms=8.5,
               mfc="none", mec="#111111", mew=1.35, label="continuous optimum"),
        Patch(color="#0072B2", alpha=0.18, label="sign-change interval"),
    ], x=0.50, y=0.03, ncol=4, loc="lower center")

    guardar(fig, "figura_6")


# ---------------------------------------------------------------------------
# Figura 4 — Contraste global con T_c fija frente a libre (ambos N)
# ---------------------------------------------------------------------------

# Colores y marcadores para los dos valores de N (distinguibles también en
# escala de grises por la forma del marcador).
C_N0 = "#0072B2"   # N = 0
C_N13 = "#E69F00"  # N = 1/3


def _comparacion_tc_datos():
    """Organiza γ̂ y T̂c por (N, ventana, tipo) desde ``ajustes.csv``.

    Devuelve ``(gamma, tc, derivados)``. ``gamma``/``tc`` se indexan por
    ``(nk, ventana, tipo)`` con ``nk`` en ``{"0", "1/3"}`` y ``tipo`` en
    ``{"fijo", "libre"}``. ``derivados`` es el JSON de D/E/ΔT por N.
    """
    gamma: Dict[Tuple[str, str, str], float] = {}
    tc: Dict[Tuple[str, str, str], float] = {}
    for r in cargar_csv("v14_comparacion_tc/ajustes.csv"):
        nk = "0" if abs(float(r["N"])) < 1e-9 else "1/3"
        clave = (nk, r["ventana"], r["tipo"])
        gamma[clave] = float(r["gamma"])
        tc[clave] = float(r["Tc"])
    derivados = cargar_json("v14_comparacion_tc/derivados.json")
    return gamma, tc, derivados


def figura_4() -> None:
    """Figura 4: (a) γ̂ por ventana, (b) D_γ = γ̂₃₀₋₄₀ − γ̂₂₀₋₄₀ y (c) T̂c por
    ventana, con T_c fija (24 K) frente a libre, para N = 0 y N = 1/3.

    Los desplazamientos verticales dentro de cada ventana muestran el efecto de
    liberar T_c sin tocar el resto del diseño; la pendiente entre ventanas
    muestra el signo de D_γ (positivo con T_c fija, negativo con T_c libre).
    """
    estilo()
    gamma, tc, derivados = _comparacion_tc_datos()
    ventanas = ["20-40", "30-40"]
    xpos = [0, 1]
    series = (("0", C_N0, "o", r"$N=0$"),
              ("1/3", C_N13, "s", r"$N=1/3$"))
    d0 = derivados["N=0.000000"]
    d13 = derivados["N=0.333333"]

    fig = plt.figure(figsize=(7.6, 4.7))

    # ---- (a) γ̂ por ventana ----
    axa = fig.add_axes([0.06, 0.36, 0.26, 0.52])
    # desplazamiento vertical fijo -> libre dentro de cada ventana
    for nk, _, _, _ in series:
        for x, v in zip(xpos, ventanas):
            y0 = gamma[(nk, v, "fijo")]
            y1 = gamma[(nk, v, "libre")]
            axa.plot([x, x], [y0, y1], "-", color="#888888", lw=0.8,
                     alpha=0.55, zorder=1)
    # solo las líneas de ambas series
    for nk, color, _, _ in series:
        for tipo, ls in (("fijo", "-"), ("libre", "--")):
            ys = [gamma[(nk, v, tipo)] for v in ventanas]
            axa.plot(xpos, ys, ls=ls, color=color, marker="None", lw=1.5,
                     zorder=2)
    # marcadores llenos (fijo) y contornos abiertos (libre) con halo blanco
    for nk, color, mk, _ in series:
        ys_fijo = [gamma[(nk, v, "fijo")] for v in ventanas]
        axa.plot(xpos, ys_fijo, ls="none", color=color, marker=mk, ms=4.8,
                 mfc=color, mec=color, mew=0.8, zorder=4)
        ys_libre = [gamma[(nk, v, "libre")] for v in ventanas]
        axa.plot(xpos, ys_libre, ls="none", marker=mk,
                 mfc="white", mec="none",
                 ms=(11.0 if nk == "0" else 6.8), zorder=3)
        axa.plot(xpos, ys_libre, ls="none", marker=mk,
                 mfc="none", mec=color,
                 ms=(13.0 if nk == "0" else 7.8),
                 mew=(1.1 if nk == "0" else 1.5), zorder=5)
    axa.set_xticks(xpos)
    axa.set_xticklabels(["20–40", "30–40"], fontsize=7.6)
    axa.set_xlim(-0.45, 1.45)
    axa.set_xlabel("internal-field window (kOe)")
    axa.set_ylabel(r"$\widehat\gamma$")
    axa.set_ylim(0.55, 1.30)
    axa.set_title(r"$\widehat\gamma$ by window", fontsize=8.5)
    etiqueta_panel(axa, "(a)")

    # ---- (b) D_γ = γ̂₃₀₋₄₀ − γ̂₂₀₋₄₀ ----
    axb = fig.add_axes([0.43, 0.36, 0.25, 0.52])
    axb.axhline(0.0, color="#333333", lw=1.1, zorder=0)
    for j, (nk, color, mk, _) in enumerate(series):
        d = d0 if nk == "0" else d13
        vals = [d["D_gamma_fija"], d["D_gamma_libre"]]
        xs = np.array([-0.16, 0.84]) + (0.16 if j == 1 else 0.0)
        # same convention as (a)/(c) and legend: filled = fixed, open = free.
        for x, v, fill in zip(xs, vals, (True, False)):
            axb.plot([x], [v], marker=mk, ls="none", color=color, ms=7.0,
                     mfc=(color if fill else "white"), mec=color, zorder=3)
    axb.set_xticks([0.0, 1.0])
    axb.set_xticklabels([r"Fixed $T_c$ (24 K)", r"Free $T_c$"], fontsize=7.4)
    axb.set_ylabel(r"$D_\gamma$")
    axb.set_ylim(-0.62, 0.16)
    axb.set_title(r"Window shift $D_\gamma$", fontsize=8.5)
    etiqueta_panel(axb, "(b)")

    # ---- (c) T̂c by window (free) ----
    axc = fig.add_axes([0.76, 0.36, 0.22, 0.52])
    axc.axhline(24.0, color="#666666", ls=":", lw=1.2, zorder=0)
    for nk, color, mk, _ in series:
        ys = [tc[(nk, v, "libre")] for v in ventanas]
        axc.plot(xpos, ys, "--", color=color, marker=mk, ms=5.5, lw=1.4,
                 mfc="white", mec=color, zorder=3)
    axc.set_xticks(xpos)
    axc.set_xticklabels(["20–40", "30–40"], fontsize=7.6)
    axc.set_xlabel("internal-field window (kOe)")
    axc.set_ylabel(r"$\widehat T_c$ (K)")
    axc.set_ylim(22.0, 31.0)
    axc.set_title(r"$\widehat T_c$ by window (free $T_c$)", fontsize=8.5)
    etiqueta_panel(axc, "(c)")

    # ---- Bottom strip: shared legend ----
    leyenda_figura(fig, [
        Line2D([], [], color=C_N0, marker="o", ls="-", ms=4.8, mfc=C_N0,
               mec=C_N0, mew=0.8, label=r"$N=0$, fixed $T_c$ (24 K)"),
        Line2D([], [], color=C_N0, marker="o", ls="--", ms=7.2, mfc="none",
               mec=C_N0, mew=1.5, label=r"$N=0$, free $T_c$"),
        Line2D([], [], color=C_N13, marker="s", ls="-", ms=4.8, mfc=C_N13,
               mec=C_N13, mew=0.8, label=r"$N=1/3$, fixed $T_c$ (24 K)"),
        Line2D([], [], color=C_N13, marker="s", ls="--", ms=7.2, mfc="none",
               mec=C_N13, mew=1.5, label=r"$N=1/3$, free $T_c$"),
        Line2D([], [], color="#666666", ls=":", lw=1.2, label=r"Fixed $T_c$ = 24 K"),
    ], x=0.50, y=0.10, ncol=3)

    guardar(fig, "figura_4")


# ---------------------------------------------------------------------------
# Figura 5 — Distribuciones emparejadas de D_γ (MAP)
# ---------------------------------------------------------------------------

C_P1 = "#0072B2"   # control sintético P1 (AN exacta + ruido)
C_E1 = "#E69F00"   # E1 (observada + ruido independiente)
C_E2 = "#009E73"   # E2 (observada + ruido correlacionado)


def _dgamma_map_por_escenario():
    """D_γ (MAP) por escenario y referencia experimental focal.

    P1 usa el análisis principal (soporte exacto en ambas ventanas,
    ``disponible == True``, 86/128 réplicas), conforme a validacion_1.md §1.
    Devuelve ``(p1, e1, e2, referencia)`` con la referencia experimental
    ``D_γ = γ̂₃₀₋₄₀ − γ̂₂₀₋₄₀`` del MAP focal.
    """
    filas = cargar_csv("pareados/contrastes.csv")
    p1 = np.array([float(r["D_gamma_map"]) for r in filas
                   if r["escenario"] == "P1" and r["disponible"] == "True"])
    e1 = np.array([float(r["D_gamma_map"]) for r in filas
                   if r["escenario"] == "E1"])
    e2 = np.array([float(r["D_gamma_map"]) for r in filas
                   if r["escenario"] == "E2"])
    reg = cargar_csv("map/regresiones_termicas.csv")
    g20 = float(next(r for r in reg if r["ventana_H"] == "20-40")["gamma"])
    g30 = float(next(r for r in reg if r["ventana_H"] == "30-40")["gamma"])
    return p1, e1, e2, g30 - g20


def _dgamma_pareados_e1_e2():
    """Pareja (E1, E2) de D_γ por réplica compartida ``r`` (mismas innovaciones)."""
    filas = cargar_csv("pareados/contrastes.csv")
    e1 = {int(r["r"]): float(r["D_gamma_map"]) for r in filas
          if r["escenario"] == "E1"}
    e2 = {int(r["r"]): float(r["D_gamma_map"]) for r in filas
          if r["escenario"] == "E2"}
    claves = sorted(set(e1) & set(e2))
    return (np.array([e1[k] for k in claves]),
            np.array([e2[k] for k in claves]))


def _dgamma_map_p1_estadisticas() -> Dict[str, Any]:
    """Máximos/mínimos de D_gamma_map de P1 para la figura 5(a).

    Distingue explícitamente las dos poblaciones: las 86 principales (soporte
    exacto, ``disponible == True``) y las 127 convergentes, devolviendo el máximo
    de cada una (que identifica su denominador) y el mínimo de las 86.
    """
    filas = cargar_csv("pareados/contrastes.csv")
    p1 = [r for r in filas if r["escenario"] == "P1"]
    conv = np.array([float(r["D_gamma_map"]) for r in p1
                     if r["convergente"] == "True"], dtype=np.float64)
    princ = np.array([float(r["D_gamma_map"]) for r in p1
                      if r["disponible"] == "True"], dtype=np.float64)
    return {
        "n_convergentes": int(len(conv)),
        "n_principal": int(len(princ)),
        "max_convergentes": float(np.max(conv)) if conv.size else None,
        "max_principal": float(np.max(princ)) if princ.size else None,
        "min_principal": float(np.min(princ)) if princ.size else None,
    }


def _hist_dgamma(ax, datos, color, titulo, referencia=None, ylabel=True,
                 xlim=None) -> float:
    """Histograma de densidad de D_γ con media y líneas de referencia.

    El histograma es una densidad (área total 1) para que la distribución
    pequeña de P1 conserve su forma sin quedar diluida por las de E1/E2. La
    media se marca con línea continua negra; no se dibuja ninguna barra que
    pueda leerse como intervalo de confianza. El cero (gris discontinuo) y la
    referencia experimental (bermellón punteado) se distinguen de la media.
    ``ylabel`` rotula el eje de densidad sólo en el primer panel (eje compartido).
    ``xlim`` fija el rango horizontal (p. ej. −0.195 a +0.110 en 5(a) para mostrar
    el mínimo −0.1786, el cero y la referencia +0.0886).
    """
    ax.hist(datos, bins=24, density=True, color=color, alpha=0.55,
            edgecolor=color, linewidth=0.6, zorder=2)
    media = float(np.mean(datos))
    ylo, yhi = ax.get_ylim()
    ax.plot([media, media], [ylo, yhi], "-", color="#000000", lw=1.8, zorder=4)
    ax.plot([0.0, 0.0], [ylo, yhi], "--", color="#999999", lw=0.9, zorder=3)
    if referencia is not None:
        ax.plot([referencia, referencia], [ylo, yhi], ":", color="#D55E00",
                lw=1.6, zorder=3)
    ax.set_ylim(ylo, yhi)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(3, prune="both"))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"{x:.2f}"))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(4, prune="both"))
    ax.set_title(titulo, fontsize=8.5)
    ax.set_xlabel(r"$D_\gamma$ (MAP)")
    if ylabel:
        ax.set_ylabel("density")
    return media


def figura_5() -> None:
    """Figura 5: distribuciones emparejadas de D_γ (MAP) de P1 (soporte exacto),
    E1 y E2, con la referencia experimental del MAP focal y el pareo E1–E2.

    5(a) amplía el eje horizontal (−0.195 a +0.110) para mostrar el
    mínimo −0.1786, el cero y la referencia +0.0886, marca el máximo de las 86 y
    muestra el máximo +0.0752 de las 127 convergentes como marca exterior con su
    denominador, sin mezclarlo con el histograma de las 86.
    """
    estilo()
    p1, e1, e2, ref = _dgamma_map_por_escenario()
    est = _dgamma_map_p1_estadisticas()
    pe1, pe2 = _dgamma_pareados_e1_e2()

    fig = plt.figure(figsize=(7.6, 6.9))

    # ---- Fila superior: histogramas (a), (b), (c) ----
    axa = fig.add_axes([0.06, 0.60, 0.27, 0.26])
    _hist_dgamma(axa, p1, C_P1, f"P1, exact branch ($n={len(p1)}$)",
                 referencia=ref, xlim=(-0.195, 0.110))
    axa.xaxis.set_major_locator(
        mticker.FixedLocator([-0.16, -0.08, 0.00, 0.08]))
    axa.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
    axa.tick_params(axis='x', labelsize=7.5, pad=3.0)
    # máximo de las 86 (marca dentro del histograma)
    if est["max_principal"] is not None:
        axa.plot([est["max_principal"]], [0.085], "^",
                 transform=axa.get_xaxis_transform(), color=C_P1, ms=8.0,
                 mec="#000000", mew=0.8, zorder=6)
    # máximo de las 127 convergentes: marca exterior diferenciada (denominador
    # explícito en la leyenda, sin anotación dentro del área de datos).
    if est["max_convergentes"] is not None:
        axa.plot([est["max_convergentes"]], [0.155], "*",
                 transform=axa.get_xaxis_transform(), color="#D55E00",
                 ms=11.0, mec="#000000", mew=0.4, zorder=6)
    etiqueta_panel(axa, "(a)")

    axb = fig.add_axes([0.385, 0.60, 0.27, 0.26])
    _hist_dgamma(axb, e1, C_E1, f"E1, independent noise ($n={len(e1)}$)",
                 referencia=ref, ylabel=False)
    etiqueta_panel(axb, "(b)")

    axc = fig.add_axes([0.705, 0.60, 0.265, 0.26])
    _hist_dgamma(axc, e2, C_E2, f"E2, correlated noise ($n={len(e2)}$)",
                 referencia=ref, ylabel=False)
    # separa la etiqueta superior (p. ej. «60» de densidad) del título mediante
    # margen superior y ajuste de marcas; evita que la leyenda invada el panel.
    ylo, yhi = axc.get_ylim()
    axc.set_ylim(ylo, yhi * 1.18)
    axc.title.set_y(1.04)
    etiqueta_panel(axc, "(c)")

    # ---- Fila inferior: pareo E1–E2 (d) ----
    axd = fig.add_axes([0.30, 0.22, 0.40, 0.28])
    axd.plot(pe1, pe2, "o", color="#777777", ms=3.0, alpha=0.55, mec="none",
             zorder=2)
    xlo, xhi = 0.06, 0.11
    axd.plot([xlo, xhi], [xlo, xhi], "-", color="#333333", lw=1.0, zorder=1)
    axd.plot([xlo, xhi], [ref, ref], ":", color="#333333", lw=1.0, zorder=0)
    axd.plot([ref, ref], [xlo, xhi], ":", color="#333333", lw=1.0, zorder=0)
    axd.set_xlim(xlo, xhi)
    axd.set_ylim(xlo, xhi)
    axd.set_box_aspect(1.0)
    axd.xaxis.set_major_locator(mticker.MaxNLocator(3, prune="both"))
    axd.yaxis.set_major_locator(mticker.MaxNLocator(3, prune="both"))
    axd.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"{x:.2f}"))
    axd.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f"{x:.2f}"))
    axd.set_xlabel(r"$D_\gamma$ (MAP), E1")
    axd.set_ylabel(r"$D_\gamma$ (MAP), E2")
    axd.set_title("E1–E2 pairing (shared innovations)", fontsize=8.5)
    etiqueta_panel(axd, "(d)")

    # ---- Bottom strip: shared legend (does not invade panel (d)) ----
    leyenda_figura(fig, [
        Patch(color=C_P1, alpha=0.55, label="P1 (exact AN + noise)"),
        Patch(color=C_E1, alpha=0.55, label="E1 (observed + indep. noise)"),
        Patch(color=C_E2, alpha=0.55, label="E2 (observed + corr. noise)"),
        Line2D([], [], color="#000000", ls="-", lw=1.8, label="control mean"),
        Line2D([], [], color="#999999", ls="--", lw=0.9, label=r"$D_\gamma=0$"),
        Line2D([], [], color="#D55E00", ls=":", lw=1.6,
               label=f"empirical reference $D_\\gamma={ref:.4f}$"),
        Line2D([], [], color=C_P1, marker="^", ls="none", ms=6.0,
               mec="#000000", mew=0.8, label="max. of 86 (exact)"),
        Line2D([], [], color="#D55E00", marker="*", ls="none", ms=8.0,
               mec="#000000", mew=0.4,
               label=f"max. of 127 convergent ({est['max_convergentes']:+.4f})"),
        Line2D([], [], color="#444444", ls="-", lw=1.0, label="diagonal (E1 = E2)"),
    ], x=0.50, y=0.05, ncol=3, loc="lower center")

    guardar(fig, "figura_5")


# ---------------------------------------------------------------------------
# Tablas principales
# ---------------------------------------------------------------------------

from decimal import Decimal, ROUND_HALF_UP


def _r(x: float, nd: int = 4) -> float:
    """Redondeo uniforme ROUND_HALF_UP (especificación §3.2) desde el valor completo."""
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return float("nan")
    q = Decimal("1." + "0" * nd)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def _fmt(x: float, nd: int = 4) -> str:
    return f"{_r(x, nd):.{nd}f}"


def _escribir_csv_tabla(nombre: str, columnas: List[str],
                        filas: List[Dict[str, Any]]) -> None:
    TABLAS.mkdir(parents=True, exist_ok=True)
    with (TABLAS / f"{nombre}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        for r in filas:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columnas})


def _escribir_tex_tabla(nombre: str, anchos: List[float], caption: str,
                        encabezado: List[str], filas: List[List[str]]) -> None:
    """Escribe una tabla LaTeX (booktabs) plana, coincidente con la tabla
    Markdown del manuscrito: una fila de encabezado y una fila por dato, con
    columnas ``p{}`` de ancho fijo (el ``cm`` queda dentro de las llaves, p. ej.
    ``p{3.40cm}``). ``encabezado`` y ``filas`` contienen celdas ya formateadas
    para LaTeX.
    """
    TABLAS.mkdir(parents=True, exist_ok=True)
    spec = " ".join(f"p{{{w:.2f}cm}}" for w in anchos)
    lineas = []
    lineas.append(r"\begin{table}[t]")
    lineas.append(r"  \centering")
    lineas.append(r"  \small")
    lineas.append(r"  \setlength{\tabcolsep}{4pt}")
    lineas.append(r"  \renewcommand{\arraystretch}{1.05}")
    lineas.append(r"  \caption{" + caption + "}")
    lineas.append(r"  \label{tab:" + nombre + "}")
    lineas.append(r"  \begin{tabular}{" + spec + "}")
    lineas.append(r"    \toprule")
    lineas.append("    " + " & ".join(r"\textbf{" + c + "}" for c in encabezado)
                  + r" \\")
    lineas.append(r"    \midrule")
    for fila in filas:
        lineas.append("    " + " & ".join(fila) + r" \\")
    lineas.append(r"    \bottomrule")
    lineas.append(r"  \end{tabular}")
    lineas.append(r"\end{table}")
    (TABLAS / f"{nombre}.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def _escape_tex(s: str) -> str:
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("$", r"\$"), ("~", r"\textasciitilde{}")):
        s = s.replace(a, b)
    return s


def tabla_I() -> None:
    """Tabla I — Evidencia documental (denominadores explícitos por fila).

    Genera el CSV y el LaTeX con las mismas columnas y filas de la Tabla I de
    MANUSCRITO.md, sin etiquetas internas (V1/V2): los conteos se recalculan
    desde los artefactos de ``datos/`` (fuente única) y quedan listos para el
    cotejo numérico de ``tests/test_figuras_tablas.py``.
    """
    res_nom = cargar_csv("v1/resolucion_nominal.csv")
    escala = cargar_csv("v1/escala_estadistica.csv")
    unidades = cargar_csv("v1/widom_unidades.csv")
    rutas = cargar_csv("v1/widom_rutas.csv")
    v2 = cargar_csv("v2/compatibilidad_simultanea.csv")

    n_res = len(res_nom)
    n_res_ok = sum(1 for r in res_nom if r["resuelve_ambas"] == "True")
    n_esc = len(escala)
    n_esc_doc = sum(1 for r in escala if r["escala_estadistica_documentada"] == "si")

    un_pp = [u for u in unidades if u["procedencia"] == "primaria"
             and u["convencion"] == "principal"]
    ru_pp = [r for r in rutas if r["procedencia"] == "primaria"
             and r["convencion"] == "principal"]
    cu_pp = _contar(un_pp, "clase")
    cru_pp = _contar(ru_pp, "clase")
    cv2 = _contar(v2, "clase")

    def resultado(c):
        return f"{c['C']} C / {c['R']} R / {c['X']} X"

    for origen, conteos in ((un_pp, cu_pp), (ru_pp, cru_pp), (v2, cv2)):
        if sum(conteos.values()) != len(origen):
            raise ValueError("Incomplete classification in Table I")

    def casos_total(casos, total):
        if not 0 <= casos <= total or total <= 0:
            raise ValueError("Inconsistent count in Table I")
        return f"{casos} / {total}"

    columnas = ["Question", "Unit of analysis", "Cases / total", "Outcome"]
    filas = [
        ["Are all three classes separated?", "Audited row",
         casos_total(n_res_ok, n_res), "Both readings"],
        ["Is the statistical scale documented?", "Record reporting uncertainties",
         casos_total(n_esc_doc, n_esc), "Undetermined"],
        ["Is the δ bar reconstructed?", "Study",
         casos_total(cu_pp["C"], len(un_pp)), resultado(cu_pp)],
        ["Is the δ bar reconstructed?", "Determination",
         casos_total(cru_pp["C"], len(ru_pp)), resultado(cru_pp)],
        ["Are δ center and bar reproduced in EuIn₂X₂?", "Compound–orientation–method cell",
         casos_total(cv2["C"], len(v2)), resultado(cv2)],
    ]
    nombre = "tabla_I_evidencia_documental"
    _escribir_csv_tabla(nombre, columnas,
                        [dict(zip(columnas, fila)) for fila in filas])

    def celda_tex(v):
        return (str(v).replace("δ", r"$\delta$")
                .replace("EuIn₂X₂", r"EuIn$_2$X$_2$")
                .replace("–", "--"))

    _escribir_tex_tabla(
        nombre, [4.8, 3.6, 2.3, 3.2],
        r"Nominal resolution and arithmetic consistency of reported uncertainties. "
        r"In the last three rows, the numerator counts class C (compatible at "
        r"reported central inputs). R denotes compatibility only after allowing "
        r"for rounding, and X denotes exclusion under linear propagation with "
        r"unknown correlation. Original decimal precision of primary sources is "
        r"preserved. Sections S3, S4, and S21 detail all classifications and "
        r"denominators.",
        columnas,
        [[celda_tex(v) for v in fila] for fila in filas],
    )


def _s(x: float, nd: int = 4) -> str:
    """Valor con signo explícito (``+`` o ``−`` U+2212), redondeo uniforme."""
    v = _r(x, nd)
    return (f"−{-v:.{nd}f}" if v < 0 else f"+{v:.{nd}f}")


def _t(v: str) -> str:
    """Valor para LaTeX: signo menos tipográfico por guion ASCII."""
    return v.replace("−", "-")


def _escribir_md_tabla(nombre: str, columnas: List[str], filas: List[List[str]]) -> None:
    """Escribe una tabla Markdown plana (para el suplemento)."""
    TABLAS.mkdir(parents=True, exist_ok=True)
    lineas = ["| " + " | ".join(columnas) + " |",
              "|" + "|".join("---" for _ in columnas) + "|"]
    for fila in filas:
        lineas.append("| " + " | ".join(str(c) for c in fila) + " |")
    (TABLAS / f"{nombre}.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def _representacion_tabla_II() -> Dict[str, Any]:
    """Representación numérica única (precisión completa) de la Tabla II y de su
    material suplementario (S6, S7, S8, S10, S12, S13).

    Ninguna cifra se escribe a mano: todo se recalcula desde los artefactos de
    ``datos/``. El cuerpo (II.A, II.B) y las tablas suplementarias se generan a
    partir de esta única fuente.
    """
    demag = cargar_csv("map/desmagnetizacion.csv")
    pred = cargar_csv("v5/prediccion_bidireccional.csv")
    aplicada = cargar_csv("aplicado/matriz.csv")
    ajustes = cargar_csv("v14_comparacion_tc/ajustes.csv")
    p_gamma = cargar_csv("v6/perfil_gamma.csv")
    p_beta = cargar_csv("v6/perfil_beta.csv")
    pond = cargar_csv("v6/ponderaciones.csv")
    cmp2375 = cargar_json("map/comparaciones_2375.json")
    pendientes = cargar_json("influencia/resumen_pendientes.json")
    omision = cargar_csv("influencia/omision_condicionada.csv")
    pareada = cargar_csv("influencia/comparacion_pareada.csv")

    # --- MAP (desmagnetización H∥c, 10–38 K, Tc = 24 K) ---
    dg_map: Dict[Tuple[str, float], Dict[str, float]] = {}
    for r in demag:
        if r["orientacion"] == "H||c" and abs(float(r["Tc"]) - 24.0) < 1e-9:
            dg_map.setdefault((r["ventana_T"], float(r["N"])), {})[
                r["ventana_H"]] = float(r["gamma"])

    def _map(N: float):
        d = dg_map[("10-38", N)]
        return d["20-40"], d["30-40"]

    # --- Global (ajustes.csv) ---
    def _global(N: float, tipo: str):
        g = {r["ventana"]: float(r["gamma"]) for r in ajustes
             if abs(float(r["N"]) - N) < 1e-9 and r["tipo"] == tipo}
        return g["20-40"], g["30-40"]

    def _global_tc(N: float):
        tc = {r["ventana"]: float(r["Tc"]) for r in ajustes
              if abs(float(r["N"]) - N) < 1e-9 and r["tipo"] == "libre"}
        return tc["20-40"], tc["30-40"]

    # II.A — estimación en ventanas anidadas (H∥c, 10–38 K)
    II_A: List[Dict[str, Any]] = []
    for N, nlab in ((0.0, "0"), (1.0 / 3.0, "1/3")):
        g20m, g30m = _map(N)
        II_A.append({"estimador": "MAP", "N": nlab, "Tc": "24 K",
                     "g20": g20m, "g30": g30m, "D": g30m - g20m})
    for N, nlab in ((0.0, "0"), (1.0 / 3.0, "1/3")):
        g20f, g30f = _global(N, "fijo")
        II_A.append({"estimador": "Global", "N": nlab, "Tc": "24 K",
                     "g20": g20f, "g30": g30f, "D": g30f - g20f})
        g20l, g30l = _global(N, "libre")
        tc20, tc30 = _global_tc(N)
        II_A.append({"estimador": "Global", "N": nlab, "Tc": "Free",
                     "g20": g20l, "g30": g30l, "D": g30l - g20l,
                     "tc20": tc20, "tc30": tc30})

    # II.B — predicción autoconsistente desde el campo aplicado (H∥c, N = 1/3, 10–38 K)
    def _pred(direc: str, tc_fijo: str):
        return next(r for r in pred if r["datos"] == "experimento"
                    and r["direccion"] == direc and r["Tc_fijo"] == tc_fijo
                    and r["ventana_T"] == "10-38"
                    and r["N"] == "0.3333333333333333")

    def _prospectiva(direc: str, tc_fijo: str):
        filas = [
            r for r in aplicada
            if r["evaluacion"] == "prospectiva"
            and r["datos"] == "experimento"
            and r["direccion"] == direc
            and r["Tc_fijo"] == tc_fijo
            and r["ventana_T"] == "10-38"
            and float(r["N"]) == 1.0 / 3.0
        ]
        if len(filas) != 1:
            raise ValueError(
                f"Table II.B: non-unique selection for {direc}, {tc_fijo!r}")
        fila = filas[0]
        if (fila["estado"] != "ok"
                or int(fila["n_solapamiento"]) != 0
                or int(fila["n_fallos_test"]) != 0
                or int(fila["n_evaluado"]) != int(fila["n_test"])):
            raise ValueError(f"Table II.B: incomplete evaluation for {direc}")
        return fila

    II_B: List[Dict[str, Any]] = []
    for direc, lab in (("A_to_B", "A→B"), ("B_to_A", "B→A")):
        f = _prospectiva(direc, "24.0")
        l = _prospectiva(direc, "")
        II_B.append({"direccion": lab, "rmse_fija": float(f["RMSE"]),
                     "rmse_libre": float(l["RMSE"]), "tc_libre": float(l["Tc"])})

    # --- S7: transmission and ratios ---
    S7 = [
        {"descripcion": "Δβ, slope of log ratios", "contexto": "7 lower-branch isotherms",
         "valor": float(pendientes["delta_beta"])},
        {"descripcion": "Δγ, slope of log ratios", "contexto": "6 upper-branch isotherms",
         "valor": float(pendientes["delta_gamma"])},
        {"descripcion": "geometric mean of ratios, β", "contexto": "lower branch",
         "valor": float(pendientes["resumen"]["inferior"]["amplitud"])},
        {"descripcion": "geometric mean of ratios, γ", "contexto": "upper branch",
         "valor": float(pendientes["resumen"]["superior"]["amplitud"])},
    ]

    # --- S8: influence ---
    omi_26 = next(r for r in omision if r["rama"] == "superior"
                  and abs(float(r["omitido_T_K"]) - 26.000815) < 1e-3)

    def _reest(T, tipo):
        for r in pareada:
            if (r["modalidad"] == "congelada" and r["inicio"] == "nominal"
                    and r["tipo_omision"] == tipo
                    and abs(float(r["omision_T_K"]) - T) < 1e-3):
                return r
        raise KeyError(T)

    r26 = _reest(26.000815, "superior")
    r22 = _reest(22.00107, "inferior")
    S8 = [
        {"descripcion": "Δγ omitting 26 K, conditional", "contexto": "final regression",
         "valor": float(omi_26["pendiente_reducida"])},
        {"descripcion": "Δβ omitting 26 K, reestimated", "contexto": "7/5 support",
         "valor": float(r26["delta_beta"])},
        {"descripcion": "Δγ omitting 26 K, reestimated", "contexto": "7/5 support",
         "valor": float(r26["delta_gamma"])},
        {"descripcion": "Δβ omitting 22 K, reestimated", "contexto": "6/6 support",
         "valor": float(r22["delta_beta"])},
        {"descripcion": "Δγ omitting 22 K, reestimated", "contexto": "6/6 support",
         "valor": float(r22["delta_gamma"])},
    ]

    # --- S6: multiplicity and MAP thermal sensitivity ---
    cmp = cmp2375["comparaciones"]
    sit = cmp2375["situacion_2425"]
    S6 = [
        {"descripcion": "Δγ (adaptive, 7/7 vs. 7/7)", "contexto": "23.75 K, adaptive series",
         "valor": float(cmp['H_7_7_vs_7_7']['Delta_gamma'])},
        {"descripcion": "Δγ (multi-init, 7/7 vs. 7/6)", "contexto": "23.75 K, multi-init series",
         "valor": float(cmp['S_7_7_vs_7_6']['Delta_gamma'])},
        {"descripcion": "Δγ (fixed support, 7/6 vs. 7/6)", "contexto": "23.75 K, fixed support",
         "valor": float(cmp['F1_7_6_vs_7_6']['Delta_gamma'])},
        {"descripcion": "Δγ (adaptive, 8/6)", "contexto": "24.25 K, sign change",
         "valor": float(sit['adaptativo']['Delta_gamma'])},
        {"descripcion": "Δγ (fixed support, 7/6)", "contexto": "24.25 K, fixed support",
         "valor": float(sit['F1']['Delta_gamma'])},
    ]

    # --- S10: secondary demagnetization ---
    def _dgd(vt: str, n: float):
        d = dg_map[(vt, n)]
        return d["30-40"] - d["20-40"]

    S10 = [
        {"descripcion": "Δγ (N = 0, 10–38 K)", "contexto": "H∥c, 24 K",
         "valor": _dgd("10-38", 0.0)},
        {"descripcion": "Δγ (N = 1/3, 10–38 K)", "contexto": "H∥c, 24 K",
         "valor": _dgd("10-38", 1.0 / 3.0)},
        {"descripcion": "Δγ (N = 0.7, 15.5–32.5 K)", "contexto": "restricted temperature filter",
         "valor": _dgd("15.5-32.5", 0.7)},
    ]

    # --- S12: biases and predictive control ---
    f = _pred("A_to_B", "24.0")
    l = _pred("A_to_B", "")
    s1 = next(r for r in pred if r["datos"] == "S1" and r["direccion"] == "A_to_B"
              and r["Tc_fijo"] == "24.0" and r["ventana_T"] == "10-38"
              and r["N"] == "0.3333333333333333")
    S12 = [
        {"descripcion": "bias (A→B, fixed T_c)", "contexto": "emu/g",
         "valor": float(f["sesgo"])},
        {"descripcion": "bias (A→B, free T_c)", "contexto": "emu/g",
         "valor": float(l["sesgo"])},
        {"descripcion": "RMSE (control, A→B, fixed T_c)", "contexto": "synthetic control",
         "valor": float(s1["RMSE"])},
    ]

    # --- S13: profile widths and weighting ---
    g_exp20 = next(r for r in p_gamma if r["ventana"] == "20-40" and r["datos"] == "experimento")
    g_exp30 = next(r for r in p_gamma if r["ventana"] == "30-40" and r["datos"] == "experimento")
    b_exp20 = next(r for r in p_beta if r["ventana"] == "20-40" and r["datos"] == "experimento")
    b_exp30 = next(r for r in p_beta if r["ventana"] == "30-40" and r["datos"] == "experimento")
    p_punto20 = next(r for r in pond if r["ventana"] == "20-40" and r["ponderacion"] == "punto")
    p_punto30 = next(r for r in pond if r["ventana"] == "30-40" and r["ponderacion"] == "punto")
    p_iso20 = next(r for r in pond if r["ventana"] == "20-40" and r["ponderacion"] == "iso")
    p_iso30 = next(r for r in pond if r["ventana"] == "30-40" and r["ponderacion"] == "iso")
    S13 = [
        {"descripcion": "W_10% (experiment 20–40 / 30–40)", "contexto": "γ profile",
         "valor": (float(g_exp20['W_10']), float(g_exp30['W_10']))},
        {"descripcion": "W_10% (experiment 20–40 / 30–40)", "contexto": "β profile",
         "valor": (float(b_exp20['W_10']), float(b_exp30['W_10']))},
        {"descripcion": "T̂_c per point (20–40 / 30–40)", "contexto":
         f"ΔT_c = +{_fmt(float(p_punto30['Tc']) - float(p_punto20['Tc']), 3)} K",
         "valor": (float(p_punto20['Tc']), float(p_punto30['Tc']))},
        {"descripcion": "T̂_c per isotherm (20–40 / 30–40)", "contexto":
         f"ΔT_c = +{_fmt(float(p_iso30['Tc']) - float(p_iso20['Tc']), 3)} K",
         "valor": (float(p_iso20['Tc']), float(p_iso30['Tc']))},
    ]

    return {"II_A": II_A, "II_B": II_B, "S6": S6, "S7": S7, "S8": S8,
            "S10": S10, "S12": S12, "S13": S13}


def tabla_II() -> None:
    """Tabla II — Dependencia de las estimaciones respecto del protocolo (§3).

    Reorganizada en dos bloques con encabezados propios:

    - **II.A** estimación en ventanas anidadas (H∥c, 10–38 K): MAP con
      T_c fija en 24 K y Global con T_c fija o libre, N = 0 y 1/3,
      columnas γ(20–40), γ(30–40), D_γ;
    - **II.B** predicción autoconsistente por campo aplicado A=[30,40] y B=[20,30) kOe
      (H∥c, N = 1/3, 10–38 K): RMSE fija, RMSE libre y T_c libre de entrenamiento.

    Todo se genera desde :func:`_representacion_tabla_II` (fuente única).
    """
    rep = _representacion_tabla_II()
    II_A = rep["II_A"]
    II_B = rep["II_B"]

    _escribir_csv_tabla("tabla_II_dependencia_protocolo",
                        ["Estimator", "N", "Tc_treatment", "gamma_20_40",
                         "gamma_30_40", "D_gamma"],
                        [{"Estimator": r["estimador"], "N": r["N"],
                          "Tc_treatment": r["Tc"], "gamma_20_40": r["g20"],
                          "gamma_30_40": r["g30"], "D_gamma": r["D"]} for r in II_A])
    _escribir_csv_tabla("tabla_II_prediccion",
                        ["Direction", "RMSE_fixed_24K", "RMSE_free", "Tc_free_K"],
                        [{"Direction": r["direccion"], "RMSE_fixed_24K": r["rmse_fija"],
                          "RMSE_free": r["rmse_libre"], "Tc_free_K": r["tc_libre"]}
                         for r in II_B])

    # LaTeX — II.A
    _escribir_tex_tabla(
        "tabla_II_dependencia_protocolo",
        [2.0, 1.2, 2.0, 2.0, 2.0, 2.2],
        r"Protocol dependence in EuIn$_2$P$_2$. Block II.A: estimation in nested "
        r"windows, $H\parallel c$, 10--38 K (internal field for $N>0$). MAP uses "
        r"fixed $T_c = 24$ K, while the direct global fit uses fixed or free $T_c$. "
        r"$D_\gamma=\gamma_{30-40}-\gamma_{20-40}$ is computed before rounding.",
        ["Estimator", "N", r"$T_c$ treatment", r"$\gamma$ 20--40",
         r"$\gamma$ 30--40", r"$D_\gamma$"],
        [[r["estimador"], r["N"], ("24 K" if r["Tc"] == "24 K" else "Free"),
          _t(_fmt(r["g20"], 4)), _t(_fmt(r["g30"], 4)),
          _t(_s(r["D"], 5 if r["estimador"] == "Global" else 4))]
         for r in II_A],
    )
    # LaTeX — II.B
    _escribir_tex_tabla(
        "tabla_II_prediccion",
        [1.8, 2.8, 2.6, 2.8],
        r"Protocol dependence in EuIn$_2$P$_2$. Block II.B: self-consistent "
        r"prediction across disjoint applied-field bands $A=[30,40]$ and "
        r"$B=[20,30)$ kOe, $H\parallel c$, $N=1/3$, 10--38 K. "
        r"Fitting uses only the training band. RMSE values are in emu/g and "
        r"free training $T_c$ is in K.",
        ["Direction", r"RMSE at 24 K", r"RMSE free", r"Free $T_c$"],
        [[r["direccion"].replace("→", r"$\to$"), _t(_fmt(r["rmse_fija"], 3)), _t(_fmt(r["rmse_libre"], 3)),
          _t(_fmt(r["tc_libre"], 3)) + " K"] for r in II_B],
    )


def _valor_celda(v: Any, nd: int = 4) -> str:
    """Formatea un valor (float o tupla de floats) para TeX/MD (redondeado)."""
    if isinstance(v, tuple):
        return " / ".join(_fmt(x, nd) for x in v)
    return _fmt(v, nd)


def _valor_crudo(v: Any) -> str:
    """Valor en precisión completa (CSV), sin perder ninguna cifra."""
    if isinstance(v, tuple):
        return " / ".join(repr(float(x)) for x in v)
    return repr(float(v))


def tablas_suplementarias() -> None:
    """Tablas suplementarias S6, S7, S8, S10, S12, S13 (§3).

    Se generan desde la misma representación numérica de :func:`tabla_II`, en
    CSV (precisión completa), TeX y Markdown (redondeo de visualización), sin
    perder ninguna cifra.
    """
    rep = _representacion_tabla_II()
    for nombre in ("S6", "S7", "S8", "S10", "S12", "S13"):
        filas = rep[nombre]
        columnas = ["Description", "Context", "Value"]
        filas_tex = [[r["descripcion"].replace("Δ", r"$\Delta$")
                      .replace("γ", r"$\gamma$").replace("β", r"$\beta$"),
                      r["contexto"].replace("Δ", r"$\Delta$")
                      .replace("γ", r"$\gamma$").replace("β", r"$\beta$"),
                      _t(_valor_celda(r["valor"]))] for r in filas]
        filas_csv = [{"Description": r["descripcion"], "Context": r["contexto"],
                      "Value": _valor_crudo(r["valor"])} for r in filas]
        filas_md = [[r["descripcion"], r["contexto"], _valor_celda(r["valor"])]
                    for r in filas]
        _escribir_csv_tabla(f"tabla_suplemento_{nombre}", columnas, filas_csv)
        _escribir_tex_tabla(
            f"tabla_suplemento_{nombre}", [5.6, 3.2, 2.4],
            f"Supplemental Material {nombre} (Table II).",
            columnas,
            filas_tex,
        )
        _escribir_md_tabla(f"tabla_suplemento_{nombre}", columnas, filas_md)





# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def generar_figuras() -> Dict[str, str]:
    """Genera únicamente las seis figuras principales (sin tablas).

    Se usa durante la oleada 4 para materializar las figuras de trabajo sin
    regenerar las tablas, cuya compatibilidad se cierra aparte. Devuelve un
    mapa de rutas relativas -> hash SHA-256 de cada salida.
    """
    figura_1()
    figura_2()
    figura_3()
    figura_4()
    figura_5()
    figura_6()
    salidas: Dict[str, str] = {}
    for ruta in sorted(FIGURAS.glob("figura_*.pdf")) + sorted(FIGURAS.glob("figura_*.png")):
        rel = ruta.relative_to(CAND).as_posix()
        salidas[rel] = sha256(ruta)
    return salidas


def generar_todo() -> Dict[str, str]:
    """Genera las seis figuras y las tablas principales y suplementarias.
    Devuelve un mapa de rutas relativas -> hash SHA-256 de cada salida."""
    generar_figuras()
    tabla_I()
    tabla_II()
    tablas_suplementarias()
    salidas: Dict[str, str] = {}
    for ruta in sorted(list(FIGURAS.glob("figura_*"))) + sorted(list(TABLAS.glob("tabla_*"))):
        rel = ruta.relative_to(CAND).as_posix()
        salidas[rel] = sha256(ruta)
    return salidas
