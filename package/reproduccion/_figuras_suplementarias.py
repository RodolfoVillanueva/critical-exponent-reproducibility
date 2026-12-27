# -*- coding: utf-8 -*-
"""Figuras suplementarias de la candidata v0.13 (oleadas 1–3).

Genera cuatro figuras suplementarias numeradas (PDF vectorial + PNG de alta
resolución) a partir de los CSVs verificados de ``datos/``. No recalcula ningún
cómputo pesado: toda cifra se lee de los artefactos materializados en la oleada 3.

- ``figura_S1``: isoterma M(H) y rectas ajustadas de la antigua figura 2
  (transformación MAP por ventana y regresión térmica de χ₀⁻¹), con máscaras
  verificadas contra el CSV (sin texto de advertencia superpuesto), para
  conservar el contexto físico del mecanismo del desplazamiento de γ.
- ``figura_S2``: controles sintéticos (perfiles D_s y amplitud en nodos comunes, V3).
- ``figura_S3``: residuos físicos con signo por configuración (V6).
- ``figura_S4``: residuos predictivos entre ventanas de campo (V5).
- ``figura_S5``: perfiles continuos de β y perfil térmico discreto (V6).

Uso (desde la raíz del paquete):

    python -B reproduccion/figuras_suplementarias.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ._comun import OUTPUT_DIR, sha256
from ._figuras import (COLOR, cargar_csv, estilo, etiqueta_panel,
                       leyenda_figura, _verificar_solapes)

# ---------------------------------------------------------------------------
# Rutas de trabajo
# ---------------------------------------------------------------------------

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
FIGURAS_SUP = CAND / "figuras_suplementarias"

# Colores de familia de controles sintéticos (coherentes con _figuras).
COLOR_FAMILIA = {
    "S0": "#999999",            # control exacto (gris)
    "S1": COLOR["S1"],          # control con ruido (rosa)
    "S2a": COLOR["X"],          # desviación sistemática de bajo campo (bermellón)
    "S2a_replica": "#E69F00",   # réplica con ruido (naranja)
    "S2b": "#56B4E9",           # curvatura (celeste)
}


def guardar_sup(fig, nombre: str) -> None:
    """Guarda una figura suplementaria como PDF vectorial y PNG."""
    _verificar_solapes(fig, nombre)
    FIGURAS_SUP.mkdir(parents=True, exist_ok=True)
    # S2: quantize vector profile vertices to 0.001 typographic point.
    # Keep axis limits, all scientific data and the original PNG geometry.
    saved = []
    if nombre == "figura_S2":
        ax = fig.axes[0]
        scale = 72.0 / fig.dpi
        for line in ax.lines:
            if line.get_transform() != ax.transData:
                continue
            xy = line.get_xydata()
            saved.append((line, line.get_ydata().copy()))
            screen = ax.transData.transform(xy)
            screen[:, 1] = np.round(screen[:, 1] * scale, 3) / scale
            line.set_ydata(ax.transData.inverted().transform(screen)[:, 1])
    try:
        fig.savefig(FIGURAS_SUP / f"{nombre}.pdf", format="pdf")
    finally:
        for line, y in saved:
            line.set_ydata(y)
    fig.savefig(FIGURAS_SUP / f"{nombre}.png", format="png", dpi=300)
    plt.close(fig)


def _f(x: Any) -> float:
    return float(x)


def _letra(ax, s: str) -> None:
    """Letra de panel encima del área de datos, junto al margen izquierdo, sin
    invadir la zona de marcas del eje vertical."""
    ax.text(0.015, 1.06, s, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom", ha="left", zorder=10)


def _limitar_ticks(ax, nx: int = 5, ny: int = 5) -> None:
    """Limita el número de marcas para evitar solapes en paneles estrechos."""
    ax.xaxis.set_major_locator(plt.MaxNLocator(nx))
    ax.yaxis.set_major_locator(plt.MaxNLocator(ny))


# Grilla térmica discreta de los perfiles D_s(T_c): paso nominal de 0.25 K.
PASO_TC = 0.25
# Media celda de tolerancia para declarar un hueco (nodo faltante por fallo de
# admisibilidad). Un salto entre nodos consecutivos mayor que PASO_TC + TOL_GAP
# indica que falta al menos un nodo y el trazo debe interrumpirse.
TOL_GAP = 0.125


def romper_huecos(tc, ds, paso: float = PASO_TC, tol: float = TOL_GAP):
    """Inserta ``NaN`` entre nodos consecutivos separados por más de ``paso+tol``.

    Los perfiles D_s(T_c) se evalúan sobre una grilla discreta de 0.25 K; un
    escenario puede carecer de un nodo por fallo de admisibilidad (p. ej.
    S2a/V-A con κ = +0.02 carece del nodo de 24 K). Unir esos nodos con una
    línea continua simularía un valor en el nodo ausente. Esta función rompe el
    trazo en cada hueco para que la figura no lo lea como continuo
    (validacion_3.md §8, figura S2(a)).
    """
    if tc is None or len(tc) == 0:
        return tc, ds
    tc_out: List[float] = [float(tc[0])]
    ds_out: List[float] = [float(ds[0])]
    for i in range(1, len(tc)):
        if float(tc[i]) - float(tc[i - 1]) > paso + tol:
            tc_out.append(float("nan"))
            ds_out.append(float("nan"))
        tc_out.append(float(tc[i]))
        ds_out.append(float(ds[i]))
    return np.asarray(tc_out), np.asarray(ds_out)


# ---------------------------------------------------------------------------
# Figura S3 — Residuos físicos con signo por configuración (V6)
# ---------------------------------------------------------------------------

def figura_S3() -> None:
    """Residuos M_exp − M_AN frente a temperatura para cuatro configuraciones.

    Complementa la figura 6(b) del cuerpo (H∥c, N=1/3, 20–40 kOe): (a) H∥c N=0,
    (b) H∥c N=1/3 en 30–40 kOe, (c) H∥ab N=0, (d) control sintético S1.
    """
    estilo()
    residuos = cargar_csv("v6/residuos_signed.csv")
    configs = [
        "Hc/10-38/N=0.000000/20-40",
        "Hc/10-38/N=0.333333/30-40",
        "Hab/10-38/N=0.000000/20-40",
        "Synt/S1/10-38/N=0.000000/20-40",
    ]

    fig = plt.figure(figsize=(7.6, 7.4))
    pos = [
        [0.14, 0.50, 0.35, 0.30],
        [0.62, 0.50, 0.35, 0.30],
        [0.14, 0.12, 0.35, 0.30],
        [0.62, 0.12, 0.35, 0.30],
    ]
    axs = [fig.add_axes(p) for p in pos]

    for ax, cfg in zip(axs, configs):
        filas = [r for r in residuos if r["perfil"] == cfg]
        T = np.array([_f(r["T_K"]) for r in filas])
        res = np.array([_f(r["residuo"]) for r in filas])
        ax.axhline(0.0, color="#AAAAAA", lw=0.8, zorder=0)
        ax.plot(T[res >= 0], res[res >= 0], "o", color=COLOR["X"], ms=2.0,
                alpha=0.45, mec="none", zorder=3)
        ax.plot(T[res < 0], res[res < 0], "o", color=COLOR["exp"], ms=2.0,
                alpha=0.45, mec="none", zorder=3)
        m = max(float(np.max(np.abs(res))), 1e-6)
        ax.set_ylim(-1.15 * m, 1.15 * m)
        ax.set_xlim(10.0, 36.5)
        ax.set_xticks([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))

    # Etiquetas de eje: abscisa sólo fila inferior, ordenada sólo columna izquierda.
    for ax in axs[2:]:
        ax.set_xlabel(r"$T$ (K)")
    for ax in (axs[0], axs[2]):
        ax.set_ylabel(r"$M_{\rm exp}-M_{\rm AN}$ (emu/g)")

    for ax, letra in zip(axs, ["(a)", "(b)", "(c)", "(d)"]):
        _letra(ax, letra)

    leyenda_figura(fig, [
        Line2D([], [], color=COLOR["X"], marker="o", ls="none", ms=4.0,
               label=r"Residual $\geq 0$"),
        Line2D([], [], color=COLOR["exp"], marker="o", ls="none", ms=4.0,
               label=r"Residual $< 0$"),
    ], x=0.50, y=0.045, ncol=2)

    guardar_sup(fig, "figura_S3")


# ---------------------------------------------------------------------------
# Figura S2 — Controles sintéticos (V3)
# ---------------------------------------------------------------------------

def figura_S2() -> None:
    """Controles sintéticos: (a) perfiles D_s(T_c); (b) amplitud en nodos comunes."""
    estilo()
    perfil_exp = cargar_csv("v3/perfil_D_exp.csv")
    controles = cargar_csv("v3/perfiles_controles.csv")
    amplitudes = cargar_csv("v3/amplitudes.csv")

    fig = plt.figure(figsize=(7.6, 6.0))

    # ---- (a) perfiles D_s(T_c) ----
    axa = fig.add_axes([0.13, 0.30, 0.36, 0.50])
    tc_exp = np.array([_f(r["Tc"]) for r in perfil_exp])
    dexp = np.array([_f(r["D_exp"]) for r in perfil_exp])
    tc_exp, dexp = romper_huecos(tc_exp, dexp)
    axa.axhline(0.0, color="#AAAAAA", lw=0.8, zorder=0)
    axa.plot(tc_exp, dexp, "-o", color=COLOR["exp"], lw=1.7, ms=3.2,
             label="experiment")
    escenarios = [
        ("S0", "V-A", "G-exp", "", COLOR_FAMILIA["S0"], "S0 (exact)"),
        ("S1", "V-A", "G-exp", "seed_202612061", COLOR_FAMILIA["S1"],
         "S1 (noise)"),
        ("S2a", "V-A", "G-exp", "kappa_0.02", COLOR_FAMILIA["S2a"],
         "S2a, $\\kappa$=0.02"),
        ("S2b", "V-A", "G-exp", "eta_0.15", COLOR_FAMILIA["S2b"], "S2b"),
    ]
    for esc, verdad, grilla, variante, color, lab in escenarios:
        filas = [r for r in controles if r["escenario"] == esc
                 and r["verdad"] == verdad and r["grilla"] == grilla
                 and r["variante"] == variante]
        filas.sort(key=lambda r: _f(r["Tc"]))
        tc = np.array([_f(r["Tc"]) for r in filas])
        ds = np.array([_f(r["D_s"]) for r in filas])
        tc, ds = romper_huecos(tc, ds)
        axa.plot(tc, ds, "-o", color=color, lw=1.2, ms=3.0, label=lab)
    axa.set_xlabel(r"$T_c$ (K)")
    axa.set_ylabel(r"$D_s(T_c)=\gamma_{30-40}-\gamma_{20-40}$")
    axa.set_xlim(20.0, 25.25)
    _limitar_ticks(axa, 5, 5)
    _letra(axa, "(a)")

    # ---- (b) amplitud sobre la intersección global (3 nodos) ----
    axb = fig.add_axes([0.62, 0.30, 0.33, 0.50])
    familias = ["S0", "S1", "S2a", "S2a_replica", "S2b"]
    xs: List[float] = []
    ys: List[float] = []
    cs: List[str] = []
    for i, fam in enumerate(familias):
        vals = [_f(r["A_pp_ctrl_global"]) for r in amplitudes
                if r["escenario"] == fam]
        for k, v in enumerate(vals):
            xs.append(i + 0.16 * (k % 3 - 1))
            ys.append(v)
            cs.append(COLOR_FAMILIA[fam])
    exp_global = _f(amplitudes[0]["A_pp_exp_global"])
    axb.scatter(xs, ys, c=cs, s=26, alpha=0.9, zorder=3)
    axb.axhline(exp_global, color=COLOR["exp"], lw=1.4, ls="--", zorder=2)
    axb.set_xticks(list(range(len(familias))))
    axb.set_xticklabels(["S0", "S1", "S2a", "S2a (r)", "S2b"], fontsize=7.5)
    axb.set_ylabel(r"$A_{\rm pp}$ on 3 common nodes")
    axb.set_ylim(0.0, 0.11)
    axb.yaxis.set_major_locator(plt.MaxNLocator(5))
    _letra(axb, "(b)")

    leyenda_figura(fig, [
        Line2D([], [], color=COLOR["exp"], marker="o", lw=1.7, ms=3.2,
               label="experiment"),
        Line2D([], [], color=COLOR_FAMILIA["S0"], marker="o", lw=1.2,
               label="S0 (exact)"),
        Line2D([], [], color=COLOR_FAMILIA["S1"], marker="o", lw=1.2,
               label="S1 (noise)"),
        Line2D([], [], color=COLOR_FAMILIA["S2a"], marker="o", lw=1.2,
               label="S2a ($\\kappa$=0.02)"),
        Line2D([], [], color=COLOR_FAMILIA["S2b"], marker="o", lw=1.2,
               label="S2b (curvature)"),
        Line2D([], [], color=COLOR["exp"], ls="--", lw=1.4,
               label="experiment (3 nodes)"),
    ], x=0.50, y=0.185, ncol=3)

    guardar_sup(fig, "figura_S2")


# ---------------------------------------------------------------------------
# Figura S5 — Perfiles continuos de β y perfil térmico discreto (V6)
# ---------------------------------------------------------------------------

def figura_S5() -> None:
    """Izquierda: perfiles continuos Q_rel(β); derecha: perfil térmico discreto
    con N=0. Sin letras de panel (se describen por posición izquierda/derecha)."""
    estilo()
    malla = cargar_csv("v6/malla_perfil.csv")
    nodos = cargar_csv("v6/perfil_tc_nodos.csv")

    fig = plt.figure(figsize=(7.6, 6.0))

    # ---- (a) perfiles Q_rel(β) ----
    axa = fig.add_axes([0.13, 0.30, 0.36, 0.50])
    for ventana, color, ls, datos, lab in (
        ("20-40", COLOR["w20"], "-", "experimento", "experiment 20–40"),
        ("30-40", COLOR["w30"], "-", "experimento", "experiment 30–40"),
        ("20-40", COLOR["S1"], "--", "S1", "control S1 20–40"),
        ("30-40", "#B284BE", "--", "S1", "control S1 30–40"),
    ):
        filas = [r for r in malla if r["ventana"] == ventana
                 and r["datos"] == datos and r["parametro"] == "beta"]
        filas.sort(key=lambda r: _f(r["x"]))
        x = np.array([_f(r["x"]) for r in filas])
        q = np.array([_f(r["Q_rel"]) for r in filas])
        axa.plot(x, q, ls, color=color, lw=1.5, label=lab)
    axa.axhline(1.10, color="#999999", lw=0.9, ls=":")
    axa.set_xlabel(r"$\beta$")
    axa.set_ylabel(r"$Q_{\rm rel}(\beta)$")
    axa.set_ylim(0.9, 2.6)
    _limitar_ticks(axa, 5, 5)

    # ---- (b) perfil térmico discreto, N=0 ----
    axb = fig.add_axes([0.62, 0.30, 0.33, 0.50])
    configs = [
        ("Hc/10-38/N=0.000000/20-40", COLOR["w20"], "-", "N=0, 20–40"),
        ("Hc/10-38/N=0.000000/30-40", COLOR["w30"], "-", "N=0, 30–40"),
        ("Synt/S1/10-38/N=0.000000/20-40", COLOR["S1"], "--", "S1, N=0, 20–40"),
        ("Synt/S1/10-38/N=0.000000/30-40", "#B284BE", "--", "S1, N=0, 30–40"),
    ]
    for cfg, color, ls, lab in configs:
        filas = [r for r in nodos if r["config"] == cfg]
        filas.sort(key=lambda r: _f(r["Tc"]))
        tc = np.array([_f(r["Tc"]) for r in filas])
        rss = np.array([_f(r["rss"]) for r in filas])
        q = rss / np.min(rss)
        axb.plot(tc, q, ls, color=color, lw=1.4, label=lab)
    axb.axhline(1.10, color="#999999", lw=0.9, ls=":")
    axb.set_xlabel(r"$T_c$ (K)")
    axb.set_ylabel(r"$Q_{\rm rel}(T_c)$")
    axb.set_yscale("log")
    axb.set_ylim(0.9, 200.0)
    # El eje vertical logarítmico conserva su escala y límites con marcas fijas
    # en 1, 10 y 100; no se aplica `_limitar_ticks` (MaxNLocator) sobre ese eje,
    # que destruía el localizador logarítmico dejando una sola etiqueta.
    axb.xaxis.set_major_locator(plt.MaxNLocator(5))
    axb.set_yticks([1.0, 10.0, 100.0])
    axb.set_yticklabels(["1", "10", "100"])
    axb.yaxis.set_minor_locator(plt.NullLocator())

    leyenda_figura(fig, [
        Line2D([], [], color=COLOR["w20"], ls="-", label="experiment 20–40"),
        Line2D([], [], color=COLOR["w30"], ls="-", label="experiment 30–40"),
        Line2D([], [], color=COLOR["S1"], ls="--", label="control S1 20–40"),
        Line2D([], [], color="#B284BE", ls="--", label="control S1 30–40"),
        Line2D([], [], color="#999999", ls=":", label="$Q_{\\rm rel}=1.10$"),
    ], x=0.46, y=0.185, ncol=3)

    guardar_sup(fig, "figura_S5")


# ---------------------------------------------------------------------------
# Figura S4 — Residuos predictivos entre ventanas (V5)
# ---------------------------------------------------------------------------

def figura_S4() -> None:
    """Residuos r_i = M_exp − M_pred frente al campo interno en la ventana retenida."""
    estilo()
    residuos = cargar_csv("v5/residuos_predictivos.csv")
    focos = [
        ("experimento", "A_to_B", "24.0"),
        ("experimento", "A_to_B", ""),
        ("experimento", "B_to_A", "24.0"),
        ("S1", "A_to_B", "24.0"),
    ]

    fig = plt.figure(figsize=(7.6, 7.4))
    pos = [
        [0.14, 0.50, 0.35, 0.30],
        [0.62, 0.50, 0.35, 0.30],
        [0.14, 0.12, 0.35, 0.30],
        [0.62, 0.12, 0.35, 0.30],
    ]
    axs = [fig.add_axes(p) for p in pos]

    for ax, (datos, direc, tc_fijo) in zip(axs, focos):
        filas = [r for r in residuos if r["datos"] == datos
                 and r["direccion"] == direc and r["Tc_fijo"] == tc_fijo
                 and r["N"] == "0.3333333333333333"
                 and r["ventana_T"] == "10-38"]
        H = np.array([_f(r["H_int_Oe"]) for r in filas]) / 1e3
        res = np.array([_f(r["residuo"]) for r in filas])
        ax.axhline(0.0, color="#AAAAAA", lw=0.8, zorder=0)
        ax.plot(H[res >= 0], res[res >= 0], "o", color=COLOR["X"], ms=2.0,
                alpha=0.4, mec="none", zorder=3)
        ax.plot(H[res < 0], res[res < 0], "o", color=COLOR["exp"], ms=2.0,
                alpha=0.4, mec="none", zorder=3)
        m = max(float(np.max(np.abs(res))), 1e-6)
        ax.set_ylim(-1.15 * m, 1.15 * m)
        ax.set_xlim(20.0, 30.0) if direc == "A_to_B" else ax.set_xlim(30.0, 40.0)
        _limitar_ticks(ax, 5, 4)

    for ax in axs[2:]:
        ax.set_xlabel(r"$H_{\rm int}$ (kOe)")
    for ax in (axs[0], axs[2]):
        ax.set_ylabel(r"$M_{\rm exp}-M_{\rm AN}$ (emu/g)")

    for ax, letra in zip(axs, ["(a)", "(b)", "(c)", "(d)"]):
        _letra(ax, letra)

    leyenda_figura(fig, [
        Line2D([], [], color=COLOR["X"], marker="o", ls="none", ms=4.0,
               label=r"Residual $\geq 0$"),
        Line2D([], [], color=COLOR["exp"], marker="o", ls="none", ms=4.0,
               label=r"Residual $< 0$"),
    ], x=0.50, y=0.045, ncol=2)

    guardar_sup(fig, "figura_S4")


# ---------------------------------------------------------------------------
# Figura S1 — Isoterma y rectas ajustadas de la antigua figura 2 (contexto físico)
# ---------------------------------------------------------------------------

def _panel_map(ax, H, M, g, b, a, bb, color, titulo) -> None:
    """Panel de transformación MAP de una ventana de campo (antigua figura 2).

    Dibuja los puntos transformados ``(x=(H/M)^{1/γ}, y=M^{1/β})``, la recta
    ajustada ``y=a+b·x`` prolongada hasta la intersección con el eje vertical
    (x=0, intercepto ``a``), con el tramo medido en trazo continuo y el tramo
    extrapolado en trazo discontinuo. Marca el intercepto y la raíz (y=0).
    """
    mask = (M > 0.0) & (H > 0.0)
    Hm, Mm = H[mask], M[mask]
    x = (Hm / Mm) ** (1.0 / g)
    y = Mm ** (1.0 / b)
    ax.plot(x, y, "o", color=color, ms=2.6, alpha=0.75, mec="none", zorder=3)

    x_min = float(x.min())
    x_max = float(x.max())
    x_root = -a / bb if bb != 0.0 else float("nan")
    x_plot_max = max(x_max, x_root) * 1.06
    x_medido = np.linspace(x_min, x_max, 60)
    x_extra = np.linspace(0.0, x_min, 60) if x_min > 0.0 else np.array([])
    ax.plot(x_medido, a + bb * x_medido, "-", color=color, lw=1.6, zorder=4)
    if x_extra.size:
        ax.plot(x_extra, a + bb * x_extra, "--", color=color, lw=1.2,
                alpha=0.9, zorder=4)
    ax.plot([0.0], [a], marker="o", color=color, ms=5.0, mfc="none", zorder=5)
    if math.isfinite(x_root) and x_root > 0.0:
        ax.plot([x_root], [0.0], marker="D", color=color, ms=5.0,
                mfc="white", zorder=5)
    ax.axhline(0.0, color="#AAAAAA", lw=0.7, zorder=1)
    ax.set_xlim(-0.04 * x_plot_max, x_plot_max)
    ax.set_xticks([t for t in ax.get_xticks() if 0.0 <= t <= x_plot_max])
    ax.set_xlim(-0.04 * x_plot_max, x_plot_max)
    ax.set_xlabel(r"$x=(H/M)^{1/\gamma}$")
    ax.set_ylabel(r"$y=M^{1/\beta}$")
    ax.set_title(titulo, fontsize=8.5)


def figura_S1() -> None:
    """Figura S1: conserva la isoterma M(H) y las rectas ajustadas de la antigua
    figura 2 (transformación MAP por ventana y regresión térmica de χ₀⁻¹), con
    sus máscaras y advertencias, para no perder el contexto físico del mecanismo
    del desplazamiento de γ.

    La comprobación de máscaras reproduce el conteo ``n`` de
    ``map/interceptos_por_isoterma.csv`` (ventanas anidadas 20–40 y 30–40 kOe,
    margen numérico 1e-9 y M > 0); si no coincide se aborta la generación.
    """
    from ._isotermas import load_isotherms
    estilo()
    interceptos = cargar_csv("map/interceptos_por_isoterma.csv")
    regresiones = cargar_csv("map/regresiones_termicas.csv")

    reg20 = next(r for r in regresiones if r["ventana_H"] == "20-40")
    reg30 = next(r for r in regresiones if r["ventana_H"] == "30-40")
    g20 = float(reg20["gamma"]); b20 = float(reg20["beta"])
    g30 = float(reg30["gamma"]); b30 = float(reg30["beta"])
    c_mas_20 = float(reg20["c_mas"]); c_mas_30 = float(reg30["c_mas"])

    isos, _ = load_isotherms()  # cols (0,1,2) = H∥c
    T_rep = 30.00016
    iso = min(isos, key=lambda d: abs(d["T_K"] - T_rep))
    H = np.asarray(iso["H_Oe"], dtype=np.float64)
    M = np.asarray(iso["M"], dtype=np.float64)
    Tc = 24.0

    row20 = next(r for r in interceptos if r["ventana_H"] == "20-40"
                 and abs(float(r["T_K"]) - 30.00016) < 1e-4)
    row30 = next(r for r in interceptos if r["ventana_H"] == "30-40"
                 and abs(float(r["T_K"]) - 30.00016) < 1e-4)
    a20, bb20 = float(row20["a"]), float(row20["b"])
    a30, bb30 = float(row30["a"]), float(row30["b"])

    fig = plt.figure(figsize=(7.6, 6.2))

    # ---- (a) isoterma M(H) ----
    axa = fig.add_axes([0.15, 0.52, 0.34, 0.33])
    axa.plot(H / 1e3, M, "-", color="#333333", lw=1.0)
    axa.axvspan(20.0, 40.0, color=COLOR["w20"], alpha=0.10, zorder=0)
    axa.axvspan(30.0, 40.0, color=COLOR["w30"], alpha=0.12, zorder=0)
    axa.set_xlabel(r"$H$ (kOe)")
    axa.set_ylabel(r"$M$ (emu/g)")
    axa.set_ylim(0.0, 60.0)
    axa.set_title(r"Isotherm $T=30.0$ K ($H\parallel c$)", fontsize=8.5)
    etiqueta_panel(axa, "(a)")

    # ---- (b) regresión térmica de χ₀⁻¹ (logaritmos adimensionales) ----
    axc = fig.add_axes([0.60, 0.52, 0.33, 0.33])
    # Unidades de referencia coherentes en ambos ejes: 1 K para la abscisa
    # (distancia térmica) y 1 g·cm⁻³ para la ordenada (inversa de la
    # susceptibilidad másica; la susceptibilidad másica χ_m está en cm³/g según
    # §S5.4, de modo que χ₀⁻¹ está en g·cm⁻³).
    REF_T_K = 1.0        # 1 K
    REF_CHI_INV = 1.0    # 1 g·cm⁻³
    for ventana, color, g, c_mas in (("20-40", COLOR["w20"], g20, c_mas_20),
                                     ("30-40", COLOR["w30"], g30, c_mas_30)):
        sup = [r for r in interceptos if r["ventana_H"] == ventana
               and r["rama"] == "superior"]
        xs = [math.log((float(r["T_K"]) - Tc) / REF_T_K) for r in sup]
        ys = [math.log(float(r["chi0_inv"]) / REF_CHI_INV) for r in sup]
        axc.plot(xs, ys, "o", color=color, ms=4.0, mec="none")
        xf = np.linspace(min(xs) - 0.05, max(xs) + 0.05, 20)
        axc.plot(xf, c_mas + g * xf, "-", color=color, lw=1.4)
    axc.set_xlim(0.62, 2.62)
    axc.set_ylim(4.7, 6.7)
    axc.set_xticks([1.0, 1.5, 2.0, 2.5])
    axc.set_yticks([5.0, 5.5, 6.0, 6.5])
    axc.set_xlabel(r"$z_\gamma=\ln[(T-T_c)/1\,\mathrm{K}]$")
    axc.set_ylabel(r"$\ln[\chi_0^{-1}/(1\,\mathrm{g\,cm^{-3}})]$", fontsize=7.5)
    dg = g30 - g20
    axc.set_title(r"Thermal regression, $\Delta\gamma=+%.4f$" % dg, fontsize=8.5)
    etiqueta_panel(axc, "(b)")

    # ---- (c) y (d): transformación MAP por ventana, ejes separados ----
    axb1 = fig.add_axes([0.15, 0.08, 0.34, 0.33])
    m20 = (H >= 20000.0 - 1e-9) & (H <= 40000.0 + 1e-9) & (M > 0.0)
    m30 = (H >= 30000.0 - 1e-9) & (H <= 40000.0 + 1e-9) & (M > 0.0)
    n20_csv = int(row20["n"]); n30_csv = int(row30["n"])
    if int(np.sum(m20)) != n20_csv or int(np.sum(m30)) != n30_csv:
        raise AssertionError(
            f"figura_S1: mask inconsistent with CSV (m20={int(np.sum(m20))}"
            f" vs {n20_csv}, m30={int(np.sum(m30))} vs {n30_csv})")
    _panel_map(axb1, H[m20], M[m20], g20, b20, a20, bb20, COLOR["w20"],
               "MAP, 20–40 kOe (γ=%.3f, β=%.3f)" % (g20, b20))
    etiqueta_panel(axb1, "(c)")

    axb2 = fig.add_axes([0.60, 0.08, 0.33, 0.33])
    _panel_map(axb2, H[m30], M[m30], g30, b30, a30, bb30, COLOR["w30"],
               "MAP, 30–40 kOe (γ=%.3f, β=%.3f)" % (g30, b30))
    etiqueta_panel(axb2, "(d)")

    # Leyenda en franja superior reservada, sin texto de advertencia sobre los
    # paneles (la nota de máscaras verificadas y de tramo discontinuo como
    # extrapolación se traslada al pie de figura editorial, fuera del gráfico).
    leyenda_figura(fig, [
        Line2D([], [], color=COLOR["w20"], marker="o", ls="none", ms=4.0,
               label="20–40 kOe"),
        Line2D([], [], color=COLOR["w30"], marker="o", ls="none", ms=4.0,
               label="30–40 kOe"),
    ], x=0.50, y=0.985, ncol=2)

    guardar_sup(fig, "figura_S1")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def generar_todo_sup() -> Dict[str, str]:
    """Genera las cinco figuras suplementarias y devuelve rutas -> SHA-256."""
    figura_S1()
    figura_S2()
    figura_S3()
    figura_S4()
    figura_S5()
    salidas: Dict[str, str] = {}
    for ruta in sorted(FIGURAS_SUP.glob("figura_S*")):
        rel = ruta.relative_to(CAND).as_posix()
        salidas[rel] = sha256(ruta)
    return salidas
