# -*- coding: utf-8 -*-
"""Artist-level verification of Figure 4(a)/(b) Matplotlib objects against datos/v14_comparacion_tc/ajustes.csv."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from reproduccion import _figuras as F

from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
AJUSTES_CSV = CAND / "datos" / "v14_comparacion_tc" / "ajustes.csv"

Key = Tuple[str, str, str]  # (nk in {"0", "1/3"}, ventana in {"20-40", "30-40"}, tipo in {"fijo", "libre"})


def load_ajustes_reference() -> Dict[Key, float]:
    """Load the 8 (N, ventana, tipo) -> gamma reference values directly from ajustes.csv."""
    ref: Dict[Key, float] = {}
    with AJUSTES_CSV.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8, f"Expected 8 rows in ajustes.csv, found {len(rows)}"
    for r in rows:
        assert r["converged"] == "True", f"Non-converged row in ajustes.csv: {r}"
        nk = "0" if abs(float(r["N"])) < 1e-9 else "1/3"
        key: Key = (nk, r["ventana"], r["tipo"])
        ref[key] = float(r["gamma"])
    assert len(ref) == 8
    return ref


def capture_figura_4(monkeypatch):
    """Run reproduccion._figuras.figura_4() and capture the Matplotlib Figure without writing files."""
    captured = {}

    def _capture(fig, nombre: str) -> None:
        captured["fig"] = fig
        captured["nombre"] = nombre

    monkeypatch.setattr(F, "guardar", _capture)
    F.figura_4()
    assert captured.get("nombre") == "figura_4"
    assert "fig" in captured
    return captured["fig"]


def _is_white_halo(ln) -> bool:
    return (
        str(ln.get_markerfacecolor()).lower() == "white"
        and str(ln.get_markeredgecolor()).lower() == "none"
    )


def _is_gray_vertical(ln) -> bool:
    xs = np.asarray(ln.get_xdata(), dtype=float)
    return (
        str(ln.get_color()).lower() == "#888888"
        or (
            ln.get_marker() in ("None", None, "")
            and len(xs) == 2
            and abs(xs[0] - xs[1]) < 1e-12
        )
    )


def extract_panel_a_centers(axa) -> Tuple[Dict[Key, Tuple[float, float]], List[str]]:
    """Extract the 8 real marker centers (x, y) from panel (a), ignoring halos and vertical gray segments."""
    centers: Dict[Key, Tuple[float, float]] = {}
    errs: List[str] = []
    expected_color = {"0": F.C_N0.lower(), "1/3": F.C_N13.lower()}

    for ln in axa.get_lines():
        if _is_gray_vertical(ln) or _is_white_halo(ln):
            continue
        marker = ln.get_marker()
        if marker in ("None", None, ""):
            continue
        if marker == "o":
            nk = "0"
        elif marker == "s":
            nk = "1/3"
        else:
            errs.append(f"Unexpected marker {marker!r} in panel (a)")
            continue

        mfc = str(ln.get_markerfacecolor()).lower()
        mec = str(ln.get_markeredgecolor()).lower()
        tipo = "libre" if mfc == "none" else "fijo"
        if mec != expected_color[nk]:
            errs.append(f"Panel (a) marker edge color mismatch for N={nk}, {tipo}: {mec!r}")

        xs = np.asarray(ln.get_xdata(), dtype=float)
        ys = np.asarray(ln.get_ydata(), dtype=float)
        if len(xs) != 2 or len(ys) != 2:
            errs.append(f"Panel (a) marker artist for N={nk}, {tipo} has {len(xs)} points, expected 2")
            continue

        for x_val, y_val in zip(xs, ys):
            if abs(x_val - 0.0) < 1e-9:
                ventana = "20-40"
            elif abs(x_val - 1.0) < 1e-9:
                ventana = "30-40"
            else:
                errs.append(f"Unexpected x coordinate {x_val} for N={nk}, {tipo}")
                continue
            key: Key = (nk, ventana, tipo)
            if key in centers:
                errs.append(f"Duplicate marker center for {key}")
            centers[key] = (float(x_val), float(y_val))

    return centers, errs


def extract_panel_b_dgamma(axb) -> Tuple[Dict[Tuple[str, str], float], List[str]]:
    """Extract the 4 D_gamma points from panel (b) keyed by (nk, tipo)."""
    dgamma: Dict[Tuple[str, str], float] = {}
    errs: List[str] = []

    for ln in axb.get_lines():
        marker = ln.get_marker()
        if marker in ("None", None, ""):
            continue
        if marker == "o":
            nk = "0"
        elif marker == "s":
            nk = "1/3"
        else:
            errs.append(f"Unexpected marker {marker!r} in panel (b)")
            continue
        mfc = str(ln.get_markerfacecolor()).lower()
        tipo = "libre" if mfc in ("white", "none") else "fijo"
        ys = np.asarray(ln.get_ydata(), dtype=float)
        if len(ys) != 1:
            errs.append(f"Panel (b) artist for N={nk}, {tipo} has {len(ys)} points, expected 1")
            continue
        dgamma[(nk, tipo)] = float(ys[0])

    return dgamma, errs


def validate_fig4_artists(fig, ref_gamma: Dict[Key, float], tol: float = 1e-9) -> List[str]:
    """Validate panel (a) marker centers and panel (b) D_gamma artists against ref_gamma."""
    errs: List[str] = []
    if len(fig.axes) < 2:
        return [f"Expected at least 2 axes in Figure 4, found {len(fig.axes)}"]

    axa, axb = fig.axes[0], fig.axes[1]
    centers, c_errs = extract_panel_a_centers(axa)
    errs.extend(c_errs)

    expected_x = {"20-40": 0.0, "30-40": 1.0}
    for key, gamma_ref in sorted(ref_gamma.items()):
        nk, ventana, tipo = key
        if key not in centers:
            errs.append(f"Missing panel (a) center for {key}")
            continue
        x_obs, y_obs = centers[key]
        if abs(x_obs - expected_x[ventana]) > tol:
            errs.append(
                f"Panel (a) x mismatch for {key}: observed={x_obs}, expected={expected_x[ventana]}"
            )
        diff = y_obs - gamma_ref
        if abs(diff) > tol:
            errs.append(
                f"Panel (a) gamma mismatch for {key}: observed={y_obs:.12f}, "
                f"expected={gamma_ref:.12f}, delta={diff:+.9f}"
            )

    dgamma_b, b_errs = extract_panel_b_dgamma(axb)
    errs.extend(b_errs)

    for nk in ("0", "1/3"):
        for tipo in ("fijo", "libre"):
            k20: Key = (nk, "20-40", tipo)
            k30: Key = (nk, "30-40", tipo)
            if k20 not in centers or k30 not in centers:
                continue
            dg_from_a = centers[k30][1] - centers[k20][1]
            if tipo == "fijo" and not (dg_from_a > 0.0):
                errs.append(f"Panel (a) slope sign inversion for N={nk}, fijo: D_gamma={dg_from_a:+.9f} <= 0")
            if tipo == "libre" and not (dg_from_a < 0.0):
                errs.append(f"Panel (a) slope sign inversion for N={nk}, libre: D_gamma={dg_from_a:+.9f} >= 0")
            if (nk, tipo) not in dgamma_b:
                errs.append(f"Missing panel (b) D_gamma point for N={nk}, {tipo}")
                continue
            dg_b = dgamma_b[(nk, tipo)]
            if tipo == "fijo" and not (dg_b > 0.0):
                errs.append(f"Panel (b) D_gamma sign mismatch for N={nk}, fijo: {dg_b:+.9f} <= 0")
            if tipo == "libre" and not (dg_b < 0.0):
                errs.append(f"Panel (b) D_gamma sign mismatch for N={nk}, libre: {dg_b:+.9f} >= 0")
            if abs(dg_from_a - dg_b) > tol:
                errs.append(
                    f"Panel (a)/(b) D_gamma discrepancy for N={nk}, {tipo}: "
                    f"panel_a={dg_from_a:+.12f}, panel_b={dg_b:+.12f}"
                )

    return errs


def test_fig4_artists_match_ajustes_csv(monkeypatch):
    """All 8 panel (a) marker centers and 4 panel (b) D_gamma artists match ajustes.csv within 1e-9."""
    ref_gamma = load_ajustes_reference()
    fig = capture_figura_4(monkeypatch)
    try:
        errs = validate_fig4_artists(fig, ref_gamma, tol=1e-9)
        assert errs == [], f"Figure 4 artist validation failed: {errs}"
    finally:
        plt.close(fig)


def test_fig4_negative_mutation_plus_0063(monkeypatch):
    """In-memory +0.063 mutation of (N=0, 20-40, fijo) in panel (a) is detected on that exact point."""
    ref_gamma = load_ajustes_reference()
    fig = capture_figura_4(monkeypatch)
    try:
        axa = fig.axes[0]
        mutated = False
        for ln in axa.get_lines():
            if _is_gray_vertical(ln) or _is_white_halo(ln):
                continue
            if ln.get_marker() == "o" and str(ln.get_markerfacecolor()).lower() != "none":
                ys = np.asarray(ln.get_ydata(), dtype=float).copy()
                ys[0] += 0.063
                ln.set_ydata(ys)
                mutated = True
                break
        assert mutated, "Target artist (N=0, fijo) not found in panel (a)"

        errs = validate_fig4_artists(fig, ref_gamma, tol=1e-9)
        gamma_errs = [e for e in errs if "Panel (a) gamma mismatch" in e]
        assert len(gamma_errs) == 1, f"Expected exactly 1 gamma mismatch, got: {gamma_errs}"
        assert "('0', '20-40', 'fijo')" in gamma_errs[0], gamma_errs[0]
        assert "+0.063" in gamma_errs[0], gamma_errs[0]
        assert any("Panel (a)/(b) D_gamma discrepancy for N=0, fijo" in e for e in errs), errs
    finally:
        plt.close(fig)


def test_fig4_negative_window_permutation(monkeypatch):
    """In-memory swap of 20-40 <-> 30-40 in panel (a) is rejected by value and slope-sign checks."""
    ref_gamma = load_ajustes_reference()
    fig = capture_figura_4(monkeypatch)
    try:
        axa = fig.axes[0]
        swapped = 0
        for ln in axa.get_lines():
            if _is_gray_vertical(ln) or _is_white_halo(ln):
                continue
            if ln.get_marker() in ("o", "s"):
                ys = np.asarray(ln.get_ydata(), dtype=float)
                ln.set_ydata(ys[::-1])
                swapped += 1
        assert swapped == 4, f"Expected 4 marker artists swapped, got {swapped}"

        errs = validate_fig4_artists(fig, ref_gamma, tol=1e-9)
        gamma_errs = [e for e in errs if "Panel (a) gamma mismatch" in e]
        sign_errs = [e for e in errs if "slope sign inversion" in e]
        assert len(gamma_errs) == 8, f"Expected all 8 points flagged on window swap, got {len(gamma_errs)}"
        assert len(sign_errs) == 4, f"Expected all 4 slope signs inverted, got {sign_errs}"
    finally:
        plt.close(fig)
