# -*- coding: utf-8 -*-
"""Regression tests for v0.12 remediation (M-1, M-2, E-1), adapted for candidate_en_v0.21."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

import pytest
from reproduccion._comun import OUTPUT_DIR, PACKAGE_ROOT

CAND = OUTPUT_DIR
DATOS = CAND / "datos"

MANUSCRIPT_MD = (CAND / "MANUSCRIPT.md").read_text(encoding="utf-8") if (CAND / "MANUSCRIPT.md").is_file() else None
SUPPLEMENT_MD = (CAND / "SUPPLEMENT.md").read_text(encoding="utf-8") if (CAND / "SUPPLEMENT.md").is_file() else None
FIGURAS_SRC = (PACKAGE_ROOT / "reproduccion" / "_figuras.py").read_text(encoding="utf-8")
FIGURAS_SUP_SRC = (PACKAGE_ROOT / "reproduccion" / "_figuras_suplementarias.py").read_text(
    encoding="utf-8"
)


def _isoterma_representativa():
    from reproduccion import _isotermas as IV

    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    iso = min(isos, key=lambda d: abs(d["T_K"] - 30.00016))
    H = np.asarray(iso["H_Oe"], dtype=np.float64)
    M = np.asarray(iso["M"], dtype=np.float64)
    return H, M


def _mascaras_n(H, M):
    m20 = (H >= 20000.0 - 1e-9) & (H <= 40000.0 + 1e-9) & (M > 0.0)
    m30 = (H >= 30000.0 - 1e-9) & (H <= 40000.0 + 1e-9) & (M > 0.0)
    return int(np.sum(m20)), int(np.sum(m30))


def _n_csv():
    with (DATOS / "map" / "interceptos_por_isoterma.csv").open(encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    n20 = next(r for r in filas if r["ventana_H"] == "20-40"
               and abs(float(r["T_K"]) - 30.00016) < 1e-4)
    n30 = next(r for r in filas if r["ventana_H"] == "30-40"
               and abs(float(r["T_K"]) - 30.00016) < 1e-4)
    return int(n20["n"]), int(n30["n"])


def test_figura2_mascara_reproduce_n_csv():
    H, M = _isoterma_representativa()
    n20_calc, n30_calc = _mascaras_n(H, M)
    n20_csv, n30_csv = _n_csv()
    assert n20_calc == n20_csv
    assert n30_calc == n30_csv


def test_figura2_mascara_puntos_190_95():
    H, M = _isoterma_representativa()
    n20, n30 = _mascaras_n(H, M)
    assert n20 == 190
    assert n30 == 95


def test_figura2_mascara_antigua_era_defectuosa():
    H, M = _isoterma_representativa()
    m20_antigua = (H >= 20000.0) & (H < 30000.0)
    assert int(np.sum(m20_antigua)) == 95


def test_figura2_titulo_ventana_20_40():
    assert "MAP, 20–40 kOe" in FIGURAS_SUP_SRC
    assert "MAP, 20–30 kOe" not in FIGURAS_SUP_SRC
    assert "MAP, 30–40 kOe" in FIGURAS_SUP_SRC


def test_figura2_sombreado_anidado():
    assert "axa.axvspan(20.0, 40.0" in FIGURAS_SUP_SRC
    assert "axa.axvspan(30.0, 40.0" in FIGURAS_SUP_SRC


def test_figura2_comprobacion_n_incorporada():
    assert "interceptos_por_isoterma.csv" in FIGURAS_SUP_SRC
    assert "n20_csv" in FIGURAS_SUP_SRC and "n30_csv" in FIGURAS_SUP_SRC


@pytest.mark.skipif(MANUSCRIPT_MD is None, reason="MANUSCRIPT.md is private editorial")
def test_m1_manuscrito_mec():
    assert "MEC determination of" in MANUSCRIPT_MD
    assert "critical-isotherm determination of $\\text{CrVI}_6$" not in MANUSCRIPT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_m1_suplemento_tabla_s1():
    assert "Kouvel–Fisher (KFP), iterative MAP (iMAP), magnetic entropy change (MEC)" in SUPPLEMENT_MD
    assert "inverse MAP" not in SUPPLEMENT_MD
    assert "critical isotherm | X |" not in SUPPLEMENT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_m1_suplemento_tabla_s2_imap():
    assert "CrVI₆ (iMAP) [25]" in SUPPLEMENT_MD
    assert "CrVI₆ (inverse MAP)" not in SUPPLEMENT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_m1_suplemento_ecuaciones_mec():
    assert "magnetic entropy change (MEC)" in SUPPLEMENT_MD
    assert "iterative MAP (iMAP)" in SUPPLEMENT_MD
    assert "does not establish a physical breakdown of the Widom scaling relation" in SUPPLEMENT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_e1_s6_redondeo_0_04177():
    assert "3763720/90115647 = 0.04177" in SUPPLEMENT_MD
    assert "3763720/90115647 = 0.04176" not in SUPPLEMENT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_e1_s14_bloque_unico():
    bloque = re.search(
        r"1\. \*\*Restart guarantee in the continuous profile\..*?lies outside the scope of this work\.",
        SUPPLEMENT_MD, flags=re.S,
    )
    assert bloque is not None, "S14 limitations block not found"
    assert re.findall(r"(?m)^(\d+)\. \*\*", bloque.group(0)) == list("123456")
    assert "\n\n" not in bloque.group(0), "S14 block contains blank lines"


def test_e1_figura4_nota_direccion():
    assert "$A=[30,40]$ and" in FIGURAS_SRC and "$B=[20,30)$ kOe" in FIGURAS_SRC
    assert "A = 30–40 kOe (fit), B = 20–30 kOe (held-out)" not in FIGURAS_SRC


def test_e1_figura3_marcadores_2425_huecos():
    lineas_2425 = [ln for ln in FIGURAS_SRC.splitlines()
                   if "[24.25]" in ln and "axa.plot" in ln]
    assert len(lineas_2425) == 2, f"expected 2 markers at 24.25 K: {lineas_2425}"
    for ln in lineas_2425:
        assert 'mfc="none"' in ln, f"24.25 K marker missing mfc=\"none\": {ln!r}"


def test_e1_figura_S4_ticks_log():
    assert "axb.set_yticks([1.0, 10.0, 100.0])" in FIGURAS_SUP_SRC
    assert 'axb.set_yscale("log")' in FIGURAS_SUP_SRC
    assert "_limitar_ticks(axb" not in FIGURAS_SUP_SRC
