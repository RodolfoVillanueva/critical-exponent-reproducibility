# -*- coding: utf-8 -*-
"""Tests for redesigned figures (v0.13 invariants), adapted for candidate_en_v0.21."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from reproduccion import _figuras as F
from reproduccion import _figuras_suplementarias as FS
from reproduccion import _geometria as G

from reproduccion._comun import OUTPUT_DIR, PACKAGE_ROOT

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
FIGURAS_SUP = CAND / "figuras_suplementarias"

_FIGURAS_SRC = (PACKAGE_ROOT / "reproduccion" / "_figuras.py").read_text(encoding="utf-8")
_FIGURAS_SUP_SRC = (PACKAGE_ROOT / "reproduccion" / "_figuras_suplementarias.py").read_text(
    encoding="utf-8"
)


def _load(rel):
    with (DATOS / rel).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_figura_1_umbrales_coinciden_geometria():
    sb, sg = F._frontera_resolucion()
    b_beta, b_gamma = G.umbrales_geometricos()
    assert abs(sb - b_beta) < 1e-12
    assert abs(sg - b_gamma) < 1e-12


def test_figura_1_frontera_en_L_sin_rectas_completas():
    assert "axa.plot([sb_crit, xmax], [sg_crit, sg_crit]" in _FIGURAS_SRC
    assert "axa.plot([sb_crit, sb_crit], [sg_crit, ymax]" in _FIGURAS_SRC
    assert "FACTOR_LECTURA2" in _FIGURAS_SRC
    assert "sb2_crit" in _FIGURAS_SRC and "sg2_crit" in _FIGURAS_SRC
    assert "axa.axvline" not in _FIGURAS_SRC
    assert "axhline(sg_crit" not in _FIGURAS_SRC


def test_figura_2_cocientes_ambas_ramas():
    coc = _load("influencia/cocientes_termicos.csv")
    inf = [r for r in coc if r["rama"] == "inferior"]
    sup = [r for r in coc if r["rama"] == "superior"]
    assert len(inf) == 7 and len(sup) == 6


def test_figura_2_pendientes_desde_csv():
    from reproduccion._comun import _ols

    coc = _load("influencia/cocientes_termicos.csv")
    for rama, ref in (("inferior", 0.0029095599), ("superior", 0.0886278700)):
        sub = [r for r in coc if r["rama"] == rama]
        z = np.array([float(r["z_ln"]) for r in sub])
        d = np.array([float(r["d_ln"]) for r in sub])
        assert abs(_ols(z, d)["slope"] - ref) < 1e-8


def test_figura_2_influencia_congelada_nominal_comparable():
    pare = _load("influencia/comparacion_pareada.csv")
    focal = [r for r in pare if r["modalidad"] == "congelada"
             and r["inicio"] == "nominal"
             and r["tipo_omision"] in ("inferior", "superior")]
    assert len(focal) == 13
    assert all(r["comparable"] == "True" for r in focal)


def test_figura_2_influencia_no_mezcla_adaptativas_fallidas():
    pare = _load("influencia/comparacion_pareada.csv")
    adapt = [r for r in pare if r["modalidad"] == "adaptativa"
             and r["tipo_omision"] in ("inferior", "superior")
             and r["comparable"] == "False"]
    omisiones = {round(float(r["omision_T_K"]), 3) for r in adapt}
    assert omisiones == {20.002, 22.001}


def test_S1_existe():
    for ext in ("pdf", "png"):
        p = FIGURAS_SUP / f"figura_S1.{ext}"
        assert p.exists() and p.stat().st_size > 10_000, f"{p} missing or trivial"


def test_figuras_suplementarias_cinco():
    pdfs = sorted(p.name for p in FIGURAS_SUP.glob("figura_S*.pdf"))
    assert pdfs == [f"figura_S{i}.pdf" for i in (1, 2, 3, 4, 5)]


def test_S1_conserva_isoterma_y_map():
    assert "Isotherm $T=30.0$ K" in _FIGURAS_SUP_SRC
    assert "Thermal regression" in _FIGURAS_SUP_SRC
    assert "MAP, 20–40 kOe" in _FIGURAS_SUP_SRC
    assert "MAP, 30–40 kOe" in _FIGURAS_SUP_SRC
    assert "figura_S1" in _FIGURAS_SUP_SRC


def test_S1_mascaras_reproducen_csv():
    from reproduccion import _isotermas as IV

    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    iso = min(isos, key=lambda d: abs(d["T_K"] - 30.00016))
    H = np.asarray(iso["H_Oe"], dtype=np.float64)
    M = np.asarray(iso["M"], dtype=np.float64)
    m20 = int(np.sum((H >= 20000.0 - 1e-9) & (H <= 40000.0 + 1e-9) & (M > 0.0)))
    m30 = int(np.sum((H >= 30000.0 - 1e-9) & (H <= 40000.0 + 1e-9) & (M > 0.0)))
    filas = _load("map/interceptos_por_isoterma.csv")
    n20 = int(next(r for r in filas if r["ventana_H"] == "20-40"
                    and abs(float(r["T_K"]) - 30.00016) < 1e-4)["n"])
    n30 = int(next(r for r in filas if r["ventana_H"] == "30-40"
                    and abs(float(r["T_K"]) - 30.00016) < 1e-4)["n"])
    assert m20 == n20 == 190
    assert m30 == n30 == 95


def test_figura_2_reestimacion_completa_trece_omisiones():
    assert 'r["tipo_omision"] in ("inferior", "superior")' in _FIGURAS_SRC
    assert "comp_inf" in _FIGURAS_SRC and "comp_sup" in _FIGURAS_SRC


def test_figura_2_condicionada_solo_rama_pertinente():
    assert 'r["rama"] == rama' in _FIGURAS_SRC


def test_figura_2_influencia_sin_union_de_curvas():
    assert '"o-"' not in _FIGURAS_SRC
    assert '"s--"' not in _FIGURAS_SRC


def test_figura_2_marca_26K():
    assert "T_26K" in _FIGURAS_SRC
    assert "C_INFL_26K" in _FIGURAS_SRC
    assert 'marker="*"' in _FIGURAS_SRC
    assert "26 K isotherm" in _FIGURAS_SRC


def test_figura_2_leyenda_ingles_sin_siglas():
    assert "OLS" not in _FIGURAS_SRC
    assert "linear regression (slope)" in _FIGURAS_SRC
    assert "geometric mean factor" in _FIGURAS_SRC


def test_figura_2_notacion_precisa_sin_extrap():
    assert r"$d=\ln(M_{s,30}/M_{s,20})$" in _FIGURAS_SRC
    assert r"$d=\ln(\chi_{0,30}^{-1}/\chi_{0,20}^{-1})$" in _FIGURAS_SRC
    assert r"\mathrm{extrap}" not in _FIGURAS_SRC


def test_figura_2_z_adimensional():
    assert r"$z=\ln[(T_c-T)/1\,\mathrm{K}]$" in _FIGURAS_SRC
    assert r"$z=\ln[(T-T_c)/1\,\mathrm{K}]$" in _FIGURAS_SRC


def test_figura_2_cambio_en_pie_manuscrito():
    assert "Cambio = valor con la isoterma omitida" not in _FIGURAS_SRC
    assert "salto de rama en $T_c$ = 24 K" not in _FIGURAS_SRC
    assert "fig.text(0.50, 0.028" not in _FIGURAS_SRC
    if (CAND / "MANUSCRIPT.md").is_file():
        manuscrito_md = (CAND / "MANUSCRIPT.md").read_text(encoding="utf-8")
        (pie,) = (l for l in manuscrito_md.splitlines() if l.startswith("**Figure 2.** "))
        assert r"$T_c = 24.00\text{ K}$." in pie
        assert "corresponds to crossing $T_c$." in pie
        assert "estimate without the isotherm minus full estimate" in pie


def test_S1_sin_texto_advertencia_superior():
    assert "Ventanas anidadas 20–40 y 30–40 kOe (máscaras verificadas" not in _FIGURAS_SUP_SRC
    assert "fig.text(0.50, 0.985" not in _FIGURAS_SUP_SRC
    assert 'label="20–40 kOe"' in _FIGURAS_SUP_SRC
    assert 'label="30–40 kOe"' in _FIGURAS_SUP_SRC


def test_S2a_VA_kappa_002_falta_nodo_24K():
    filas = _load("v3/perfiles_controles.csv")
    sel = [r for r in filas if r["escenario"] == "S2a" and r["verdad"] == "V-A"
           and r["grilla"] == "G-exp" and r["variante"] == "kappa_0.02"]
    assert len(sel) >= 10
    tc = sorted(float(r["Tc"]) for r in sel)
    assert 24.0 not in tc
    assert 23.75 in tc and 24.25 in tc
    i2375 = tc.index(23.75)
    assert tc[i2375 + 1] - tc[i2375] > FS.PASO_TC + FS.TOL_GAP


def test_S2a_romper_huecos_inserta_nan_en_24K():
    filas = _load("v3/perfiles_controles.csv")
    sel = [r for r in filas if r["escenario"] == "S2a" and r["verdad"] == "V-A"
           and r["grilla"] == "G-exp" and r["variante"] == "kappa_0.02"]
    sel.sort(key=lambda r: float(r["Tc"]))
    tc = np.array([float(r["Tc"]) for r in sel])
    ds = np.array([float(r["D_s"]) for r in sel])
    tc_r, ds_r = FS.romper_huecos(tc, ds)
    n_nan = int(np.sum(np.isnan(tc_r)))
    assert n_nan == 1
    idx = int(np.where(np.isnan(tc_r))[0][0])
    assert tc_r[idx - 1] == 23.75
    assert tc_r[idx + 1] == 24.25
    assert len(tc_r) == len(tc) + 1


def test_S2a_figura_usa_romper_huecos():
    assert "romper_huecos" in _FIGURAS_SUP_SRC
    assert "tc_exp, dexp = romper_huecos(tc_exp, dexp)" in _FIGURAS_SUP_SRC
    assert "tc, ds = romper_huecos(tc, ds)" in _FIGURAS_SUP_SRC
