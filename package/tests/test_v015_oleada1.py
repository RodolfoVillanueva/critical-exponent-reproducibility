# -*- coding: utf-8 -*-
"""Pruebas de la Oleada 1 de v0.15 (Mejoras 10, 6, 3 y 8).

Verifica, sin re-ejecutar la campaña ni el pipeline completo (los artefactos de
``datos/`` son heredados de v0.14):

- el diagnóstico térmico prioritario (Mejora 10, §10.1–§10.2): identidad frente
  al ajuste v0.14, 49 nodos por configuración, mínimos discretos/continuos,
  coincidencia a 24 K, cruces de signo de ``D_gamma`` y recorridos acotados;
- la reagregación de P1 (Mejora 6, §6): identidades de población y estadísticos
  de ``D_gamma_map`` distinguido de ``contraste_D_gamma``;
- la Figura 6 (nueva) y los artefactos del diagnóstico térmico.

Ejecución:
    python -m pytest manuscript/candidate_en_v0.21/tests/test_v015_oleada1.py -p no:cacheprovider
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
FIGURAS = CAND / "figuras"

from reproduccion import _diagnostico_termico as DT
from reproduccion import _p1_reagregacion as P1R
from reproduccion import _isotermas as IV

_HAS_FULL = (DATOS / "v6/perfil_tc_nodos.csv").is_file() and (DATOS / "pareados/p1_replicas_map.csv").is_file()
if _HAS_FULL:
    _isos_hc, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    _rho = float(json.loads(IV.RHO_JSON.read_text(encoding="utf-8"))["density"]["rho_m_g_cm3"])
    _RES_DT = DT.diagnostico_termico(isos_hc=_isos_hc, rho=_rho)
    _RES_P1 = P1R.reagregar_p1(escribir=False)
else:
    _RES_DT = None
    _RES_P1 = None


# ---------------------------------------------------------------------------
# Mejora 10 — diagnóstico térmico
# ---------------------------------------------------------------------------

def test_diagnostico_identidad_v014():
    identidad = _RES_DT["identidad"]
    assert identidad is not None and len(identidad) == 4
    for r in identidad:
        assert r["n_iso_ok"] and r["n_pts_ok"] and r["hash_datos_ok"] and r["hash_ids_ok"]


def test_diagnostico_nodos_49():
    for N in (0.0, 1.0 / 3.0):
        for wname in ("20-40", "30-40"):
            pv = _RES_DT["por_ventana"][DT._config_key(N, wname)]
            d = pv["diagnostico_nodos"]
            assert d["n_nodos"] == 49
            assert d["sin_duplicados"] and d["sin_ausencias"]
            assert d["todos_convergentes"] and d["todos_finitos"]


def test_diagnostico_minimos_y_continuo():
    ref = {(0.0, "20-40"): (23.25, 23.2033),
           (0.0, "30-40"): (28.75, 28.6951),
           (1.0 / 3.0, "20-40"): (25.50, 25.4526),
           (1.0 / 3.0, "30-40"): (29.50, 29.5402)}
    for (N, wname), (disc, cont) in ref.items():
        pv = _RES_DT["por_ventana"][DT._config_key(N, wname)]
        assert pv["Tc_min_discreto"] == pytest.approx(disc, abs=1e-6)
        assert pv["Tc_optimo_continuo"] == pytest.approx(cont, abs=1e-4)
        assert pv["continuo_no_supera_discreto"]


def test_diagnostico_coincidencia_24K():
    for c in _RES_DT["coincidencia_24K"]:
        assert c["gamma_ok"] and c["beta_ok"] and c["rss_ok"]


def test_diagnostico_cruces_signo_sin_raices_interpoladas():
    ref = {"N=0.000000": (26.50, 26.75, 0.002925, -0.000978),
           "N=0.333333": (27.25, 27.50, 0.002820, -0.000861)}
    for nk, (a, b, vi, vd) in ref.items():
        d = _RES_DT["por_N"][nk]
        camb = d["cambios_final"]["cambios_signo"]
        assert len(camb) == 1
        assert camb[0]["Tc_izq"] == pytest.approx(a, abs=1e-9)
        assert camb[0]["Tc_der"] == pytest.approx(b, abs=1e-9)
        assert camb[0]["D_gamma_izq"] == pytest.approx(vi, abs=1e-5)
        assert camb[0]["D_gamma_der"] == pytest.approx(vd, abs=1e-5)
        assert d["cambios_final"]["ceros_exactos"] == []
        # mismo cambio de signo en los tres recorridos
        assert len(d["cambios_asc"]["cambios_signo"]) == 1
        assert len(d["cambios_desc"]["cambios_signo"]) == 1


def test_diagnostico_recorridos_acotados():
    for clave, rr in _RES_DT["recorridos_resumen"].items():
        assert rr["max_abs_diff_gamma"] < 8e-7, clave
        assert rr["max_abs_diff_beta"] < 1.4e-7, clave
        assert rr["max_abs_diff_rss"] < 6e-10, clave


def test_diagnostico_artefactos_materializados():
    base = DATOS / "v15_diagnostico_termico"
    for nombre in ("nodos.csv", "diferencias.csv", "minimos.csv", "cruces.csv",
                   "coincidencia_24K.csv", "recorridos.csv", "identidad.csv",
                   "resumen.json", "tabla_suplementaria.md"):
        assert (base / nombre).exists(), f"{nombre} ausente"


# ---------------------------------------------------------------------------
# Mejora 6 — reagregación de P1
# ---------------------------------------------------------------------------

def test_p1_identidades_poblacion():
    idn = _RES_P1["identidades"]
    assert idn["n_tentativas"] == 128
    assert idn["n_convergentes"] == 127
    assert idn["n_fallidas"] == 1
    assert idn["n_soporte_exacto"] == 87
    assert idn["n_convergentes_soporte_exacto"] == 86
    assert idn["n_convergentes_perdida_soporte"] == 41
    assert idn["n_admisibles_ambas_ventanas"] == 121
    assert idn["n_admisibles_soporte_exacto"] == 84
    assert idn["convergentes_es_principal_mas_perdida"]
    assert idn["tentativas_es_convergentes_mas_fallidas"]


def test_p1_D_gamma_map_estadisticos():
    conv = _RES_P1["poblaciones"]["convergentes"]["D_gamma_map"]
    assert conv["media"] == pytest.approx(-0.00660, abs=1e-5)
    assert conv["desv"] == pytest.approx(0.02568, abs=1e-5)
    assert conv["max"] == pytest.approx(0.07520, abs=1e-5)
    princ = _RES_P1["poblaciones"]["convergentes_soporte_exacto"]["D_gamma_map"]
    assert princ["media"] == pytest.approx(-0.01064, abs=1e-5)
    assert princ["desv"] == pytest.approx(0.02235, abs=1e-5)
    assert princ["max"] == pytest.approx(0.00769, abs=1e-5)
    assert princ["min"] == pytest.approx(-0.1786, abs=1e-4)
    perd = _RES_P1["poblaciones"]["convergentes_perdida_soporte"]["D_gamma_map"]
    assert perd["media"] == pytest.approx(0.00187, abs=1e-5)
    assert perd["desv"] == pytest.approx(0.03012, abs=1e-5)
    adm = _RES_P1["poblaciones"]["admisibles_soporte_exacto"]["D_gamma_map"]
    assert adm["media"] == pytest.approx(-0.00790, abs=1e-5)
    assert adm["desv"] == pytest.approx(0.01085, abs=1e-5)


def test_p1_D_gamma_map_distinto_de_contraste():
    conv = _RES_P1["poblaciones"]["convergentes"]
    assert conv["D_gamma_map"]["n"] == conv["contraste_D_gamma"]["n"] == 127
    # contraste_D_gamma = D_gamma_map − D_gamma_global ≠ D_gamma_map (D_global ≈ 0 pero ≠ 0)
    assert conv["D_gamma_map"]["media"] != pytest.approx(conv["contraste_D_gamma"]["media"], abs=1e-9)


def test_p1_resumen_materializado():
    assert (DATOS / "pareados/p1_reagregado.json").exists()
    assert (DATOS / "pareados/p1_reagregado.csv").exists()


# ---------------------------------------------------------------------------
# Mejora 8 / §10.3 — Figura 6 (nueva) y figura 5
# ---------------------------------------------------------------------------

def test_figura_6_generada():
    assert (FIGURAS / "figura_6.pdf").exists() and (FIGURAS / "figura_6.pdf").stat().st_size > 10_000
    assert (FIGURAS / "figura_6.png").exists() and (FIGURAS / "figura_6.png").stat().st_size > 50_000


def test_figura_5_generada():
    assert (FIGURAS / "figura_5.pdf").exists()
    assert (FIGURAS / "figura_5.png").exists()
