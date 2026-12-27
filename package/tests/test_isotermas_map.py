# -*- coding: utf-8 -*-
"""Pruebas V4 y MAP — isotermas, recorridos, dominio y operador MAP."""
import json
import math

import numpy as np
import pytest

from reproduccion import _isotermas as IV
from reproduccion import _bloques as B
from reproduccion import _map as M
from reproduccion._comun import REPO_ROOT


@pytest.fixture(scope="module")
def isos_hc():
    isos, diag = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def isos_ab():
    isos, diag = IV.load_isotherms(IV.ISO_CSV, cols=(4, 5, 6))
    return isos


def test_sha_isotermas():
    assert IV.sha256(IV.ISO_CSV) == IV.ISO_SHA


def test_v4_observaciones(isos_hc, isos_ab):
    assert sum(len(i["M"]) for i in isos_hc) == 13524
    assert sum(len(i["M"]) for i in isos_ab) == 12526
    assert sum(len(i["M"]) for i in isos_hc) + sum(len(i["M"]) for i in isos_ab) == 26050


def test_v4_isotermas(isos_hc, isos_ab):
    assert len(isos_hc) == 21
    assert len(isos_ab) == 19


def test_v4_recorridos_descendentes(isos_hc, isos_ab):
    for isos in (isos_hc, isos_ab):
        rec = IV.recorridos(isos)
        assert rec["recorridos_descendentes"] == len(isos)
        assert rec["pasos_nulos"] == 0
        assert rec["pasos_positivos"] == 0
        assert rec["pasos_no_descendentes"] == 0
        assert rec["pasos_no_finitos"] == 0
        assert rec["pasos_negativos"] == rec["pasos_total"]
        for iso in isos:
            dH = np.diff(np.asarray(iso["H_Oe"], float))
            assert int(np.sum(dH >= 0.0)) == 0
            assert int(np.sum(~np.isfinite(dH))) == 0


def test_v4_recorridos_unitarios():
    rec_estricto = IV.recorridos([{"H_Oe": [3.0, 2.0, 1.0]}])
    assert rec_estricto["recorridos_descendentes"] == 1
    assert rec_estricto["pasos_negativos"] == 2
    assert rec_estricto["pasos_nulos"] == 0
    assert rec_estricto["pasos_positivos"] == 0
    assert rec_estricto["pasos_no_descendentes"] == 0

    rec_empate = IV.recorridos([{"H_Oe": [3.0, 3.0, 2.0]}])
    assert rec_empate["recorridos_descendentes"] == 0
    assert rec_empate["pasos_nulos"] == 1
    assert rec_empate["pasos_positivos"] == 0
    assert rec_empate["pasos_no_descendentes"] == 1
    assert rec_empate["recorridos_con_empate"] == 1

    rec_ascenso = IV.recorridos([{"H_Oe": [3.0, 4.0, 2.0]}])
    assert rec_ascenso["recorridos_descendentes"] == 0
    assert rec_ascenso["pasos_positivos"] == 1
    assert rec_ascenso["pasos_no_descendentes"] == 1
    assert rec_ascenso["recorridos_con_ascenso"] == 1

    rec_empate_ascenso = IV.recorridos([{"H_Oe": [3.0, 3.0, 4.0, 2.0]}])
    assert rec_empate_ascenso["recorridos_descendentes"] == 0
    assert rec_empate_ascenso["pasos_nulos"] == 1
    assert rec_empate_ascenso["pasos_positivos"] == 1
    assert rec_empate_ascenso["pasos_no_descendentes"] == 2

    rec_dos_bloques = IV.recorridos([
        {"H_Oe": [3.0, 2.0, 1.0]},
        {"H_Oe": [5.0, 4.0, 2.0]},
    ])
    assert rec_dos_bloques["isotermas"] == 2
    assert rec_dos_bloques["recorridos_descendentes"] == 2
    assert rec_dos_bloques["pasos_total"] == 4
    assert rec_dos_bloques["pasos_negativos"] == 4
    assert rec_dos_bloques["pasos_no_descendentes"] == 0

    rec_no_finito = IV.recorridos([{"H_Oe": [3.0, float("nan"), 1.0]}])
    assert rec_no_finito["recorridos_descendentes"] == 0
    assert rec_no_finito["pasos_no_finitos"] == 2
    assert rec_no_finito["pasos_no_descendentes"] == 2


def test_v4_M_ref(isos_hc, isos_ab):
    assert abs(IV.m_ref(isos_hc) - 83.00860) < 1e-5
    assert abs(IV.m_ref(isos_ab) - 81.29972) < 1e-5


def test_v4_mediana_24_y_38(isos_hc):
    medianas = [iso["T_K"] for iso in isos_hc]
    assert any(abs(t - 24.000720) < 1e-4 for t in medianas)
    assert any(abs(t - 38.000245) < 1e-4 for t in medianas)


def test_v4_dominio_termico(isos_hc):
    dom = IV.dominio_termico(isos_hc)
    assert dom["archivo_completo"]["n"] == 21
    assert dom["filtro_nominal_10_38"]["n"] == 14
    assert dom["ramas_7_6"]["n"] == 13
    assert abs(dom["ramas_7_6"]["min_abs_t"] - 0.08328875) < 1e-6


def test_v4_campo_interno_N0():
    H = np.array([1000.0, 2000.0])
    Mv = np.array([50.0, 60.0])
    out = M.compute_internal_field_cgs(H, Mv, 0.0)
    assert np.allclose(out, H)


def test_v4_campo_interno_CGS():
    H = np.array([5000.0])
    Mv = np.array([80.0])
    rho = 5.77862
    N = 1.0 / 3.0
    out = M.compute_internal_field_cgs(H, Mv, N, rho)
    expected = 5000.0 - 4 * math.pi * rho * N * 80.0
    assert abs(out[0] - expected) < 1e-10


def test_v4_secante_demag(isos_hc):
    rho = json.loads(IV.RHO_JSON.read_text(encoding="utf-8"))["density"]["rho_m_g_cm3"]
    sec = IV.secante_demag(isos_hc, rho)
    assert abs(sec["secante_completa_Nc"] - 0.7915884025) < 1e-9
    assert abs(sec["min_adyacente_Nc"] - 0.5806145767) < 1e-9


# ---------------------------------------------------------------------------
# MAP
# ---------------------------------------------------------------------------

def test_map_focal_24K(isos_hc):
    f20 = M.fit_map_iterativo(isos_hc, T_min=10, T_max=38, H_min_Oe=20000, H_max_Oe=40000,
                              tc_mode="fijo_impreso", tc_fixed=24.0)
    f30 = M.fit_map_iterativo(isos_hc, T_min=10, T_max=38, H_min_Oe=30000, H_max_Oe=40000,
                              tc_mode="fijo_impreso", tc_fixed=24.0)
    assert abs(f20["gamma"] - 0.864444) < 1e-6
    assert abs(f30["gamma"] - 0.953072) < 1e-6
    assert abs((f30["gamma"] - f20["gamma"]) - 0.08862785) < 1e-6
    assert f20["n_below"] == 7 and f20["n_above"] == 6
    assert f30["n_below"] == 7 and f30["n_above"] == 6


def test_map_D_exp_y_pares(isos_hc):
    perfil = B.perfil_D_exp(isos_hc)
    assert len(perfil["pairs"]) == 21
    assert abs(perfil["A_pp"] - 0.4130008) < 1e-6
    d = dict(perfil["D_exp"])
    assert abs(d[22.5] - 0.0186469) < 1e-6
    assert abs(d[22.75] - 0.0700340) < 1e-6
    assert abs(d[23.0] - 0.1150653) < 1e-6


def test_map_signos_15_6(isos_hc):
    perfil = B.perfil_D_exp(isos_hc)
    pos = sum(1 for p in perfil["pairs"] if p["dg"] > 0)
    neg = sum(1 for p in perfil["pairs"] if p["dg"] < 0)
    assert (pos, neg) == (15, 6)


def test_map_identidad_transmision():
    """Δγ es la pendiente de la regresión de (ln χ⁻¹_30 − ln χ⁻¹_20) vs ln(T−Tc).

    Identidad algebraica de transmisión (§7.2): construyendo ln χ⁻¹_ventana como
    función lineal de z=ln(T−Tc) con pendiente γ_ventana, la pendiente de la
    diferencia coincide exactamente con γ_30 − γ_20 = Δγ.
    """
    T = np.array([26.0, 28.0, 30.0, 32.0, 34.0])
    Tc = 24.0
    z = np.log(T - Tc)
    gamma_20 = 0.864
    gamma_30 = 0.953
    ln_chi20 = 1.0 + gamma_20 * z
    ln_chi30 = 0.8 + gamma_30 * z
    d = ln_chi30 - ln_chi20
    slope = float(np.dot(z - z.mean(), d - d.mean()) / np.dot(z - z.mean(), z - z.mean()))
    assert abs(slope - (gamma_30 - gamma_20)) < 1e-12


def test_map_soporte_anclaje_24K(isos_hc):
    """El soporte congelado 7/6 reproduce el ajuste natural a 24 K."""
    f30 = M.fit_map_iterativo(isos_hc, T_min=10, T_max=38, H_min_Oe=30000, H_max_Oe=40000,
                              tc_mode="fijo_impreso", tc_fixed=24.0)
    assert (f30["n_below"], f30["n_above"]) == (7, 6)
