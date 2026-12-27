# -*- coding: utf-8 -*-
"""Pruebas de la subentrega V3, V4 y MAP completas (oleada 2).

Cubre la materialización faltante: tabla de isotermas y dominios (V4), los 23
controles sintéticos con amplitudes propias/por pares/globales (V3), el barrido
F1 de soporte congelado 7/6 separado del adaptativo, las tres comparaciones a
23.75 K, la situación de 24.25 K, las regresiones térmicas y los escenarios de
desmagnetización (MAP).
"""
import csv
import json
import math

import numpy as np
import pytest

from reproduccion import _isotermas as IV
from reproduccion import _bloques as B
from reproduccion import _map as M
from reproduccion._comun import INPUTS_DIR


@pytest.fixture(scope="module")
def isos_hc():
    return IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))[0]


@pytest.fixture(scope="module")
def isos_ab():
    return IV.load_isotherms(IV.ISO_CSV, cols=(4, 5, 6))[0]


@pytest.fixture(scope="module")
def rho():
    return float(json.loads(IV.RHO_JSON.read_text(encoding="utf-8"))["density"]["rho_m_g_cm3"])


@pytest.fixture(scope="module")
def v3(isos_hc):
    return B.v3_controles(isos_hc)


# ---------------------------------------------------------------------------
# V4
# ---------------------------------------------------------------------------

def test_v4_tabla_isotermas(isos_hc, isos_ab):
    filas = IV.tabla_isotermas(isos_hc, "c") + IV.tabla_isotermas(isos_ab, "ab")
    assert len(filas) == 21 + 19
    # la isoterma de 24.00072 K está presente y su |t| ~ 0.00003
    med24 = [r for r in filas if abs(r["T_K"] - 24.00072) < 1e-4]
    assert med24 and abs(med24[0]["abs_t"] - 0.00003) < 1e-5
    # la isoterma de 38.000245 K excede el filtro nominal
    med38 = [r for r in filas if abs(r["T_K"] - 38.000245) < 1e-4]
    assert med38


def test_v4_dominio_por_ventana(isos_hc):
    dom = {r["dominio"]: r for r in IV.dominio_por_ventana(isos_hc, "c")}
    assert dom["archivo_completo"]["n_isotermas"] == 21
    assert dom["filtro_nominal_10_38"]["n_isotermas"] == 14
    assert dom["ramas_7_6"]["n_isotermas"] == 13
    assert abs(dom["ramas_7_6"]["min_abs_t"] - 0.08328875) < 1e-6
    assert dom["ajuste_global_amplio"]["n_isotermas"] == 14
    assert abs(dom["archivo_completo"]["min_abs_t"] - 0.000030) < 1e-5


# ---------------------------------------------------------------------------
# MAP — barrido F1 7/6 separado del adaptativo
# ---------------------------------------------------------------------------

def test_map_f1_soporte_76(isos_hc):
    f1 = B.map_soporte_fijo_sweep(isos_hc)
    by = {(r["Tc"], r["ventana"]): r for r in f1["rows"]}
    assert (24.0, "20-40") in by and by[(24.0, "20-40")]["n_below"] == 7
    assert by[(24.0, "20-40")]["n_above"] == 6
    # todos los nodos del barrido tienen soporte 7/6
    assert all(r["n_below"] == 7 and r["n_above"] == 6 for r in f1["rows"])
    assert abs(by[(23.75, "20-40")]["gamma"] - 0.87524891) < 1e-6
    assert abs(by[(23.75, "30-40")]["gamma"] - 0.94668656) < 1e-6
    assert abs(by[(24.25, "30-40")]["gamma"] - 0.95669893) < 1e-6


def test_map_f1_separado_del_adaptativo(isos_hc):
    """F1 (7/6) y adaptativo difieren a 24.25 K (cambio de signo)."""
    comp = B.comparaciones_2375(isos_hc)
    assert comp["situacion_2425"]["adaptativo"]["soporte_20"] == "8/6"
    assert comp["situacion_2425"]["F1"]["soporte_20"] == "7/6"


def test_map_congelado_independiente_24K(isos_hc):
    """R3: la comprobación congelada independiente a 24 K está materializada.

    A 24 K el barrido exporta el anclaje natural histórico (``fit_map_iterativo``,
    criterio <1e-12 frente a ``focales_24K.csv``) y, por separado, la comprobación
    congelada independiente (``fit_map_frozen``), admisible y con la identidad
    exacta de isotermas exigida en ambas ramas (7 inferiores, 6 superiores).
    """
    f1 = B.map_soporte_fijo_sweep(isos_hc)
    por = {(r["protocolo"], r["ventana"]): r for r in f1["rows"] if r["Tc"] == 24.0}
    anclaje_20 = por[("F1_anclaje_natural", "20-40")]
    anclaje_30 = por[("F1_anclaje_natural", "30-40")]
    cong_20 = por[("F1_congelado_independiente", "20-40")]
    cong_30 = por[("F1_congelado_independiente", "30-40")]
    # anclaje histórico: reproduce focales_24K.csv (criterio <1e-12)
    assert abs(anclaje_20["gamma"] - 0.8644442330690809) < 1e-12
    assert abs(anclaje_30["gamma"] - 0.953072081811467) < 1e-12
    # congelado independiente: admisible y con las dos evaluaciones exportadas
    assert cong_20["admisible"] and cong_30["admisible"]
    assert abs(cong_20["gamma"] - 0.8644442631) < 1e-6
    assert abs(cong_30["gamma"] - 0.9530720833) < 1e-6
    # identidad exacta de isotermas en ambas ramas (7 inferiores, 6 superiores)
    for r in (anclaje_20, anclaje_30, cong_20, cong_30):
        assert r["n_below"] == 7 and r["n_above"] == 6
        assert len(r["T_below_members"]) == 7 and len(r["T_above_members"]) == 6
    # el congelado independiente conserva la MISMA identidad de miembros que el anclaje
    assert cong_20["T_below_members"] == anclaje_20["T_below_members"]
    assert cong_20["T_above_members"] == anclaje_20["T_above_members"]
    assert cong_30["T_below_members"] == anclaje_30["T_below_members"]
    assert cong_30["T_above_members"] == anclaje_30["T_above_members"]


# ---------------------------------------------------------------------------
# MAP — tres comparaciones a 23.75 K y situación 24.25 K
# ---------------------------------------------------------------------------

def test_map_tres_comparaciones_2375(isos_hc):
    """R2: cada comparación usa sus dos estimaciones de la MISMA serie.

    H = adaptativa (7/7 frente a 7/7), S = semillas (7/7 frente a 7/6) y
    F1 = congelado (7/6 frente a 7/6). Ninguna serie toma la raíz agrupada de
    otra: la ventana baja de S es su propia raíz de semillas 7/7, no la rama
    inferior adaptativa de H.
    """
    comp = B.comparaciones_2375(isos_hc)["comparaciones"]
    assert abs(comp["H_7_7_vs_7_7"]["Delta_gamma"] - 0.21641205) < 1e-5
    assert abs(comp["S_7_7_vs_7_6"]["Delta_gamma"] - 0.05700369) < 1e-5
    assert abs(comp["F1_7_6_vs_7_6"]["Delta_gamma"] - 0.07143765) < 1e-5
    # etiqueta de serie y soportes de cada comparación
    assert comp["H_7_7_vs_7_7"]["serie"] == "H"
    assert comp["S_7_7_vs_7_6"]["serie"] == "S"
    assert comp["F1_7_6_vs_7_6"]["serie"] == "F1"
    assert comp["H_7_7_vs_7_7"]["soporte_20"] == "7/7"
    assert comp["H_7_7_vs_7_7"]["soporte_30"] == "7/7"
    assert comp["S_7_7_vs_7_6"]["soporte_20"] == "7/7"
    assert comp["S_7_7_vs_7_6"]["soporte_30"] == "7/6"
    assert comp["F1_7_6_vs_7_6"]["soporte_20"] == "7/6"
    assert comp["F1_7_6_vs_7_6"]["soporte_30"] == "7/6"
    # consistencia interna: Δγ se reconstruye desde su propia serie (γ30 − γ20)
    for k in comp:
        assert abs(comp[k]["Delta_gamma"] - (comp[k]["gamma_30"] - comp[k]["gamma_20"])) < 1e-15
    # la ventana baja de H (adaptativa) y de S (semillas) son series distintas
    assert abs(comp["H_7_7_vs_7_7"]["gamma_20"] - comp["S_7_7_vs_7_6"]["gamma_20"]) < 1e-6
    assert comp["H_7_7_vs_7_7"]["gamma_20"] != comp["S_7_7_vs_7_6"]["gamma_20"]


def test_map_situacion_2425(isos_hc):
    comp = B.comparaciones_2375(isos_hc)["situacion_2425"]
    assert abs(comp["adaptativo"]["Delta_gamma"] - (-0.04622062)) < 1e-5
    assert abs(comp["F1"]["Delta_gamma"] - 0.10409853) < 1e-5
    assert comp["adaptativo"]["Delta_gamma"] < 0.0 < comp["F1"]["Delta_gamma"]


def test_map_multiplicidad_2375_grupos(isos_hc):
    """La ventana alta a 23.75 K tiene dos raíces admisibles con soportes 7/6 y 7/7.

    R2: ``_agrupar_raices`` devuelve una lista (no un diccionario indexado por la
    cadena de conteos), de modo que grupos distintos con igual cardinalidad no se
    sobrescriban; cada grupo conserva ``grupo_id`` (identidad completa de miembros).
    """
    comp = B.comparaciones_2375(isos_hc)
    grupos = comp["grupos_30_40"]
    gmap = {g["soporte"]: g for g in grupos}
    assert set(gmap.keys()) == {"7/6", "7/7"}
    assert abs(gmap["7/6"]["gamma"] - 0.94668655) < 1e-6
    assert abs(gmap["7/7"]["gamma"] - 1.10609509) < 1e-6
    # identidad completa de miembros preservada en grupo_id hasta la exportación
    assert all(g["grupo_id"] for g in grupos)


# ---------------------------------------------------------------------------
# MAP — regresiones térmicas y detalle por isoterma (figura 2)
# ---------------------------------------------------------------------------

def test_map_regresion_termica(isos_hc):
    det20 = B.map_isotherm_detail(isos_hc, 24.0, 20000.0, 0.290389, 0.864444)
    det30 = B.map_isotherm_detail(isos_hc, 24.0, 30000.0, 0.293299, 0.953072)
    reg20 = det20["regresion_termica"]
    reg30 = det30["regresion_termica"]
    assert (reg20["n_below"], reg20["n_above"]) == (7, 6)
    # la pendiente de la regresión térmica de χ⁻¹ recupera γ del punto fijo
    assert abs(reg20["gamma"] - 0.864444) < 1e-4
    assert abs(reg30["gamma"] - 0.953072) < 1e-4
    assert reg20["r2_chi"] > 0.999


def test_map_intercepto_isoterma_24_excluida(isos_hc):
    """La isoterma de 24.00072 K queda excluida de ambas ramas (soporte 7/6)."""
    det = B.map_isotherm_detail(isos_hc, 24.0, 20000.0, 0.290389, 0.864444)
    fila24 = [r for r in det["rows"] if abs(r["T_K"] - 24.00072) < 1e-4]
    assert fila24 and fila24[0]["rama"] is None


# ---------------------------------------------------------------------------
# MAP — desmagnetización (escenarios N y ventanas térmicas)
# ---------------------------------------------------------------------------

def test_map_desmagnetizacion(isos_hc, isos_ab, rho):
    dem = B.map_desmagnetizacion(isos_hc, isos_ab, rho)
    rows = dem["rows"]
    # H||c con N=0,0.1,0.2,1/3,0.5,0.7 y H||ab con N=0,0.1,0.2,1/3
    ns_c = {r["N"] for r in rows if r["orientacion"] == "H||c"}
    ns_ab = {r["N"] for r in rows if r["orientacion"] == "H||ab"}
    assert ns_c == {0.0, 0.1, 0.2, 1.0 / 3.0, 0.5, 0.7}
    assert ns_ab == {0.0, 0.1, 0.2, 1.0 / 3.0}
    # N=1/3 amplia: Δγ ≈ 0.07222
    n13 = [r for r in rows if r["orientacion"] == "H||c" and r["ventana_T"] == "10-38"
           and abs(r["N"] - 1.0 / 3.0) < 1e-9]
    dg13 = next(r for r in n13 if r["ventana_H"] == "30-40")["gamma"] - \
           next(r for r in n13 if r["ventana_H"] == "20-40")["gamma"]
    assert abs(dg13 - 0.07222357) < 1e-5
    # N=0.7 estrecha: Δγ ≈ 0.022768 (< 0.03)
    n07 = [r for r in rows if r["orientacion"] == "H||c" and r["ventana_T"] == "15.5-32.5"
           and abs(r["N"] - 0.7) < 1e-9]
    dg07 = next(r for r in n07 if r["ventana_H"] == "30-40")["gamma"] - \
           next(r for r in n07 if r["ventana_H"] == "20-40")["gamma"]
    assert abs(dg07 - 0.02276816) < 1e-5
    assert dg07 < 0.03


# ---------------------------------------------------------------------------
# V3 — 23 controles, amplitudes y contraste con cond03_1_sintetico.csv
# ---------------------------------------------------------------------------

def test_v3_23_escenarios(v3):
    assert v3["n_escenarios"] == 23


def test_v3_contraste_cond03_1(v3):
    ref = {}
    with (INPUTS_DIR / "cond03_1_sintetico.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[(r["escenario"], r["verdad"], r["grilla"], r["variante"])] = (
                int(r["n_pares"]), float(r["A_pp"]), r["sign_change"] == "True")
    assert len(ref) == 23
    for e in v3["escenarios"]:
        key = (e["escenario"], e["verdad"], e["grilla"], e["variante"])
        assert key in ref
        n_ref, a_ref, s_ref = ref[key]
        assert e["n_pares"] == n_ref, key
        assert abs(e["A_pp"] - a_ref) < 1e-6, key
        assert e["sign_change"] == s_ref, key


def test_v3_amplitudes_s2a(v3):
    for a in v3["amplitudes"]:
        if (a["escenario"], a["verdad"], a["variante"]) == ("S2a", "V-A", "kappa_0.02"):
            assert abs(a["A_pp_propio"] - 0.52011623) < 1e-6
            assert abs(a["A_pp_exp_pair"] - 0.28303929) < 1e-6
            assert a["n_pair"] == 16
            break
    else:
        raise AssertionError("no se encontró S2a/V-A kappa_0.02")


def test_v3_experimento_supera_global(v3):
    for a in v3["amplitudes"]:
        assert a["A_pp_ctrl_global"] is not None
        assert a["A_pp_ctrl_global"] < v3["A_pp_global"] - 1e-9


def test_v3_recuperacion_S0(v3):
    for r in v3["recuperacion_S0"]:
        assert r["converged"]
        assert abs(r["dbeta"]) < 5e-4
        assert abs(r["dgamma"]) < 5e-4


def test_v3_perfil_D_exp_componentes(v3):
    filas = v3["perfil_D_exp_rows"]
    assert len(filas) == 21
    d = {r["Tc"]: r for r in filas}
    assert abs(d[22.5]["D_exp"] - 0.01864693) < 1e-6
    assert abs(d[22.75]["D_exp"] - 0.07003397) < 1e-6
    assert abs(d[23.0]["D_exp"] - 0.11506533) < 1e-6
    # componentes y soportes presentes en cada nodo
    assert all(r["gamma_20"] is not None and r["gamma_30"] is not None for r in filas)


# ---------------------------------------------------------------------------
# Subentrega correctiva — puntos 2 (MAP) y 3 (V3/V4)
# ---------------------------------------------------------------------------

def test_map_dv27_por_raiz(isos_hc):
    """D-v2.7 se aplica a cada raíz: a 23.75 K (30-40) las 7 raíces convergentes son admisibles."""
    rows = B.map_semillas_raices(isos_hc, tc_grid=[23.75])["rows"]
    conv = [r for r in rows if r["ventana"] == "30-40" and r["converged"]]
    assert len(conv) == 7
    assert all(r["admisible"] for r in conv)


def test_map_agrupacion_miembros_distancia(isos_hc):
    """Agrupación por identidad de miembros + distancia ≤ 1e-3 selecciona 2 raíces a 23.75 K."""
    rows = B.map_semillas_raices(isos_hc, tc_grid=[23.75])["rows"]
    grupos = B.agrupar_raices_por_soporte([r for r in rows if r["ventana"] == "30-40"])
    assert len(grupos) == 2
    gmap = {g["soporte"]: g for g in grupos}
    assert abs(gmap["7/6"]["gamma"] - 0.94668655) < 1e-6
    assert abs(gmap["7/7"]["gamma"] - 1.10609509) < 1e-6
    # primera semilla admisible (no se ordena por tamaño del desplazamiento)
    assert gmap["7/6"]["primera_semilla"] == "S1_heisenberg3d_motor"
    assert gmap["7/7"]["primera_semilla"] == "S4_tricritico_mf"
    # identidad de miembros: rama inferior compartida, rama superior distinta
    assert gmap["7/6"]["T_below_members"] == gmap["7/7"]["T_below_members"]
    assert gmap["7/6"]["T_above_members"] != gmap["7/7"]["T_above_members"]


def test_map_agrupacion_dos_raices_mismos_miembros():
    """R2.1 (negativa): dos raíces suficientemente separadas en γ con miembros
    térmicos idénticos producen dos grupos con identificadores distintos.

    La antigua construcción de ``grupo_id`` dependía sólo del soporte y de las
    temperaturas de los miembros, por lo que dos grupos con idénticos miembros
    colisionaban en un único identificador. La reparación incorpora la identidad
    del agrupamiento numérico (``cluster_id``) al identificador.
    """
    members_b = [10.00137, 12.00216, 14.00023, 16.00052, 18.0008, 20.0018, 22.00107]
    members_a = [26.000815, 28.000275, 30.00016, 32.00014, 34.00022, 36.000475]
    rows = [
        {"converged": True, "admisible": True, "semilla": "S1",
         "beta": 0.300, "gamma": 0.900, "n_below": 7, "n_above": 6,
         "T_below_members": members_b, "T_above_members": members_a},
        {"converged": True, "admisible": True, "semilla": "S2",
         "beta": 0.300, "gamma": 1.100, "n_below": 7, "n_above": 6,
         "T_below_members": members_b, "T_above_members": members_a},
    ]
    grupos = B.agrupar_raices_por_soporte(rows)
    assert len(grupos) == 2
    ids = {g["grupo_id"] for g in grupos}
    assert len(ids) == 2, "dos grupos con miembros idénticos deben distinguirse"
    # ambos comparten el soporte y los miembros, pero con cluster_id distinto
    assert {g["soporte"] for g in grupos} == {"7/6"}
    assert {g["cluster_id"] for g in grupos} == {0, 1}
    assert all(g["T_below_members"] == members_b for g in grupos)
    assert all(g["T_above_members"] == members_a for g in grupos)


def test_map_agrupacion_complete_linkage():
    """R2.1: la agrupación es de tipo completo (proximidad respecto de todos
    los integrantes), no single-linkage.

    Con eps=1e-2, A(γ=1.000), B(γ=1.006), C(γ=1.012): A–B distan 0.006 ≤ eps y
    B–C distan 0.006 ≤ eps, pero A–C distan 0.012 > eps. Bajo single-linkage
    A–B–C formarían una única cadena; bajo agrupación completa A y B quedan en
    un grupo y C en otro (C no dista ≤ eps de A).
    """
    members_b = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
    members_a = [26.0, 28.0, 30.0, 32.0, 34.0, 36.0]
    def raiz(sid, g):
        return {"converged": True, "admisible": True, "semilla": sid,
                "beta": 0.300, "gamma": g, "n_below": 7, "n_above": 6,
                "T_below_members": members_b, "T_above_members": members_a}
    rows = [raiz("S1", 1.000), raiz("S2", 1.006), raiz("S3", 1.012)]
    grupos = B.agrupar_raices_por_soporte(rows, eps=1e-2)
    # A y B agrupados (distan 0.006 ≤ eps); C aislado (dista 0.012 de A)
    assert len(grupos) == 2
    tamanos = sorted(g["n_semillas"] for g in grupos)
    assert tamanos == [1, 2]
    c_aislado = next(g for g in grupos if g["n_semillas"] == 1)
    assert abs(c_aislado["gamma"] - 1.012) < 1e-12
    assert c_aislado["semillas"] == ["S3"]
    # identificadores distintos entre los dos grupos
    assert len({g["grupo_id"] for g in grupos}) == 2


def test_map_miembros_exportados(isos_hc):
    """La membresía efectiva (IDs primarios) se exporta por raíz y ventana."""
    rows = B.run_sweep(isos_hc, [24.0])
    for r in rows:
        assert len(r["T_below_members"]) == r["n_below"]
        assert len(r["T_above_members"]) == r["n_above"]
        assert r["n_below"] == 7 and r["n_above"] == 6


def test_map_f2_exclusion(isos_hc):
    """F2 (exclusión dinámica) reduce el rango de Δγ respecto de A_pp=0.413001."""
    f2 = B.map_f2_exclusion(isos_hc)["resultado"]
    assert f2["dt_min_1.0"]["n_admisibles"] == 18
    assert abs(f2["dt_min_1.0"]["rango_dg"] - 0.21386055707352647) < 1e-9
    assert abs(f2["dt_min_1.5"]["rango_dg"] - 0.0952762858042231) < 1e-9
    assert f2["dt_min_1.5"]["rango_dg"] < f2["dt_min_1.0"]["rango_dg"] < 0.413001


def test_map_libre_kf(isos_hc, isos_ab, rho):
    """Kouvel–Fisher derivado reproduce la referencia (spot check H||c 10-38 N=0 20-40)."""
    rows = B.map_libre_kf(isos_hc, isos_ab, rho)["rows"]
    f = next(r for r in rows if r["orientacion"] == "H||c" and r["ventana_T"] == "10-38"
             and abs(r["N"]) < 1e-12 and r["ventana_H"] == "20-40")
    assert abs(f["libre_Tc"] - 22.45626611044625) < 1e-9
    assert abs(f["kf_gamma"] - 0.935682251419468) < 1e-6
    assert abs(f["kf_Tc"] - 22.058260931734353) < 1e-9


def test_map_transmision_real(isos_hc):
    """Identidad de transmisión (§7.2) sobre la rama superior compartida a 24 K.

    La pendiente de la regresión de (ln χ⁻¹₃₀ − ln χ⁻¹₂₀) vs ln(T−Tc) coincide
    con Δγ = γ₃₀−γ₂₀ sobre los miembros superiores comunes.
    """
    det20 = B.map_isotherm_detail(isos_hc, 24.0, 20000.0, 0.290389, 0.864444)
    det30 = B.map_isotherm_detail(isos_hc, 24.0, 30000.0, 0.293299, 0.953072)
    up20 = {r["T_K"]: r["chi0_inv"] for r in det20["rows"] if r["rama"] == "superior"}
    up30 = {r["T_K"]: r["chi0_inv"] for r in det30["rows"] if r["rama"] == "superior"}
    common = sorted(set(up20) & set(up30))
    assert len(common) == 6
    z = np.log(np.array(common) - 24.0)
    d = np.log(np.array([up30[t] for t in common])) - np.log(np.array([up20[t] for t in common]))
    slope = float(np.dot(z - z.mean(), d - d.mean()) / np.dot(z - z.mean(), z - z.mean()))
    assert abs(slope - (0.953072 - 0.864444)) < 1e-5


def test_v4_secante_trazabilidad(isos_hc):
    """La cota secante se traza a las filas primarias L4161-4165 (H||c, T≈10 K)."""
    sec = IV.secante_demag(isos_hc, float(json.loads(IV.RHO_JSON.read_text(encoding="utf-8"))
                                          ["density"]["rho_m_g_cm3"]))
    assert [p["linea"] for p in sec["puntos_usados"]] == [4161, 4162, 4163, 4164, 4165]
    assert abs(sec["puntos_usados"][0]["M_emu_g"] - 6.35497) < 1e-6
    assert abs(sec["secante_completa_Nc"] - 0.7915884025) < 1e-9


def test_v3_distribucion_tamanos(v3):
    """La distribución completa de tamaños de soporte cubre {8,10,12,13,15,16,18}."""
    dist = v3["distribucion_tamanos"]
    assert {8, 10, 12, 13, 15, 16, 18} <= set(dist.keys())
    assert len(dist[12]) == 14
