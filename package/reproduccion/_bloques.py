# -*- coding: utf-8 -*-
"""Barrido MAP (D_exp), V3 (controles sintéticos), V5 (predicción) y V6 (perfiles).

Reimplementación autónoma y determinista de los bloques restantes a partir de
los motores congelados (`diagnostico_grilla_semillas.py`, `perfil_an_core.py`,
`perfil_objetivo_tc.py`). Ninguna cifra se escribe a mano.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from ._comun import (
    _ols, _empirical_second_diff_noise, _empirical_second_diff_noise_detailed,
    canonicalize_isotherms,
    solve_arrott_noakes_point, solve_an_vec, an_calibration, compute_internal_field_cgs,
)
from ._map import (
    fit_map_iterativo, fit_map_frozen, evaluate_admissibility,
    _solve_map_fixed_point_root, fit_kf_from_map, soporte_members, member_signature,
    BETA0, GAMMA0,
)

T_MIN, T_MAX, H_MAX = 10.0, 38.0, 40000.0
WINDOWS = [("20-40", 20000.0), ("30-40", 30000.0)]
T_WINDOWS_DEMAG = [("10-38", 10.0, 38.0), ("15.5-32.5", 15.5, 32.5)]
N_BASE_DEMAG = [0.0, 0.1, 0.2, 1.0 / 3.0]
N_LAMINAR = [0.5, 0.7]
EPS_RAIZ = 1e-3
SEMILLAS_HYBR = [
    ("S1_heisenberg3d_motor", 0.3650, 1.3860),
    ("S2_ising3d", 0.3265, 1.2372),
    ("S3_xy3d", 0.3485, 1.3177),
    ("S4_tricritico_mf", 0.2500, 1.0000),
    ("S5_campo_medio", 0.5000, 1.0000),
    ("S6_ising2d", 0.1250, 1.7500),
    ("S7_euin2p2_kf", 0.2570, 0.8640),
    ("S8_cuadrante_bajo", 0.1500, 0.6000),
    ("S9_cuadrante_alto", 0.4500, 1.6000),
]
SEMILLAS_S1 = [202612061, 202612062, 202612063, 202612064, 202612065]
TRUTHS = {
    "V-A": {"beta": 0.257, "gamma": 0.864, "Tc": 24.0, "delta": 1.0 + 0.864 / 0.257},
    "V-B": {"beta": 0.250, "gamma": 1.000, "Tc": 24.0, "delta": 5.0},
    "V-C": {"beta": 0.257, "gamma": 0.864, "Tc": 23.0, "delta": 1.0 + 0.864 / 0.257},
}


# ---------------------------------------------------------------------------
# Barrido MAP (D_exp, pares, 23.75 K)
# ---------------------------------------------------------------------------

def fit_fijo(isos, tc, hmin, N_demag=0.0, rho=None):
    return fit_map_iterativo(
        isos, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin, H_max_Oe=H_MAX,
        tc_mode="fijo_impreso", tc_fixed=float(tc), N_demag=N_demag, rho_g_cm3=rho,
    )


def run_sweep(isos, tc_grid, N_demag=0.0, rho=None) -> List[Dict[str, Any]]:
    """Barrido de Tc impuesto, dos ventanas de campo."""
    rows = []
    for tc in tc_grid:
        for wname, hmin in WINDOWS:
            res = fit_fijo(isos, tc, hmin, N_demag, rho)
            adm, reasons = evaluate_admissibility(res)
            mem = soporte_members(res)
            rows.append({
                "Tc": float(tc), "ventana": wname,
                "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                "r2_map_mediana": float(res["r2_map_mediana"]),
                "converged": bool(res["converged"]), "admisible": bool(adm),
                "motivos": reasons,
                "T_below_members": mem["T_below_members"],
                "T_above_members": mem["T_above_members"],
            })
    return rows


def pairs_from_rows(rows):
    by_tc = {}
    for r in rows:
        by_tc.setdefault(r["Tc"], {})[r["ventana"]] = r
    pairs = []
    for tc in sorted(by_tc):
        a = by_tc[tc].get("20-40")
        b = by_tc[tc].get("30-40")
        if a and b and a["admisible"] and b["admisible"]:
            pairs.append({
                "Tc": tc,
                "dg": b["gamma"] - a["gamma"],
                "gamma_20": a["gamma"], "gamma_30": b["gamma"],
                "nb": a["n_below"], "na": a["n_above"],
            })
    return pairs


def perfil_D_exp(isos, tc_grid=None, N_demag=0.0, rho=None) -> Dict[str, Any]:
    """Perfil experimental D_exp(Tc) = gamma_30-40 - gamma_20-40."""
    if tc_grid is None:
        tc_grid = [20.0 + 0.25 * k for k in range(21)]  # 20.00..25.00
    rows = run_sweep(isos, tc_grid, N_demag, rho)
    pairs = pairs_from_rows(rows)
    dgs = [p["dg"] for p in pairs]
    A_pp = float(max(dgs) - min(dgs)) if dgs else None
    return {
        "rows": rows, "pairs": pairs,
        "D_exp": [(p["Tc"], p["dg"]) for p in pairs],
        "A_pp": A_pp,
        "n_nodos": len(pairs),
    }


def multiplicidad_2375(isos, tc=23.75):
    """Soluciones múltiples a 23.75 K en la ventana 30-40 kOe (9 semillas)."""
    per_seed = []
    for wname, hmin in WINDOWS:
        filtered = _build_filtered(isos, hmin, H_MAX)
        for sid, b0, g0 in SEMILLAS_HYBR:
            res = _solve_map_fixed_point_root(filtered, [(float(b0), float(g0))],
                                              "fijo_impreso", tc, tc, 1e-4)
            if res is None:
                per_seed.append({"ventana": wname, "semilla": sid, "converged": False,
                                 "beta": None, "gamma": None, "n_below": None, "n_above": None})
                continue
            per_seed.append({"ventana": wname, "semilla": sid, "converged": True,
                             "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                             "n_below": int(res.get("n_below", 0)),
                             "n_above": int(res.get("n_above", 0)),
                             "residual_fp": float(res.get("residual_fp", float("nan")))})
    return per_seed


def _build_filtered(isos, H_min, H_max, N_demag=0.0, rho=None):
    canon = canonicalize_isotherms(isos)
    sub = [iso for iso in canon if T_MIN - 1e-9 <= iso["T_K"] <= T_MAX + 1e-9]
    out = []
    for iso in sub:
        H = iso["H_Oe"]
        M = iso["M"]
        hi = compute_internal_field_cgs(H, M, N_demag, rho)
        mask = (hi >= H_min - 1e-9) & (hi <= H_max + 1e-9) & (hi > 0.0) & (M > 0.0)
        if int(np.sum(mask)) < 3:
            continue
        out.append((iso["T_K"], hi[mask], M[mask]))
    return out


# ---------------------------------------------------------------------------
# Detalle por isoterma del operador MAP (figura 2) y barridos F1 / semillas
# ---------------------------------------------------------------------------

def map_isotherm_detail(isos, tc, hmin, beta, gamma, N_demag=0.0, rho=None,
                        H_max=H_MAX, T_min=T_MIN, T_max=T_MAX):
    """Ajuste MAP por isoterma: intercepto a_j, pendiente b_j, R², rama, Ms y χ₀⁻¹.

    Reutiliza exactamente la misma transformación y filtrado que
    `fit_map_iterativo` (filtro sobre campo interno por defecto). Devuelve la
    tabla de isotermas y las regresiones térmicas de ambas ramas.
    """
    filtered = _build_filtered(isos, hmin, H_max, N_demag, rho)
    rows = []
    for t_k, h_int, m_ok in filtered:
        ratio = h_int / m_ok
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x = np.power(ratio, 1.0 / gamma)
            y = np.power(m_ok, 1.0 / beta)
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            continue
        fit = _ols(x, y)
        if not (math.isfinite(fit["slope"]) and math.isfinite(fit["intercept"])):
            continue
        a_j, b_j = float(fit["intercept"]), float(fit["slope"])
        r2_j = float(fit["r2"])
        rama = None
        ms = chi0_inv = None
        if t_k < tc - 1e-9 and a_j > 0.0:
            rama = "inferior"
            ms = float(a_j ** beta)
        elif t_k > tc + 1e-9 and a_j < 0.0 and b_j > 0.0:
            rama = "superior"
            chi0_inv = float((-a_j / b_j) ** gamma)
        rows.append({
            "T_K": float(t_k), "ventana_H": f"{int(hmin // 1000)}-{int(H_max // 1000)}",
            "a": a_j, "b": b_j, "r2": r2_j, "n": int(fit["n"]),
            "rama": rama, "Ms": ms, "chi0_inv": chi0_inv,
            "x_extrapolado": float(-a_j / b_j) if b_j != 0.0 and a_j < 0.0 else None,
        })

    T_b = np.array([r["T_K"] for r in rows if r["rama"] == "inferior"], dtype=np.float64)
    Ms = np.array([r["Ms"] for r in rows if r["rama"] == "inferior"], dtype=np.float64)
    T_a = np.array([r["T_K"] for r in rows if r["rama"] == "superior"], dtype=np.float64)
    chi = np.array([r["chi0_inv"] for r in rows if r["rama"] == "superior"], dtype=np.float64)

    reg = {"beta": None, "gamma": None, "r2_ms": None, "r2_chi": None,
           "n_below": int(len(T_b)), "n_above": int(len(T_a)),
           "c_menos": None, "c_mas": None}
    if len(T_b) >= 2 and np.all(Ms > 0.0) and np.all(tc - T_b > 0.0):
        fb = _ols(np.log(tc - T_b), np.log(Ms))
        reg["beta"] = float(fb["slope"])
        reg["c_menos"] = float(fb["intercept"])
        reg["r2_ms"] = float(fb["r2"])
    if len(T_a) >= 2 and np.all(chi > 0.0) and np.all(T_a - tc > 0.0):
        fg = _ols(np.log(T_a - tc), np.log(chi))
        reg["gamma"] = float(fg["slope"])
        reg["c_mas"] = float(fg["intercept"])
        reg["r2_chi"] = float(fg["r2"])
    return {"rows": rows, "regresion_termica": reg}


def map_soporte_fijo_sweep(isos, tc_grid=None, N_demag=0.0, rho=None) -> Dict[str, Any]:
    """Serie F1 — barrido de Tc con soporte congelado 7/6 (separado del adaptativo).

    Restituye el procedimiento histórico de ``diagnostico_grilla_semillas.py``
    (run_cond_03_1b): en Tc = 24.00 K el soporte congelado coincide con el soporte
    natural, por lo que se usa el ajuste natural (``fit_map_iterativo``) como
    **anclaje histórico** (criterio <1e-12 frente a ``focales_24K.csv``). Además,
    en Tc = 24.00 K se materializa la **comprobación congelada independiente**
    (``fit_map_frozen``) como verificación adicional, sin exigirle el criterio
    1e-12 del anclaje. En el resto de nodos se usa el congelado independiente
    (protocolo ``F1``).
    """
    if tc_grid is None:
        tc_grid = [23.0 + 0.25 * k for k in range(9)]  # 23.00..25.00
    lower_nominals = [10, 12, 14, 16, 18, 20, 22]
    upper_nominals = [26, 28, 30, 32, 34, 36]
    rows: List[Dict[str, Any]] = []

    def _row(protocolo, tc, wname, res):
        adm, motivos = evaluate_admissibility(res)
        mem = soporte_members(res)
        return {
            "protocolo": protocolo, "Tc": float(tc), "ventana": wname,
            "beta": float(res["beta"]), "gamma": float(res["gamma"]),
            "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
            "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
            "converged": bool(res["converged"]), "admisible": bool(adm),
            "motivos": motivos,
            "T_below_members": mem["T_below_members"],
            "T_above_members": mem["T_above_members"],
        }

    for tc in tc_grid:
        for wname, hmin in WINDOWS:
            if abs(tc - 24.0) < 1e-9:
                # anclaje natural histórico (fit_map_iterativo, criterio <1e-12)
                res_nat = fit_map_iterativo(
                    isos, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin, H_max_Oe=H_MAX,
                    tc_mode="fijo_impreso", tc_fixed=float(tc), N_demag=N_demag, rho_g_cm3=rho)
                rows.append(_row("F1_anclaje_natural", tc, wname, res_nat))
                # comprobación congelada independiente a 24 K (fit_map_frozen)
                res_fr = fit_map_frozen(isos, lower_nominals, upper_nominals,
                                         T_min=T_MIN, T_max=T_MAX, H_min=hmin, H_max=H_MAX,
                                         tc=float(tc), beta0=BETA0, gamma0=GAMMA0,
                                         max_iter=100, tol=1e-4)
                rows.append(_row("F1_congelado_independiente", tc, wname, res_fr))
            else:
                res = fit_map_frozen(isos, lower_nominals, upper_nominals,
                                     T_min=T_MIN, T_max=T_MAX, H_min=hmin, H_max=H_MAX,
                                     tc=float(tc), beta0=BETA0, gamma0=GAMMA0,
                                     max_iter=100, tol=1e-4)
                rows.append(_row("F1", tc, wname, res))
    return {"rows": rows, "lower_nominals": lower_nominals, "upper_nominals": upper_nominals}


def map_semillas_raices(isos, tc_grid=None, N_demag=0.0, rho=None) -> Dict[str, Any]:
    """Serie S — raíces hybr de las 9 semillas por nodo y ventana.

    Aplica D-v2.7 a cada raíz (admisible/motivos) y exporta la membresía efectiva
    de ambas ramas (identificadores primarios de isoterma).
    """
    if tc_grid is None:
        tc_grid = [20.0 + 0.25 * k for k in range(21)]  # 20.00..25.00
    rows: List[Dict[str, Any]] = []
    for tc in tc_grid:
        for wname, hmin in WINDOWS:
            filtered = _build_filtered(isos, hmin, H_MAX, N_demag, rho)
            for sid, b0, g0 in SEMILLAS_HYBR:
                res = _solve_map_fixed_point_root(filtered, [(float(b0), float(g0))],
                                                  "fijo_impreso", float(tc), float(tc), 1e-4)
                if res is None:
                    rows.append({"Tc": float(tc), "ventana": wname, "semilla": sid,
                                 "converged": False, "beta": None, "gamma": None,
                                 "n_below": None, "n_above": None, "residual_fp": None,
                                 "soporte": None, "admisible": False, "motivos": [],
                                 "T_below_members": [], "T_above_members": []})
                    continue
                # P2: convergencia estricta del par efectivamente devuelto
                spec = dict(res)
                spec["estimador"] = "MAP_iterativo"
                spec["T_min"] = float(T_MIN)
                spec["T_max"] = float(T_MAX)
                resid = res.get("residual_fp")
                spec["residual_fp"] = float(resid) if resid is not None else None
                spec["converged"] = bool(resid is not None and resid <= 1e-4)
                adm, motivos = evaluate_admissibility(spec)
                mem = soporte_members(res)
                sop = f"{int(res['n_below'])}/{int(res['n_above'])}"
                rows.append({"Tc": float(tc), "ventana": wname, "semilla": sid,
                             "converged": bool(spec["converged"]),
                             "beta": float(res["beta"]),
                             "gamma": float(res["gamma"]),
                             "n_below": int(res.get("n_below", 0)),
                             "n_above": int(res.get("n_above", 0)),
                             "residual_fp": spec["residual_fp"],
                             "soporte": sop, "admisible": bool(adm), "motivos": motivos,
                             "T_below_members": mem["T_below_members"],
                             "T_above_members": mem["T_above_members"]})
    return {"rows": rows, "semillas": [s[0] for s in SEMILLAS_HYBR]}


def agrupar_raices_por_soporte(rows: List[Dict[str, Any]], eps: float = EPS_RAIZ) -> List[Dict[str, Any]]:
    """Agrupa raíces convergentes y admisibles (D-v2.7) en dos niveles.

    Nivel 1: identidad exacta de miembros de ambas ramas (firma por temperatura
    mediana). Nivel 2: dentro de cada identidad, agrupación por distancia infinita
    ‖(Δβ, Δγ)‖∞ ≤ eps (agrupación **completa**: una raíz se une a un grupo sólo si
    está a distancia ≤ eps de *todos* sus integrantes, en orden de semilla). El
    representante es la primera semilla admisible del grupo (no se ordena por
    tamaño del desplazamiento).

    ``grupo_id`` incorpora la identidad del agrupamiento numérico dentro del
    soporte (``cluster_id``), de modo que dos raíces suficientemente separadas en
    (β, γ) con miembros térmicos idénticos producen identificadores distintos.
    """
    por_miembros: Dict[Any, List[Dict[str, Any]]] = {}
    for r in rows:
        if not (r.get("converged") and r.get("admisible")):
            continue
        sig = member_signature(r)
        por_miembros.setdefault(sig, []).append(r)

    def _orden(sig):
        b, a = sig
        return (len(b), b, len(a), a)

    grupos: List[Dict[str, Any]] = []
    for sig in sorted(por_miembros.keys(), key=_orden):
        rs = por_miembros[sig]
        clusters: List[List[Dict[str, Any]]] = []
        for r in rs:  # orden de semilla preservado
            for cl in clusters:
                if all(max(abs(r["beta"] - c["beta"]), abs(r["gamma"] - c["gamma"])) <= eps
                       for c in cl):
                    cl.append(r)
                    break
            else:
                clusters.append([r])
        for cluster_id, cl in enumerate(clusters):
            rep = cl[0]
            below = ",".join(f"{t:.9g}" for t in rep["T_below_members"])
            above = ",".join(f"{t:.9g}" for t in rep["T_above_members"])
            grupo_id = f"{int(rep['n_below'])}/{int(rep['n_above'])}|{below}|{above}|c{cluster_id}"
            grupos.append({
                "grupo_id": grupo_id,
                "cluster_id": int(cluster_id),
                "n_below": int(rep["n_below"]), "n_above": int(rep["n_above"]),
                "soporte": f"{int(rep['n_below'])}/{int(rep['n_above'])}",
                "T_below_members": rep["T_below_members"],
                "T_above_members": rep["T_above_members"],
                "beta": float(rep["beta"]), "gamma": float(rep["gamma"]),
                "primera_semilla": rep["semilla"], "n_semillas": int(len(cl)),
                "semillas": [c["semilla"] for c in cl],
            })
    return grupos


def _agrupar_raices(rows: List[Dict[str, Any]], ventana: str) -> List[Dict[str, Any]]:
    """Lista de raíces agrupadas por identidad de miembros + distancia ≤ 1e-3.

    Devuelve la lista completa (no un diccionario indexado por la cadena de
    conteos del soporte), de modo que grupos distintos con igual cardinalidad
    no se sobrescriban: cada grupo conserva ``grupo_id`` (identidad completa de
    miembros de ambas ramas) hasta la exportación final.
    """
    sel = [r for r in rows if r["ventana"] == ventana]
    return agrupar_raices_por_soporte(sel)


def comparaciones_2375(isos, N_demag=0.0, rho=None) -> Dict[str, Any]:
    """Tres comparaciones a 23.75 K y situación de 24.25 K (§7.5).

    Cada comparación se construye con sus dos estimaciones de **la misma serie**:

    - **H**: serie adaptativa (``fit_fijo``) en ambas ventanas (7/7 frente a 7/7);
    - **S**: serie de semillas (``map_semillas_raices``) en ambas ventanas, con la
      raíz 7/7 de la ventana baja y la raíz 7/6 de la ventana alta;
    - **F1**: soporte congelado 7/6 en ambas ventanas.

    Ninguna serie toma la raíz agrupada de otra.
    """
    tc = 23.75
    # adaptativo (Serie H) en ambas ventanas
    h20 = fit_fijo(isos, tc, 20000.0, N_demag, rho)
    h30 = fit_fijo(isos, tc, 30000.0, N_demag, rho)
    g20_adapt = float(h20["gamma"])
    g30_adapt = float(h30["gamma"])
    # semillas (Serie S) en AMBAS ventanas
    semillas_rows = map_semillas_raices(isos, tc_grid=[tc], N_demag=N_demag, rho=rho)["rows"]
    grupos20 = _agrupar_raices(semillas_rows, "20-40")
    grupos30 = _agrupar_raices(semillas_rows, "30-40")
    # F1 congelado
    f1 = map_soporte_fijo_sweep(isos, tc_grid=[tc], N_demag=N_demag, rho=rho)["rows"]
    f1_20 = next(r for r in f1 if r["ventana"] == "20-40" and r["protocolo"] == "F1")
    f1_30 = next(r for r in f1 if r["ventana"] == "30-40" and r["protocolo"] == "F1")

    def _por_soporte(grupos, soporte):
        return next((g for g in grupos if g["soporte"] == soporte), None)

    comparaciones = {}
    # H: adaptativo 7/7 frente a 7/7 (ambos de la serie H)
    comparaciones["H_7_7_vs_7_7"] = {"gamma_20": g20_adapt, "gamma_30": g30_adapt,
                                     "Delta_gamma": float(g30_adapt - g20_adapt),
                                     "soporte_20": f"{h20['n_below']}/{h20['n_above']}",
                                     "soporte_30": f"{h30['n_below']}/{h30['n_above']}",
                                     "serie": "H"}
    # S: semillas 7/7 (ventana baja) frente a 7/6 (ventana alta) — ambos de la serie S
    g20_77s = _por_soporte(grupos20, "7/7")
    g30_76s = _por_soporte(grupos30, "7/6")
    if g20_77s is not None and g30_76s is not None:
        comparaciones["S_7_7_vs_7_6"] = {
            "gamma_20": float(g20_77s["gamma"]), "gamma_30": float(g30_76s["gamma"]),
            "Delta_gamma": float(g30_76s["gamma"] - g20_77s["gamma"]),
            "soporte_20": "7/7", "soporte_30": "7/6", "serie": "S",
            "grupo_id_20": g20_77s["grupo_id"], "grupo_id_30": g30_76s["grupo_id"]}
    # F1: 7/6 frente a 7/6
    comparaciones["F1_7_6_vs_7_6"] = {"gamma_20": float(f1_20["gamma"]),
                                      "gamma_30": float(f1_30["gamma"]),
                                      "Delta_gamma": float(f1_30["gamma"] - f1_20["gamma"]),
                                      "soporte_20": f"{f1_20['n_below']}/{f1_20['n_above']}",
                                      "soporte_30": f"{f1_30['n_below']}/{f1_30['n_above']}",
                                      "serie": "F1"}

    # 24.25 K: adaptativo (8/6) y F1
    tc25 = 24.25
    a20 = fit_fijo(isos, tc25, 20000.0, N_demag, rho)
    a30 = fit_fijo(isos, tc25, 30000.0, N_demag, rho)
    f1_25 = map_soporte_fijo_sweep(isos, tc_grid=[tc25], N_demag=N_demag, rho=rho)["rows"]
    f1_25_20 = next(r for r in f1_25 if r["ventana"] == "20-40" and r["protocolo"] == "F1")
    f1_25_30 = next(r for r in f1_25 if r["ventana"] == "30-40" and r["protocolo"] == "F1")
    situacion_2425 = {
        "adaptativo": {"gamma_20": float(a20["gamma"]), "gamma_30": float(a30["gamma"]),
                       "Delta_gamma": float(a30["gamma"] - a20["gamma"]),
                       "soporte_20": f"{a20['n_below']}/{a20['n_above']}",
                       "soporte_30": f"{a30['n_below']}/{a30['n_above']}"},
        "F1": {"gamma_20": float(f1_25_20["gamma"]), "gamma_30": float(f1_25_30["gamma"]),
               "Delta_gamma": float(f1_25_30["gamma"] - f1_25_20["gamma"]),
               "soporte_20": f"{f1_25_20['n_below']}/{f1_25_20['n_above']}",
               "soporte_30": f"{f1_25_30['n_below']}/{f1_25_30['n_above']}"},
    }
    return {"Tc": tc, "comparaciones": comparaciones,
            "grupos_20_40": grupos20, "grupos_30_40": grupos30,
            "situacion_2425": situacion_2425}


def map_desmagnetizacion(isos_hc, isos_ab, rho) -> Dict[str, Any]:
    """Escenarios de desmagnetización: N × ventana térmica × ventana de campo a 24 K."""
    rows: List[Dict[str, Any]] = []
    for orientacion, isos, Ns in (
        ("c", isos_hc, [0.0, 0.1, 0.2, 1.0 / 3.0, 0.5, 0.7]),
        ("ab", isos_ab, [0.0, 0.1, 0.2, 1.0 / 3.0]),
    ):
        for vT, tmin, tmax in (("10-38", 10.0, 38.0), ("15.5-32.5", 15.5, 32.5)):
            for N in Ns:
                for wname, hmin in WINDOWS:
                    rho_use = rho if N > 0.0 else None
                    res = fit_map_iterativo(
                        isos, T_min=tmin, T_max=tmax, H_min_Oe=hmin, H_max_Oe=H_MAX,
                        tc_mode="fijo_impreso", tc_fixed=24.0, N_demag=N, rho_g_cm3=rho_use,
                    )
                    adm, motivos = evaluate_admissibility(res)
                    rows.append({
                        "orientacion": f"H||{orientacion}", "ventana_T": vT, "N": N,
                        "ventana_H": wname,
                        "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                        "Tc": float(res["Tc"]),
                        "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                        "r2_map_mediana": float(res["r2_map_mediana"]),
                        "r2_ms": float(res["r2_ms"]), "r2_chi": float(res["r2_chi"]),
                        "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
                        "converged": bool(res["converged"]), "admisible": bool(adm),
                        "motivos": motivos,
                    })
    return {"rows": rows}


def map_f2_exclusion(isos_hc, dt_mins=(1.0, 1.5)) -> Dict[str, Any]:
    """Serie F2 — exclusión dinámica por zona muerta (§7.4, cond_03_1b).

    En cada nodo Tc de [20, 25] K se excluyen las isotermas con |T − Tc| < dt_min
    y se reajusta el MAP; se reporta el rango de Δγ resultante y su cociente
    frente a la amplitud archivada A_pp = 0.413001.
    """
    tc_f2 = [20.0 + 0.25 * k for k in range(21)]
    resultado: Dict[str, Any] = {}
    filas: List[Dict[str, Any]] = []
    for dt_min in dt_mins:
        rows: List[Dict[str, Any]] = []
        for tc in tc_f2:
            subset = [iso for iso in isos_hc if abs(iso["T_K"] - tc) >= dt_min - 1e-12]
            for wname, hmin in WINDOWS:
                res = fit_map_iterativo(
                    subset, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin, H_max_Oe=H_MAX,
                    tc_mode="fijo_impreso", tc_fixed=float(tc), N_demag=0.0)
                adm, motivos = evaluate_admissibility(res)
                mem = soporte_members(res)
                rows.append({
                    "dt_min": dt_min, "Tc": float(tc), "ventana": wname,
                    "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                    "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                    "converged": bool(res["converged"]), "admisible": bool(adm),
                    "motivos": motivos,
                    "T_below_members": mem["T_below_members"],
                    "T_above_members": mem["T_above_members"],
                })
                filas.append(rows[-1])
        pairs = pairs_from_rows(rows)
        dgs = [p["dg"] for p in pairs]
        rango = (max(dgs) - min(dgs)) if dgs else None
        resultado[f"dt_min_{dt_min}"] = {
            "n_admisibles": int(len(pairs)),
            "rango_dg": float(rango) if rango is not None else None,
            "ratio_vs_0_413001": float(rango / 0.413001) if rango is not None else None,
            "signos": {"positivos": sum(1 for d in dgs if d > 0),
                       "negativos": sum(1 for d in dgs if d < 0),
                       "cero": sum(1 for d in dgs if d == 0)},
        }
    return {"resultado": resultado, "filas": filas}


def map_libre_kf(isos_hc, isos_ab, rho) -> Dict[str, Any]:
    """Ajuste libre (tc_mode='libre') y Kouvel–Fisher derivado (§7.6, 32 combos base)."""
    rows: List[Dict[str, Any]] = []
    for orientacion, isos in (("c", isos_hc), ("ab", isos_ab)):
        for vT, tmin, tmax in T_WINDOWS_DEMAG:
            for N in N_BASE_DEMAG:
                for wname, hmin in WINDOWS:
                    rho_use = rho if N > 0.0 else None
                    res = fit_map_iterativo(
                        isos, T_min=tmin, T_max=tmax, H_min_Oe=hmin, H_max_Oe=H_MAX,
                        tc_mode="libre", tc_fixed=None, N_demag=N, rho_g_cm3=rho_use)
                    adm_l, _ = evaluate_admissibility(res)
                    kf = fit_kf_from_map(res)
                    adm_k, _ = evaluate_admissibility(kf)
                    rows.append({
                        "orientacion": f"H||{orientacion}", "ventana_T": vT, "N": N,
                        "ventana_H": wname,
                        "libre_beta": float(res["beta"]), "libre_gamma": float(res["gamma"]),
                        "libre_Tc": float(res["Tc"]),
                        "libre_converged": bool(res["converged"]),
                        "libre_residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
                        "libre_admisible": bool(adm_l),
                        "kf_beta": float(kf["beta"]), "kf_gamma": float(kf["gamma"]),
                        "kf_Tc": float(kf["Tc"]), "kf_converged": bool(kf["converged"]),
                        "kf_admisible": bool(adm_k),
                    })
    return {"rows": rows}


def map_demag_barrido(isos_hc, isos_ab, rho) -> Dict[str, Any]:
    """Barrido de Tc impuesto (20–25 K, paso 0.25) sobre las 32 combinaciones base
    más la extensión 25.25–32.00 K en H∥c, ventana amplia, N=1/3 (§7.6)."""
    tc_grid_base = [20.0 + 0.25 * k for k in range(21)]
    rows: List[Dict[str, Any]] = []
    for orientacion, isos in (("c", isos_hc), ("ab", isos_ab)):
        for vT, tmin, tmax in T_WINDOWS_DEMAG:
            for N in N_BASE_DEMAG:
                for wname, hmin in WINDOWS:
                    rho_use = rho if N > 0.0 else None
                    for tc in tc_grid_base:
                        res = fit_map_iterativo(
                            isos, T_min=tmin, T_max=tmax, H_min_Oe=hmin, H_max_Oe=H_MAX,
                            tc_mode="fijo_impreso", tc_fixed=float(tc), N_demag=N, rho_g_cm3=rho_use)
                        adm, motivos = evaluate_admissibility(res)
                        rows.append({
                            "orientacion": f"H||{orientacion}", "ventana_T": vT, "N": N,
                            "ventana_H": wname, "Tc": float(tc),
                            "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                            "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                            "r2_map_mediana": float(res["r2_map_mediana"]),
                            "r2_ms": float(res["r2_ms"]), "r2_chi": float(res["r2_chi"]),
                            "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
                            "converged": bool(res["converged"]), "admisible": bool(adm),
                            "motivos": motivos,
                        })
    tc_ext = [25.25 + 0.25 * k for k in range(28)]
    for wname, hmin in WINDOWS:
        for tc in tc_ext:
            res = fit_map_iterativo(
                isos_hc, T_min=10.0, T_max=38.0, H_min_Oe=hmin, H_max_Oe=H_MAX,
                tc_mode="fijo_impreso", tc_fixed=float(tc), N_demag=1.0 / 3.0, rho_g_cm3=rho)
            adm, motivos = evaluate_admissibility(res)
            rows.append({
                "orientacion": "H||c", "ventana_T": "10-38", "N": 1.0 / 3.0,
                "ventana_H": wname, "Tc": float(tc),
                "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                "r2_map_mediana": float(res["r2_map_mediana"]),
                "r2_ms": float(res["r2_ms"]), "r2_chi": float(res["r2_chi"]),
                "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
                "converged": bool(res["converged"]), "admisible": bool(adm),
                "motivos": motivos,
            })
    return {"rows": rows}


def map_demag_control_16_32(isos_hc, isos_ab, rho) -> Dict[str, Any]:
    """Control de transparencia térmica [16, 32] K (§7.6, Tc=24 K)."""
    rows: List[Dict[str, Any]] = []
    for orientacion, isos in (("c", isos_hc), ("ab", isos_ab)):
        for N in (0.0, 1.0 / 3.0):
            rho_use = rho if N > 0.0 else None
            for wname, hmin in WINDOWS:
                res = fit_map_iterativo(
                    isos, T_min=16.0, T_max=32.0, H_min_Oe=hmin, H_max_Oe=H_MAX,
                    tc_mode="fijo_impreso", tc_fixed=24.0, N_demag=N, rho_g_cm3=rho_use)
                adm, motivos = evaluate_admissibility(res)
                rows.append({
                    "orientacion": f"H||{orientacion}", "ventana_T": "16-32", "N": N,
                    "ventana_H": wname, "Tc": 24.0,
                    "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                    "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                    "r2_map_mediana": float(res["r2_map_mediana"]),
                    "r2_ms": float(res["r2_ms"]), "r2_chi": float(res["r2_chi"]),
                    "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
                    "converged": bool(res["converged"]), "admisible": bool(adm),
                    "motivos": motivos,
                })
    return {"rows": rows}


def map_demag_checks(isos_hc, rho, rho_eds) -> Dict[str, Any]:
    """Chequeos §7.6: filter_on_internal_field=False (4) y densidad EDS (2)."""
    rows: List[Dict[str, Any]] = []
    # 4 chequeos con filter_internal=False (H||c, N=1/3)
    for vT, tmin, tmax in T_WINDOWS_DEMAG:
        for wname, hmin in WINDOWS:
            res = fit_map_iterativo(
                isos_hc, T_min=tmin, T_max=tmax, H_min_Oe=hmin, H_max_Oe=H_MAX,
                tc_mode="fijo_impreso", tc_fixed=24.0, N_demag=1.0 / 3.0, rho_g_cm3=rho,
                filter_on_internal_field=False)
            adm, motivos = evaluate_admissibility(res)
            rows.append({
                "tipo": "filter_internal_false", "orientacion": "H||c", "ventana_T": vT,
                "N": 1.0 / 3.0, "ventana_H": wname, "rho": "rho_m",
                "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                "converged": bool(res["converged"]), "admisible": bool(adm), "motivos": motivos,
            })
    # 2 chequeos con densidad EDS (H||c, N=1/3, ventana amplia)
    for wname, hmin in WINDOWS:
        res = fit_map_iterativo(
            isos_hc, T_min=10.0, T_max=38.0, H_min_Oe=hmin, H_max_Oe=H_MAX,
            tc_mode="fijo_impreso", tc_fixed=24.0, N_demag=1.0 / 3.0, rho_g_cm3=rho_eds)
        adm, motivos = evaluate_admissibility(res)
        rows.append({
            "tipo": "rho_EDS", "orientacion": "H||c", "ventana_T": "10-38",
            "N": 1.0 / 3.0, "ventana_H": wname, "rho": "rho_EDS",
            "beta": float(res["beta"]), "gamma": float(res["gamma"]),
            "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
            "converged": bool(res["converged"]), "admisible": bool(adm), "motivos": motivos,
        })
    return {"rows": rows}


def miembros_soporte_consolidados(isos_hc) -> Dict[str, Any]:
    """Consolida la membresía efectiva (IDs primarios de isoterma) por raíz/ventana.

    Cubre las tres series (H adaptativo, S semillas, F1 congelado) y F2, para que
    la trazabilidad de soportes quede materializada en un único artefacto.
    """
    filas: List[Dict[str, Any]] = []
    tc_grid = [20.0 + 0.25 * k for k in range(21)]
    for tc in tc_grid:
        for wname, hmin in WINDOWS:
            # H (adaptativo natural)
            res = fit_fijo(isos_hc, tc, hmin)
            mem = soporte_members(res)
            filas.append({"serie": "H", "Tc": float(tc), "ventana": wname,
                          "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                          "T_below_members": mem["T_below_members"],
                          "T_above_members": mem["T_above_members"]})
    return {"filas": filas}


# ---------------------------------------------------------------------------
# Generadores sintéticos (V3)
# ---------------------------------------------------------------------------

def grid_unif():
    isos = []
    Hs = np.arange(0.0, 50001.0, 500.0)
    for T in [10.0 + 2.0 * k for k in range(14)]:
        isos.append({"T_K": T, "H_Oe": Hs.copy(), "M": None})
    return isos


def make_an(grid_isos, beta_true, gamma_true, tc_true, h_max_oe, m_max):
    a, b = an_calibration(beta_true, gamma_true, h_max_oe, m_max)
    out = []
    for iso in grid_isos:
        T, H = iso["T_K"], iso["H_Oe"]
        M = np.array([solve_arrott_noakes_point(float(h), T, tc_true, beta_true, gamma_true, a, b)
                      for h in H], dtype=np.float64)
        out.append({"T_K": T, "H_Oe": H.copy(), "M": M})
    return out


def solve_an_curv(H, T, Tc, beta, gamma, a, b, eta, Mmax):
    t_red = (T - Tc) / Tc
    at = a * t_red
    inv_g, inv_b = 1.0 / gamma, 1.0 / beta

    def f(m):
        return b * (m ** inv_b) * (1.0 + eta * ((m / Mmax) ** inv_b)) + at - (
            (H / m) ** inv_g if H > 0.0 else 0.0)

    if H <= 0.0:
        if at < 0.0:
            def g(m):
                return b * (m ** inv_b) * (1.0 + eta * ((m / Mmax) ** inv_b)) + at
            lo, hi = 0.0, Mmax
            while g(hi) <= 0.0:
                hi *= 2.0
            return float(brentq(g, lo, hi, xtol=1e-14, rtol=1e-12, maxiter=200))
        return 0.0
    if at < 0.0:
        def g(m):
            return b * (m ** inv_b) * (1.0 + eta * ((m / Mmax) ** inv_b)) + at
        lo_sp, hi_sp = 0.0, Mmax
        while g(hi_sp) <= 0.0:
            hi_sp *= 2.0
        m_spont = float(brentq(g, lo_sp, hi_sp, xtol=1e-14, rtol=1e-12, maxiter=200))
        lo = m_spont * (1.0 + 1e-12)
        if f(lo) > 0.0:
            lo = m_spont * 0.5
            while f(lo) > 0.0 and lo > 1e-30:
                lo *= 0.1
    else:
        lo = 1e-12
        while f(lo) > 0.0 and lo > 1e-30:
            lo *= 0.01
    hi = max(lo * 2.0, ((H ** inv_g) / b) ** (1.0 / (inv_b + inv_g)) * 2.0)
    while f(hi) < 0.0:
        hi *= 2.0
    return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-12, maxiter=200))


def make_an_curv(grid_isos, beta_true, gamma_true, tc_true, h_max_oe, m_max, eta):
    a, b = an_calibration(beta_true, gamma_true, h_max_oe, m_max)
    out = []
    for iso in grid_isos:
        T, H = iso["T_K"], iso["H_Oe"]
        M = np.array([solve_an_curv(float(h), T, tc_true, beta_true, gamma_true, a, b, eta, m_max)
                      for h in H], dtype=np.float64)
        out.append({"T_K": T, "H_Oe": H.copy(), "M": M})
    return out


def add_noise(isos, sigma_by_T, seed):
    rng = np.random.default_rng(int(seed))
    out = []
    for iso in isos:
        sig = float(sigma_by_T.get(iso["T_K"], 0.0))
        noise = rng.normal(0.0, sig, size=len(iso["M"])) if sig > 0.0 else np.zeros_like(iso["M"])
        out.append({"T_K": iso["T_K"], "H_Oe": iso["H_Oe"].copy(), "M": iso["M"] + noise})
    return out


def apply_lowfield_dev(isos, kappa, H0=15000.0):
    out = []
    for iso in isos:
        M = iso["M"] * (1.0 - kappa * np.exp(-iso["H_Oe"] / H0))
        d = {"T_K": iso["T_K"], "H_Oe": iso["H_Oe"].copy(), "M": M}
        # conservar identificadores primarios cuando están presentes (control
        # puntual de signo de κ sobre V-A sin ruido; no altera la serie
        # histórica S2a, que parte de ``make_an`` sin identificadores).
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        if "linea_inicial" in iso:
            d["linea_inicial"] = iso["linea_inicial"]
        if "linea" in iso:
            d["linea"] = np.asarray(iso["linea"], dtype=np.int64).copy()
        out.append(d)
    return out


def compute_stats(pairs):
    if len(pairs) < 2:
        return {"n_pares": len(pairs), "A_pp": None, "insuficiente": True}
    dgs = [p["dg"] for p in pairs]
    A_pp = float(max(dgs) - min(dgs))
    sign_change = bool(min(dgs) < 0.0 < max(dgs))
    return {"n_pares": len(pairs), "A_pp": A_pp, "sign_change": sign_change,
            "insuficiente": False, "min_dg": min(dgs), "max_dg": max(dgs)}


def v3_controles(isos_hc) -> Dict[str, Any]:
    """Regenera los 23 escenarios sintéticos y sus amplitudes.

    Devuelve la materialización completa (perfil D_exp con componentes y
    soportes, nodos por escenario, generadores, admisibilidad, intersecciones,
    amplitudes propias/por pares/globales y recuperación S0). Mantiene las
    claves de resumen que consume `verificar.py`.
    """
    h_max_exp = max(float(np.max(iso["H_Oe"])) for iso in isos_hc)
    m_max_exp = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    noise_by_T = {iso["T_K"]: _empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in isos_hc}
    tc_grid = [20.0 + 0.25 * k for k in range(49)]  # 20..32 (grilla generadora completa)

    # D_exp experimental (21 nodos 20-25 K)
    exp_grid = [20.0 + 0.25 * k for k in range(21)]
    exp_rows = run_sweep(isos_hc, exp_grid)
    exp_pairs = pairs_from_rows(exp_rows)
    exp_A_pp = float(max(p["dg"] for p in exp_pairs) - min(p["dg"] for p in exp_pairs))
    exp_por_nodo = {p["Tc"]: p for p in exp_pairs}
    exp_nodes = sorted(exp_por_nodo.keys())

    escenarios: List[Dict[str, Any]] = []
    admisibilidad: List[Dict[str, Any]] = []
    perfiles_controles: List[Dict[str, Any]] = []
    generadores: List[Dict[str, Any]] = []
    intersecciones: List[Dict[str, Any]] = []
    amplitudes: List[Dict[str, Any]] = []
    recuperacion_S0: List[Dict[str, Any]] = []
    control_S0: Dict[str, Any] = {}

    def _cal(verdad, grilla):
        tv = TRUTHS[verdad]
        hm, mm = (h_max_exp, m_max_exp) if grilla == "G-exp" else (50000.0, 83.0)
        a, b = an_calibration(tv["beta"], tv["gamma"], hm, mm)
        return tv, hm, mm, a, b

    def record(esc, verdad, grilla, variante, isos_synth, gen_meta):
        rows = run_sweep(isos_synth, tc_grid)
        pairs = pairs_from_rows(rows)
        st = compute_stats(pairs)
        n_pares = st.get("n_pares") or 0
        A_pp = st.get("A_pp")
        sign_change = st.get("sign_change")
        escenarios.append({"escenario": esc, "verdad": verdad, "grilla": grilla,
                           "variante": variante, "n_pares": n_pares,
                           "A_pp": A_pp, "sign_change": sign_change})
        generadores.append({"escenario": esc, "verdad": verdad, "grilla": grilla,
                            "variante": variante, **gen_meta})
        for r in rows:
            admisibilidad.append({"escenario": esc, "verdad": verdad, "grilla": grilla,
                                  "variante": variante, **r})
        for p in pairs:
            a20 = next(x for x in rows if x["Tc"] == p["Tc"] and x["ventana"] == "20-40")
            a30 = next(x for x in rows if x["Tc"] == p["Tc"] and x["ventana"] == "30-40")
            perfiles_controles.append({
                "escenario": esc, "verdad": verdad, "grilla": grilla, "variante": variante,
                "Tc": p["Tc"], "gamma_20": p["gamma_20"], "gamma_30": p["gamma_30"],
                "D_s": p["dg"], "n_below_20": a20["n_below"], "n_above_20": a20["n_above"],
                "n_below_30": a30["n_below"], "n_above_30": a30["n_above"],
                "T_below_20": a20["T_below_members"], "T_above_20": a20["T_above_members"],
                "T_below_30": a30["T_below_members"], "T_above_30": a30["T_above_members"],
            })
        # intersecciones y amplitudes
        K_s = sorted(p["Tc"] for p in pairs)
        K_pair = [tc for tc in K_s if tc in exp_por_nodo]
        return {"rows": rows, "pairs": pairs, "st": st, "K_s": K_s, "K_pair": K_pair}

    # S0
    s0_meta: List[Tuple[str, str, str]] = []
    for verdad, grilla in (("V-A", "G-exp"), ("V-B", "G-exp"), ("V-C", "G-exp"), ("V-A", "G-unif")):
        tv, hm, mm, a, b = _cal(verdad, grilla)
        grid = isos_hc if grilla == "G-exp" else grid_unif()
        isos = make_an(grid, tv["beta"], tv["gamma"], tv["Tc"], hm, mm)
        variante = ""
        record("S0", verdad, grilla, variante, isos,
               {"beta_true": tv["beta"], "gamma_true": tv["gamma"], "Tc_true": tv["Tc"],
                "a": a, "b": b, "kappa": None, "eta": None, "seed": None})
        ctl = {}
        for wname, hmin in WINDOWS:
            res = fit_fijo(isos, tv["Tc"], hmin)
            ctl[wname] = {"dbeta": float(res["beta"]) - tv["beta"],
                          "dgamma": float(res["gamma"]) - tv["gamma"],
                          "converged": bool(res["converged"])}
            recuperacion_S0.append({"verdad": verdad, "grilla": grilla, "ventana": wname,
                                    "dbeta": float(res["beta"]) - tv["beta"],
                                    "dgamma": float(res["gamma"]) - tv["gamma"],
                                    "converged": bool(res["converged"]),
                                    "beta": float(res["beta"]), "gamma": float(res["gamma"])})
        control_S0[f"{verdad}/{grilla}"] = ctl

    # S1
    for verdad in ("V-A", "V-B"):
        tv, hm, mm, a, b = _cal(verdad, "G-exp")
        base = make_an(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp)
        for seed in SEMILLAS_S1:
            isos = add_noise(base, noise_by_T, seed)
            record("S1", verdad, "G-exp", f"seed_{seed}", isos,
                   {"beta_true": tv["beta"], "gamma_true": tv["gamma"], "Tc_true": tv["Tc"],
                    "a": a, "b": b, "kappa": None, "eta": None, "seed": seed})

    # S2a
    for kappa in (0.02, 0.05):
        for verdad in ("V-A", "V-B", "V-C"):
            tv, hm, mm, a, b = _cal(verdad, "G-exp")
            base = make_an(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp)
            isos = apply_lowfield_dev(base, kappa)
            record("S2a", verdad, "G-exp", f"kappa_{kappa}", isos,
                   {"beta_true": tv["beta"], "gamma_true": tv["gamma"], "Tc_true": tv["Tc"],
                    "a": a, "b": b, "kappa": kappa, "eta": None, "seed": None})
        tv, hm, mm, a, b = _cal("V-A", "G-exp")
        base = make_an(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp)
        base = add_noise(base, noise_by_T, 202612061)
        isos = apply_lowfield_dev(base, kappa)
        record("S2a_replica", "V-A", "G-exp", f"kappa_{kappa}_seed_202612061", isos,
               {"beta_true": tv["beta"], "gamma_true": tv["gamma"], "Tc_true": tv["Tc"],
                "a": a, "b": b, "kappa": kappa, "eta": None, "seed": 202612061})

    # S2b
    tv, hm, mm, a, b = _cal("V-A", "G-exp")
    isos = make_an_curv(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp, 0.15)
    record("S2b", "V-A", "G-exp", "eta_0.15", isos,
           {"beta_true": tv["beta"], "gamma_true": tv["gamma"], "Tc_true": tv["Tc"],
            "a": a, "b": b, "kappa": None, "eta": 0.15, "seed": None})

    # intersección global (todos los escenarios admisibles en los mismos nodos)
    from collections import defaultdict
    K_s_by_esc = defaultdict(list)
    for p in perfiles_controles:
        K_s_by_esc[(p["escenario"], p["verdad"], p["grilla"], p["variante"])].append(p["Tc"])
    K_global = list(exp_nodes)
    for key, nodes in K_s_by_esc.items():
        K_global = [tc for tc in K_global if tc in nodes]
    K_global = sorted(K_global)

    # amplitudes e intersecciones por escenario
    dg_exp_val = {tc: exp_por_nodo[tc]["dg"] for tc in exp_por_nodo}
    for key, nodes in K_s_by_esc.items():
        esc, verdad, grilla, variante = key
        K_s = sorted(set(nodes))
        K_pair = [tc for tc in K_s if tc in exp_por_nodo]
        K_glob = [tc for tc in K_global if tc in K_s]
        # A_pp propio ya está en escenarios
        dg_s = {p["Tc"]: p["D_s"] for p in perfiles_controles
                if (p["escenario"], p["verdad"], p["grilla"], p["variante"]) == key}
        def _app(nodes, d):
            vals = [d[tc] for tc in nodes if tc in d]
            return float(max(vals) - min(vals)) if len(vals) >= 2 else None
        intersecciones.append({
            "escenario": esc, "verdad": verdad, "grilla": grilla, "variante": variante,
            "n_propio": len(K_s), "K_s": K_s,
            "n_pair": len(K_pair), "K_pair": K_pair,
            "n_global": len(K_glob), "K_global": K_glob,
        })
        amplitudes.append({
            "escenario": esc, "verdad": verdad, "grilla": grilla, "variante": variante,
            "A_pp_propio": _app(K_s, dg_s),
            "A_pp_ctrl_pair": _app(K_pair, dg_s),
            "A_pp_exp_pair": _app(K_pair, dg_exp_val),
            "A_pp_ctrl_global": _app(K_glob, dg_s),
            "A_pp_exp_global": _app(K_glob, dg_exp_val),
            "n_propio": len(K_s), "n_pair": len(K_pair), "n_global": len(K_glob),
        })

    # amplitud experimental en la intersección global
    exp_global = [exp_por_nodo[tc]["dg"] for tc in K_global]
    A_pp_global = float(max(exp_global) - min(exp_global)) if len(exp_global) >= 2 else None

    exp_por_ventana = {(r["Tc"], r["ventana"]): r for r in exp_rows}

    # distribución completa de tamaños de soporte (nodos admisibles por escenario)
    distribucion_tamanos: Dict[int, List[str]] = {}
    for e in escenarios:
        distribucion_tamanos.setdefault(int(e["n_pares"]), []).append(
            f"{e['escenario']}/{e['verdad']}/{e['grilla']}/{e['variante']}")

    return {
        "D_exp": exp_por_nodo,
        "perfil_D_exp_rows": [
            {"Tc": p["Tc"], "gamma_20": p["gamma_20"], "gamma_30": p["gamma_30"],
             "D_exp": p["dg"], "n_below_20": p["nb"], "n_above_20": p["na"],
             "n_below_30": exp_por_ventana[(p["Tc"], "30-40")]["n_below"],
             "n_above_30": exp_por_ventana[(p["Tc"], "30-40")]["n_above"],
             "T_below_20": exp_por_ventana[(p["Tc"], "20-40")]["T_below_members"],
             "T_above_20": exp_por_ventana[(p["Tc"], "20-40")]["T_above_members"],
             "T_below_30": exp_por_ventana[(p["Tc"], "30-40")]["T_below_members"],
             "T_above_30": exp_por_ventana[(p["Tc"], "30-40")]["T_above_members"]}
            for p in exp_pairs
        ],
        "A_pp_experimental_21nodos": exp_A_pp,
        "K_global": K_global,
        "D_exp_K_global": {tc: exp_por_nodo[tc]["dg"] for tc in K_global},
        "A_pp_global": A_pp_global,
        "n_escenarios": len(escenarios),
        "escenarios": escenarios,
        "perfiles_controles": perfiles_controles,
        "admisibilidad": admisibilidad,
        "generadores": generadores,
        "intersecciones": intersecciones,
        "amplitudes": amplitudes,
        "recuperacion_S0": recuperacion_S0,
        "control_S0": control_S0,
        "nodos_por_escenario": {e["variante"]: e["n_pares"] for e in escenarios},
        "distribucion_tamanos": distribucion_tamanos,
    }


# ---------------------------------------------------------------------------
# V5 — predicción entre ventanas
# ---------------------------------------------------------------------------

def _canon_id(isos):
    """Canonicaliza (orden por T_K y por H dentro de cada isoterma) conservando ``linea``.

    Réplica de ``canonicalize_isotherms`` preservando el identificador original
    de observación. Si una isoterma carece de ``linea`` se genera un índice
    estable por posición (0-based) dentro de la isoterma.
    """
    out = []
    for iso in isos:
        H = np.asarray(iso["H_Oe"], dtype=np.float64)
        M = np.asarray(iso["M"], dtype=np.float64)
        L = np.asarray(iso.get("linea", np.arange(len(H), dtype=np.int64)), dtype=np.int64)
        mask = np.isfinite(H) & np.isfinite(M)
        H, M, L = H[mask], M[mask], L[mask]
        if len(H) == 0:
            continue
        order = np.lexsort((M, H))
        out.append({"T_K": float(iso["T_K"]), "H_Oe": H[order], "M": M[order], "linea": L[order]})
    out.sort(key=lambda d: d["T_K"])
    return out


def _particionar(isos, N_demag, rho, ventana_T, A, B):
    """Divide el campo interno en A=[30000,40000] y B=[20000,30000).

    Se construye primero la máscara conjunta 20–40 kOe y se divide con
    H_int >= 30000 (borde limpio, sin margen en el corte). Devuelve tuplas
    ``(T, H_int, M, obs_id)`` por isoterma, donde ``obs_id`` es el identificador
    original de observación (número de línea 1-indexado del CSV primario, o un
    índice estable por isoterma si no se dispone de ``linea``).
    """
    canon = _canon_id(isos)
    n_val = float(N_demag)
    pts_A, pts_B = [], []
    for iso in canon:
        if not (ventana_T[0] - 1e-9 <= iso["T_K"] <= ventana_T[1] + 1e-9):
            continue
        H = iso["H_Oe"]        # ya ordenado por H (canonicalización)
        M = iso["M"]
        L = iso["linea"]
        if n_val != 0.0:
            h_int = compute_internal_field_cgs(iso["H_Oe"], iso["M"], n_val, rho)
            order = np.lexsort((iso["M"], h_int))
            H = h_int[order]
            M = iso["M"][order]
            L = iso["linea"][order]
        ok = H > 0.0
        H, M, L = H[ok], M[ok], L[ok]
        m_joint = (H >= B[0] - 1e-9) & (H <= A[1] + 1e-9)
        mA = m_joint & (H >= 30000.0)
        mB = m_joint & (H < 30000.0)
        if np.any(mA):
            pts_A.append((iso["T_K"], H[mA], M[mA], L[mA]))
        if np.any(mB):
            pts_B.append((iso["T_K"], H[mB], M[mB], L[mB]))
    return pts_A, pts_B


INITS_V5 = [(0.257, 0.864), (0.365, 1.386), (0.250, 1.000)]
TC_GRID_LIBRE = [20.0, 22.0, 26.0, 28.0, 30.0]


def _pts_to_ds(pts):
    """Convierte [(T, H_int, M, obs_id), ...] en un dataset compatible con `_perfiles.fit_an`."""
    T = np.concatenate([np.full(len(h), t) for t, h, *_ in pts])
    H = np.concatenate([h for _, h, *_ in pts])
    M = np.concatenate([m for _, _, m, *_ in pts])
    return {"T": T, "H": H, "M": M, "w": np.ones(len(T)),
            "n_iso": len(pts), "n_pts": len(T)}


def _ajustar_an_v5(pts, Tc_fijo, grid_tc=None):
    """Ajusta el modelo AN con `_perfiles.fit_an` (jacobiano analítico).

    Devuelve `(best, per_init)`: el mejor ajuste y el registro por inicialización
    (RSS, convergencia, optimalidad, nfev), conforme a §9.2. Para Tc libre se
    verifica además desde nodos adicionales de la grilla térmica.
    """
    from . import _perfiles as P
    ds = _pts_to_ds(pts)
    Hmax = float(np.max(ds["H"]))
    Mmax = float(np.max(np.abs(ds["M"])))
    tcs = [float(Tc_fijo)] if Tc_fijo is not None else ([24.0] + list(grid_tc or []))
    per_init: List[Dict[str, Any]] = []
    best: Optional[Dict[str, Any]] = None
    for (b0, g0) in INITS_V5:
        a0, b_0 = an_calibration(b0, g0, Hmax, Mmax)
        for tc0 in tcs:
            x = np.array([b0, g0, math.log(a0), math.log(b_0), float(tc0)])
            fijar = "Tc" if Tc_fijo is not None else None
            valor = float(Tc_fijo) if Tc_fijo is not None else None
            f = P.fit_an(ds, fijar=fijar, valor=valor, inits=[x], tol=1e-10)
            row: Dict[str, Any] = {"beta0": b0, "gamma0": g0, "Tc0": float(tc0),
                                   "converged": f is not None}
            if f is None:
                row.update({"beta": None, "gamma": None, "a": None, "b": None,
                            "Tc": None, "rss": None, "success": False,
                            "nfev": None, "optimality": None})
            else:
                row.update({"beta": float(f["theta"][0]), "gamma": float(f["theta"][1]),
                            "a": float(math.exp(f["theta"][2])), "b": float(math.exp(f["theta"][3])),
                            "Tc": float(f["theta"][4]), "rss": float(f["rss"]),
                            "success": bool(f["success"]), "nfev": int(f["nfev"]),
                            "optimality": float(f["optimality"])})
            per_init.append(row)
            if f is not None and (best is None or f["rss"] < best["rss"]):
                best = row
    return best, per_init


def _sigma_por_punto(pts, sigma_map):
    """Array de sigma por punto del conjunto de test (según T -> sigma)."""
    return np.concatenate([np.full(len(h), float(sigma_map.get(t, 1e-9)))
                           for t, h, *_ in pts])


def _predict_v5(pts_test, best, sig_test, M_ref=None):
    """Predice sobre test sin reajustar; devuelve métricas y residuos por punto.

    Devuelve también ``L_t`` (identificador original de observación por punto) y
    ``RMSE_rel = 100·RMSE/M_ref`` (cuando se dispone de ``M_ref``, §9.5).
    """
    T_t = np.concatenate([np.full(len(h), t) for t, h, *_ in pts_test])
    H_t = np.concatenate([h for _, h, *_ in pts_test])
    M_t = np.concatenate([m for _, _, m, *_ in pts_test])
    L_t = np.concatenate([np.asarray(obs_id, dtype=np.int64) for _, _, _, obs_id in pts_test])
    M_pred = solve_an_vec(T_t, H_t, best["Tc"], best["beta"], best["gamma"],
                          best["a"], best["b"])
    r = M_t - M_pred
    n_test = int(len(r))
    rmse = math.sqrt(float(np.sum(r ** 2)) / n_test)
    sesgo = float(np.sum(r)) / n_test
    chi2_red = float(np.sum((r / sig_test) ** 2)) / n_test
    rmse_rel = 100.0 * rmse / M_ref if M_ref else None
    return {"RMSE": rmse, "RMSE_rel": rmse_rel, "sesgo": sesgo, "chi2_red_pred": chi2_red,
            "n_test": n_test, "rss": float(np.sum(r ** 2)),
            "T_t": T_t, "H_t": H_t, "M_t": M_t, "M_pred": M_pred,
            "r": r, "sig": sig_test, "L_t": L_t}


def _v5_correr(datos, N, tname, direccion, train, test, sigma_map, respaldo_map,
               resultados, residuos, ajustes, M_ref):
    """Ajusta (Tc fijo y libre) y predice una configuración; registra todo."""
    for Tc_fijo in (24.0, None):
        grid = TC_GRID_LIBRE if Tc_fijo is None else None
        best, per_init = _ajustar_an_v5(train, Tc_fijo, grid_tc=grid)
        for p in per_init:
            ajustes.append({"datos": datos, "N": N, "ventana_T": tname,
                            "direccion": direccion, "Tc_fijo": Tc_fijo, **p})
        base = {"datos": datos, "N": N, "ventana_T": tname,
                "direccion": direccion, "Tc_fijo": Tc_fijo,
                "n_train": sum(len(h) for _, h, *_ in train)}
        if best is None:
            resultados.append({**base, "Tc": None, "beta": None, "gamma": None,
                               "a": None, "b": None, "RMSE": None, "RMSE_rel": None,
                               "sesgo": None, "chi2_red_pred": None, "n_test": None,
                               "rss": None, "converged": False})
            continue
        sig_test = _sigma_por_punto(test, sigma_map)
        pred = _predict_v5(test, best, sig_test, M_ref)
        resultados.append({**base, "Tc": best["Tc"], "beta": best["beta"],
                           "gamma": best["gamma"], "a": best["a"], "b": best["b"],
                           "RMSE": pred["RMSE"], "RMSE_rel": pred["RMSE_rel"],
                           "sesgo": pred["sesgo"],
                           "chi2_red_pred": pred["chi2_red_pred"],
                           "n_test": pred["n_test"], "rss": pred["rss"],
                           "converged": best["converged"]})
        for i in range(pred["n_test"]):
            residuos.append({"datos": datos, "N": N, "ventana_T": tname,
                             "direccion": direccion, "Tc_fijo": Tc_fijo,
                             "obs_id": int(pred["L_t"][i]),
                             "isoterma_T": float(pred["T_t"][i]),
                             "H_int_Oe": float(pred["H_t"][i]),
                             "M_exp": float(pred["M_t"][i]),
                             "M_pred": float(pred["M_pred"][i]),
                             "residuo": float(pred["r"][i]),
                             "sigma": float(pred["sig"][i]),
                             "sigma_respaldo": respaldo_map.get(float(pred["T_t"][i]), "")})


def v5_completo(isos_hc, rho) -> Dict[str, Any]:
    """Matriz completa V5: experimento, S0 y S1 × dirección × Tc × N × ventana T.

    Reproduce las 48 combinaciones de §9.3 (A→B y B→A; Tc=24 fijo y libre;
    N=0 y 1/3; ventanas térmicas 10–38 y 15.5–32.5 K) para experimento, S0 y S1,
    con residuos punto a punto, identificador original de observación,
    RMSE relativo y respaldo de estimación de ruido.
    """
    from . import _perfiles as P, _isotermas as IV
    # recargar con el identificador original de observación (número de línea)
    isos_hc, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    A, B = (30000.0, 40000.0), (20000.0, 30000.0)
    T_WIN = [("10-38", 10.0, 38.0), ("15.5-32.5", 15.5, 32.5)]
    N_VALS = [0.0, 1.0 / 3.0]

    M_ref = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)

    noise_det = {iso["T_K"]: _empirical_second_diff_noise_detailed(iso["H_Oe"], iso["M"])
                 for iso in isos_hc}
    noise_by_T = {t: s for t, (s, _) in noise_det.items()}
    respaldo_by_T = {t: r for t, (_, r) in noise_det.items()}

    resultados: List[Dict[str, Any]] = []
    residuos: List[Dict[str, Any]] = []
    ruido: List[Dict[str, Any]] = []
    ajustes: List[Dict[str, Any]] = []
    generacion: List[Dict[str, Any]] = []
    particiones: List[Dict[str, Any]] = []

    for iso in sorted(isos_hc, key=lambda d: d["T_K"]):
        ruido.append({"isoterma_T": float(iso["T_K"]), "sigma": noise_by_T[iso["T_K"]],
                      "respaldo": respaldo_by_T[iso["T_K"]], "n_puntos": int(len(iso["M"]))})

    h_max = max(float(np.max(iso["H_Oe"])) for iso in isos_hc)
    m_max = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    a_gen, b_gen = an_calibration(0.257, 0.864, h_max, m_max)

    for N in N_VALS:
        rho_use = rho if N > 0.0 else None
        s0 = P.generar_s0(isos_hc, N, rho_use)
        s1 = P.generar_s1(isos_hc, N, rho_use, seed=202612061)
        generacion.append({"datos": "S0", "N": N, "beta_true": 0.257, "gamma_true": 0.864,
                           "Tc_true": 24.0, "a": a_gen, "b": b_gen, "seed": None,
                           "n_isotermas": len(s0)})
        generacion.append({"datos": "S1", "N": N, "beta_true": 0.257, "gamma_true": 0.864,
                           "Tc_true": 24.0, "a": a_gen, "b": b_gen, "seed": 202612061,
                           "n_isotermas": len(s1)})

        for (tname, tmin, tmax) in T_WIN:
            pts_A, pts_B = _particionar(isos_hc, N, rho_use, (tmin, tmax), A, B)
            particiones.append({"N": N, "ventana_T": tname, "particion": "A_30_40",
                                "n": sum(len(h) for _, h, *_ in pts_A)})
            particiones.append({"N": N, "ventana_T": tname, "particion": "B_20_30",
                                "n": sum(len(h) for _, h, *_ in pts_B)})

            for direccion, train, test in (("A_to_B", pts_A, pts_B), ("B_to_A", pts_B, pts_A)):
                sig_det = {t: _empirical_second_diff_noise_detailed(h, m) for t, h, m, *_ in test}
                sig_map = {t: s for t, (s, _) in sig_det.items()}
                respaldo_map = {t: r for t, (_, r) in sig_det.items()}
                _v5_correr("experimento", N, tname, direccion, train, test, sig_map, respaldo_map,
                           resultados, residuos, ajustes, M_ref)

            for datos, synth in (("S0", s0), ("S1", s1)):
                pts_A_s, pts_B_s = _particionar(synth, 0.0, None, (tmin, tmax), A, B)
                for direccion, train, test in (("A_to_B", pts_A_s, pts_B_s),
                                               ("B_to_A", pts_B_s, pts_A_s)):
                    _v5_correr(datos, N, tname, direccion, train, test, noise_by_T, respaldo_by_T,
                               resultados, residuos, ajustes, M_ref)

    return {"resultados": resultados, "residuos": residuos, "ruido": ruido,
            "ajustes": ajustes, "generacion": generacion, "particiones": particiones,
            "M_ref": M_ref}


def v5_prediccion(isos_hc, rho, N_demag=1.0 / 3.0, ventana_T=(10.0, 38.0)) -> Dict[str, Any]:
    """Prueba predictiva focal (experimento + S1) para una configuración.

    Mantiene la interfaz histórica: `resultados` (A→B y B→A × Tc fijo/libre),
    `control_S1` (A→B fijo) y los tamaños de partición A/B. Añade RMSE relativo
    (100·RMSE/M_ref, §9.5) en cada resultado.
    """
    from . import _perfiles as P
    A, B = (30000.0, 40000.0), (20000.0, 30000.0)
    N = float(N_demag)
    rho_use = rho if N > 0.0 else None
    M_ref = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    noise_by_T = {iso["T_K"]: _empirical_second_diff_noise(iso["H_Oe"], iso["M"])
                  for iso in isos_hc}
    pts_A, pts_B = _particionar(isos_hc, N, rho_use, ventana_T, A, B)

    resultados = []
    for nombre, train, test in (("A_to_B", pts_A, pts_B), ("B_to_A", pts_B, pts_A)):
        sig_map = {t: _empirical_second_diff_noise(h, m) for t, h, m, *_ in test}
        for Tc_fijo in (24.0, None):
            best, _ = _ajustar_an_v5(train, Tc_fijo, TC_GRID_LIBRE if Tc_fijo is None else None)
            sig_test = _sigma_por_punto(test, sig_map)
            pred = _predict_v5(test, best, sig_test, M_ref)
            resultados.append({
                "direccion": nombre, "Tc_fijo": Tc_fijo,
                "Tc": float(best["Tc"]), "beta": float(best["beta"]), "gamma": float(best["gamma"]),
                "RMSE": pred["RMSE"], "RMSE_rel": pred["RMSE_rel"], "sesgo": pred["sesgo"],
                "chi2_red_pred": pred["chi2_red_pred"],
                "n_train": sum(len(h) for _, h, *_ in train),
                "n_test": pred["n_test"],
            })

    # control S1 (generado con la receta §9.4 y ajustado en A, evaluado en B)
    s1 = P.generar_s1(isos_hc, N, rho_use, seed=202612061)
    pts_A_s, pts_B_s = _particionar(s1, 0.0, None, ventana_T, A, B)
    best_s1, _ = _ajustar_an_v5(pts_A_s, 24.0, None)
    sig_s1 = _sigma_por_punto(pts_B_s, noise_by_T)
    pred_s1 = _predict_v5(pts_B_s, best_s1, sig_s1, M_ref)
    control_S1 = {"RMSE": pred_s1["RMSE"], "RMSE_rel": pred_s1["RMSE_rel"],
                  "sesgo": pred_s1["sesgo"], "Tc": float(best_s1["Tc"]),
                  "beta": float(best_s1["beta"]), "gamma": float(best_s1["gamma"]),
                  "chi2_red_pred": pred_s1["chi2_red_pred"]}
    return {"resultados": resultados, "control_S1": control_S1,
            "M_ref": M_ref,
            "n_particion_A": sum(len(h) for _, h, *_ in pts_A),
            "n_particion_B": sum(len(h) for _, h, *_ in pts_B)}


# ---------------------------------------------------------------------------
# V6 — perfiles continuos de beta y gamma (delegado a _perfiles)
# ---------------------------------------------------------------------------

def v6_perfiles(isos_hc, rho, N_demag=1.0 / 3.0, ventana_T=(10.0, 38.0)) -> Dict[str, Any]:
    """Perfiles continuos de β y γ (experimento) por ventana de campo.

    Delegado a `_perfiles.v6_completo` (brentq con reoptimización). Mantiene la
    interfaz histórica {ventana: {parámetro: {optimo, intervalo, W_10}}}.
    """
    from . import _perfiles as P

    r = P.v6_completo(isos_hc, rho, N_demag)
    out: Dict[str, Any] = {}
    for wn in ("20-40", "30-40"):
        exp = r["perfiles_continuos"][wn]["experimento"]
        out[wn] = {}
        for param in ("gamma", "beta"):
            p = exp[param]
            out[wn][param] = {"optimo": p["optimo"], "intervalo": p["intervalo"], "W_10": p["W_10"]}
    return out
