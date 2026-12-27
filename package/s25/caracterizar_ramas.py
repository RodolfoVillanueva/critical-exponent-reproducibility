#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Characterize all distinct fixed-point branches for multiplicity rows (S25.1).

Scope:
- All synthetic V3 rows with multiplicity (``n_distinct_fixed_points >= 2``)
  from ``--ms-dir`` (``multiarranque_por_fila.csv``, ``multiarranque_clusters.csv``).
- All experimental sweep rows with multiplicity (``n_distinct_fixed_points >= 2``)
  from ``--exp-dir`` (``exp_por_fila.csv``, ``exp_clusters.csv``).

For each distinct fixed point (cluster), evaluates directly on the reconstructed
isotherms (NO re-optimization):
- ``beta``, ``gamma``, ``residual_fp``, ``rss_norm``, ``r2_map_mediana``, ``r2_ms``, ``r2_chi``;
- ``cond(J_F)``, ``det(J_F)``, ``spectral_radius(J_Phi)`` via central differences
  (``h_rel in (1e-7, 1e-9)``);
- basin size (``n_seeds``, ``n_seeds/17``, ``seed_indices``) and admissibility;
- continuity along the ``Tc`` grid and descriptive physical plausibility.

Outputs (written to ``--out-dir``):
- ``ramas.csv``, ``ramas.json``, ``RAMAS.md``
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    DEFAULT_PKG_DIR,
    DEFAULT_PROTOCOL,
    configure_pkg_env,
    isfinite_num,
    json_clean,
    load_csv_rows,
    parse_float_exact,
    reconstruct_scenario_isos,
    sha256_file,
    validate_external_out_dir,
    write_csv_canonical,
)

UNIVERSALITY_CLASSES: List[Tuple[str, float, float]] = [
    ("Ising_2D", 0.1250, 1.7500),
    ("Tricritico_MF", 0.2500, 1.0000),
    ("EuIn2P2_KF_VA_VC", 0.2570, 0.8640),
    ("Ising_3D", 0.3265, 1.2372),
    ("XY_3D", 0.3485, 1.3177),
    ("Heisenberg_3D", 0.3650, 1.3860),
    ("Campo_medio", 0.5000, 1.0000),
]

PHYS_BETA_BOX = (0.05, 1.50)
PHYS_GAMMA_BOX = (0.20, 3.00)
XPLAT_ROWS = (3, 99, 108, 297, 1975, 1993, 1994)


def _direct_eval_and_jacobian(
    M_mod: Any,
    comun_mod: Any,
    filtered_isos: List[Tuple[float, np.ndarray, np.ndarray]],
    beta: float,
    gamma: float,
    tc: float,
) -> Dict[str, Any]:
    """Direct evaluation at (beta, gamma) + central-difference Jacobian (no re-optimization)."""
    step = M_mod._map_single_step(filtered_isos, float(beta), float(gamma), "fijo_impreso", float(tc), float(tc))
    if step is None:
        return {
            "eval_ok": False,
            "residual_fp_recomp": None,
            "rss_norm_recomp": None,
            "r2_map_mediana": None,
            "r2_ms": None,
            "r2_chi": None,
            "jacobian_calculable": False,
            "jacobian_branch_jump": None,
            "jacobian_step": None,
            "cond_JF": None,
            "det_JF": None,
            "spectral_radius_JPhi": None,
        }

    fb = float(step["beta"] - beta)
    fg = float(step["gamma"] - gamma)
    resid_inf = float(max(abs(fb), abs(fg)))

    T_b, Ms = step["_ms_series"]
    T_a, chi = step["_chi_series"]
    ols_b = comun_mod._ols(np.log(tc - T_b), np.log(Ms))
    ols_g = comun_mod._ols(np.log(T_a - tc), np.log(chi))
    rss_norm = 0.5 * (float(ols_b["rss"]) / max(ols_b["n"], 1) + float(ols_g["rss"]) / max(ols_g["n"], 1))

    out: Dict[str, Any] = {
        "eval_ok": True,
        "residual_fp_recomp": resid_inf,
        "rss_norm_recomp": float(rss_norm),
        "r2_map_mediana": float(step["r2_map_mediana"]),
        "r2_ms": float(step["r2_ms"]),
        "r2_chi": float(step["r2_chi"]),
        "jacobian_calculable": False,
        "jacobian_branch_jump": None,
        "jacobian_step": None,
        "cond_JF": None,
        "det_JF": None,
        "spectral_radius_JPhi": None,
    }

    sig0 = (tuple(step["T_below_members"]), tuple(step["T_above_members"]))
    for h_rel in (1e-7, 1e-9):
        hb = h_rel * max(1.0, abs(beta))
        hg = h_rel * max(1.0, abs(gamma))
        sp_b = M_mod._map_single_step(filtered_isos, beta + hb, gamma, "fijo_impreso", tc, tc)
        sm_b = M_mod._map_single_step(filtered_isos, beta - hb, gamma, "fijo_impreso", tc, tc)
        sp_g = M_mod._map_single_step(filtered_isos, beta, gamma + hg, "fijo_impreso", tc, tc)
        sm_g = M_mod._map_single_step(filtered_isos, beta, gamma - hg, "fijo_impreso", tc, tc)
        if any(s is None for s in (sp_b, sm_b, sp_g, sm_g)):
            continue
        sigs = [(tuple(s["T_below_members"]), tuple(s["T_above_members"])) for s in (sp_b, sm_b, sp_g, sm_g)]
        branch_jump = any(sg != sig0 for sg in sigs)
        if branch_jump and h_rel == 1e-7:
            continue
        dPhi_db = np.array([(sp_b["beta"] - sm_b["beta"]) / (2.0 * hb), (sp_b["gamma"] - sm_b["gamma"]) / (2.0 * hb)], dtype=np.float64)
        dPhi_dg = np.array([(sp_g["beta"] - sm_g["beta"]) / (2.0 * hg), (sp_g["gamma"] - sm_g["gamma"]) / (2.0 * hg)], dtype=np.float64)
        J_Phi = np.column_stack([dPhi_db, dPhi_dg])
        J_F = J_Phi - np.eye(2, dtype=np.float64)
        sv = np.linalg.svd(J_F, compute_uv=False)
        cond = float(sv[0] / sv[1]) if sv[1] > 0.0 else float("inf")
        det = float(np.linalg.det(J_F))
        rho_phi = float(np.max(np.abs(np.linalg.eigvals(J_Phi))))
        out.update(
            {
                "jacobian_calculable": True,
                "jacobian_branch_jump": bool(branch_jump),
                "jacobian_step": h_rel,
                "cond_JF": cond if math.isfinite(cond) else None,
                "det_JF": det,
                "spectral_radius_JPhi": rho_phi,
            }
        )
        break
    return out


def _physical_plausibility(beta: float, gamma: float, M_mod: Any) -> Dict[str, Any]:
    in_hard = bool(M_mod.BETA_RANGE[0] < beta < M_mod.BETA_RANGE[1] and M_mod.GAMMA_RANGE[0] < gamma < M_mod.GAMMA_RANGE[1])
    in_phys = bool(PHYS_BETA_BOX[0] <= beta <= PHYS_BETA_BOX[1] and PHYS_GAMMA_BOX[0] <= gamma <= PHYS_GAMMA_BOX[1])
    best_name, best_dist = min(
        ((name, float(max(abs(beta - ub), abs(gamma - ug)))) for name, ub, ug in UNIVERSALITY_CLASSES),
        key=lambda t: t[1],
    )
    return {
        "in_hard_range": in_hard,
        "in_physical_box": in_phys,
        "nearest_uclass": best_name,
        "dist_linf_nearest_uclass": best_dist,
    }


def _compute_continuity_metrics(
    tc: float,
    beta: float,
    gamma: float,
    clusters_by_tc: Dict[float, List[Tuple[float, float]]],
    med_dbeta: float,
    med_dgamma: float,
) -> Dict[str, Any]:
    """Continuity metric along the Tc grid (step 0.25 K)."""
    prev_tc = round(tc - 0.25, 6)
    next_tc = round(tc + 0.25, 6)

    def _nearest(t_nbr: float) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        pts = clusters_by_tc.get(t_nbr, [])
        if not pts:
            return None, None, None
        best_dg = min(abs(gamma - g) for _, g in pts)
        best_db = min(abs(beta - b) for b, _ in pts)
        best_linf = min(max(abs(beta - b), abs(gamma - g)) for b, g in pts)
        return float(best_db), float(best_dg), float(best_linf)

    db_prev, dg_prev, linf_prev = _nearest(prev_tc)
    db_next, dg_next, linf_next = _nearest(next_tc)

    dg_cands = [x for x in (dg_prev, dg_next) if x is not None]
    linf_cands = [x for x in (linf_prev, linf_next) if x is not None]
    min_dg = min(dg_cands) if dg_cands else None
    min_linf = min(linf_cands) if linf_cands else None

    scale_g = max(med_dgamma, 1e-3)
    scale_b = max(med_dbeta, 1e-3)
    thr_g = max(3.0 * scale_g, 0.05)
    thr_b = max(3.0 * scale_b, 0.03)
    ratio_g = (min_dg / scale_g) if min_dg is not None else None

    def _connected_one_step(b_cur: float, g_cur: float, t_target: float) -> Optional[Tuple[float, float]]:
        pts = clusters_by_tc.get(t_target, [])
        matches = [(b2, g2) for b2, g2 in pts if abs(g2 - g_cur) <= thr_g and abs(b2 - b_cur) <= thr_b]
        if not matches:
            return None
        return min(matches, key=lambda p: max(abs(p[0] - b_cur), abs(p[1] - g_cur)))

    conn_prev = _connected_one_step(beta, gamma, prev_tc) is not None
    conn_next = _connected_one_step(beta, gamma, next_tc) is not None

    run_len = 1
    b_cur, g_cur, t_cur = beta, gamma, tc
    while True:
        t_step = round(t_cur - 0.25, 6)
        nxt = _connected_one_step(b_cur, g_cur, t_step)
        if nxt is None:
            break
        run_len += 1
        b_cur, g_cur, t_cur = nxt[0], nxt[1], t_step
    b_cur, g_cur, t_cur = beta, gamma, tc
    while True:
        t_step = round(t_cur + 0.25, 6)
        nxt = _connected_one_step(b_cur, g_cur, t_step)
        if nxt is None:
            break
        run_len += 1
        b_cur, g_cur, t_cur = nxt[0], nxt[1], t_step

    if conn_prev and conn_next:
        cls = "continua_bilateral"
    elif conn_prev or conn_next:
        cls = "borde_de_rama"
    else:
        cls = "aislada"

    return {
        "scenario_median_dgamma": float(med_dgamma),
        "scenario_median_dbeta": float(med_dbeta),
        "min_dgamma_prev": dg_prev,
        "min_dgamma_next": dg_next,
        "min_dgamma_neighbor": min_dg,
        "min_dlinf_neighbor": min_linf,
        "continuity_ratio_gamma": ratio_g,
        "connected_prev": conn_prev,
        "connected_next": conn_next,
        "branch_run_length": run_len,
        "continuity_class": cls,
    }


def _fmt(v: Any, dec: int = 4) -> str:
    if v is None or not isfinite_num(v):
        return "-"
    return f"{float(v):.{dec}f}"


def _fmt_e(v: Any) -> str:
    if v is None or not isfinite_num(v):
        return "-"
    return f"{float(v):.3e}"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Characterize all branches for multiplicity rows (S25.1).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--ms-dir", type=Path, required=True, help="Directory containing multiarranque_por_fila.csv and multiarranque_clusters.csv")
    parser.add_argument("--exp-dir", type=Path, required=True, help="Directory containing exp_por_fila.csv and exp_clusters.csv")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    ms_dir = args.ms_dir.resolve()
    exp_dir = args.exp_dir.resolve()
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)
    inputs_dir = (pkg_dir / "inputs").resolve()

    for req in (
        pkg_dir / "reproduccion/_bloques.py",
        inputs_dir / "isotermas_fig1.csv",
        ms_dir / "multiarranque_por_fila.csv",
        ms_dir / "multiarranque_clusters.csv",
        exp_dir / "exp_por_fila.csv",
        exp_dir / "exp_clusters.csv",
        args.protocol.resolve(),
    ):
        if not req.is_file():
            raise SystemExit(f"ERROR: required input not found: {req}")

    proto_sha = sha256_file(args.protocol.resolve())
    configure_pkg_env(pkg_dir, out_dir)

    from reproduccion import _bloques as B
    from reproduccion import _comun as comun
    from reproduccion import _isotermas as IV
    from reproduccion import _map as M_mod

    isos_hc, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    h_max_exp = max(float(np.max(iso["H_Oe"])) for iso in isos_hc)
    m_max_exp = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    noise_by_T = {iso["T_K"]: comun._empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in isos_hc}
    window_hmin = {"20-40": 20000.0, "30-40": 30000.0}

    syn_rows = load_csv_rows(ms_dir / "multiarranque_por_fila.csv")
    syn_clusters = load_csv_rows(ms_dir / "multiarranque_clusters.csv")
    exp_rows = load_csv_rows(exp_dir / "exp_por_fila.csv")
    exp_clusters = load_csv_rows(exp_dir / "exp_clusters.csv")

    syn_clusters_by_row: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    syn_pts_by_sw: Dict[Tuple[str, str, str, str, str], Dict[float, List[Tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for c in syn_clusters:
        r_id = int(c["row_1based"])
        syn_clusters_by_row[r_id].append(c)
        sw = (c["escenario"], c["verdad"], c["grilla"], c["variante"], c["ventana"])
        syn_pts_by_sw[sw][round(float(c["Tc"]), 6)].append((float(c["beta"]), float(c["gamma"])))

    exp_clusters_by_row: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    exp_pts_by_w: Dict[str, Dict[float, List[Tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for c in exp_clusters:
        r_id = int(c["row_1based"])
        exp_clusters_by_row[r_id].append(c)
        exp_pts_by_w[c["ventana"]][round(float(c["Tc"]), 6)].append((float(c["beta"]), float(c["gamma"])))

    def _median_steps_from_series(tc_to_bg: Dict[float, Tuple[float, float]]) -> Tuple[float, float]:
        tcs = sorted(tc_to_bg.keys())
        dbs, dgs = [], []
        for t1, t2 in zip(tcs[:-1], tcs[1:]):
            if abs((t2 - t1) - 0.25) < 1e-6:
                b1, g1 = tc_to_bg[t1]
                b2, g2 = tc_to_bg[t2]
                dbs.append(abs(b2 - b1))
                dgs.append(abs(g2 - g1))
        mb = float(np.median(dbs)) if dbs else 0.01
        mg = float(np.median(dgs)) if dgs else 0.05
        return mb, mg

    syn_p2_series: Dict[Tuple[str, str, str, str, str], Dict[float, Tuple[float, float]]] = defaultdict(dict)
    for r in syn_rows:
        r_id = int(r["row_1based"])
        cls = syn_clusters_by_row.get(r_id, [])
        if cls:
            best_p2 = min(cls, key=lambda c: (float(c["rss_norm"]), float(c["residual_fp"]), int(c["min_seed_idx"])))
            sw = (r["escenario"], r["verdad"], r["grilla"], r["variante"], r["ventana"])
            syn_p2_series[sw][round(float(r["Tc"]), 6)] = (float(best_p2["beta"]), float(best_p2["gamma"]))

    syn_medians: Dict[Tuple[str, str, str, str, str], Tuple[float, float]] = {
        sw: _median_steps_from_series(series) for sw, series in syn_p2_series.items()
    }

    exp_p2_series: Dict[str, Dict[float, Tuple[float, float]]] = defaultdict(dict)
    for r in exp_rows:
        if r["p2_converged"] == "True":
            exp_p2_series[r["ventana"]][round(float(r["Tc"]), 6)] = (float(r["p2_beta"]), float(r["p2_gamma"]))
    exp_medians: Dict[str, Tuple[float, float]] = {w: _median_steps_from_series(s) for w, s in exp_p2_series.items()}

    filtered_cache: Dict[Tuple[str, Tuple[str, str, str, str], str], List[Tuple[float, np.ndarray, np.ndarray]]] = {}

    def _get_filtered(domain: str, sc_key: Tuple[str, str, str, str], wname: str) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        ck = (domain, sc_key, wname)
        if ck not in filtered_cache:
            if domain == "experimental":
                isos = isos_hc
            else:
                isos = reconstruct_scenario_isos(B, isos_hc, h_max_exp, m_max_exp, noise_by_T, *sc_key)
            filtered_cache[ck] = B._build_filtered(isos, window_hmin[wname], B.H_MAX)
        return filtered_cache[ck]

    ramas_rows: List[Dict[str, Any]] = []
    priority_rows_detail: List[Dict[str, Any]] = []

    syn_mult_rows = [r for r in syn_rows if int(r["n_distinct_fixed_points"]) >= 2]
    for r in syn_mult_rows:
        r_id = int(r["row_1based"])
        sc_key = (r["escenario"], r["verdad"], r["grilla"], r["variante"])
        tc = float(r["Tc"])
        wname = r["ventana"]
        sw = (*sc_key, wname)
        med_b, med_g = syn_medians[sw]
        filtered = _get_filtered("sintetico", sc_key, wname)

        cls = syn_clusters_by_row[r_id]
        cls_p2_sorted = sorted(cls, key=lambda c: (float(c["rss_norm"]), float(c["residual_fp"]), int(c["min_seed_idx"])))
        p2_rank_map = {int(c["min_seed_idx"]): rank for rank, c in enumerate(cls_p2_sorted, start=1)}

        ref_b = parse_float_exact(r["ref_beta"])
        ref_g = parse_float_exact(r["ref_gamma"])
        ref_conv = r["ref_converged"] == "True"

        row_branch_records: List[Dict[str, Any]] = []
        for c in cls:
            b = float(c["beta"])
            g = float(c["gamma"])
            ev = _direct_eval_and_jacobian(M_mod, comun, filtered, b, g, tc)
            cont = _compute_continuity_metrics(tc, b, g, syn_pts_by_sw[sw], med_b, med_g)
            phys = _physical_plausibility(b, g, M_mod)
            seed_ids = ast.literal_eval(c["seed_indices"])
            min_seed = int(c["min_seed_idx"])
            n_seeds = int(c["n_seeds"])
            rank_p1 = int(c["cluster_rank"])
            rank_p2 = p2_rank_map[min_seed]
            matches_off = bool(ref_conv and isfinite_num(ref_b) and isfinite_num(ref_g) and max(abs(b - ref_b), abs(g - ref_g)) <= 1e-3)

            rec = {
                "domain": "sintetico",
                "row_1based": r_id,
                "escenario": sc_key[0],
                "verdad": sc_key[1],
                "grilla": sc_key[2],
                "variante": sc_key[3],
                "Tc": tc,
                "ventana": wname,
                "n_distinct_fixed_points": int(r["n_distinct_fixed_points"]),
                "n_distinct_admissible": int(r["n_distinct_admissible"]),
                "cluster_rank_p1": rank_p1,
                "cluster_rank_p2": rank_p2,
                "selected_by_p1": rank_p1 == 1,
                "selected_by_p2": rank_p2 == 1,
                "matches_official": matches_off,
                "official_in_basin": 0 in seed_ids,
                "beta": b,
                "gamma": g,
                "residual_fp": float(c["residual_fp"]),
                "rss_norm": float(c["rss_norm"]),
                "r2_map_mediana": ev["r2_map_mediana"],
                "r2_ms": ev["r2_ms"],
                "r2_chi": ev["r2_chi"],
                "cond_JF": ev["cond_JF"],
                "det_JF": ev["det_JF"],
                "spectral_radius_JPhi": ev["spectral_radius_JPhi"],
                "jacobian_branch_jump": ev["jacobian_branch_jump"],
                "n_seeds": n_seeds,
                "basin_fraction": n_seeds / 17.0,
                "min_seed_idx": min_seed,
                "seed_indices": str(seed_ids),
                "n_below": int(c["n_below"]),
                "n_above": int(c["n_above"]),
                "admisible": c["admisible"] == "True",
                "motivos": c["motivos"],
                **cont,
                **phys,
            }
            ramas_rows.append(rec)
            row_branch_records.append(rec)

        if int(r["n_distinct_admissible"]) >= 2:
            priority_rows_detail.append(
                {
                    "domain": "sintetico",
                    "row_1based": r_id,
                    "scenario": "/".join(sc_key),
                    "Tc": tc,
                    "ventana": wname,
                    "n_distinct_fixed_points": int(r["n_distinct_fixed_points"]),
                    "n_distinct_admissible": int(r["n_distinct_admissible"]),
                    "ref_converged": ref_conv,
                    "ref_admisible": r["ref_admisible"] == "True",
                    "branches": row_branch_records,
                }
            )

    exp_mult_rows = [r for r in exp_rows if int(r["n_distinct_fixed_points"]) >= 2]
    for r in exp_mult_rows:
        r_id = int(r["row_1based"])
        tc = float(r["Tc"])
        wname = r["ventana"]
        med_b, med_g = exp_medians[wname]
        filtered = _get_filtered("experimental", ("EXP", "EuIn2P2", "G-exp", ""), wname)
        cls = exp_clusters_by_row[r_id]
        off_b = parse_float_exact(r["off_beta"])
        off_g = parse_float_exact(r["off_gamma"])
        off_conv = r["off_converged"] == "True"

        row_branch_records = []
        for c in cls:
            b = float(c["beta"])
            g = float(c["gamma"])
            ev = _direct_eval_and_jacobian(M_mod, comun, filtered, b, g, tc)
            cont = _compute_continuity_metrics(tc, b, g, exp_pts_by_w[wname], med_b, med_g)
            phys = _physical_plausibility(b, g, M_mod)
            seed_ids = ast.literal_eval(c["seed_indices"])
            min_seed = int(c["min_seed_idx"])
            n_seeds = int(c["n_seeds"])
            rank_p1 = int(c["cluster_rank_p1"])
            rank_p2 = int(c["cluster_rank_p2"])
            matches_off = bool(off_conv and isfinite_num(off_b) and isfinite_num(off_g) and max(abs(b - off_b), abs(g - off_g)) <= 1e-3)

            rec = {
                "domain": "experimental",
                "row_1based": r_id,
                "escenario": "EXP",
                "verdad": "EuIn2P2",
                "grilla": "G-exp",
                "variante": "",
                "Tc": tc,
                "ventana": wname,
                "n_distinct_fixed_points": int(r["n_distinct_fixed_points"]),
                "n_distinct_admissible": int(r["n_distinct_admissible"]),
                "cluster_rank_p1": rank_p1,
                "cluster_rank_p2": rank_p2,
                "selected_by_p1": rank_p1 == 1,
                "selected_by_p2": rank_p2 == 1,
                "matches_official": matches_off,
                "official_in_basin": 0 in seed_ids,
                "beta": b,
                "gamma": g,
                "residual_fp": float(c["residual_fp"]),
                "rss_norm": float(c["rss_norm"]),
                "r2_map_mediana": ev["r2_map_mediana"],
                "r2_ms": ev["r2_ms"],
                "r2_chi": ev["r2_chi"],
                "cond_JF": ev["cond_JF"],
                "det_JF": ev["det_JF"],
                "spectral_radius_JPhi": ev["spectral_radius_JPhi"],
                "jacobian_branch_jump": ev["jacobian_branch_jump"],
                "n_seeds": n_seeds,
                "basin_fraction": n_seeds / 17.0,
                "min_seed_idx": min_seed,
                "seed_indices": str(seed_ids),
                "n_below": int(c["n_below"]),
                "n_above": int(c["n_above"]),
                "admisible": c["admisible"] == "True",
                "motivos": c["motivos"],
                **cont,
                **phys,
            }
            ramas_rows.append(rec)
            row_branch_records.append(rec)

        if int(r["n_distinct_admissible"]) >= 2:
            priority_rows_detail.append(
                {
                    "domain": "experimental",
                    "row_1based": r_id,
                    "scenario": "EXP/EuIn2P2/G-exp/",
                    "Tc": tc,
                    "ventana": wname,
                    "n_distinct_fixed_points": int(r["n_distinct_fixed_points"]),
                    "n_distinct_admissible": int(r["n_distinct_admissible"]),
                    "ref_converged": off_conv,
                    "ref_admisible": r["off_admisible"] == "True",
                    "branches": row_branch_records,
                }
            )

    syn_row_by_id = {int(r["row_1based"]): r for r in syn_rows}
    xplat_multistart_summary: List[Dict[str, Any]] = []
    for rid in XPLAT_ROWS:
        r = syn_row_by_id[rid]
        cls = syn_clusters_by_row.get(rid, [])
        cls_p2 = sorted(cls, key=lambda c: (float(c["rss_norm"]), float(c["residual_fp"]), int(c["min_seed_idx"])))
        xplat_multistart_summary.append(
            {
                "row_1based": rid,
                "scenario": f"{r['escenario']}/{r['verdad']}/{r['grilla']}/{r['variante']}",
                "Tc": float(r["Tc"]),
                "ventana": r["ventana"],
                "ref_estado_3": r["ref_estado_3"],
                "n_starts_converged": int(r["n_starts_converged"]),
                "n_distinct_fixed_points": int(r["n_distinct_fixed_points"]),
                "n_distinct_admissible": int(r["n_distinct_admissible"]),
                "p1_selected": {
                    "beta": parse_float_exact(r["sel_beta"]),
                    "gamma": parse_float_exact(r["sel_gamma"]),
                    "admisible": r["sel_admisible"] == "True",
                    "estado_3": r["sel_estado_3"],
                    "n_seeds": int(r["sel_n_seeds_in_cluster"]),
                },
                "p2_selected": (
                    {
                        "beta": float(cls_p2[0]["beta"]),
                        "gamma": float(cls_p2[0]["gamma"]),
                        "admisible": cls_p2[0]["admisible"] == "True",
                        "rss_norm": float(cls_p2[0]["rss_norm"]),
                        "residual_fp": float(cls_p2[0]["residual_fp"]),
                        "n_seeds": int(cls_p2[0]["n_seeds"]),
                    }
                    if cls_p2
                    else None
                ),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ramas.csv"
    json_path = out_dir / "ramas.json"
    md_path = out_dir / "RAMAS.md"

    if ramas_rows:
        write_csv_canonical(csv_path, ramas_rows, list(ramas_rows[0].keys()))

    cont_counts: Dict[str, int] = defaultdict(int)
    for rec in ramas_rows:
        cont_counts[rec["continuity_class"]] += 1

    elapsed = round(time.perf_counter() - t0, 4)
    payload = {
        "schema_version": "s25_1_ramas_v1.0",
        "protocol_sha256": proto_sha,
        "elapsed_s": elapsed,
        "totals": {
            "n_synthetic_mult_rows": len(syn_mult_rows),
            "n_experimental_mult_rows": len(exp_mult_rows),
            "n_total_mult_rows": len(syn_mult_rows) + len(exp_mult_rows),
            "n_total_branch_records": len(ramas_rows),
            "n_priority_rows_ge_2_admissible": len(priority_rows_detail),
            "n_branches_in_hard_range": sum(1 for x in ramas_rows if x["in_hard_range"]),
            "n_branches_in_physical_box": sum(1 for x in ramas_rows if x["in_physical_box"]),
            "n_branches_picard_stable_rho_lt_1": sum(
                1 for x in ramas_rows if isfinite_num(x["spectral_radius_JPhi"]) and float(x["spectral_radius_JPhi"]) < 1.0
            ),
            "continuity_class_counts": dict(sorted(cont_counts.items())),
        },
        "priority_rows_ge_2_admissible": priority_rows_detail,
        "xplat_7_rows_multistart": xplat_multistart_summary,
        "branches": ramas_rows,
    }
    json_path.write_text(json.dumps(json_clean(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tot = payload["totals"]
    md: List[str] = [
        "# Fixed-Point Branch Characterization (`RAMAS.md`, S25.1)",
        "",
        f"- **Protocol file SHA-256:** `{proto_sha}`",
        f"- **Generated by:** `s25/caracterizar_ramas.py` (elapsed: `{elapsed} s`)",
        "",
        "## 1. Global Summary",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Synthetic rows with multiplicity (`>= 2` fixed points) | `{tot['n_synthetic_mult_rows']}` |",
        f"| Experimental rows with multiplicity (`>= 2` fixed points) | `{tot['n_experimental_mult_rows']}` |",
        f"| Total characterized branches | `{tot['n_total_branch_records']}` |",
        f"| Priority rows with `>= 2` admissible roots | `{tot['n_priority_rows_ge_2_admissible']}` |",
        f"| Branches inside hard range | `{tot['n_branches_in_hard_range']}` / `{tot['n_total_branch_records']}` |",
        f"| Branches inside physical box `[0.05, 1.50] x [0.20, 3.00]` | `{tot['n_branches_in_physical_box']}` / `{tot['n_total_branch_records']}` |",
        f"| Picard-stable branches (`rho(J_Phi) < 1`) | `{tot['n_branches_picard_stable_rho_lt_1']}` / `{tot['n_total_branch_records']}` |",
        f"| Continuity distribution | `{tot['continuity_class_counts']}` |",
        "",
        "## 2. Priority Rows with Two or More Admissible Roots",
        "",
    ]
    for item in priority_rows_detail:
        md.append(f"### Row `{item['row_1based']}` ({item['domain']}) - `{item['scenario']}`, `Tc = {item['Tc']} K`, window `{item['ventana']}`")
        md.append("")
        md.append("| Rank P1/P2 | Official | `beta` | `gamma` | `residual_fp` | `rss_norm` | `cond(J_F)` | `rho(J_Phi)` | Basin | Support | Continuity | Physical box |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for b in item["branches"]:
            md.append(
                f"| P1:{b['cluster_rank_p1']}/P2:{b['cluster_rank_p2']} | `{b['matches_official']}` "
                f"| `{_fmt(b['beta'], 5)}` | `{_fmt(b['gamma'], 5)}` | `{_fmt_e(b['residual_fp'])}` | `{_fmt_e(b['rss_norm'])}` "
                f"| `{_fmt(b['cond_JF'], 1)}` | `{_fmt(b['spectral_radius_JPhi'], 3)}` "
                f"| `{b['n_seeds']}/17` | `{b['n_below']}/{b['n_above']}` "
                f"| `{b['continuity_class']}` (`L={b['branch_run_length']}`) | `{b['in_physical_box']}` |"
            )
        md.append("")

    md.extend(
        [
            "## 3. Multi-Start Behavior of the 7 Cross-Platform Sensitive Rows",
            "",
            "| Row | Scenario | `Tc` | Window | Ref state | Conv. (`/17`) | Clusters (`adm`) | P1 (`state`, `n`) | P2 (`adm`, `n`) |",
            "|---:|---|---:|---|---|---:|---:|---|---|",
        ]
    )
    for x in xplat_multistart_summary:
        p2s = x["p2_selected"]
        p2_txt = f"`adm={p2s['admisible']}`, `n={p2s['n_seeds']}`" if p2s else "`none`"
        md.append(
            f"| `{x['row_1based']}` | `{x['scenario']}` | `{x['Tc']}` | `{x['ventana']}` | `{x['ref_estado_3']}` "
            f"| `{x['n_starts_converged']}` | `{x['n_distinct_fixed_points']}` (`{x['n_distinct_admissible']}`) "
            f"| `{x['p1_selected']['estado_3']}`, `n={x['p1_selected']['n_seeds']}` | {p2_txt} |"
        )

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        f"caracterizar_ramas: syn_mult={len(syn_mult_rows)} exp_mult={len(exp_mult_rows)} "
        f"total_branches={len(ramas_rows)} priority_rows={len(priority_rows_detail)} elapsed={elapsed:.2f}s"
    )
    print(f"  wrote: {csv_path}, {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
