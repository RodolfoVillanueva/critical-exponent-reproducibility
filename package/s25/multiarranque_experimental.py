#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic 17-start study over the experimental MAP sweep (21 Tc x 2 windows = 42 fits).

Applies the exact same 17 preregistered starts and connected-components clustering
(``L_inf <= 1e-3``) to the 21 experimental Tc nodes (20.00..25.00 K, step 0.25 K)
across both field windows (20-40 and 30-40 kOe).

Evaluates BOTH tie-breaking rules:
- P1 (preregistered): ``(residual_fp, rss_norm, min_seed_idx)``
- P2 (post-hoc fit-quality primary): ``(rss_norm, residual_fp, min_seed_idx)``

Control mode (``--only-official``):
- Runs ONLY ``seed_idx = 0`` (``BETA0=0.365, GAMMA0=1.386``) and asserts identity
  against ``--ref-dir/datos/v3/perfil_D_exp.csv``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    EPS_CLUSTER,
    build_preregistered_starts,
    configure_pkg_env,
    isfinite_num,
    json_clean,
    load_csv_rows,
    resolve_ref_dir,
    sha256_file,
    three_state_label,
    validate_external_out_dir,
    write_csv_canonical,
)

PERFIL_D_EXP_COLS = [
    "Tc",
    "D_exp",
    "gamma_20",
    "gamma_30",
    "n_below_20",
    "n_above_20",
    "n_below_30",
    "n_above_30",
    "T_below_20",
    "T_above_20",
    "T_below_30",
    "T_above_30",
]


def _compute_rss_norm(comun_mod: Any, res: Dict[str, Any], tc: float) -> float:
    """Compute rss_norm identically to ``reproduccion/_map.py``."""
    ms_series = res.get("_ms_series")
    chi_series = res.get("_chi_series")
    if not ms_series or not chi_series:
        return float("inf")
    T_b, Ms = ms_series
    T_a, chi = chi_series
    dt_b = float(tc) - np.asarray(T_b, dtype=np.float64)
    dt_a = np.asarray(T_a, dtype=np.float64) - float(tc)
    if np.any(dt_b <= 0.0) or np.any(dt_a <= 0.0) or np.any(Ms <= 0.0) or np.any(chi <= 0.0):
        return float("inf")
    fb = comun_mod._ols(np.log(dt_b), np.log(Ms))
    fg = comun_mod._ols(np.log(dt_a), np.log(chi))
    if not (isfinite_num(fb["rss"]) and isfinite_num(fg["rss"])):
        return float("inf")
    return float(0.5 * (fb["rss"] / max(fb["n"], 1) + fg["rss"] / max(fg["n"], 1)))


def _cluster_converged_runs_dual(
    conv_runs: List[Dict[str, Any]],
    eps: float = EPS_CLUSTER,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Connected-components clustering (L_inf <= eps), ranked under P1 and P2."""
    n = len(conv_runs)
    if n == 0:
        return [], []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n):
        bi, gi = conv_runs[i]["beta"], conv_runs[i]["gamma"]
        for j in range(i + 1, n):
            bj, gj = conv_runs[j]["beta"], conv_runs[j]["gamma"]
            if max(abs(bi - bj), abs(gi - gj)) <= eps:
                union(i, j)

    groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(conv_runs[i])

    raw_clusters: List[Dict[str, Any]] = []
    for members in groups.values():
        rep_p1 = sorted(members, key=lambda r: (r["residual_fp"], r["rss_norm"], r["seed_idx"]))[0]
        rep_p2 = sorted(members, key=lambda r: (r["rss_norm"], r["residual_fp"], r["seed_idx"]))[0]
        min_seed_idx = min(m["seed_idx"] for m in members)
        seed_ids = sorted(m["seed_idx"] for m in members)
        diam_b = max(m["beta"] for m in members) - min(m["beta"] for m in members)
        diam_g = max(m["gamma"] for m in members) - min(m["gamma"] for m in members)
        raw_clusters.append(
            {
                "rep_p1": rep_p1,
                "rep_p2": rep_p2,
                "min_seed_idx": min_seed_idx,
                "n_seeds": len(members),
                "seed_indices": seed_ids,
                "diameter_linf": float(max(diam_b, diam_g)),
            }
        )

    clusters_p1 = sorted(
        raw_clusters,
        key=lambda c: (c["rep_p1"]["residual_fp"], c["rep_p1"]["rss_norm"], c["min_seed_idx"]),
    )
    clusters_p2 = sorted(
        raw_clusters,
        key=lambda c: (c["rep_p2"]["rss_norm"], c["rep_p2"]["residual_fp"], c["min_seed_idx"]),
    )
    return clusters_p1, clusters_p2


def _build_perfil_d_exp_rows(selected_by_tc: Dict[float, Dict[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Build perfil_D_exp rows identically to ``reproduccion/ejecutar.py``."""
    perfil_d: List[Dict[str, Any]] = []
    for tc in sorted(selected_by_tc.keys()):
        r20 = selected_by_tc[tc].get("20-40")
        r30 = selected_by_tc[tc].get("30-40")
        if r20 and r30 and r20["admisible"] and r30["admisible"]:
            perfil_d.append(
                {
                    "Tc": float(tc),
                    "D_exp": float(r30["gamma"]) - float(r20["gamma"]),
                    "gamma_20": float(r20["gamma"]),
                    "gamma_30": float(r30["gamma"]),
                    "n_below_20": int(r20["n_below"]),
                    "n_above_20": int(r20["n_above"]),
                    "n_below_30": int(r30["n_below"]),
                    "n_above_30": int(r30["n_above"]),
                    "T_below_20": r20["T_below_members"],
                    "T_above_20": r20["T_above_members"],
                    "T_below_30": r30["T_below_members"],
                    "T_above_30": r30["T_above_members"],
                }
            )
    return perfil_d


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="17-start study over experimental MAP sweep (21 Tc x 2 windows = 42 fits).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--ref-dir", type=Path, default=None, help="Directory with datos/v3/perfil_D_exp.csv (default: <pkg-dir>/reference)")
    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory.")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "--only-official",
        action="store_true",
        help="Control mode: run ONLY seed_idx=0 and verify identity of perfil_D_exp.csv.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    ref_dir = resolve_ref_dir(pkg_dir, args.ref_dir)
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)
    inputs_dir = (pkg_dir / "inputs").resolve()
    ref_perfil_path = ref_dir / "datos/v3/perfil_D_exp.csv"

    for req in (pkg_dir / "reproduccion/_bloques.py", inputs_dir / "isotermas_fig1.csv", ref_perfil_path, args.protocol.resolve()):
        if not req.is_file():
            raise SystemExit(f"ERROR: required input not found: {req}")

    proto_sha = sha256_file(args.protocol.resolve())
    configure_pkg_env(pkg_dir, out_dir)

    from reproduccion import _bloques as B
    from reproduccion import _comun as comun
    from reproduccion import _isotermas as IV
    from reproduccion import _map as M_mod

    isos_hc, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    tc_grid = [20.0 + 0.25 * k for k in range(21)]
    starts = build_preregistered_starts(only_official=args.only_official)

    exp_items: List[Dict[str, Any]] = []
    sel_p1_by_tc: Dict[float, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    sel_p2_by_tc: Dict[float, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    sel_off_by_tc: Dict[float, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    row_idx = 0
    for tc in tc_grid:
        for wname, hmin in B.WINDOWS:
            row_idx += 1
            official_rec: Optional[Dict[str, Any]] = None
            conv_runs: List[Dict[str, Any]] = []
            for seed_idx, seed_label, b0, g0 in starts:
                res = M_mod.fit_map_iterativo(
                    isos_hc,
                    T_min=B.T_MIN,
                    T_max=B.T_MAX,
                    H_min_Oe=float(hmin),
                    H_max_Oe=B.H_MAX,
                    tc_mode="fijo_impreso",
                    tc_fixed=float(tc),
                    beta_0=float(b0),
                    gamma_0=float(g0),
                )
                adm, reasons = M_mod.evaluate_admissibility(res)
                mem = M_mod.soporte_members(res)
                rfp = float(res["residual_fp"]) if isfinite_num(res.get("residual_fp")) else float("inf")
                rss_n = _compute_rss_norm(comun, res, tc) if res["converged"] else float("inf")
                rec = {
                    "seed_idx": int(seed_idx),
                    "seed_label": seed_label,
                    "beta": float(res["beta"]),
                    "gamma": float(res["gamma"]),
                    "n_below": int(res["n_below"]),
                    "n_above": int(res["n_above"]),
                    "r2_map_mediana": float(res["r2_map_mediana"]),
                    "r2_ms": float(res["r2_ms"]),
                    "r2_chi": float(res["r2_chi"]),
                    "residual_fp": rfp,
                    "rss_norm": rss_n,
                    "n_iter": int(res["n_iter"]),
                    "converged": bool(res["converged"]),
                    "admisible": bool(adm),
                    "motivos": list(reasons),
                    "T_below_members": mem["T_below_members"],
                    "T_above_members": mem["T_above_members"],
                }
                if seed_idx == 0:
                    official_rec = rec
                if rec["converged"]:
                    conv_runs.append(rec)

            assert official_rec is not None
            clusters_p1, clusters_p2 = _cluster_converged_runs_dual(conv_runs, eps=EPS_CLUSTER)

            if clusters_p1:
                sel_p1 = clusters_p1[0]["rep_p1"]
                sel_p1_min_seed = clusters_p1[0]["min_seed_idx"]
                sel_p1_n_seeds = clusters_p1[0]["n_seeds"]
                sel_p2 = clusters_p2[0]["rep_p2"]
                sel_p2_min_seed = clusters_p2[0]["min_seed_idx"]
                sel_p2_n_seeds = clusters_p2[0]["n_seeds"]
            else:
                sel_p1 = official_rec
                sel_p1_min_seed = 0
                sel_p1_n_seeds = 0
                sel_p2 = official_rec
                sel_p2_min_seed = 0
                sel_p2_n_seeds = 0

            sel_off_by_tc[float(tc)][wname] = official_rec
            sel_p1_by_tc[float(tc)][wname] = sel_p1
            sel_p2_by_tc[float(tc)][wname] = sel_p2

            exp_items.append(
                {
                    "row_1based": row_idx,
                    "Tc": float(tc),
                    "ventana": wname,
                    "n_starts_total": len(starts),
                    "n_starts_converged": len(conv_runs),
                    "n_distinct_fixed_points": len(clusters_p1),
                    "n_distinct_admissible": sum(1 for c in clusters_p1 if c["rep_p1"]["admisible"]),
                    "official": official_rec,
                    "sel_p1": sel_p1,
                    "sel_p1_min_seed_idx": sel_p1_min_seed,
                    "sel_p1_n_seeds": sel_p1_n_seeds,
                    "sel_p2": sel_p2,
                    "sel_p2_min_seed_idx": sel_p2_min_seed,
                    "sel_p2_n_seeds": sel_p2_n_seeds,
                    "clusters_p1": clusters_p1,
                    "clusters_p2": clusters_p2,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_official:
        perfil_ctrl = _build_perfil_d_exp_rows(sel_off_by_tc)
        cand_path = out_dir / "perfil_D_exp.csv"
        write_csv_canonical(cand_path, perfil_ctrl, PERFIL_D_EXP_COLS)
        rb = ref_perfil_path.read_bytes()
        cb = cand_path.read_bytes()
        byte_eq = rb == cb
        eol_eq = rb.replace(b"\r\n", b"\n") == cb.replace(b"\r\n", b"\n")
        ref_rows = load_csv_rows(ref_perfil_path)
        num_eq = len(ref_rows) == len(perfil_ctrl) and all(
            abs(float(rr["D_exp"]) - float(cr["D_exp"])) <= 1e-9 for rr, cr in zip(ref_rows, perfil_ctrl)
        )
        elapsed = round(time.perf_counter() - t0, 4)
        ctrl_rep = {
            "mode": "exp_only_official_control",
            "protocol_sha256": proto_sha,
            "n_rows_sweep": len(exp_items),
            "n_pairs": len(perfil_ctrl),
            "perfil_D_exp_byte_identical": byte_eq,
            "eol_normalized_identical": eol_eq,
            "numeric_equivalent_1e9": num_eq,
            "sha256_ref": hashlib.sha256(rb).hexdigest(),
            "sha256_cand": hashlib.sha256(cb).hexdigest(),
            "bytes_ref": len(rb),
            "bytes_cand": len(cb),
            "elapsed_s": elapsed,
        }
        rep_path = out_dir / "control_report.json"
        rep_path.write_text(json.dumps(json_clean(ctrl_rep), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"multiarranque_experimental --only-official: perfil_D_exp_byte_identical={byte_eq} "
            f"numeric_equivalent={num_eq} n_pairs={len(perfil_ctrl)} elapsed={elapsed:.2f}s"
        )
        print(f"  wrote: {rep_path}")
        if not (eol_eq or num_eq):
            raise SystemExit("ERROR: --only-official control FAILED (perfil_D_exp.csv does not match reference).")
        return 0

    perfil_p1 = _build_perfil_d_exp_rows(sel_p1_by_tc)
    perfil_p2 = _build_perfil_d_exp_rows(sel_p2_by_tc)
    write_csv_canonical(out_dir / "perfil_D_exp_P1.csv", perfil_p1, PERFIL_D_EXP_COLS)
    write_csv_canonical(out_dir / "perfil_D_exp_P2.csv", perfil_p2, PERFIL_D_EXP_COLS)

    per_row_csv: List[Dict[str, Any]] = []
    clusters_csv: List[Dict[str, Any]] = []
    node_multiplicity: List[Dict[str, Any]] = []

    for item in exp_items:
        off = item["official"]
        p1 = item["sel_p1"]
        p2 = item["sel_p2"]
        d_p1_off = float(max(abs(p1["beta"] - off["beta"]), abs(p1["gamma"] - off["gamma"])))
        d_p2_off = float(max(abs(p2["beta"] - off["beta"]), abs(p2["gamma"] - off["gamma"])))
        d_p1_p2 = float(max(abs(p1["beta"] - p2["beta"]), abs(p1["gamma"] - p2["gamma"])))

        per_row_csv.append(
            {
                "row_1based": item["row_1based"],
                "Tc": item["Tc"],
                "ventana": item["ventana"],
                "n_starts_total": item["n_starts_total"],
                "n_starts_converged": item["n_starts_converged"],
                "n_distinct_fixed_points": item["n_distinct_fixed_points"],
                "n_distinct_admissible": item["n_distinct_admissible"],
                "off_beta": off["beta"],
                "off_gamma": off["gamma"],
                "off_residual_fp": off["residual_fp"] if isfinite_num(off["residual_fp"]) else "",
                "off_rss_norm": off["rss_norm"] if isfinite_num(off["rss_norm"]) else "",
                "off_n_below": off["n_below"],
                "off_n_above": off["n_above"],
                "off_converged": off["converged"],
                "off_admisible": off["admisible"],
                "off_estado_3": three_state_label(off["converged"], off["admisible"]),
                "p1_beta": p1["beta"],
                "p1_gamma": p1["gamma"],
                "p1_residual_fp": p1["residual_fp"] if isfinite_num(p1["residual_fp"]) else "",
                "p1_rss_norm": p1["rss_norm"] if isfinite_num(p1["rss_norm"]) else "",
                "p1_min_seed_idx": item["sel_p1_min_seed_idx"],
                "p1_n_seeds": item["sel_p1_n_seeds"],
                "p1_n_below": p1["n_below"],
                "p1_n_above": p1["n_above"],
                "p1_converged": p1["converged"],
                "p1_admisible": p1["admisible"],
                "p1_estado_3": three_state_label(p1["converged"], p1["admisible"]),
                "p1_motivos": str(p1["motivos"]),
                "p2_beta": p2["beta"],
                "p2_gamma": p2["gamma"],
                "p2_residual_fp": p2["residual_fp"] if isfinite_num(p2["residual_fp"]) else "",
                "p2_rss_norm": p2["rss_norm"] if isfinite_num(p2["rss_norm"]) else "",
                "p2_min_seed_idx": item["sel_p2_min_seed_idx"],
                "p2_n_seeds": item["sel_p2_n_seeds"],
                "p2_n_below": p2["n_below"],
                "p2_n_above": p2["n_above"],
                "p2_converged": p2["converged"],
                "p2_admisible": p2["admisible"],
                "p2_estado_3": three_state_label(p2["converged"], p2["admisible"]),
                "p2_motivos": str(p2["motivos"]),
                "dist_p1_vs_off": d_p1_off,
                "dist_p2_vs_off": d_p2_off,
                "dist_p1_vs_p2": d_p1_p2,
                "p1_differs_from_off": d_p1_off > EPS_CLUSTER,
                "p2_differs_from_off": d_p2_off > EPS_CLUSTER,
                "p1_differs_from_p2": d_p1_p2 > EPS_CLUSTER,
            }
        )

        p2_rank_by_min_seed = {c["min_seed_idx"]: rank for rank, c in enumerate(item["clusters_p2"], start=1)}
        for rank_p1, c in enumerate(item["clusters_p1"], start=1):
            rep = c["rep_p1"]
            rank_p2 = p2_rank_by_min_seed[c["min_seed_idx"]]
            clusters_csv.append(
                {
                    "row_1based": item["row_1based"],
                    "Tc": item["Tc"],
                    "ventana": item["ventana"],
                    "cluster_rank_p1": rank_p1,
                    "cluster_rank_p2": rank_p2,
                    "selected_by_p1": rank_p1 == 1,
                    "selected_by_p2": rank_p2 == 1,
                    "beta": rep["beta"],
                    "gamma": rep["gamma"],
                    "residual_fp": rep["residual_fp"],
                    "rss_norm": rep["rss_norm"],
                    "r2_map_mediana": rep["r2_map_mediana"],
                    "r2_ms": rep["r2_ms"],
                    "r2_chi": rep["r2_chi"],
                    "min_seed_idx": c["min_seed_idx"],
                    "n_seeds": c["n_seeds"],
                    "seed_indices": str(c["seed_indices"]),
                    "diameter_linf": c["diameter_linf"],
                    "n_below": rep["n_below"],
                    "n_above": rep["n_above"],
                    "admisible": rep["admisible"],
                    "motivos": str(rep["motivos"]),
                    "T_below_members": str(rep["T_below_members"]),
                    "T_above_members": str(rep["T_above_members"]),
                }
            )

    by_tc_items: Dict[float, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for item in exp_items:
        by_tc_items[item["Tc"]][item["ventana"]] = item

    ref_perfil_rows = load_csv_rows(ref_perfil_path)
    ref_D_exp = {float(r["Tc"]): float(r["D_exp"]) for r in ref_perfil_rows}
    p1_D_exp = {r["Tc"]: r["D_exp"] for r in perfil_p1}
    p2_D_exp = {r["Tc"]: r["D_exp"] for r in perfil_p2}

    for tc in tc_grid:
        i20 = by_tc_items[tc]["20-40"]
        i30 = by_tc_items[tc]["30-40"]
        node_multiplicity.append(
            {
                "Tc": tc,
                "n_fp_20": i20["n_distinct_fixed_points"],
                "n_adm_20": i20["n_distinct_admissible"],
                "n_fp_30": i30["n_distinct_fixed_points"],
                "n_adm_30": i30["n_distinct_admissible"],
                "has_multiplicity": (i20["n_distinct_fixed_points"] >= 2) or (i30["n_distinct_fixed_points"] >= 2),
                "D_exp_ref": ref_D_exp.get(tc),
                "D_exp_p1": p1_D_exp.get(tc),
                "D_exp_p2": p2_D_exp.get(tc),
                "p1_differs_from_off_20": float(max(abs(i20["sel_p1"]["beta"] - i20["official"]["beta"]), abs(i20["sel_p1"]["gamma"] - i20["official"]["gamma"]))) > EPS_CLUSTER,
                "p1_differs_from_off_30": float(max(abs(i30["sel_p1"]["beta"] - i30["official"]["beta"]), abs(i30["sel_p1"]["gamma"] - i30["official"]["gamma"]))) > EPS_CLUSTER,
                "p2_differs_from_off_20": float(max(abs(i20["sel_p2"]["beta"] - i20["official"]["beta"]), abs(i20["sel_p2"]["gamma"] - i20["official"]["gamma"]))) > EPS_CLUSTER,
                "p2_differs_from_off_30": float(max(abs(i30["sel_p2"]["beta"] - i30["official"]["beta"]), abs(i30["sel_p2"]["gamma"] - i30["official"]["gamma"]))) > EPS_CLUSTER,
            }
        )

    write_csv_canonical(out_dir / "exp_por_fila.csv", per_row_csv, list(per_row_csv[0].keys()))
    write_csv_canonical(out_dir / "exp_clusters.csv", clusters_csv, list(clusters_csv[0].keys()))

    def _app_dict(d: Dict[float, float], nodes: Optional[List[float]] = None) -> Optional[float]:
        vals = [d[t] for t in (nodes if nodes is not None else sorted(d.keys())) if t in d]
        return float(max(vals) - min(vals)) if len(vals) >= 2 else None

    k_ref_glob = [22.5, 22.75, 23.0]
    elapsed = round(time.perf_counter() - t0, 4)
    summary = {
        "mode": "multiarranque_experimental",
        "protocol_sha256": proto_sha,
        "n_nodes_grid": len(tc_grid),
        "n_rows_total": len(exp_items),
        "n_starts_per_row": len(starts),
        "eps_cluster": EPS_CLUSTER,
        "elapsed_s": elapsed,
        "totals": {
            "n_rows_with_multiplicity_ge_2": sum(1 for x in exp_items if x["n_distinct_fixed_points"] >= 2),
            "n_rows_with_admissible_multiplicity_ge_2": sum(1 for x in exp_items if x["n_distinct_admissible"] >= 2),
            "n_nodes_with_any_multiplicity": sum(1 for x in node_multiplicity if x["has_multiplicity"]),
            "n_rows_p1_differs_from_off": sum(1 for r in per_row_csv if r["p1_differs_from_off"]),
            "n_rows_p2_differs_from_off": sum(1 for r in per_row_csv if r["p2_differs_from_off"]),
            "n_rows_p1_differs_from_p2": sum(1 for r in per_row_csv if r["p1_differs_from_p2"]),
            "n_pairs_ref": len(ref_D_exp),
            "n_pairs_p1": len(p1_D_exp),
            "n_pairs_p2": len(p2_D_exp),
        },
        "A_pp_21nodos": {
            "ref": _app_dict(ref_D_exp),
            "p1": _app_dict(p1_D_exp),
            "p2": _app_dict(p2_D_exp),
        },
        "A_pp_on_ref_K_global_22_5_23_0": {
            "ref": _app_dict(ref_D_exp, k_ref_glob),
            "p1": _app_dict(p1_D_exp, k_ref_glob),
            "p2": _app_dict(p2_D_exp, k_ref_glob),
        },
        "node_multiplicity": node_multiplicity,
        "output_hashes": {
            "exp_por_fila.csv": sha256_file(out_dir / "exp_por_fila.csv"),
            "exp_clusters.csv": sha256_file(out_dir / "exp_clusters.csv"),
            "perfil_D_exp_P1.csv": sha256_file(out_dir / "perfil_D_exp_P1.csv"),
            "perfil_D_exp_P2.csv": sha256_file(out_dir / "perfil_D_exp_P2.csv"),
        },
    }
    summary_path = out_dir / "exp_resumen.json"
    summary_path.write_text(json.dumps(json_clean(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"multiarranque_experimental: rows={len(exp_items)} elapsed={elapsed:.2f}s "
        f"mult_rows={summary['totals']['n_rows_with_multiplicity_ge_2']} "
        f"adm_mult_rows={summary['totals']['n_rows_with_admissible_multiplicity_ge_2']} "
        f"p1_diff_off={summary['totals']['n_rows_p1_differs_from_off']} "
        f"p2_diff_off={summary['totals']['n_rows_p2_differs_from_off']} "
        f"p1_diff_p2={summary['totals']['n_rows_p1_differs_from_p2']}"
    )
    print(f"  wrote: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
