#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global deterministic 17-start robustness study over all 2,254 synthetic V3 rows.

Applies the preregistered protocol (Supplement Section S25.1):
- 17 deterministic starts per row: official ``(BETA0, GAMMA0) = (0.365, 1.386)``
  plus 4x4 grid ``{0.10, 0.25, 0.40, 0.65} x {0.40, 0.90, 1.40, 2.20}``.
- Official convergence criterion (``TOL_FP = 1e-4``, ``TOL_HYBR = 1e-5``,
  ``MAX_ITER = 100``) without modifying ``reproduccion/``.
- Distinct fixed-point clustering by connected components in L_inf distance
  ``<= 1e-3`` (order-independent).
- Selection strictly by P1 ``(residual_fp, rss_norm, min_seed_idx)`` — NEVER by
  admissibility or closeness to truth. (All distinct clusters are recorded in
  ``multiarranque_clusters.csv`` so post-hoc P2 sensitivity is computed directly
  without recomputing solver runs.)
- Admissibility evaluated AFTER selection with official ``evaluate_admissibility``.

Control mode (``--only-official``):
- Runs ONLY ``seed_idx = 0`` across all 2,254 rows and compares against
  ``--ref-dir/datos/v3/admisibilidad.csv``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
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
    V3_DERIVED_CSVS,
    build_preregistered_starts,
    compare_v3_dirs_byte_exact,
    configure_pkg_env,
    derive_v3_from_admisibilidad,
    isfinite_num,
    json_clean,
    load_csv_rows,
    parse_float_exact,
    reconstruct_scenario_isos,
    resolve_ref_dir,
    sha256_file,
    three_state_label,
    validate_external_out_dir,
    write_csv_canonical,
    write_v3_outputs,
)

# Worker-local globals (populated once per process)
_W_B: Any = None
_W_COMUN: Any = None
_W_M: Any = None
_W_ISOS_HC: Any = None
_W_H_MAX_EXP: float = 0.0
_W_M_MAX_EXP: float = 0.0
_W_NOISE_BY_T: Dict[float, float] = {}


def _init_worker(pkg_dir_str: str, out_dir_str: str) -> None:
    global _W_B, _W_COMUN, _W_M, _W_ISOS_HC, _W_H_MAX_EXP, _W_M_MAX_EXP, _W_NOISE_BY_T
    configure_pkg_env(Path(pkg_dir_str), Path(out_dir_str))
    from reproduccion import _bloques as B
    from reproduccion import _comun as comun
    from reproduccion import _isotermas as IV
    from reproduccion import _map as M_mod

    _W_B = B
    _W_COMUN = comun
    _W_M = M_mod
    _W_ISOS_HC, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    _W_H_MAX_EXP = max(float(np.max(iso["H_Oe"])) for iso in _W_ISOS_HC)
    _W_M_MAX_EXP = max(float(np.max(np.abs(iso["M"]))) for iso in _W_ISOS_HC)
    _W_NOISE_BY_T = {iso["T_K"]: comun._empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in _W_ISOS_HC}


def _compute_rss_norm(res: Dict[str, Any], tc: float) -> float:
    """Compute secondary tie-breaker rss_norm identically to ``reproduccion/_map.py``."""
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
    fb = _W_COMUN._ols(np.log(dt_b), np.log(Ms))
    fg = _W_COMUN._ols(np.log(dt_a), np.log(chi))
    if not (isfinite_num(fb["rss"]) and isfinite_num(fg["rss"])):
        return float("inf")
    return float(0.5 * (fb["rss"] / max(fb["n"], 1) + fg["rss"] / max(fg["n"], 1)))


def _cluster_converged_runs(conv_runs: List[Dict[str, Any]], eps: float = EPS_CLUSTER) -> List[Dict[str, Any]]:
    """Order-independent connected-components clustering by L_inf distance <= eps in (beta, gamma)."""
    n = len(conv_runs)
    if n == 0:
        return []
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

    clusters: List[Dict[str, Any]] = []
    for members in groups.values():
        members_sorted = sorted(members, key=lambda r: (r["residual_fp"], r["rss_norm"], r["seed_idx"]))
        rep = members_sorted[0]
        min_seed_idx = min(m["seed_idx"] for m in members)
        seed_ids = sorted(m["seed_idx"] for m in members)
        diam_b = max(m["beta"] for m in members) - min(m["beta"] for m in members)
        diam_g = max(m["gamma"] for m in members) - min(m["gamma"] for m in members)
        clusters.append(
            {
                "rep": rep,
                "min_seed_idx": min_seed_idx,
                "n_seeds": len(members),
                "seed_indices": seed_ids,
                "diameter_linf": float(max(diam_b, diam_g)),
                "admisible": bool(rep["admisible"]),
                "motivos": list(rep["motivos"]),
            }
        )

    clusters.sort(key=lambda c: (c["rep"]["residual_fp"], c["rep"]["rss_norm"], c["min_seed_idx"]))
    return clusters


def _process_chunk(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Worker task: evaluate a slice of rows for one scenario across all configured starts."""
    sc_key = tuple(task["scenario_key"])
    esc, verdad, grilla, variante = sc_key
    starts = task["starts"]
    row_specs = task["row_specs"]

    isos_synth = reconstruct_scenario_isos(
        _W_B, _W_ISOS_HC, _W_H_MAX_EXP, _W_M_MAX_EXP, _W_NOISE_BY_T, esc, verdad, grilla, variante
    )

    out_items: List[Dict[str, Any]] = []
    for row_1based, tc, wname, hmin in row_specs:
        official_rec: Optional[Dict[str, Any]] = None
        conv_runs: List[Dict[str, Any]] = []

        for seed_idx, seed_label, b0, g0 in starts:
            res = _W_M.fit_map_iterativo(
                isos_synth,
                T_min=_W_B.T_MIN,
                T_max=_W_B.T_MAX,
                H_min_Oe=float(hmin),
                H_max_Oe=_W_B.H_MAX,
                tc_mode="fijo_impreso",
                tc_fixed=float(tc),
                beta_0=float(b0),
                gamma_0=float(g0),
            )
            adm, reasons = _W_M.evaluate_admissibility(res)
            mem = _W_M.soporte_members(res)
            rfp = float(res["residual_fp"]) if isfinite_num(res.get("residual_fp")) else float("inf")
            rss_n = _compute_rss_norm(res, tc) if res["converged"] else float("inf")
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
        clusters = _cluster_converged_runs(conv_runs, eps=EPS_CLUSTER)

        if clusters:
            winning_cluster = clusters[0]
            selected = winning_cluster["rep"]
            sel_min_seed_idx = winning_cluster["min_seed_idx"]
            sel_n_seeds = winning_cluster["n_seeds"]
        else:
            selected = official_rec
            sel_min_seed_idx = 0
            sel_n_seeds = 0

        out_items.append(
            {
                "row_1based": int(row_1based),
                "escenario": esc,
                "verdad": verdad,
                "grilla": grilla,
                "variante": variante,
                "Tc": float(tc),
                "ventana": wname,
                "n_starts_total": len(starts),
                "n_starts_converged": len(conv_runs),
                "n_distinct_fixed_points": len(clusters),
                "n_distinct_admissible": sum(1 for c in clusters if c["admisible"]),
                "official": official_rec,
                "selected": selected,
                "sel_min_seed_idx": sel_min_seed_idx,
                "sel_n_seeds_in_cluster": sel_n_seeds,
                "clusters": [
                    {
                        "cluster_rank": rank,
                        "beta": c["rep"]["beta"],
                        "gamma": c["rep"]["gamma"],
                        "residual_fp": c["rep"]["residual_fp"],
                        "rss_norm": c["rep"]["rss_norm"],
                        "min_seed_idx": c["min_seed_idx"],
                        "n_seeds": c["n_seeds"],
                        "seed_indices": c["seed_indices"],
                        "diameter_linf": c["diameter_linf"],
                        "n_below": c["rep"]["n_below"],
                        "n_above": c["rep"]["n_above"],
                        "admisible": c["admisible"],
                        "motivos": c["motivos"],
                    }
                    for rank, c in enumerate(clusters, start=1)
                ],
            }
        )
    return out_items


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Global deterministic 17-start over all 2,254 V3 rows (S25.1).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--ref-dir", type=Path, default=None, help="Directory with datos/v3/ and datos/resumen_ejecucion.json (default: <pkg-dir>/reference)")
    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory.")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 8)),
        help="Number of worker processes (results are strictly order-independent).",
    )
    parser.add_argument(
        "--only-official",
        action="store_true",
        help="Control mode: run ONLY seed_idx=0 and compare against reference admisibilidad.csv.",
    )
    parser.add_argument(
        "--allow-crossplatform-control",
        action="store_true",
        help="In --only-official mode, verify exact K_global/A_pp_global/scenario pair counts if byte identity differs on non-reference platforms.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    ref_dir = resolve_ref_dir(pkg_dir, args.ref_dir)
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)
    inputs_dir = (pkg_dir / "inputs").resolve()
    ref_v3_dir = ref_dir / "datos/v3"

    if not (pkg_dir / "reproduccion/_bloques.py").is_file():
        raise SystemExit(f"ERROR: missing reproduccion/_bloques.py in {pkg_dir}")
    if not (inputs_dir / "isotermas_fig1.csv").is_file():
        raise SystemExit(f"ERROR: missing isotermas_fig1.csv in {inputs_dir}")
    if not (ref_v3_dir / "admisibilidad.csv").is_file():
        raise SystemExit(f"ERROR: missing reference admisibilidad.csv in {ref_v3_dir}")
    if not args.protocol.is_file():
        raise SystemExit(f"ERROR: protocol file not found: {args.protocol}")

    proto_sha = sha256_file(args.protocol.resolve())

    ref_adm_rows = load_csv_rows(ref_v3_dir / "admisibilidad.csv")
    if len(ref_adm_rows) != 2254:
        raise SystemExit(f"ERROR: expected 2254 rows in reference admisibilidad.csv, got {len(ref_adm_rows)}")
    perfil_exp_rows = load_csv_rows(ref_v3_dir / "perfil_D_exp.csv")
    exp_por_nodo = {float(r["Tc"]): float(r["D_exp"]) for r in perfil_exp_rows}

    resumen_ref_path = ref_dir / "datos/resumen_ejecucion.json"
    if not resumen_ref_path.is_file():
        raise SystemExit(f"ERROR: missing reference resumen_ejecucion.json: {resumen_ref_path}")
    resumen_ref_full = json.loads(resumen_ref_path.read_text(encoding="utf-8"))
    resumen_v3_ref = resumen_ref_full.get("resumen", resumen_ref_full).get("V3")
    control_S0_ref = resumen_v3_ref.get("control_S0") if resumen_v3_ref else None

    starts = build_preregistered_starts(only_official=args.only_official)
    window_hmin = {"20-40": 20000.0, "30-40": 30000.0}

    by_sc: Dict[Tuple[str, str, str, str], List[Tuple[int, float, str, float]]] = defaultdict(list)
    sc_order: List[Tuple[str, str, str, str]] = []
    for idx_1based, r in enumerate(ref_adm_rows, start=1):
        sc = (r["escenario"], r["verdad"], r["grilla"], r["variante"])
        if sc not in by_sc:
            sc_order.append(sc)
        by_sc[sc].append((idx_1based, float(r["Tc"]), r["ventana"], window_hmin[r["ventana"]]))

    tasks: List[Dict[str, Any]] = []
    for sc in sc_order:
        specs = by_sc[sc]
        mid = len(specs) // 2
        tasks.append({"scenario_key": sc, "starts": starts, "row_specs": specs[:mid]})
        tasks.append({"scenario_key": sc, "starts": starts, "row_specs": specs[mid:]})

    all_results: List[Dict[str, Any]] = []
    workers = max(1, int(args.workers))
    if workers == 1:
        _init_worker(str(pkg_dir), str(out_dir))
        for t in tasks:
            all_results.extend(_process_chunk(t))
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(pkg_dir), str(out_dir)),
        ) as ex:
            for chunk_res in ex.map(_process_chunk, tasks):
                all_results.extend(chunk_res)

    all_results.sort(key=lambda item: item["row_1based"])
    if len(all_results) != 2254:
        raise SystemExit(f"ERROR: expected 2254 computed rows, got {len(all_results)}")

    adm_typed_rows: List[Dict[str, Any]] = []
    for item in all_results:
        sel = item["selected"]
        adm_typed_rows.append(
            {
                "escenario": item["escenario"],
                "verdad": item["verdad"],
                "grilla": item["grilla"],
                "variante": item["variante"],
                "Tc": item["Tc"],
                "ventana": item["ventana"],
                "beta": sel["beta"],
                "gamma": sel["gamma"],
                "n_below": sel["n_below"],
                "n_above": sel["n_above"],
                "converged": sel["converged"],
                "admisible": sel["admisible"],
                "motivos": sel["motivos"],
                "T_below_members": sel["T_below_members"],
                "T_above_members": sel["T_above_members"],
            }
        )

    out_v3_dir = out_dir / "datos/v3"
    derived = derive_v3_from_admisibilidad(adm_typed_rows, exp_por_nodo, control_S0=control_S0_ref)
    out_hashes = write_v3_outputs(out_v3_dir, derived, ref_v3_dir=ref_v3_dir)

    if args.only_official:
        byte_cmp = compare_v3_dirs_byte_exact(ref_v3_dir, out_v3_dir, files=V3_DERIVED_CSVS)
        adm_byte_eq = byte_cmp["files"]["admisibilidad.csv"]["byte_identical"]
        adm_eol_eq = byte_cmp["files"]["admisibilidad.csv"]["eol_normalized_identical"]
        k_glob_eq = derived["resumen_V3"]["K_global"] == resumen_v3_ref["K_global"]
        ref_esc = load_csv_rows(ref_v3_dir / "escenarios.csv")
        n_pares_eq = [int(r["n_pares"]) for r in ref_esc] == [int(e["n_pares"]) for e in derived["escenarios"]]
        elapsed = round(time.perf_counter() - t0, 4)
        ctrl_rep = {
            "mode": "only_official_control",
            "protocol_sha256": proto_sha,
            "workers": workers,
            "n_rows": len(all_results),
            "admisibilidad_byte_identical": adm_byte_eq,
            "admisibilidad_eol_identical": adm_eol_eq,
            "all_v3_csv_byte_identical": byte_cmp["all_byte_identical"],
            "K_global_equal": k_glob_eq,
            "all_23_n_pares_equal": n_pares_eq,
            "byte_comparison": byte_cmp,
            "elapsed_s": elapsed,
        }
        rep_path = out_dir / "control_report.json"
        rep_path.write_text(json.dumps(json_clean(ctrl_rep), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"multiarranque_sintetico --only-official: admisibilidad_byte_identical={adm_byte_eq} "
            f"all_v3_csv_byte_identical={byte_cmp['all_byte_identical']} K_global_equal={k_glob_eq} "
            f"n_pares_equal={n_pares_eq} elapsed={elapsed:.2f}s"
        )
        print(f"  wrote: {rep_path}")
        if not adm_eol_eq:
            if args.allow_crossplatform_control and k_glob_eq and n_pares_eq:
                return 0
            raise SystemExit("ERROR: --only-official control FAILED (admisibilidad.csv differs from reference).")
        return 0

    # FULL MULTI-START ANALYSIS
    per_row_csv: List[Dict[str, Any]] = []
    clusters_csv: List[Dict[str, Any]] = []

    n_ref_nonconv = 0
    n_ref_nonconv_has_conv = 0
    n_ref_nonconv_has_any_adm = 0
    n_ref_nonconv_sel_adm = 0
    n_ref_conv = 0
    n_ref_conv_mult_distinct = 0
    n_ref_conv_sel_differs = 0
    n_ref_conv_state_changed = 0
    n_any_mult_distinct = 0
    category_counts: Dict[str, int] = defaultdict(int)
    changed_rows_detail: List[Dict[str, Any]] = []

    for item, ref_r in zip(all_results, ref_adm_rows):
        ref_conv = ref_r["converged"] == "True"
        ref_adm = ref_r["admisible"] == "True"
        ref_st3 = three_state_label(ref_conv, ref_adm)
        ref_b = parse_float_exact(ref_r["beta"])
        ref_g = parse_float_exact(ref_r["gamma"])

        sel = item["selected"]
        sel_conv = bool(sel["converged"])
        sel_adm = bool(sel["admisible"])
        sel_st3 = three_state_label(sel_conv, sel_adm)

        same_st3 = sel_st3 == ref_st3
        if isfinite_num(ref_b) and isfinite_num(ref_g) and isfinite_num(sel["beta"]) and isfinite_num(sel["gamma"]):
            dist_ref = float(max(abs(sel["beta"] - ref_b), abs(sel["gamma"] - ref_g)))
            same_sol = bool(dist_ref <= EPS_CLUSTER)
        elif (not isfinite_num(ref_b)) and (not isfinite_num(sel["beta"])):
            dist_ref = None
            same_sol = True
        else:
            dist_ref = None
            same_sol = False

        if item["n_distinct_fixed_points"] >= 2:
            n_any_mult_distinct += 1

        if not ref_conv:
            n_ref_nonconv += 1
            if item["n_distinct_fixed_points"] >= 1:
                n_ref_nonconv_has_conv += 1
            if item["n_distinct_admissible"] >= 1:
                n_ref_nonconv_has_any_adm += 1
            if sel_adm:
                n_ref_nonconv_sel_adm += 1
        else:
            n_ref_conv += 1
            if item["n_distinct_fixed_points"] >= 2:
                n_ref_conv_mult_distinct += 1
            if not same_sol:
                n_ref_conv_sel_differs += 1
            if not same_st3:
                n_ref_conv_state_changed += 1

        if same_st3 and same_sol:
            cat = "mismo_estado_misma_solucion"
        elif same_st3 and not same_sol:
            cat = "mismo_estado_distinta_solucion_multiplicidad"
        elif (not ref_conv) and sel_conv and (not sel_adm):
            cat = "cambio_de_estado_no_conv_a_conv_no_adm"
        elif (not ref_conv) and sel_adm:
            cat = "cambio_de_estado_no_conv_a_admisible"
        else:
            cat = "cambio_de_estado_otros"
        category_counts[cat] += 1

        if cat != "mismo_estado_misma_solucion":
            changed_rows_detail.append(
                {
                    "row_1based": item["row_1based"],
                    "escenario": item["escenario"],
                    "verdad": item["verdad"],
                    "grilla": item["grilla"],
                    "variante": item["variante"],
                    "Tc": item["Tc"],
                    "ventana": item["ventana"],
                    "category": cat,
                    "ref_estado_3": ref_st3,
                    "sel_estado_3": sel_st3,
                    "ref_beta": ref_b if isfinite_num(ref_b) else None,
                    "ref_gamma": ref_g if isfinite_num(ref_g) else None,
                    "sel_beta": sel["beta"] if isfinite_num(sel["beta"]) else None,
                    "sel_gamma": sel["gamma"] if isfinite_num(sel["gamma"]) else None,
                    "dist_linf_vs_ref": dist_ref,
                    "sel_residual_fp": sel["residual_fp"] if isfinite_num(sel["residual_fp"]) else None,
                    "sel_rss_norm": sel["rss_norm"] if isfinite_num(sel["rss_norm"]) else None,
                    "sel_min_seed_idx": item["sel_min_seed_idx"],
                    "n_distinct_fixed_points": item["n_distinct_fixed_points"],
                    "n_distinct_admissible": item["n_distinct_admissible"],
                }
            )

        per_row_csv.append(
            {
                "row_1based": item["row_1based"],
                "escenario": item["escenario"],
                "verdad": item["verdad"],
                "grilla": item["grilla"],
                "variante": item["variante"],
                "Tc": item["Tc"],
                "ventana": item["ventana"],
                "n_starts_total": item["n_starts_total"],
                "n_starts_converged": item["n_starts_converged"],
                "n_distinct_fixed_points": item["n_distinct_fixed_points"],
                "n_distinct_admissible": item["n_distinct_admissible"],
                "sel_beta": sel["beta"],
                "sel_gamma": sel["gamma"],
                "sel_residual_fp": sel["residual_fp"] if isfinite_num(sel["residual_fp"]) else "",
                "sel_rss_norm": sel["rss_norm"] if isfinite_num(sel["rss_norm"]) else "",
                "sel_min_seed_idx": item["sel_min_seed_idx"],
                "sel_n_seeds_in_cluster": item["sel_n_seeds_in_cluster"],
                "sel_n_below": sel["n_below"],
                "sel_n_above": sel["n_above"],
                "sel_converged": sel_conv,
                "sel_admisible": sel_adm,
                "sel_estado_3": sel_st3,
                "sel_motivos": str(sel["motivos"]),
                "ref_converged": ref_conv,
                "ref_admisible": ref_adm,
                "ref_estado_3": ref_st3,
                "ref_beta": ref_r["beta"],
                "ref_gamma": ref_r["gamma"],
                "dist_linf_vs_ref": "" if dist_ref is None else repr(dist_ref),
                "same_estado_3": same_st3,
                "same_solution_within_1e3": same_sol,
                "comparison_category": cat,
            }
        )

        for cl in item["clusters"]:
            clusters_csv.append(
                {
                    "row_1based": item["row_1based"],
                    "escenario": item["escenario"],
                    "verdad": item["verdad"],
                    "grilla": item["grilla"],
                    "variante": item["variante"],
                    "Tc": item["Tc"],
                    "ventana": item["ventana"],
                    "cluster_rank": cl["cluster_rank"],
                    "selected_by_protocol": cl["cluster_rank"] == 1,
                    "beta": cl["beta"],
                    "gamma": cl["gamma"],
                    "residual_fp": cl["residual_fp"],
                    "rss_norm": cl["rss_norm"],
                    "min_seed_idx": cl["min_seed_idx"],
                    "n_seeds": cl["n_seeds"],
                    "seed_indices": str(cl["seed_indices"]),
                    "diameter_linf": cl["diameter_linf"],
                    "n_below": cl["n_below"],
                    "n_above": cl["n_above"],
                    "admisible": cl["admisible"],
                    "motivos": str(cl["motivos"]),
                }
            )

    write_csv_canonical(out_dir / "multiarranque_por_fila.csv", per_row_csv, list(per_row_csv[0].keys()))
    if clusters_csv:
        write_csv_canonical(out_dir / "multiarranque_clusters.csv", clusters_csv, list(clusters_csv[0].keys()))

    resumen_v3_path = out_dir / "resumen_V3.json"
    resumen_v3_path.write_text(
        json.dumps(json_clean(derived["resumen_V3"]), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    elapsed = round(time.perf_counter() - t0, 4)
    summary = {
        "mode": "multiarranque_global",
        "protocol_sha256": proto_sha,
        "starts": [{"seed_idx": i, "label": lbl, "beta_0": b, "gamma_0": g} for i, lbl, b, g in starts],
        "eps_cluster": EPS_CLUSTER,
        "workers": workers,
        "elapsed_s": elapsed,
        "rows_per_sec": round(len(all_results) / elapsed, 3) if elapsed > 0 else None,
        "totals": {
            "n_rows_total": len(all_results),
            "n_ref_converged": n_ref_conv,
            "n_ref_nonconverged": n_ref_nonconv,
            "n_ref_nonconverged_with_any_converged": n_ref_nonconv_has_conv,
            "n_ref_nonconverged_with_any_admissible": n_ref_nonconv_has_any_adm,
            "n_ref_nonconverged_selected_admissible": n_ref_nonconv_sel_adm,
            "n_rows_with_multiplicity_ge_2_clusters": n_any_mult_distinct,
            "n_ref_converged_with_multiplicity_ge_2_clusters": n_ref_conv_mult_distinct,
            "n_ref_converged_selected_differs_from_official": n_ref_conv_sel_differs,
            "n_ref_converged_state_changed": n_ref_conv_state_changed,
            "category_counts": dict(sorted(category_counts.items())),
        },
        "resumen_V3_ref": resumen_v3_ref,
        "resumen_V3_multiarranque": derived["resumen_V3"],
        "K_global_changed": derived["resumen_V3"]["K_global"] != resumen_v3_ref["K_global"],
        "A_pp_global_changed": derived["resumen_V3"]["A_pp_global"] != resumen_v3_ref["A_pp_global"],
        "distribucion_tamanos_multiarranque": derived["distribucion_tamanos_map"],
        "changed_rows_count": len(changed_rows_detail),
        "changed_rows": changed_rows_detail,
        "output_hashes": out_hashes,
    }
    summary_path = out_dir / "multiarranque_resumen.json"
    summary_path.write_text(json.dumps(json_clean(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"multiarranque_sintetico: rows={len(all_results)} elapsed={elapsed:.2f}s workers={workers} "
        f"ref_nonconv={n_ref_nonconv} -> any_conv={n_ref_nonconv_has_conv}, any_adm={n_ref_nonconv_has_any_adm}, "
        f"sel_adm={n_ref_nonconv_sel_adm}; ref_conv_sel_differs={n_ref_conv_sel_differs}; "
        f"mult_ge_2={n_any_mult_distinct}"
    )
    print(f"  wrote: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
