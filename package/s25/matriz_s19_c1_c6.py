#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build Table S19 / Table S48 comparison and Claims Matrix C1-C6 across four variants (S25.1).

Variants:
1. ``referencia``: Official single-start reference (``--ref-dir/datos/v3/``).
2. ``contrafactual_1975``: Reference with only row 1975 replaced by its converged
   admissible fixed point.
3. ``multiarranque_P1_exp``: 17-start deterministic multi-start with tie-breaker P1
   ``(residual_fp, rss_norm, min_seed_idx)`` applied to BOTH synthetic controls and
   the experimental profile.
4. ``multiarranque_P2_exp``: 17-start deterministic multi-start with post-hoc tie-breaker
   P2 ``(rss_norm, residual_fp, min_seed_idx)`` applied to BOTH synthetic controls and
   the experimental profile.

Outputs (written to ``--out-dir``):
- ``matriz_comparativa.csv``, ``matriz_comparativa.json``, ``MATRIZ_COMPARATIVA.md``
- ``MATRIZ_C1_C6.csv``, ``MATRIZ_C1_C6.json``, ``MATRIZ_C1_C6.md``
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    DEFAULT_PKG_DIR,
    DEFAULT_PROTOCOL,
    derive_v3_from_admisibilidad,
    isfinite_num,
    json_clean,
    load_csv_rows,
    parse_admisibilidad_rows_from_csv,
    parse_float_exact,
    resolve_ref_dir,
    sha256_file,
    validate_external_out_dir,
    write_csv_canonical,
)

CAT_NONE = "sin_cambio"
CAT_I = "i_numerico_sin_efecto_impreso"
CAT_II = "ii_estructural_nodos_Ks_Kglobal_tamanos"
CAT_III = "iii_afecta_frase_o_tabla_impresa"

CLS_INV = "invariante"
CLS_QUANT = "cambia_cuantitativamente"
CLS_REFORM = "requiere_reformulacion"

CLAIMS_META = [
    {"id": "C1", "section": "Main text Sec. V.C; Supplement Sec. S9.2, Fig. S2(b), Sec. S9.3", "summary": "K_global = {22.50, 22.75, 23.00} K (3 nodes), A_pp_exp_global = 0.0964"},
    {"id": "C2", "section": "Main text Sec. V.C; Supplement Sec. S9.2 Fig. S2(b), Sec. S9.3", "summary": "Experiment (0.0964) exceeds all 23 synthetic controls on K_global"},
    {"id": "C3", "section": "Supplement Sec. S9.2 Table S19 (row S2a / V-C / kappa=0.05)", "summary": "Nodes=12, Own A_pp=0.15857, Global A_pp=0.01336"},
    {"id": "C4", "section": "Supplement Sec. S9.3", "summary": "Support sizes {8, 10, 12, 13, 15, 16, 18} nodes, with 14/23 at 12 nodes"},
    {"id": "C5", "section": "Main text Sec. V.C; Supplement Sec. S9.3", "summary": "S1/V-A: 0.047-0.056; S1/V-B: 0.028-0.102 (overall 0.028-0.102)"},
    {"id": "C6", "section": "Main text Sec. V.C; Supplement Sec. S9.3", "summary": "S2a/V-A kappa=0.02: A_pp=0.520 over 16 shared nodes vs 0.283 for experiment"},
]


def _fmt(val: Optional[float], dec: int = 5) -> str:
    if val is None or not isfinite_num(val):
        return "-"
    return f"{float(val):.{dec}f}"


def _build_ms_adm_rows(
    ref_adm_typed: List[Dict[str, Any]],
    clusters_by_row: Dict[int, List[Dict[str, str]]],
    mode: str,
) -> List[Dict[str, Any]]:
    """Build 2,254 typed admisibilidad rows for P1 or P2 from multiarranque_clusters.csv."""
    out: List[Dict[str, Any]] = []
    for idx_1based, base in enumerate(ref_adm_typed, start=1):
        cls = clusters_by_row.get(idx_1based, [])
        if not cls:
            r = dict(base)
            r["converged"] = False
            r["admisible"] = False
            out.append(r)
            continue
        if mode == "P1":
            chosen = min(cls, key=lambda c: (float(c["residual_fp"]), float(c["rss_norm"]), int(c["min_seed_idx"])))
        elif mode == "P2":
            chosen = min(cls, key=lambda c: (float(c["rss_norm"]), float(c["residual_fp"]), int(c["min_seed_idx"])))
        else:
            raise ValueError(mode)
        r = dict(base)
        r["beta"] = float(chosen["beta"])
        r["gamma"] = float(chosen["gamma"])
        r["n_below"] = int(chosen["n_below"])
        r["n_above"] = int(chosen["n_above"])
        r["converged"] = True
        r["admisible"] = chosen["admisible"] == "True"
        r["motivos"] = chosen["motivos"]
        out.append(r)
    return out


def _extract_metrics(derived: Dict[str, Any]) -> Dict[str, Any]:
    rv3 = derived["resumen_V3"]
    esc_map = {(r["escenario"], r["verdad"], r["grilla"], r["variante"]): r for r in derived["escenarios"]}
    amp_map = {(r["escenario"], r["verdad"], r["grilla"], r["variante"]): r for r in derived["amplitudes"]}
    inter_map = {(r["escenario"], r["verdad"], r["grilla"], r["variante"]): r for r in derived["intersecciones"]}
    order = [(r["escenario"], r["verdad"], r["grilla"], r["variante"]) for r in derived["escenarios"]]

    dist_counts: Dict[int, int] = {}
    for dr in derived["distribucion_tamanos"]:
        n = int(dr["n_nodos_admisibles"])
        dist_counts[n] = dist_counts.get(n, 0) + 1
    dist_counts = dict(sorted(dist_counts.items()))

    ctrl_globals = [
        ("/".join(k), float(amp_map[k]["A_pp_ctrl_global"]))
        for k in order
        if amp_map[k]["A_pp_ctrl_global"] is not None and isfinite_num(amp_map[k]["A_pp_ctrl_global"])
    ]
    if ctrl_globals:
        max_ctrl_sc, max_ctrl_val = max(ctrl_globals, key=lambda t: t[1])
    else:
        max_ctrl_sc, max_ctrl_val = None, None

    exp_glob = rv3["A_pp_global"]
    margin_abs = (exp_glob - max_ctrl_val) if (exp_glob is not None and max_ctrl_val is not None) else None
    margin_ratio = (exp_glob / max_ctrl_val) if (exp_glob is not None and max_ctrl_val is not None and max_ctrl_val > 0) else None
    exp_exceeds_all = bool(exp_glob is not None and max_ctrl_val is not None and exp_glob > max_ctrl_val)

    k_vc05 = ("S2a", "V-C", "G-exp", "kappa_0.05")
    c3 = {
        "nodes": int(esc_map[k_vc05]["n_pares"]),
        "own_app": amp_map[k_vc05]["A_pp_propio"],
        "global_app": amp_map[k_vc05]["A_pp_ctrl_global"],
        "K_s": inter_map[k_vc05]["K_s"],
    }

    s1_va = [float(amp_map[k]["A_pp_propio"]) for k in order if k[0] == "S1" and k[1] == "V-A" and amp_map[k]["A_pp_propio"] is not None]
    s1_vb = [float(amp_map[k]["A_pp_propio"]) for k in order if k[0] == "S1" and k[1] == "V-B" and amp_map[k]["A_pp_propio"] is not None]
    s1_all = s1_va + s1_vb
    c5 = {
        "va_range_3d": f"{min(s1_va):.3f}-{max(s1_va):.3f}",
        "vb_range_3d": f"{min(s1_vb):.3f}-{max(s1_vb):.3f}",
        "all_range_3d": f"{min(s1_all):.3f}-{max(s1_all):.3f}",
        "va_min": min(s1_va),
        "va_max": max(s1_va),
        "vb_min": min(s1_vb),
        "vb_max": max(s1_vb),
    }

    k_va02 = ("S2a", "V-A", "G-exp", "kappa_0.02")
    c6 = {
        "n_pair": int(inter_map[k_va02]["n_pair"]),
        "ctrl_pair": amp_map[k_va02]["A_pp_ctrl_pair"],
        "exp_pair": amp_map[k_va02]["A_pp_exp_pair"],
        "ctrl_gt_exp": bool(
            amp_map[k_va02]["A_pp_ctrl_pair"] is not None
            and amp_map[k_va02]["A_pp_exp_pair"] is not None
            and amp_map[k_va02]["A_pp_ctrl_pair"] > amp_map[k_va02]["A_pp_exp_pair"]
        ),
    }

    return {
        "order": order,
        "esc_map": esc_map,
        "amp_map": amp_map,
        "inter_map": inter_map,
        "K_global": rv3["K_global"],
        "D_exp_K_global": rv3["D_exp_K_global"],
        "A_pp_exp_global": exp_glob,
        "A_pp_exp_21": rv3["A_pp_experimental_21nodos"],
        "max_ctrl_global": max_ctrl_val,
        "max_ctrl_scenario": max_ctrl_sc,
        "margin_abs": margin_abs,
        "margin_ratio": margin_ratio,
        "exp_exceeds_all": exp_exceeds_all,
        "c3": c3,
        "dist_counts": dist_counts,
        "c5": c5,
        "c6": c6,
    }


def _classify_scenario_diff(
    ref_m: Dict[str, Any],
    cand_m: Dict[str, Any],
    key: Tuple[str, str, str, str],
) -> Dict[str, Any]:
    re, ce = ref_m["esc_map"][key], cand_m["esc_map"][key]
    ra, ca = ref_m["amp_map"][key], cand_m["amp_map"][key]
    ri, ci = ref_m["inter_map"][key], cand_m["inter_map"][key]

    n_ref, n_cand = int(re["n_pares"]), int(ce["n_pares"])
    ks_changed = ri["K_s"] != ci["K_s"]
    kpair_changed = ri["K_pair"] != ci["K_pair"]
    kglob_changed = ri["K_global"] != ci["K_global"]

    app_p_r, app_p_c = parse_float_exact(ra["A_pp_propio"]), parse_float_exact(ca["A_pp_propio"])
    app_g_r, app_g_c = parse_float_exact(ra["A_pp_ctrl_global"]), parse_float_exact(ca["A_pp_ctrl_global"])
    app_ep_r, app_ep_c = parse_float_exact(ra["A_pp_exp_pair"]), parse_float_exact(ca["A_pp_exp_pair"])

    nodes_chg = n_ref != n_cand
    own_chg = _fmt(app_p_r, 5) != _fmt(app_p_c, 5)
    glob_chg = _fmt(app_g_r, 5) != _fmt(app_g_c, 5)

    any_num_diff = any(
        (isfinite_num(a) != isfinite_num(b)) or (isfinite_num(a) and isfinite_num(b) and abs(a - b) > 0.0)
        for a, b in ((app_p_r, app_p_c), (app_g_r, app_g_c), (app_ep_r, app_ep_c))
    )
    structural = bool(nodes_chg or ks_changed or kpair_changed or kglob_changed)
    printed_table = bool(nodes_chg or own_chg or glob_chg)

    cats: List[str] = []
    if any_num_diff and not structural and not printed_table:
        cats.append(CAT_I)
    if structural:
        cats.append(CAT_II)
    if printed_table:
        cats.append(CAT_III)
    if not cats:
        cats.append(CAT_NONE)

    return {
        "n_pares_ref": n_ref,
        "n_pares_cand": n_cand,
        "A_pp_propio_ref": app_p_r,
        "A_pp_propio_cand": app_p_c,
        "A_pp_exp_pair_ref": app_ep_r,
        "A_pp_exp_pair_cand": app_ep_c,
        "A_pp_ctrl_global_ref": app_g_r,
        "A_pp_ctrl_global_cand": app_g_c,
        "K_s_changed": ks_changed,
        "K_pair_changed": kpair_changed,
        "K_global_changed": kglob_changed,
        "table_s19_nodes_changed": nodes_chg,
        "table_s19_own_changed": own_chg,
        "table_s19_glob_changed": glob_chg,
        "categories": cats,
    }


def _classify_claims(ref_m: Dict[str, Any], var_m: Dict[str, Any]) -> Dict[str, Tuple[str, str, str]]:
    """Return {claim_id: (classification, printed_value_str, reason)}."""
    res: Dict[str, Tuple[str, str, str]] = {}

    kg_same = var_m["K_global"] == ref_m["K_global"]
    ag_same = _fmt(var_m["A_pp_exp_global"], 4) == _fmt(ref_m["A_pp_exp_global"], 4)
    d_vals_ref = {k: _fmt(v, 4) for k, v in ref_m["D_exp_K_global"].items()}
    d_vals_var = {k: _fmt(v, 4) for k, v in var_m["D_exp_K_global"].items()}
    c1_val = f"K_global={var_m['K_global']} ({len(var_m['K_global'])} nodes), A_pp_exp_global={_fmt(var_m['A_pp_exp_global'], 4)}"
    if not kg_same:
        res["C1"] = (CLS_REFORM, c1_val, f"K_global changed from {ref_m['K_global']} to {var_m['K_global']}.")
    elif not ag_same or d_vals_ref != d_vals_var:
        res["C1"] = (CLS_QUANT, c1_val, "K_global unchanged, but A_pp_exp_global or D_exp(K_global) changed at 4 decimals.")
    else:
        res["C1"] = (CLS_INV, c1_val, "K_global, D_exp on the 3 nodes, and A_pp_exp_global=0.0964 identical at printed precision.")

    c2_val = (
        f"exp={_fmt(var_m['A_pp_exp_global'], 4)} vs max_ctrl={_fmt(var_m['max_ctrl_global'], 5)} "
        f"(margin={_fmt(var_m['margin_abs'], 5)}, ratio={_fmt(var_m['margin_ratio'], 3)}x)"
    )
    if not var_m["exp_exceeds_all"]:
        res["C2"] = (CLS_REFORM, c2_val, "Experiment no longer exceeds all 23 controls on K_global.")
    elif not kg_same:
        res["C2"] = (CLS_REFORM, c2_val, f"Inequality holds on a different K_global ({var_m['K_global']}).")
    elif _fmt(var_m["A_pp_exp_global"], 4) != _fmt(ref_m["A_pp_exp_global"], 4) or _fmt(var_m["max_ctrl_global"], 5) != _fmt(ref_m["max_ctrl_global"], 5):
        res["C2"] = (CLS_QUANT, c2_val, "Inequality holds, but printed A_pp_exp_global or max_ctrl_global changed.")
    else:
        res["C2"] = (CLS_INV, c2_val, "Inequality, K_global, A_pp_exp_global, and max_ctrl_global identical at printed precision.")

    r3, v3 = ref_m["c3"], var_m["c3"]
    c3_val = f"Nodes={v3['nodes']}, Own={_fmt(v3['own_app'], 5)}, Global={_fmt(v3['global_app'], 5)}"
    if (r3["nodes"], _fmt(r3["own_app"], 5), _fmt(r3["global_app"], 5)) == (v3["nodes"], _fmt(v3["own_app"], 5), _fmt(v3["global_app"], 5)):
        res["C3"] = (CLS_INV, c3_val, "All three printed Table S19 cells are identical.")
    else:
        diffs = []
        if r3["nodes"] != v3["nodes"]:
            diffs.append(f"Nodes {r3['nodes']}->{v3['nodes']}")
        if _fmt(r3["own_app"], 5) != _fmt(v3["own_app"], 5):
            diffs.append(f"Own {_fmt(r3['own_app'], 5)}->{_fmt(v3['own_app'], 5)}")
        if _fmt(r3["global_app"], 5) != _fmt(v3["global_app"], 5):
            diffs.append(f"Global {_fmt(r3['global_app'], 5)}->{_fmt(v3['global_app'], 5)}")
        res["C3"] = (CLS_QUANT, c3_val, f"Table S19 row S2a/V-C/kappa=0.05 changed: {', '.join(diffs)}.")

    sizes_r, sizes_v = sorted(ref_m["dist_counts"].keys()), sorted(var_m["dist_counts"].keys())
    n12_r, n12_v = ref_m["dist_counts"].get(12, 0), var_m["dist_counts"].get(12, 0)
    c4_val = f"sizes={sizes_v}, count_at_12={n12_v} ({var_m['dist_counts']})"
    if sizes_r == sizes_v and n12_r == n12_v:
        res["C4"] = (CLS_INV, c4_val, "Support-size set and 12-node count identical.")
    elif sizes_r != sizes_v:
        res["C4"] = (CLS_REFORM, c4_val, f"Support-size set ({sizes_r} -> {sizes_v}) and 12-node count ({n12_r} -> {n12_v}) changed.")
    else:
        res["C4"] = (CLS_QUANT, c4_val, f"Support-size set unchanged ({sizes_v}), but 12-node count changed ({n12_r} -> {n12_v}).")

    r5, v5 = ref_m["c5"], var_m["c5"]
    c5_val = f"S1/V-A={v5['va_range_3d']}, S1/V-B={v5['vb_range_3d']}, global={v5['all_range_3d']}"
    if (r5["va_range_3d"], r5["vb_range_3d"], r5["all_range_3d"]) == (v5["va_range_3d"], v5["vb_range_3d"], v5["all_range_3d"]):
        res["C5"] = (CLS_INV, c5_val, "3-decimal S1 ranges identical.")
    else:
        res["C5"] = (CLS_QUANT, c5_val, "At least one S1 range endpoint changed at 3 decimals.")

    r6, v6 = ref_m["c6"], var_m["c6"]
    c6_val = f"n={v6['n_pair']}, ctrl={_fmt(v6['ctrl_pair'], 3)}, exp={_fmt(v6['exp_pair'], 3)}"
    if not v6["ctrl_gt_exp"]:
        res["C6"] = (CLS_REFORM, c6_val, "S2a/V-A kappa=0.02 no longer exceeds experiment on shared nodes.")
    elif (r6["n_pair"], _fmt(r6["ctrl_pair"], 3), _fmt(r6["exp_pair"], 3)) != (v6["n_pair"], _fmt(v6["ctrl_pair"], 3), _fmt(v6["exp_pair"], 3)):
        res["C6"] = (CLS_QUANT, c6_val, "Counterexample holds, but printed 3-decimal figures or n_pair changed.")
    else:
        res["C6"] = (CLS_INV, c6_val, "16 shared nodes, ctrl=0.520, and exp=0.283 identical at printed precision.")

    return res


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Table S19 / Table S48 and C1-C6 matrices (S25.1).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--ref-dir", type=Path, default=None)
    parser.add_argument("--cf-dir", type=Path, required=True, help="Directory with contrafactual_1975_report.json")
    parser.add_argument("--ms-dir", type=Path, required=True, help="Directory with multiarranque_clusters.csv and multiarranque_resumen.json")
    parser.add_argument("--exp-dir", type=Path, required=True, help="Directory with perfil_D_exp_P1.csv and perfil_D_exp_P2.csv")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    ref_v3 = resolve_ref_dir(pkg_dir, args.ref_dir) / "datos/v3"
    cf_dir = args.cf_dir.resolve()
    ms_dir = args.ms_dir.resolve()
    exp_dir = args.exp_dir.resolve()
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)

    for req in (
        ref_v3 / "admisibilidad.csv",
        ref_v3 / "perfiles_controles.csv",
        ref_v3 / "perfil_D_exp.csv",
        cf_dir / "contrafactual_1975_report.json",
        ms_dir / "multiarranque_clusters.csv",
        ms_dir / "multiarranque_resumen.json",
        exp_dir / "perfil_D_exp_P1.csv",
        exp_dir / "perfil_D_exp_P2.csv",
        args.protocol.resolve(),
    ):
        if not req.is_file():
            raise SystemExit(f"ERROR: required input not found: {req}")

    proto_sha = sha256_file(args.protocol.resolve())

    # 1. Reference
    ref_adm_raw = load_csv_rows(ref_v3 / "admisibilidad.csv")
    ref_perf_raw = load_csv_rows(ref_v3 / "perfiles_controles.csv")
    ref_adm_typed = parse_admisibilidad_rows_from_csv(ref_adm_raw, ref_perf_raw)
    exp_ref = {float(r["Tc"]): float(r["D_exp"]) for r in load_csv_rows(ref_v3 / "perfil_D_exp.csv")}
    derived_ref = derive_v3_from_admisibilidad(ref_adm_typed, exp_ref)

    # 2. Counterfactual 1975
    cf_rep = json.loads((cf_dir / "contrafactual_1975_report.json").read_text(encoding="utf-8"))
    r1975 = cf_rep["row_1975_counterfactual"]
    cf_adm_typed = [dict(r) for r in ref_adm_typed]
    cf_row = cf_adm_typed[1974]
    if not (
        cf_row["escenario"] == "S2a"
        and cf_row["verdad"] == "V-C"
        and cf_row["variante"] == "kappa_0.05"
        and abs(cf_row["Tc"] - 21.75) < 1e-9
        and cf_row["ventana"] == "20-40"
    ):
        raise SystemExit(f"ERROR: row 1975 identity mismatch: {cf_row}")
    cf_row["beta"] = float(r1975["beta"])
    cf_row["gamma"] = float(r1975["gamma"])
    cf_row["n_below"] = int(r1975["n_below"])
    cf_row["n_above"] = int(r1975["n_above"])
    cf_row["converged"] = bool(r1975["converged"])
    cf_row["admisible"] = bool(r1975["admisible"])
    cf_row["motivos"] = list(r1975["motivos"])
    cf_row["T_below_members"] = list(r1975["T_below_members"])
    cf_row["T_above_members"] = list(r1975["T_above_members"])
    derived_cf = derive_v3_from_admisibilidad(cf_adm_typed, exp_ref)

    # 3 & 4. Multi-start P1+exp and P2+exp
    ms_rep = json.loads((ms_dir / "multiarranque_resumen.json").read_text(encoding="utf-8"))
    clusters_by_row: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for c in load_csv_rows(ms_dir / "multiarranque_clusters.csv"):
        clusters_by_row[int(c["row_1based"])].append(c)

    exp_p1 = {float(r["Tc"]): float(r["D_exp"]) for r in load_csv_rows(exp_dir / "perfil_D_exp_P1.csv")}
    exp_p2 = {float(r["Tc"]): float(r["D_exp"]) for r in load_csv_rows(exp_dir / "perfil_D_exp_P2.csv")}

    p1_adm_typed = _build_ms_adm_rows(ref_adm_typed, clusters_by_row, "P1")
    p2_adm_typed = _build_ms_adm_rows(ref_adm_typed, clusters_by_row, "P2")

    n_rows_p2_differs_p1 = sum(
        1
        for a, b in zip(p1_adm_typed, p2_adm_typed)
        if a["converged"] and b["converged"] and max(abs(a["beta"] - b["beta"]), abs(a["gamma"] - b["gamma"])) > 1e-3
    )

    derived_p1 = derive_v3_from_admisibilidad(p1_adm_typed, exp_p1)
    derived_p2 = derive_v3_from_admisibilidad(p2_adm_typed, exp_p2)

    m_ref = _extract_metrics(derived_ref)
    m_cf = _extract_metrics(derived_cf)
    m_p1 = _extract_metrics(derived_p1)
    m_p2 = _extract_metrics(derived_p2)

    # Build Table S19 / Table S48 comparative CSV/JSON
    comp_csv_rows: List[Dict[str, Any]] = []
    scenario_entries: List[Dict[str, Any]] = []
    for key in m_ref["order"]:
        sc_str = "/".join(key)
        d_cf = _classify_scenario_diff(m_ref, m_cf, key)
        d_p1 = _classify_scenario_diff(m_ref, m_p1, key)
        d_p2 = _classify_scenario_diff(m_ref, m_p2, key)
        scenario_entries.append(
            {"scenario": sc_str, "cf1975_vs_ref": d_cf, "multiarranque_p1_vs_ref": d_p1, "multiarranque_p2_vs_ref": d_p2}
        )
        comp_csv_rows.append(
            {
                "escenario": key[0],
                "verdad": key[1],
                "grilla": key[2],
                "variante": key[3],
                "n_pares_ref": d_cf["n_pares_ref"],
                "n_pares_cf1975": d_cf["n_pares_cand"],
                "n_pares_p1": d_p1["n_pares_cand"],
                "n_pares_p2": d_p2["n_pares_cand"],
                "A_pp_propio_ref": d_cf["A_pp_propio_ref"],
                "A_pp_propio_cf1975": d_cf["A_pp_propio_cand"],
                "A_pp_propio_p1": d_p1["A_pp_propio_cand"],
                "A_pp_propio_p2": d_p2["A_pp_propio_cand"],
                "A_pp_ctrl_global_ref": d_cf["A_pp_ctrl_global_ref"],
                "A_pp_ctrl_global_cf1975": d_cf["A_pp_ctrl_global_cand"],
                "A_pp_ctrl_global_p1": d_p1["A_pp_ctrl_global_cand"],
                "A_pp_ctrl_global_p2": d_p2["A_pp_ctrl_global_cand"],
                "cf1975_categories": ";".join(d_cf["categories"]),
                "p1_categories": ";".join(d_p1["categories"]),
                "p2_categories": ";".join(d_p2["categories"]),
            }
        )

    variants = [
        ("referencia", "Official reference", m_ref),
        ("contrafactual_1975", "Row-1975 counterfactual", m_cf),
        ("multiarranque_P1_exp", "Multi-start P1 (+ exp)", m_p1),
        ("multiarranque_P2_exp", "Multi-start P2 (+ exp)", m_p2),
    ]
    classifications = {vid: _classify_claims(m_ref, vm) for vid, _, vm in variants}

    c_csv_rows: List[Dict[str, Any]] = []
    c_json_map: Dict[str, Dict[str, str]] = {vid: {} for vid, _, _ in variants}
    for meta in CLAIMS_META:
        cid = meta["id"]
        row: Dict[str, Any] = {"claim_id": cid, "section": meta["section"], "summary": meta["summary"]}
        for vid, _, _ in variants:
            cls_lbl, val_str, reason = classifications[vid][cid]
            row[f"{vid}_clasificacion"] = cls_lbl
            row[f"{vid}_valor"] = val_str
            row[f"{vid}_motivo"] = reason
            c_json_map[vid][cid] = cls_lbl
        c_csv_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_canonical(out_dir / "matriz_comparativa.csv", comp_csv_rows, list(comp_csv_rows[0].keys()))
    write_csv_canonical(out_dir / "MATRIZ_C1_C6.csv", c_csv_rows, list(c_csv_rows[0].keys()))

    comp_payload = {
        "schema_version": "s25_1_matriz_comparativa_v1.0",
        "protocol_sha256": proto_sha,
        "global_summary": {
            "K_global_ref": m_ref["K_global"],
            "K_global_cf1975": m_cf["K_global"],
            "K_global_p1": m_p1["K_global"],
            "K_global_p2": m_p2["K_global"],
            "A_pp_global_ref": m_ref["A_pp_exp_global"],
            "A_pp_global_cf1975": m_cf["A_pp_exp_global"],
            "A_pp_global_p1": m_p1["A_pp_exp_global"],
            "A_pp_global_p2": m_p2["A_pp_exp_global"],
            "distribucion_tamanos_ref": m_ref["dist_counts"],
            "distribucion_tamanos_cf1975": m_cf["dist_counts"],
            "distribucion_tamanos_p1": m_p1["dist_counts"],
            "distribucion_tamanos_p2": m_p2["dist_counts"],
        },
        "p2_vs_p1_rows_changed": n_rows_p2_differs_p1,
        "row_1975_counterfactual": cf_rep["row_1975_counterfactual"],
        "multiarranque_totals": ms_rep["totals"],
        "scenarios": scenario_entries,
        "claims_c1_c6": c_json_map,
    }
    (out_dir / "matriz_comparativa.json").write_text(
        json.dumps(json_clean(comp_payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "MATRIZ_C1_C6.json").write_text(
        json.dumps(json_clean({"protocol_sha256": proto_sha, "claims_c1_c6": c_json_map, "rows": c_csv_rows}), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    elapsed = round(time.perf_counter() - t0, 4)
    # Render Markdown summaries
    md_comp: List[str] = [
        "# Table S19 / Table S48 Sensitivity Matrix (`MATRIZ_COMPARATIVA.md`, S25.1)",
        "",
        f"- **Protocol file SHA-256:** `{proto_sha}`",
        f"- **Generated by:** `s25/matriz_s19_c1_c6.py` (elapsed: `{elapsed} s`)",
        f"- **P2 vs P1 row differences:** `{n_rows_p2_differs_p1}` / `2254` rows",
        "",
        "| Scenario | Nodes (Ref / CF / P1 / P2) | Own A_pp (Ref / CF / P1 / P2) | Global A_pp (Ref / CF / P1 / P2) |",
        "|---|---|---|---|",
    ]
    for r in comp_csv_rows:
        sc = f"{r['escenario']}/{r['verdad']}/{r['grilla']}/{r['variante']}"
        md_comp.append(
            f"| `{sc}` | {r['n_pares_ref']} / {r['n_pares_cf1975']} / {r['n_pares_p1']} / {r['n_pares_p2']} "
            f"| {_fmt(r['A_pp_propio_ref'], 5)} / {_fmt(r['A_pp_propio_cf1975'], 5)} / {_fmt(r['A_pp_propio_p1'], 5)} / {_fmt(r['A_pp_propio_p2'], 5)} "
            f"| {_fmt(r['A_pp_ctrl_global_ref'], 5)} / {_fmt(r['A_pp_ctrl_global_cf1975'], 5)} / {_fmt(r['A_pp_ctrl_global_p1'], 5)} / {_fmt(r['A_pp_ctrl_global_p2'], 5)} |"
        )
    (out_dir / "MATRIZ_COMPARATIVA.md").write_text("\n".join(md_comp) + "\n", encoding="utf-8")

    md_c: List[str] = [
        "# Claims Matrix C1-C6 Across Four Variants (`MATRIZ_C1_C6.md`, S25.1)",
        "",
        f"- **Protocol file SHA-256:** `{proto_sha}`",
        f"- **Generated by:** `s25/matriz_s19_c1_c6.py` (elapsed: `{elapsed} s`)",
        "",
        "| ID | Reference | Row-1975 CF | Multi-start P1 (+ exp) | Multi-start P2 (+ exp) |",
        "|---|---|---|---|---|",
    ]
    for meta in CLAIMS_META:
        cid = meta["id"]
        cells = [f"**`{classifications[vid][cid][0]}`**<br>`{classifications[vid][cid][1]}`" for vid, _, _ in variants]
        md_c.append(f"| **`{cid}`** | {' | '.join(cells)} |")
    (out_dir / "MATRIZ_C1_C6.md").write_text("\n".join(md_c) + "\n", encoding="utf-8")

    print(f"matriz_s19_c1_c6: wrote comparative and C1-C6 outputs to {out_dir} (p2_vs_p1_rows={n_rows_p2_differs_p1}, elapsed={elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
