#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exact adversarial robustness envelope of K_global and the C2 margin (S25.1).

Considers ALL coherent root selections across the 2,254 synthetic rows and
42 experimental rows (2,296 rows total):
- In each row ``r``, the available options ``O_r`` are all distinct converged
  fixed points discovered by the 17 preregistered starts; if 0 starts converge,
  the sole option is the official non-converged record (``admisible = False``).

Exploits exact node-by-node and entity-by-entity separability of ``v3_controles``
to compute ``K_global_min``, ``K_global_max``, ``A_pp_exp_min(K)``,
``A_pp_ctrl_max(K)``, and the exact adversarial margin over all achievable ``K``.

Outputs (written to ``--out-dir``):
- ``ENVOLVENTE.json``, ``ENVOLVENTE.md``
"""
from __future__ import annotations

import argparse
import itertools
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
    isfinite_num,
    json_clean,
    load_csv_rows,
    resolve_ref_dir,
    sha256_file,
    validate_external_out_dir,
)

MAX_EXHAUSTIVE_TOGGLE_NODES = 16


def _fmt(v: Any, dec: int = 6) -> str:
    if v is None or not isfinite_num(v):
        return "-"
    return f"{float(v):.{dec}f}"


def _exact_min_span(sets_by_node: Dict[float, List[Tuple[float, Any]]]) -> Tuple[float, Dict[float, Any]]:
    """Exact minimum of (max_t v_t - min_t v_t) choosing one (v_t, meta_t) per node t."""
    nodes = sorted(sets_by_node.keys())
    sorted_opts = {t: sorted(sets_by_node[t], key=lambda x: x[0]) for t in nodes}
    all_candidates = sorted({v for t in nodes for v, _ in sorted_opts[t]})

    best_span = float("inf")
    best_choice: Dict[float, Any] = {}

    for a in all_candidates:
        cur_choice: Dict[float, Any] = {}
        cur_max = -float("inf")
        feasible = True
        for t in nodes:
            picked = None
            for v, meta in sorted_opts[t]:
                if v >= a - 1e-15:
                    picked = (v, meta)
                    break
            if picked is None:
                feasible = False
                break
            cur_choice[t] = {"D": picked[0], **picked[1]}
            if picked[0] > cur_max:
                cur_max = picked[0]
        if feasible:
            span = float(cur_max - a)
            if span < best_span:
                best_span = span
                best_choice = cur_choice
    return best_span, best_choice


def _exact_max_span(sets_by_node: Dict[float, List[Tuple[float, Any]]]) -> Tuple[float, Dict[str, Any]]:
    """Exact maximum of (v_{t1} - v_{t2}) over distinct nodes t1 != t2 in K."""
    nodes = sorted(sets_by_node.keys())
    lo_by_t = {t: min(sets_by_node[t], key=lambda x: x[0]) for t in nodes}
    hi_by_t = {t: max(sets_by_node[t], key=lambda x: x[0]) for t in nodes}

    best_span = -1.0
    witness: Dict[str, Any] = {}
    for t1 in nodes:
        for t2 in nodes:
            if t1 == t2:
                continue
            diff = float(hi_by_t[t1][0] - lo_by_t[t2][0])
            if diff > best_span:
                best_span = diff
                witness = {
                    "Tc_max": t1,
                    "D_max": hi_by_t[t1][0],
                    "meta_max": hi_by_t[t1][1],
                    "Tc_min": t2,
                    "D_min": lo_by_t[t2][0],
                    "meta_min": lo_by_t[t2][1],
                }
    return max(0.0, best_span), witness


def _evaluate_K_adversarial(
    K: List[float],
    exp_D_opts: Dict[float, List[Tuple[float, Any]]],
    ctrl_D_opts: Dict[str, Dict[float, List[Tuple[float, Any]]]],
) -> Dict[str, Any]:
    """Compute exact adversarial bounds on a fixed achievable node set K."""
    if len(K) < 2:
        return {
            "K": K,
            "n_nodes": len(K),
            "app_defined": False,
            "A_pp_exp_min": None,
            "A_pp_ctrl_max": None,
            "worst_ctrl_scenario": None,
            "margin_abs_min": None,
            "margin_ratio_min": None,
            "exp_strictly_exceeds_all": None,
        }
    exp_sub = {t: exp_D_opts[t] for t in K}
    exp_min, exp_witness = _exact_min_span(exp_sub)

    worst_ctrl_val = -1.0
    worst_ctrl_sc = None
    worst_ctrl_witness: Dict[str, Any] = {}
    for sc_id, d_map in ctrl_D_opts.items():
        c_sub = {t: d_map[t] for t in K}
        c_max, c_wit = _exact_max_span(c_sub)
        if c_max > worst_ctrl_val:
            worst_ctrl_val = c_max
            worst_ctrl_sc = sc_id
            worst_ctrl_witness = c_wit

    margin_abs = float(exp_min - worst_ctrl_val)
    margin_ratio = float(exp_min / worst_ctrl_val) if worst_ctrl_val > 0 else float("inf")
    return {
        "K": K,
        "n_nodes": len(K),
        "app_defined": True,
        "A_pp_exp_min": exp_min,
        "exp_min_witness": exp_witness,
        "A_pp_ctrl_max": worst_ctrl_val,
        "worst_ctrl_scenario": worst_ctrl_sc,
        "worst_ctrl_witness": worst_ctrl_witness,
        "margin_abs_min": margin_abs,
        "margin_ratio_min": margin_ratio,
        "exp_strictly_exceeds_all": bool(exp_min > worst_ctrl_val),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute exact adversarial robustness envelope (S25.1).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--ref-dir", type=Path, default=None)
    parser.add_argument("--ms-dir", type=Path, required=True, help="Directory with multiarranque_clusters.csv")
    parser.add_argument("--exp-dir", type=Path, required=True, help="Directory with exp_por_fila.csv and exp_clusters.csv")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    ref_v3 = resolve_ref_dir(pkg_dir, args.ref_dir) / "datos/v3"
    ms_dir = args.ms_dir.resolve()
    exp_dir = args.exp_dir.resolve()
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)

    for req in (
        ref_v3 / "admisibilidad.csv",
        ms_dir / "multiarranque_clusters.csv",
        exp_dir / "exp_por_fila.csv",
        exp_dir / "exp_clusters.csv",
        args.protocol.resolve(),
    ):
        if not req.is_file():
            raise SystemExit(f"ERROR: required input not found: {req}")

    proto_sha = sha256_file(args.protocol.resolve())

    ref_adm_rows = load_csv_rows(ref_v3 / "admisibilidad.csv")
    syn_clusters = load_csv_rows(ms_dir / "multiarranque_clusters.csv")
    exp_rows = load_csv_rows(exp_dir / "exp_por_fila.csv")
    exp_clusters = load_csv_rows(exp_dir / "exp_clusters.csv")

    syn_cls_by_row: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for c in syn_clusters:
        syn_cls_by_row[int(c["row_1based"])].append(c)

    exp_cls_by_row: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for c in exp_clusters:
        exp_cls_by_row[int(c["row_1based"])].append(c)

    opts: Dict[str, Dict[float, Dict[str, List[Dict[str, Any]]]]] = defaultdict(lambda: defaultdict(dict))
    entity_order: List[str] = ["EXP"]
    total_log10_combinations = 0.0
    n_rows_with_choices_gt_1 = 0

    for r in exp_rows:
        rid = int(r["row_1based"])
        tc = float(r["Tc"])
        w = r["ventana"]
        cls = exp_cls_by_row.get(rid, [])
        if cls:
            o = [
                {
                    "row_1based": rid,
                    "cluster_rank_p1": int(c["cluster_rank_p1"]),
                    "min_seed_idx": int(c["min_seed_idx"]),
                    "beta": float(c["beta"]),
                    "gamma": float(c["gamma"]),
                    "admisible": c["admisible"] == "True",
                }
                for c in cls
            ]
        else:
            o = [{"row_1based": rid, "cluster_rank_p1": 0, "min_seed_idx": 0, "beta": float("nan"), "gamma": float("nan"), "admisible": False}]
        opts["EXP"][tc][w] = o
        if len(o) > 1:
            n_rows_with_choices_gt_1 += 1
            total_log10_combinations += math.log10(len(o))

    for idx_1based, r in enumerate(ref_adm_rows, start=1):
        sc_id = f"{r['escenario']}/{r['verdad']}/{r['grilla']}/{r['variante']}"
        if sc_id not in entity_order:
            entity_order.append(sc_id)
        tc = float(r["Tc"])
        w = r["ventana"]
        cls = syn_cls_by_row.get(idx_1based, [])
        if cls:
            o = [
                {
                    "row_1based": idx_1based,
                    "cluster_rank_p1": int(c["cluster_rank"]),
                    "min_seed_idx": int(c["min_seed_idx"]),
                    "beta": float(c["beta"]),
                    "gamma": float(c["gamma"]),
                    "admisible": c["admisible"] == "True",
                }
                for c in cls
            ]
        else:
            o = [{"row_1based": idx_1based, "cluster_rank_p1": 0, "min_seed_idx": 0, "beta": float("nan"), "gamma": float("nan"), "admisible": False}]
        opts[sc_id][tc][w] = o
        if len(o) > 1:
            n_rows_with_choices_gt_1 += 1
            total_log10_combinations += math.log10(len(o))

    can_adm: Dict[str, Dict[float, bool]] = defaultdict(dict)
    forced_adm: Dict[str, Dict[float, bool]] = defaultdict(dict)
    D_opts: Dict[str, Dict[float, List[Tuple[float, Any]]]] = defaultdict(dict)

    per_entity_summary: List[Dict[str, Any]] = []
    for eid in entity_order:
        k_min_e: List[float] = []
        k_max_e: List[float] = []
        for tc in sorted(opts[eid].keys()):
            o20 = opts[eid][tc]["20-40"]
            o30 = opts[eid][tc]["30-40"]
            a20 = [x for x in o20 if x["admisible"]]
            a30 = [x for x in o30 if x["admisible"]]
            c_ok = bool(a20 and a30)
            f_ok = bool(c_ok and len(a20) == len(o20) and len(a30) == len(o30))
            can_adm[eid][tc] = c_ok
            forced_adm[eid][tc] = f_ok
            if c_ok:
                k_max_e.append(tc)
                d_list: List[Tuple[float, Any]] = []
                for x20 in a20:
                    for x30 in a30:
                        d_list.append(
                            (
                                float(x30["gamma"] - x20["gamma"]),
                                {
                                    "rank20_p1": x20["cluster_rank_p1"],
                                    "rank30_p1": x30["cluster_rank_p1"],
                                    "gamma_20": x20["gamma"],
                                    "gamma_30": x30["gamma"],
                                },
                            )
                        )
                D_opts[eid][tc] = d_list
            if f_ok:
                k_min_e.append(tc)
        app_max_e, _ = _exact_max_span({t: D_opts[eid][t] for t in k_max_e}) if len(k_max_e) >= 2 else (None, {})
        app_min_kmin_e, _ = _exact_min_span({t: D_opts[eid][t] for t in k_min_e}) if len(k_min_e) >= 2 else (None, {})
        per_entity_summary.append(
            {
                "entity": eid,
                "n_K_min": len(k_min_e),
                "n_K_max": len(k_max_e),
                "n_optional_nodes": len(k_max_e) - len(k_min_e),
                "optional_nodes": sorted(set(k_max_e) - set(k_min_e)),
                "A_pp_propio_min_on_K_min": app_min_kmin_e,
                "A_pp_propio_max_overall": app_max_e,
            }
        )

    exp_grid = sorted(opts["EXP"].keys())
    K_global_min = [tc for tc in exp_grid if all(forced_adm[eid].get(tc, False) for eid in entity_order)]
    K_global_max = [tc for tc in exp_grid if all(can_adm[eid].get(tc, False) for eid in entity_order)]
    toggle_nodes = [tc for tc in K_global_max if tc not in K_global_min]

    toggle_causes: Dict[str, List[str]] = {}
    for tc in toggle_nodes:
        toggle_causes[str(tc)] = [eid for eid in entity_order if can_adm[eid].get(tc, False) and not forced_adm[eid].get(tc, False)]

    exp_D = D_opts["EXP"]
    ctrl_D = {eid: D_opts[eid] for eid in entity_order if eid != "EXP"}

    exhaustive_evals: List[Dict[str, Any]] = []
    exploratory_evals: List[Dict[str, Any]] = []
    method_used = "exacto_exhaustivo"

    if len(toggle_nodes) <= MAX_EXHAUSTIVE_TOGGLE_NODES:
        for r_len in range(len(toggle_nodes) + 1):
            for sub in itertools.combinations(toggle_nodes, r_len):
                K = sorted(K_global_min + list(sub))
                exhaustive_evals.append(_evaluate_K_adversarial(K, exp_D, ctrl_D))
    else:
        method_used = "exacto_parcial_mas_exploratorio"
        exhaustive_evals.append(_evaluate_K_adversarial(K_global_min, exp_D, ctrl_D))
        exhaustive_evals.append(_evaluate_K_adversarial(K_global_max, exp_D, ctrl_D))
        rng = np.random.default_rng(20261225)
        seen = {tuple(K_global_min), tuple(K_global_max)}
        for _ in range(10000):
            mask = rng.integers(0, 2, size=len(toggle_nodes))
            K = sorted(K_global_min + [tc for tc, m in zip(toggle_nodes, mask) if m == 1])
            tk = tuple(K)
            if tk in seen:
                continue
            seen.add(tk)
            exploratory_evals.append(_evaluate_K_adversarial(K, exp_D, ctrl_D))

    all_evals = exhaustive_evals + exploratory_evals
    defined_evals = [e for e in all_evals if e["app_defined"]]
    undefined_K_exists = any(not e["app_defined"] for e in all_evals)

    worst_abs = min(defined_evals, key=lambda e: e["margin_abs_min"]) if defined_evals else None
    worst_ratio = min(defined_evals, key=lambda e: e["margin_ratio_min"]) if defined_evals else None
    ref_K_eval = next((e for e in all_evals if e["K"] == [22.5, 22.75, 23.0]), None)

    elapsed = round(time.perf_counter() - t0, 4)
    payload = {
        "schema_version": "s25_1_envolvente_v1.0",
        "protocol_sha256": proto_sha,
        "elapsed_s": elapsed,
        "method": method_used,
        "limitation": (
            "Available roots in each row are restricted to the converged fixed points "
            "discovered by the 17 deterministic starts of the preregistered protocol."
        ),
        "combinatorics": {
            "n_rows_total_syn_plus_exp": len(ref_adm_rows) + len(exp_rows),
            "n_rows_with_gt_1_option": n_rows_with_choices_gt_1,
            "log10_total_coherent_selections": total_log10_combinations,
        },
        "K_global_bounds": {
            "K_global_min": K_global_min,
            "n_K_global_min": len(K_global_min),
            "K_global_max": K_global_max,
            "n_K_global_max": len(K_global_max),
            "toggle_nodes": toggle_nodes,
            "toggle_causes": toggle_causes,
            "n_achievable_K_global_subsets": 2 ** len(toggle_nodes),
            "exists_coherent_K_with_lt_2_nodes": undefined_K_exists,
        },
        "adversarial_on_ref_K_22_5_23_0": ref_K_eval,
        "global_worst_margin_abs": worst_abs,
        "global_worst_margin_ratio": worst_ratio,
        "exhaustive_K_evaluations": exhaustive_evals,
        "exploratory_K_evaluations": exploratory_evals,
        "per_entity_bounds": per_entity_summary,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ENVOLVENTE.json"
    md_path = out_dir / "ENVOLVENTE.md"
    json_path.write_text(json.dumps(json_clean(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md: List[str] = [
        "# Exact Adversarial Robustness Envelope (`ENVOLVENTE.md`, S25.1)",
        "",
        f"- **Protocol file SHA-256:** `{proto_sha}`",
        f"- **Generated by:** `s25/envolvente_robustez.py` (elapsed: `{elapsed} s`)",
        f"- **Method:** `{method_used}`",
        f"- **Declared limitation:** {payload['limitation']}",
        "",
        "## Exact Bounds on `K_global` and Adversarial C2 Margin",
        "",
        f"- **Combinatorial space:** `{n_rows_with_choices_gt_1}` multi-root rows among `{len(ref_adm_rows) + len(exp_rows)}` rows (`log10 = {_fmt(total_log10_combinations, 3)}`)",
        f"- **`K_global_min`:** `{K_global_min}` (`{len(K_global_min)}` nodes)",
        f"- **`K_global_max`:** `{K_global_max}` (`{len(K_global_max)}` nodes)",
        f"- **Achievable subsets:** `{2 ** len(toggle_nodes)}` (`exists |K| < 2`: `{undefined_K_exists}`)",
    ]
    if worst_abs:
        md.extend(
            [
                f"- **Worst-case `A_pp_exp_min`:** `{_fmt(worst_abs['A_pp_exp_min'], 6)}`",
                f"- **Worst-case `A_pp_ctrl_max`:** `{_fmt(worst_abs['A_pp_ctrl_max'], 6)}` (`{worst_abs['worst_ctrl_scenario']}`)",
                f"- **Worst-case absolute margin:** `{_fmt(worst_abs['margin_abs_min'], 6)}`",
                f"- **Worst-case ratio:** `{_fmt(worst_abs['margin_ratio_min'], 4)}x` (`exp > all`: `{worst_abs['exp_strictly_exceeds_all']}`)",
            ]
        )
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        f"envolvente_robustez: method={method_used} K_min={K_global_min} K_max={K_global_max} "
        f"worst_margin_abs={worst_abs['margin_abs_min'] if worst_abs else None} elapsed={elapsed:.2f}s"
    )
    print(f"  wrote: {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
