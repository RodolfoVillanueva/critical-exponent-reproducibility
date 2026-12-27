#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-selection synthetic truth-recovery evaluation over V3 controls (S25.1).

Strictly evaluative: truth parameters (beta_true, gamma_true, Tc_true) are NEVER
used during selection. Evaluates three procedures:
- A_oficial: Official single-start (``--ref-dir/datos/v3/admisibilidad.csv``)
- B_P1: Multi-start P1 ``(residual_fp, rss_norm, min_seed_idx)``
- C_P2: Multi-start P2 ``(rss_norm, residual_fp, min_seed_idx)``

Outputs (written to ``--out-dir``):
- ``recuperacion_verdad.csv``, ``recuperacion_verdad.json``, ``RECUPERACION.md``
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    parse_float_exact,
    resolve_ref_dir,
    sha256_file,
    validate_external_out_dir,
    write_csv_canonical,
)

FAMILIES = ("S0", "S1", "S2a", "S2a_replica", "S2b")


def _summary_stats(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.array([float(v) for v in vals if isfinite_num(v)], dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "iqr": None,
            "mae": None,
            "rmse": None,
            "min": None,
            "max": None,
            "max_abs": None,
        }
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if n >= 2 else None,
        "iqr": float(q75 - q25),
        "mae": float(np.mean(np.abs(arr))),
        "rmse": float(math.sqrt(float(np.mean(arr * arr)))),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "max_abs": float(np.max(np.abs(arr))),
    }


def _fmt(v: Any, dec: int = 5) -> str:
    if v is None or not isfinite_num(v):
        return "-"
    return f"{float(v):.{dec}f}"


def _build_procedure_rows(
    ref_adm_rows: List[Dict[str, str]],
    ms_clusters_by_row: Dict[int, List[Dict[str, str]]],
    mode: str,
) -> List[Dict[str, Any]]:
    """Build 2,254 selected rows for mode in {'A_oficial', 'B_P1', 'C_P2'} WITHOUT looking at truth."""
    out: List[Dict[str, Any]] = []
    for idx_1based, r in enumerate(ref_adm_rows, start=1):
        sc_key = (r["escenario"], r["verdad"], r["grilla"], r["variante"])
        tc = float(r["Tc"])
        wname = r["ventana"]
        if mode == "A_oficial":
            out.append(
                {
                    "row_1based": idx_1based,
                    "sc_key": sc_key,
                    "escenario": sc_key[0],
                    "verdad": sc_key[1],
                    "grilla": sc_key[2],
                    "variante": sc_key[3],
                    "Tc": tc,
                    "ventana": wname,
                    "beta": parse_float_exact(r["beta"]),
                    "gamma": parse_float_exact(r["gamma"]),
                    "converged": r["converged"] == "True",
                    "admisible": r["admisible"] == "True",
                }
            )
            continue

        cls = ms_clusters_by_row.get(idx_1based, [])
        if not cls:
            out.append(
                {
                    "row_1based": idx_1based,
                    "sc_key": sc_key,
                    "escenario": sc_key[0],
                    "verdad": sc_key[1],
                    "grilla": sc_key[2],
                    "variante": sc_key[3],
                    "Tc": tc,
                    "ventana": wname,
                    "beta": parse_float_exact(r["beta"]),
                    "gamma": parse_float_exact(r["gamma"]),
                    "converged": False,
                    "admisible": False,
                }
            )
            continue

        if mode == "B_P1":
            chosen = min(cls, key=lambda c: (float(c["residual_fp"]), float(c["rss_norm"]), int(c["min_seed_idx"])))
        elif mode == "C_P2":
            chosen = min(cls, key=lambda c: (float(c["rss_norm"]), float(c["residual_fp"]), int(c["min_seed_idx"])))
        else:
            raise ValueError(mode)

        out.append(
            {
                "row_1based": idx_1based,
                "sc_key": sc_key,
                "escenario": sc_key[0],
                "verdad": sc_key[1],
                "grilla": sc_key[2],
                "variante": sc_key[3],
                "Tc": tc,
                "ventana": wname,
                "beta": float(chosen["beta"]),
                "gamma": float(chosen["gamma"]),
                "converged": True,
                "admisible": chosen["admisible"] == "True",
            }
        )
    return out


def _evaluate_procedure(
    rows: List[Dict[str, Any]],
    truth_by_sc: Dict[Tuple[str, str, str, str], Dict[str, float]],
    sc_order: List[Tuple[str, str, str, str]],
) -> Dict[str, Any]:
    """Evaluate all recovery metrics for one procedure."""
    by_sc: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sc[r["sc_key"]].append(r)

    ks_by_sc: Dict[Tuple[str, str, str, str], List[float]] = {}
    ds_by_sc: Dict[Tuple[str, str, str, str], Dict[float, float]] = {}
    app_by_sc: Dict[Tuple[str, str, str, str], Optional[float]] = {}

    for sc in sc_order:
        by_tc: Dict[float, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in by_sc[sc]:
            by_tc[r["Tc"]][r["ventana"]] = r
        ks: List[float] = []
        ds: Dict[float, float] = {}
        for tc in sorted(by_tc.keys()):
            a20 = by_tc[tc].get("20-40")
            a30 = by_tc[tc].get("30-40")
            if a20 and a30 and a20["admisible"] and a30["admisible"]:
                ks.append(tc)
                ds[tc] = float(a30["gamma"]) - float(a20["gamma"])
        ks_by_sc[sc] = ks
        ds_by_sc[sc] = ds
        vals = list(ds.values())
        app_by_sc[sc] = float(max(vals) - min(vals)) if len(vals) >= 2 else None

    s0_ref_key = {v: ("S0", v, "G-exp", "") for v in ("V-A", "V-B", "V-C")}

    err_adm_b, err_adm_g = [], []
    err_tct_b, err_tct_g = [], []
    err_ks_b, err_ks_g = [], []
    n_tct_rows_total = 0
    n_tct_rows_adm = 0
    n_ks_rows_total = 0

    by_family_adm_b: Dict[str, List[float]] = defaultdict(list)
    by_family_adm_g: Dict[str, List[float]] = defaultdict(list)
    by_family_tct_b: Dict[str, List[float]] = defaultdict(list)
    by_family_tct_g: Dict[str, List[float]] = defaultdict(list)
    by_family_ks_b: Dict[str, List[float]] = defaultdict(list)
    by_family_ks_g: Dict[str, List[float]] = defaultdict(list)
    by_family_row_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])

    per_scenario: List[Dict[str, Any]] = []
    by_family_sc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for sc in sc_order:
        esc, verdad, grilla, variante = sc
        tr = truth_by_sc[sc]
        b_t, g_t, tc_t = tr["beta_true"], tr["gamma_true"], tr["Tc_true"]
        ks_set = set(ks_by_sc[sc])
        sc_rows = by_sc[sc]

        sc_adm_b, sc_adm_g = [], []
        sc_tct_b, sc_tct_g = [], []
        sc_ks_b, sc_ks_g = [], []
        n_adm_sc = 0
        for r in sc_rows:
            by_family_row_counts[esc][1] += 1
            is_tct = abs(r["Tc"] - tc_t) < 1e-9
            if is_tct:
                n_tct_rows_total += 1
            if r["admisible"]:
                n_adm_sc += 1
                by_family_row_counts[esc][0] += 1
                db = r["beta"] - b_t
                dg = r["gamma"] - g_t
                err_adm_b.append(db)
                err_adm_g.append(dg)
                sc_adm_b.append(db)
                sc_adm_g.append(dg)
                by_family_adm_b[esc].append(db)
                by_family_adm_g[esc].append(dg)
                if is_tct:
                    n_tct_rows_adm += 1
                    err_tct_b.append(db)
                    err_tct_g.append(dg)
                    sc_tct_b.append(db)
                    sc_tct_g.append(dg)
                    by_family_tct_b[esc].append(db)
                    by_family_tct_g[esc].append(dg)
                if r["Tc"] in ks_set:
                    n_ks_rows_total += 1
                    err_ks_b.append(db)
                    err_ks_g.append(dg)
                    sc_ks_b.append(db)
                    sc_ks_g.append(dg)
                    by_family_ks_b[esc].append(db)
                    by_family_ks_g[esc].append(dg)

        tc_true_in_ks = any(abs(t - tc_t) < 1e-9 for t in ks_by_sc[sc])
        d_at_tct = ds_by_sc[sc].get(tc_t)
        abs_d_at_tct = abs(d_at_tct) if d_at_tct is not None else None

        s0_key = s0_ref_key[verdad]
        common_s0 = sorted(set(ks_by_sc[sc]) & set(ks_by_sc[s0_key]))
        mae_d_vs_s0 = (
            float(np.mean([abs(ds_by_sc[sc][t] - ds_by_sc[s0_key][t]) for t in common_s0]))
            if common_s0
            else None
        )
        delta_app_vs_s0 = (
            (app_by_sc[sc] - app_by_sc[s0_key])
            if (app_by_sc[sc] is not None and app_by_sc[s0_key] is not None)
            else None
        )

        sc_rec = {
            "escenario": esc,
            "verdad": verdad,
            "grilla": grilla,
            "variante": variante,
            "scenario_id": "/".join(sc),
            "beta_true": b_t,
            "gamma_true": g_t,
            "Tc_true": tc_t,
            "n_rows_total": len(sc_rows),
            "n_rows_admisible": n_adm_sc,
            "admisible_rate": n_adm_sc / len(sc_rows),
            "n_pares_Ks": len(ks_by_sc[sc]),
            "Tc_true_in_Ks": tc_true_in_ks,
            "D_at_Tc_true": d_at_tct,
            "abs_D_at_Tc_true": abs_d_at_tct,
            "A_pp_propio": app_by_sc[sc],
            "delta_A_pp_vs_S0": delta_app_vs_s0,
            "n_common_nodes_vs_S0": len(common_s0),
            "mae_D_vs_S0_common": mae_d_vs_s0,
            "err_beta_adm_mean": _summary_stats(sc_adm_b)["mean"],
            "err_gamma_adm_mean": _summary_stats(sc_adm_g)["mean"],
            "err_beta_adm_mae": _summary_stats(sc_adm_b)["mae"],
            "err_gamma_adm_mae": _summary_stats(sc_adm_g)["mae"],
            "err_beta_tct_mean": _summary_stats(sc_tct_b)["mean"],
            "err_gamma_tct_mean": _summary_stats(sc_tct_g)["mean"],
            "err_beta_tct_mae": _summary_stats(sc_tct_b)["mae"],
            "err_gamma_tct_mae": _summary_stats(sc_tct_g)["mae"],
            "err_beta_ks_mean": _summary_stats(sc_ks_b)["mean"],
            "err_gamma_ks_mean": _summary_stats(sc_ks_g)["mean"],
            "err_beta_ks_mae": _summary_stats(sc_ks_b)["mae"],
            "err_gamma_ks_mae": _summary_stats(sc_ks_g)["mae"],
        }
        per_scenario.append(sc_rec)
        by_family_sc[esc].append(sc_rec)

    by_family_summary: Dict[str, Any] = {}
    for fam in FAMILIES:
        scs = by_family_sc[fam]
        n_adm_f, n_tot_f = by_family_row_counts[fam]
        cov_count = sum(1 for x in scs if x["Tc_true_in_Ks"])
        by_family_summary[fam] = {
            "n_scenarios": len(scs),
            "n_rows_admisible": n_adm_f,
            "n_rows_total": n_tot_f,
            "admisible_rate": (n_adm_f / n_tot_f) if n_tot_f else None,
            "Tc_true_coverage_count": cov_count,
            "Tc_true_coverage_rate": (cov_count / len(scs)) if scs else None,
            "n_pares_Ks_stats": _summary_stats([x["n_pares_Ks"] for x in scs]),
            "A_pp_propio_stats": _summary_stats([x["A_pp_propio"] for x in scs if x["A_pp_propio"] is not None]),
            "abs_D_at_Tc_true_stats": _summary_stats([x["abs_D_at_Tc_true"] for x in scs if x["abs_D_at_Tc_true"] is not None]),
            "mae_D_vs_S0_stats": _summary_stats([x["mae_D_vs_S0_common"] for x in scs if x["mae_D_vs_S0_common"] is not None]),
            "err_beta_adm": _summary_stats(by_family_adm_b[fam]),
            "err_gamma_adm": _summary_stats(by_family_adm_g[fam]),
            "err_beta_tct": _summary_stats(by_family_tct_b[fam]),
            "err_gamma_tct": _summary_stats(by_family_tct_g[fam]),
            "err_beta_ks": _summary_stats(by_family_ks_b[fam]),
            "err_gamma_ks": _summary_stats(by_family_ks_g[fam]),
            "scenario_level_err_beta_ks_mean_dispersion": _summary_stats(
                [x["err_beta_ks_mean"] for x in scs if x["err_beta_ks_mean"] is not None]
            ),
            "scenario_level_err_gamma_ks_mean_dispersion": _summary_stats(
                [x["err_gamma_ks_mean"] for x in scs if x["err_gamma_ks_mean"] is not None]
            ),
        }

    overall_cov = sum(1 for x in per_scenario if x["Tc_true_in_Ks"])
    return {
        "overall": {
            "n_rows_total": len(rows),
            "n_rows_admisible": len(err_adm_b),
            "admisible_rate": len(err_adm_b) / len(rows),
            "n_tct_rows_total": n_tct_rows_total,
            "n_tct_rows_admisible": n_tct_rows_adm,
            "n_ks_rows_total": n_ks_rows_total,
            "Tc_true_coverage_count": overall_cov,
            "Tc_true_coverage_rate": overall_cov / len(sc_order),
            "err_beta_adm": _summary_stats(err_adm_b),
            "err_gamma_adm": _summary_stats(err_adm_g),
            "err_beta_tct": _summary_stats(err_tct_b),
            "err_gamma_tct": _summary_stats(err_tct_g),
            "err_beta_ks": _summary_stats(err_ks_b),
            "err_gamma_ks": _summary_stats(err_ks_g),
            "abs_D_at_Tc_true": _summary_stats([x["abs_D_at_Tc_true"] for x in per_scenario if x["abs_D_at_Tc_true"] is not None]),
        },
        "by_family": by_family_summary,
        "per_scenario": per_scenario,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-selection truth recovery evaluation (S25.1).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--ref-dir", type=Path, default=None, help="Directory with datos/v3/{admisibilidad,generadores}.csv")
    parser.add_argument("--ms-dir", type=Path, required=True, help="Directory with multiarranque_clusters.csv")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.perf_counter()
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    ref_v3 = resolve_ref_dir(pkg_dir, args.ref_dir) / "datos/v3"
    ms_dir = args.ms_dir.resolve()
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)

    for req in (
        ref_v3 / "admisibilidad.csv",
        ref_v3 / "generadores.csv",
        ms_dir / "multiarranque_clusters.csv",
        args.protocol.resolve(),
    ):
        if not req.is_file():
            raise SystemExit(f"ERROR: required input not found: {req}")

    proto_sha = sha256_file(args.protocol.resolve())
    ref_adm_rows = load_csv_rows(ref_v3 / "admisibilidad.csv")
    gen_rows = load_csv_rows(ref_v3 / "generadores.csv")
    ms_clusters = load_csv_rows(ms_dir / "multiarranque_clusters.csv")

    if len(ref_adm_rows) != 2254:
        raise SystemExit(f"ERROR: expected 2254 rows in admisibilidad.csv, got {len(ref_adm_rows)}")

    truth_by_sc: Dict[Tuple[str, str, str, str], Dict[str, float]] = {}
    sc_order: List[Tuple[str, str, str, str]] = []
    for g in gen_rows:
        k = (g["escenario"], g["verdad"], g["grilla"], g["variante"])
        sc_order.append(k)
        truth_by_sc[k] = {
            "beta_true": float(g["beta_true"]),
            "gamma_true": float(g["gamma_true"]),
            "Tc_true": float(g["Tc_true"]),
        }

    clusters_by_row: Dict[int, List[Dict[str, str]]] = defaultdict(list)
    for c in ms_clusters:
        clusters_by_row[int(c["row_1based"])].append(c)

    procedures = ("A_oficial", "B_P1", "C_P2")
    evals: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for proc in procedures:
        proc_rows = _build_procedure_rows(ref_adm_rows, clusters_by_row, proc)
        ev = _evaluate_procedure(proc_rows, truth_by_sc, sc_order)
        evals[proc] = ev
        for sr in ev["per_scenario"]:
            csv_rows.append({"procedimiento": proc, **sr})

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "recuperacion_verdad.csv"
    json_path = out_dir / "recuperacion_verdad.json"
    md_path = out_dir / "RECUPERACION.md"

    write_csv_canonical(csv_path, csv_rows, list(csv_rows[0].keys()))
    elapsed = round(time.perf_counter() - t0, 4)

    payload = {
        "schema_version": "s25_1_recuperacion_v1.0",
        "protocol_sha256": proto_sha,
        "elapsed_s": elapsed,
        "procedures": evals,
    }
    json_path.write_text(json.dumps(json_clean(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    oa, ob, oc = evals["A_oficial"]["overall"], evals["B_P1"]["overall"], evals["C_P2"]["overall"]
    md: List[str] = [
        "# Synthetic Truth Recovery Evaluation (`RECUPERACION.md`, S25.1)",
        "",
        f"- **Protocol file SHA-256:** `{proto_sha}`",
        f"- **Generated by:** `s25/recuperacion_verdad.py` (elapsed: `{elapsed} s`)",
        "- **Strict principle:** generating truths (`beta_true`, `gamma_true`, `Tc_true`) are NEVER used during selection.",
        "",
        "## Global Summary (23 scenarios, 2,254 rows)",
        "",
        "| Metric | A: Official | B: Multi-start P1 | C: Multi-start P2 |",
        "|---|---:|---:|---:|",
        f"| Admissible rows (`n / 2254`) | `{oa['n_rows_admisible']}` (`{_fmt(oa['admisible_rate']*100, 2)}%`) | `{ob['n_rows_admisible']}` (`{_fmt(ob['admisible_rate']*100, 2)}%`) | `{oc['n_rows_admisible']}` (`{_fmt(oc['admisible_rate']*100, 2)}%`) |",
        f"| `Tc_true` coverage by `K_s` | `{oa['Tc_true_coverage_count']}/23` | `{ob['Tc_true_coverage_count']}/23` | `{oc['Tc_true_coverage_count']}/23` |",
        f"| Admissible rows at `Tc = Tc_true` | `{oa['n_tct_rows_admisible']}/46` | `{ob['n_tct_rows_admisible']}/46` | `{oc['n_tct_rows_admisible']}/46` |",
        f"| `err_beta` at `Tc_true` (MAE / RMSE) | `{_fmt(oa['err_beta_tct']['mae'])} / {_fmt(oa['err_beta_tct']['rmse'])}` | `{_fmt(ob['err_beta_tct']['mae'])} / {_fmt(ob['err_beta_tct']['rmse'])}` | `{_fmt(oc['err_beta_tct']['mae'])} / {_fmt(oc['err_beta_tct']['rmse'])}` |",
        f"| `err_gamma` at `Tc_true` (MAE / RMSE) | `{_fmt(oa['err_gamma_tct']['mae'])} / {_fmt(oa['err_gamma_tct']['rmse'])}` | `{_fmt(ob['err_gamma_tct']['mae'])} / {_fmt(ob['err_gamma_tct']['rmse'])}` | `{_fmt(oc['err_gamma_tct']['mae'])} / {_fmt(oc['err_gamma_tct']['rmse'])}` |",
        f"| `|D_s(Tc_true)|` (median / mean / max) | `{_fmt(oa['abs_D_at_Tc_true']['median'])} / {_fmt(oa['abs_D_at_Tc_true']['mean'])} / {_fmt(oa['abs_D_at_Tc_true']['max'])}` | `{_fmt(ob['abs_D_at_Tc_true']['median'])} / {_fmt(ob['abs_D_at_Tc_true']['mean'])} / {_fmt(ob['abs_D_at_Tc_true']['max'])}` | `{_fmt(oc['abs_D_at_Tc_true']['median'])} / {_fmt(oc['abs_D_at_Tc_true']['mean'])} / {_fmt(oc['abs_D_at_Tc_true']['max'])}` |",
        "",
    ]
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        f"recuperacion_verdad: A_adm={oa['n_rows_admisible']} B_adm={ob['n_rows_admisible']} "
        f"C_adm={oc['n_rows_admisible']} elapsed={elapsed:.2f}s"
    )
    print(f"  wrote: {csv_path}, {json_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
