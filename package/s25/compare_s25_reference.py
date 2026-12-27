#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Numerical contrast of computed S25.1 outputs against archived reference values.

Reads actual computed JSON outputs from ``--out-dir`` and contrasts them against
``s25/reference_s25_1.json``. Never fakes calculations: any missing output file,
exact count/set/classification mismatch, or floating-point deviation beyond
tolerance fails with exit code 1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    DEFAULT_PKG_DIR,
    DEFAULT_REFERENCE_S25,
    isfinite_num,
    json_clean,
    validate_external_out_dir,
)


def _check_exact(checks: List[Dict[str, Any]], section: str, name: str, actual: Any, expected: Any) -> None:
    ok = actual == expected
    checks.append(
        {
            "section": section,
            "name": name,
            "kind": "exact",
            "expected": expected,
            "actual": actual,
            "passed": ok,
        }
    )


def _check_float(
    checks: List[Dict[str, Any]],
    section: str,
    name: str,
    actual: Any,
    expected: float,
    rtol: float,
    atol: float,
) -> None:
    if not isfinite_num(actual):
        checks.append(
            {
                "section": section,
                "name": name,
                "kind": "float",
                "expected": expected,
                "actual": actual,
                "abs_diff": None,
                "tol": atol + rtol * abs(expected),
                "passed": False,
            }
        )
        return
    a = float(actual)
    e = float(expected)
    diff = abs(a - e)
    tol = atol + rtol * abs(e)
    checks.append(
        {
            "section": section,
            "name": name,
            "kind": "float",
            "expected": e,
            "actual": a,
            "abs_diff": diff,
            "tol": tol,
            "passed": bool(diff <= tol),
        }
    )


def _load_json_or_record_missing(path: Path, checks: List[Dict[str, Any]], section: str) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        checks.append(
            {
                "section": section,
                "name": f"file_exists:{path.name}",
                "kind": "file",
                "expected": True,
                "actual": False,
                "passed": False,
            }
        )
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def compare_s25_outputs(
    out_dir: Path,
    ref_path: Path = DEFAULT_REFERENCE_S25,
    scope: str = "full",
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    """Compare computed S25.1 outputs in out_dir against reference_s25_1.json."""
    if not ref_path.is_file():
        raise SystemExit(f"ERROR: reference S25.1 file not found: {ref_path}")
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    checks: List[Dict[str, Any]] = []

    # 1. Counterfactual 1975
    cf_data = _load_json_or_record_missing(out_dir / "contrafactual/contrafactual_1975_report.json", checks, "contrafactual_1975")
    if cf_data is not None:
        r_cf = ref["row_1975_counterfactual"]
        a_row = cf_data["row_1975_counterfactual"]
        _check_exact(checks, "contrafactual_1975", "converged", a_row["converged"], r_cf["converged"])
        _check_exact(checks, "contrafactual_1975", "admisible", a_row["admisible"], r_cf["admisible"])
        _check_exact(checks, "contrafactual_1975", "n_below", a_row["n_below"], r_cf["n_below"])
        _check_exact(checks, "contrafactual_1975", "n_above", a_row["n_above"], r_cf["n_above"])
        _check_float(checks, "contrafactual_1975", "beta", a_row["beta"], r_cf["beta"], rtol, atol)
        _check_float(checks, "contrafactual_1975", "gamma", a_row["gamma"], r_cf["gamma"], rtol, atol)
        _check_exact(
            checks,
            "contrafactual_1975",
            "residual_fp_le_1e4",
            bool(isfinite_num(a_row["residual_fp"]) and float(a_row["residual_fp"]) <= 1e-4),
            True,
        )
        _check_exact(checks, "contrafactual_1975", "n_changed_scenarios", cf_data["scenario_diffs"]["n_changed_scenarios"], r_cf["n_changed_scenarios"])
        _check_exact(checks, "contrafactual_1975", "K_global", cf_data["resumen_V3_cand"]["K_global"], r_cf["K_global"])
        _check_float(checks, "contrafactual_1975", "A_pp_global", cf_data["resumen_V3_cand"]["A_pp_global"], r_cf["A_pp_global"], rtol, atol)
        _check_exact(
            checks,
            "contrafactual_1975",
            "figure_S2_all_plotted_values_identical",
            cf_data["figure_S2_comparison"]["plotted_values"]["all_plotted_values_identical"],
            r_cf["figure_S2_all_plotted_values_identical"],
        )

    # 2. Experimental 17-start (42 fits)
    exp_data = _load_json_or_record_missing(out_dir / "exp/exp_resumen.json", checks, "multiarranque_experimental")
    if exp_data is not None:
        r_exp = ref["multiarranque_experimental"]
        t_exp = exp_data["totals"]
        _check_exact(checks, "multiarranque_experimental", "n_nodes_grid", exp_data["n_nodes_grid"], r_exp["n_nodes_grid"])
        _check_exact(checks, "multiarranque_experimental", "n_rows_total", exp_data["n_rows_total"], r_exp["n_rows_total"])
        _check_exact(checks, "multiarranque_experimental", "n_rows_with_multiplicity_ge_2", t_exp["n_rows_with_multiplicity_ge_2"], r_exp["n_rows_with_multiplicity_ge_2"])
        _check_exact(checks, "multiarranque_experimental", "n_pairs_p1", t_exp["n_pairs_p1"], r_exp["n_pairs_p1"])
        _check_exact(checks, "multiarranque_experimental", "n_pairs_p2", t_exp["n_pairs_p2"], r_exp["n_pairs_p2"])
        _check_float(checks, "multiarranque_experimental", "A_pp_21nodos_p1", exp_data["A_pp_21nodos"]["p1"], r_exp["A_pp_21nodos_p1"], rtol, atol)
        _check_float(checks, "multiarranque_experimental", "A_pp_on_ref_K_global_p1", exp_data["A_pp_on_ref_K_global_22_5_23_0"]["p1"], r_exp["A_pp_on_ref_K_global_p1"], rtol, atol)
        _check_float(checks, "multiarranque_experimental", "A_pp_on_ref_K_global_p2", exp_data["A_pp_on_ref_K_global_22_5_23_0"]["p2"], r_exp["A_pp_on_ref_K_global_p2"], rtol, atol)

    if scope == "full":
        # 3. Synthetic 17-start (2,254 rows)
        ms_data = _load_json_or_record_missing(out_dir / "multiarranque/multiarranque_resumen.json", checks, "multiarranque_synthetic")
        if ms_data is not None:
            r_ms = ref["multiarranque_synthetic"]
            t_ms = ms_data["totals"]
            for k, v in r_ms["totals"].items():
                _check_exact(checks, "multiarranque_synthetic", f"totals.{k}", t_ms.get(k), v)
            _check_exact(checks, "multiarranque_synthetic", "K_global", ms_data["resumen_V3_multiarranque"]["K_global"], r_ms["K_global"])
            _check_float(checks, "multiarranque_synthetic", "A_pp_global", ms_data["resumen_V3_multiarranque"]["A_pp_global"], r_ms["A_pp_global"], rtol, atol)

        # 4. Branches
        ramas_data = _load_json_or_record_missing(out_dir / "caracterizacion/ramas.json", checks, "ramas")
        if ramas_data is not None:
            r_ram = ref["ramas"]
            t_ram = ramas_data["totals"]
            for k in (
                "n_synthetic_mult_rows",
                "n_experimental_mult_rows",
                "n_total_branch_records",
                "n_priority_rows_ge_2_admissible",
                "n_branches_in_hard_range",
                "n_branches_in_physical_box",
                "n_branches_picard_stable_rho_lt_1",
            ):
                _check_exact(checks, "ramas", k, t_ram.get(k), r_ram[k])

        # 5. Truth recovery
        rec_data = _load_json_or_record_missing(out_dir / "caracterizacion/recuperacion_verdad.json", checks, "recuperacion")
        if rec_data is not None:
            for proc, r_p in ref["recuperacion"].items():
                a_p = rec_data["procedures"][proc]["overall"]
                _check_exact(checks, "recuperacion", f"{proc}.n_rows_admisible", a_p["n_rows_admisible"], r_p["n_rows_admisible"])
                _check_exact(checks, "recuperacion", f"{proc}.Tc_true_coverage_count", a_p["Tc_true_coverage_count"], r_p["Tc_true_coverage_count"])
                _check_exact(checks, "recuperacion", f"{proc}.n_tct_rows_admisible", a_p["n_tct_rows_admisible"], r_p["n_tct_rows_admisible"])
                _check_float(checks, "recuperacion", f"{proc}.err_beta_tct_mae", a_p["err_beta_tct"]["mae"], r_p["err_beta_tct_mae"], rtol, atol)
                _check_float(checks, "recuperacion", f"{proc}.err_gamma_tct_mae", a_p["err_gamma_tct"]["mae"], r_p["err_gamma_tct_mae"], rtol, atol)
                _check_float(checks, "recuperacion", f"{proc}.err_beta_adm_mae", a_p["err_beta_adm"]["mae"], r_p["err_beta_adm_mae"], rtol, atol)
                _check_float(checks, "recuperacion", f"{proc}.err_gamma_adm_mae", a_p["err_gamma_adm"]["mae"], r_p["err_gamma_adm_mae"], rtol, atol)
                _check_float(checks, "recuperacion", f"{proc}.abs_D_at_Tc_true_median", a_p["abs_D_at_Tc_true"]["median"], r_p["abs_D_at_Tc_true_median"], rtol, atol)

        # 6. Table S19 / Table S48 and C1-C6 matrix
        comp_data = _load_json_or_record_missing(out_dir / "caracterizacion/matriz_comparativa.json", checks, "matriz_s19_c1_c6")
        if comp_data is not None:
            r_ms = ref["multiarranque_synthetic"]
            _check_exact(checks, "matriz_s19_c1_c6", "p2_vs_p1_rows_changed", comp_data["p2_vs_p1_rows_changed"], r_ms["p2_sensitivity"]["n_rows_changed_p2_vs_p1"])
            _check_exact(checks, "matriz_s19_c1_c6", "distribucion_tamanos_p1", {str(k): v for k, v in comp_data["global_summary"]["distribucion_tamanos_p1"].items()}, r_ms["distribucion_tamanos"])
            _check_exact(checks, "matriz_s19_c1_c6", "claims_c1_c6", comp_data["claims_c1_c6"], ref["claims_c1_c6"])
            by_sc = {s["scenario"]: s for s in comp_data["scenarios"]}
            for sc_id, expected_vals in r_ms["table_s19_p1"].items():
                got = by_sc.get(sc_id, {}).get("multiarranque_p1_vs_ref", {})
                _check_exact(checks, "table_s19_p1", f"{sc_id}.n_pares", got.get("n_pares_cand"), expected_vals["n_pares"])
                _check_float(checks, "table_s19_p1", f"{sc_id}.A_pp_propio", got.get("A_pp_propio_cand"), expected_vals["A_pp_propio"], rtol, atol)
                _check_float(checks, "table_s19_p1", f"{sc_id}.A_pp_ctrl_global", got.get("A_pp_ctrl_global_cand"), expected_vals["A_pp_ctrl_global"], rtol, atol)
            p2_sc = r_ms["p2_sensitivity"]["changed_scenario_own_app"]
            got_p2 = by_sc.get(p2_sc, {}).get("multiarranque_p2_vs_ref", {})
            _check_float(checks, "p2_sensitivity", f"{p2_sc}.A_pp_propio_p2", got_p2.get("A_pp_propio_cand"), r_ms["p2_sensitivity"]["A_pp_propio_p2"], rtol, atol)

        # 7. Adversarial envelope
        env_data = _load_json_or_record_missing(out_dir / "caracterizacion/ENVOLVENTE.json", checks, "envolvente")
        if env_data is not None:
            r_env = ref["envolvente"]
            _check_exact(checks, "envolvente", "method", env_data["method"], r_env["method"])
            _check_exact(checks, "envolvente", "n_rows_total_syn_plus_exp", env_data["combinatorics"]["n_rows_total_syn_plus_exp"], r_env["n_rows_total_syn_plus_exp"])
            _check_exact(checks, "envolvente", "n_rows_with_gt_1_option", env_data["combinatorics"]["n_rows_with_gt_1_option"], r_env["n_rows_with_gt_1_option"])
            _check_float(checks, "envolvente", "log10_total_coherent_selections", env_data["combinatorics"]["log10_total_coherent_selections"], r_env["log10_total_coherent_selections"], rtol, atol)
            _check_exact(checks, "envolvente", "K_global_min", env_data["K_global_bounds"]["K_global_min"], r_env["K_global_min"])
            _check_exact(checks, "envolvente", "K_global_max", env_data["K_global_bounds"]["K_global_max"], r_env["K_global_max"])
            _check_exact(checks, "envolvente", "exists_coherent_K_with_lt_2_nodes", env_data["K_global_bounds"]["exists_coherent_K_with_lt_2_nodes"], r_env["exists_coherent_K_with_lt_2_nodes"])
            w = env_data["global_worst_margin_abs"]
            _check_float(checks, "envolvente", "A_pp_exp_min", w["A_pp_exp_min"], r_env["A_pp_exp_min"], rtol, atol)
            _check_float(checks, "envolvente", "A_pp_ctrl_max", w["A_pp_ctrl_max"], r_env["A_pp_ctrl_max"], rtol, atol)
            _check_exact(checks, "envolvente", "worst_ctrl_scenario", w["worst_ctrl_scenario"], r_env["worst_ctrl_scenario"])
            _check_float(checks, "envolvente", "margin_abs_min", w["margin_abs_min"], r_env["margin_abs_min"], rtol, atol)
            _check_float(checks, "envolvente", "margin_ratio_min", w["margin_ratio_min"], r_env["margin_ratio_min"], rtol, atol)
            _check_exact(checks, "envolvente", "exp_strictly_exceeds_all", w["exp_strictly_exceeds_all"], r_env["exp_strictly_exceeds_all"])

    n_total = len(checks)
    n_passed = sum(1 for c in checks if c["passed"])
    n_failed = n_total - n_passed
    return {
        "schema_version": "s25_1_reference_comparison_v1.0",
        "scope": scope,
        "rtol": rtol,
        "atol": atol,
        "n_checks": n_total,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "passed": n_failed == 0 and n_total > 0,
        "failed_checks": [c for c in checks if not c["passed"]],
        "checks": checks,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Contrast computed S25.1 outputs against s25/reference_s25_1.json.")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--out-dir", type=Path, required=True, help="External S25.1 output directory to verify.")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_S25)
    parser.add_argument("--scope", choices=("fast", "full"), default="full")
    parser.add_argument("--strict", action="store_true", help="Use tight floating-point tolerance (rtol=1e-9, atol=1e-12).")
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument("--atol", type=float, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)
    rtol = args.rtol if args.rtol is not None else (1e-9 if args.strict else 1e-4)
    atol = args.atol if args.atol is not None else (1e-12 if args.strict else 1e-5)

    report = compare_s25_outputs(out_dir, ref_path=args.reference.resolve(), scope=args.scope, rtol=rtol, atol=atol)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / "s25_reference_comparison.json"
    rep_path.write_text(json.dumps(json_clean(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"{status} compare_s25_reference ({args.scope}): {report['n_passed']}/{report['n_checks']} checks passed "
        f"(rtol={rtol:.1e}, atol={atol:.1e})"
    )
    if not report["passed"]:
        for fc in report["failed_checks"][:20]:
            print(f"  FAIL [{fc['section']}] {fc['name']}: expected={fc['expected']!r} actual={fc['actual']!r}")
    print(f"  wrote: {rep_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
