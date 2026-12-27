#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Counterfactual for V3 row 1975 (S2a / V-C / G-exp / kappa_0.05 / Tc=21.75 / 20-40).

Standalone module inside ``s25/``. Reuses ``reproduccion/`` from the parent package
strictly by import without modifying ``reproduccion/``, tolerances, admissibility
criteria, ``inputs/``, or ``reference/``.

Modes:
- ``--control-only``: runs the V3 downstream derivation WITHOUT replacing row 1975
  and verifies byte-for-byte identity against ``--ref-dir/datos/v3/`` and exact
  equality of ``resumen["V3"]``. Exits non-zero on any mismatch.
- Default (counterfactual): refits ONLY row 1975 with the official
  ``fit_map_iterativo(..., tc_mode="fijo_impreso", tc_fixed=21.75)`` starting from
  the reference stopping point ``(beta_ref, gamma_ref)`` of row 1975, verifies
  fixed-point residual and admissibility, recomputes all V3 downstream tables and
  ``resumen.V3``, regenerates Figure S2 in ``--out-dir/figuras_suplementarias/``,
  and compares Figure S2 (bytes, pixels, and plotted values) against reference.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
    V3_DERIVED_CSVS,
    compare_v3_dirs_byte_exact,
    configure_pkg_env,
    derive_v3_from_admisibilidad,
    isfinite_num,
    json_clean,
    load_csv_rows,
    parse_admisibilidad_rows_from_csv,
    parse_float_exact,
    reconstruct_scenario_isos,
    resolve_ref_dir,
    sha256_file,
    three_state_label,
    validate_external_out_dir,
    write_v3_outputs,
)

TARGET_ROW_1BASED = 1975
TARGET_KEY = ("S2a", "V-C", "G-exp", "kappa_0.05", 21.75, "20-40")
COMPANION_ROW_1BASED = 1976
COMPANION_KEY = ("S2a", "V-C", "G-exp", "kappa_0.05", 21.75, "30-40")


def _find_ref_fig_s2(ref_dir: Path, pkg_dir: Path, explicit: Optional[Path]) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(explicit.resolve())
    candidates.append(ref_dir / "figuras_suplementarias/figura_S2.png")
    candidates.append(pkg_dir / "reference/figuras_suplementarias/figura_S2.png")
    for c in candidates:
        if c.is_file():
            return c
    return None


def _compare_figure_s2(
    ref_v3_dir: Path,
    cand_v3_dir: Path,
    ref_png: Optional[Path],
    cand_png: Path,
    cand_pdf: Path,
) -> Dict[str, Any]:
    """Compare Figure S2 pixels, bytes, and all plotted series (Panel a & Panel b)."""
    import matplotlib.image as mpimg

    def _panel_values(v3_dir: Path) -> Dict[str, Any]:
        perfil_exp = load_csv_rows(v3_dir / "perfil_D_exp.csv")
        controles = load_csv_rows(v3_dir / "perfiles_controles.csv")
        amplitudes = load_csv_rows(v3_dir / "amplitudes.csv")
        panel_a_specs = [
            ("S0", "V-A", "G-exp", ""),
            ("S1", "V-A", "G-exp", "seed_202612061"),
            ("S2a", "V-A", "G-exp", "kappa_0.02"),
            ("S2b", "V-A", "G-exp", "eta_0.15"),
        ]
        panel_a: Dict[str, List[Tuple[float, float]]] = {
            "experiment": [(float(r["Tc"]), float(r["D_exp"])) for r in perfil_exp]
        }
        for esc, ver, gri, var in panel_a_specs:
            rows = [
                r for r in controles
                if r["escenario"] == esc and r["verdad"] == ver and r["grilla"] == gri and r["variante"] == var
            ]
            rows.sort(key=lambda r: float(r["Tc"]))
            panel_a[f"{esc}/{ver}/{gri}/{var}"] = [(float(r["Tc"]), float(r["D_s"])) for r in rows]

        panel_b = {
            f"{r['escenario']}/{r['verdad']}/{r['grilla']}/{r['variante']}": float(r["A_pp_ctrl_global"])
            for r in amplitudes
        }
        panel_b["A_pp_exp_global"] = float(amplitudes[0]["A_pp_exp_global"])
        return {"panel_a": panel_a, "panel_b": panel_b}

    val_ref = _panel_values(ref_v3_dir)
    val_cand = _panel_values(cand_v3_dir)

    panel_a_diffs: Dict[str, Any] = {}
    max_panel_a_diff = 0.0
    for name, pts_r in val_ref["panel_a"].items():
        pts_c = val_cand["panel_a"].get(name, [])
        same_n = len(pts_r) == len(pts_c)
        if same_n:
            max_d = max((max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(pts_r, pts_c)), default=0.0)
        else:
            max_d = None
        if max_d is not None and max_d > max_panel_a_diff:
            max_panel_a_diff = max_d
        panel_a_diffs[name] = {
            "n_pts_ref": len(pts_r),
            "n_pts_cand": len(pts_c),
            "same_length": same_n,
            "max_abs_diff": max_d,
        }

    panel_b_diffs: Dict[str, Any] = {}
    max_panel_b_diff = 0.0
    for k, vr in val_ref["panel_b"].items():
        vc = val_cand["panel_b"].get(k)
        d = abs(vc - vr) if vc is not None else None
        if d is not None and d > max_panel_b_diff:
            max_panel_b_diff = d
        if d is None or d > 0.0:
            panel_b_diffs[k] = {"ref": vr, "cand": vc, "abs_diff": d}

    pixel_cmp: Dict[str, Any] = {
        "ref_png_path": ref_png.name if ref_png is not None else None,
        "cand_png_path": cand_png.name,
        "cand_pdf_path": cand_pdf.name,
        "cand_png_sha256": sha256_file(cand_png) if cand_png.is_file() else None,
        "cand_pdf_sha256": sha256_file(cand_pdf) if cand_pdf.is_file() else None,
    }
    if ref_png is not None and ref_png.is_file() and cand_png.is_file():
        rb = ref_png.read_bytes()
        cb = cand_png.read_bytes()
        pixel_cmp["ref_png_sha256"] = sha256_file(ref_png)
        pixel_cmp["png_byte_identical"] = rb == cb
        arr_r = np.asarray(mpimg.imread(str(ref_png)), dtype=np.float64)
        arr_c = np.asarray(mpimg.imread(str(cand_png)), dtype=np.float64)
        pixel_cmp["shape_ref"] = list(arr_r.shape)
        pixel_cmp["shape_cand"] = list(arr_c.shape)
        if arr_r.shape == arr_c.shape:
            diff = np.abs(arr_r - arr_c)
            px_diff_mask = np.any(diff > 0.0, axis=-1) if diff.ndim == 3 else (diff > 0.0)
            n_total = int(px_diff_mask.size)
            n_diff = int(np.sum(px_diff_mask))
            pixel_cmp.update(
                {
                    "n_pixels_total": n_total,
                    "n_pixels_diff": n_diff,
                    "frac_pixels_diff": n_diff / n_total if n_total else 0.0,
                    "max_abs_channel_diff": float(np.max(diff)),
                    "mean_abs_channel_diff": float(np.mean(diff)),
                }
            )
    else:
        pixel_cmp["warning"] = "Reference figura_S2.png not found; pixel comparison skipped."

    return {
        "plotted_values": {
            "panel_a_max_abs_diff": max_panel_a_diff,
            "panel_a_by_series": panel_a_diffs,
            "panel_b_max_abs_diff": max_panel_b_diff,
            "panel_b_nonzero_diffs": panel_b_diffs,
            "all_plotted_values_identical": (
                all(v["same_length"] and (v["max_abs_diff"] == 0.0) for v in panel_a_diffs.values())
                and len(panel_b_diffs) == 0
            ),
        },
        "pixels": pixel_cmp,
    }


def _diff_scenarios_summary(ref_v3_dir: Path, derived_cand: Dict[str, Any]) -> Dict[str, Any]:
    ref_esc = {
        (r["escenario"], r["verdad"], r["grilla"], r["variante"]): r
        for r in load_csv_rows(ref_v3_dir / "escenarios.csv")
    }
    ref_amp = {
        (r["escenario"], r["verdad"], r["grilla"], r["variante"]): r
        for r in load_csv_rows(ref_v3_dir / "amplitudes.csv")
    }
    ref_int = {
        (r["escenario"], r["verdad"], r["grilla"], r["variante"]): r
        for r in load_csv_rows(ref_v3_dir / "intersecciones.csv")
    }

    cand_amp = {
        (r["escenario"], r["verdad"], r["grilla"], r["variante"]): r
        for r in derived_cand["amplitudes"]
    }
    cand_int = {
        (r["escenario"], r["verdad"], r["grilla"], r["variante"]): r
        for r in derived_cand["intersecciones"]
    }

    changed: List[Dict[str, Any]] = []
    for e in derived_cand["escenarios"]:
        k = (e["escenario"], e["verdad"], e["grilla"], e["variante"])
        re = ref_esc[k]
        ra = ref_amp[k]
        ri = ref_int[k]
        ca = cand_amp[k]
        ci = cand_int[k]
        diff_fields: Dict[str, Any] = {}
        if int(re["n_pares"]) != int(e["n_pares"]):
            diff_fields["n_pares"] = {"ref": int(re["n_pares"]), "cand": int(e["n_pares"])}
        for field in ("A_pp_propio", "A_pp_ctrl_pair", "A_pp_exp_pair", "A_pp_ctrl_global", "A_pp_exp_global"):
            vr = parse_float_exact(ra[field])
            vc = ca[field]
            if (vc is None and math.isfinite(vr)) or (vc is not None and not math.isfinite(vr)) or (
                vc is not None and math.isfinite(vr) and abs(vc - vr) > 0.0
            ):
                diff_fields[field] = {
                    "ref": vr,
                    "cand": vc,
                    "delta": (vc - vr) if (vc is not None and math.isfinite(vr)) else None,
                }
        if str(ri["K_s"]) != str(ci["K_s"]):
            diff_fields["K_s"] = {"ref": ri["K_s"], "cand": str(ci["K_s"])}
        if str(ri["K_pair"]) != str(ci["K_pair"]):
            diff_fields["K_pair"] = {"ref": ri["K_pair"], "cand": str(ci["K_pair"])}
        if str(ri["K_global"]) != str(ci["K_global"]):
            diff_fields["K_global"] = {"ref": ri["K_global"], "cand": str(ci["K_global"])}
        if diff_fields:
            changed.append({"scenario": "/".join(k), "diffs": diff_fields})
    return {"n_changed_scenarios": len(changed), "changed_scenarios": changed}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Counterfactual for V3 row 1975 (Supplement Section S25.1).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR)
    parser.add_argument("--ref-dir", type=Path, default=None, help="Directory with datos/v3/ and datos/resumen_ejecucion.json (default: <pkg-dir>/reference)")
    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory.")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--ref-fig-s2", type=Path, default=None)
    parser.add_argument(
        "--control-only",
        action="store_true",
        help="Run WITHOUT replacing row 1975 and assert byte-for-byte identity with reference V3 outputs.",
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

    adm_csv_rows = load_csv_rows(ref_v3_dir / "admisibilidad.csv")
    perfiles_csv_rows = load_csv_rows(ref_v3_dir / "perfiles_controles.csv")
    perfil_exp_rows = load_csv_rows(ref_v3_dir / "perfil_D_exp.csv")
    exp_por_nodo = {float(r["Tc"]): float(r["D_exp"]) for r in perfil_exp_rows}

    resumen_ref_path = ref_dir / "datos/resumen_ejecucion.json"
    if not resumen_ref_path.is_file():
        raise SystemExit(f"ERROR: missing reference resumen_ejecucion.json: {resumen_ref_path}")
    resumen_ref_full = json.loads(resumen_ref_path.read_text(encoding="utf-8"))
    resumen_v3_ref = resumen_ref_full.get("resumen", resumen_ref_full).get("V3")
    if resumen_v3_ref is None:
        raise SystemExit("ERROR: 'V3' key missing in reference resumen_ejecucion.json")
    control_S0_ref = resumen_v3_ref.get("control_S0")

    typed_rows = parse_admisibilidad_rows_from_csv(adm_csv_rows, perfiles_csv_rows=perfiles_csv_rows)
    if len(typed_rows) != 2254:
        raise SystemExit(f"ERROR: expected 2254 rows in admisibilidad.csv, got {len(typed_rows)}")

    # CONTROL MODE: no replacement -> must match reference BYTE-FOR-BYTE
    if args.control_only:
        derived = derive_v3_from_admisibilidad(typed_rows, exp_por_nodo, control_S0=control_S0_ref)
        out_v3_dir = out_dir / "datos/v3"
        write_v3_outputs(out_v3_dir, derived, ref_v3_dir=ref_v3_dir)
        byte_cmp = compare_v3_dirs_byte_exact(ref_v3_dir, out_v3_dir, files=V3_DERIVED_CSVS)
        resumen_eq = json_clean(derived["resumen_V3"]) == json_clean(resumen_v3_ref)
        report = {
            "mode": "control_only_no_replacement",
            "protocol_sha256": proto_sha,
            "all_v3_csv_byte_identical": byte_cmp["all_byte_identical"],
            "all_v3_csv_eol_identical": byte_cmp["all_eol_normalized_identical"],
            "resumen_V3_exact_equal": resumen_eq,
            "byte_comparison": byte_cmp,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        rep_path = out_dir / "control_report.json"
        rep_path.write_text(json.dumps(json_clean(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"contrafactual_1975 --control-only: all_v3_csv_byte_identical={byte_cmp['all_byte_identical']} "
            f"resumen_V3_exact_equal={resumen_eq}"
        )
        print(f"  wrote: {rep_path}")
        if not (byte_cmp["all_eol_normalized_identical"] and resumen_eq):
            raise SystemExit("ERROR: control check FAILED (V3 outputs do not match reference).")
        return 0

    # COUNTERFACTUAL MODE: replace ONLY row 1975
    r1975 = typed_rows[TARGET_ROW_1BASED - 1]
    k1975 = (r1975["escenario"], r1975["verdad"], r1975["grilla"], r1975["variante"], r1975["Tc"], r1975["ventana"])
    if k1975 != TARGET_KEY:
        raise SystemExit(f"ERROR: row {TARGET_ROW_1BASED} mismatch: got {k1975}, expected {TARGET_KEY}")

    r1976 = typed_rows[COMPANION_ROW_1BASED - 1]
    k1976 = (r1976["escenario"], r1976["verdad"], r1976["grilla"], r1976["variante"], r1976["Tc"], r1976["ventana"])
    if k1976 != COMPANION_KEY:
        raise SystemExit(f"ERROR: row {COMPANION_ROW_1BASED} mismatch: got {k1976}, expected {COMPANION_KEY}")

    configure_pkg_env(pkg_dir, out_dir)

    from reproduccion import _bloques as B
    from reproduccion import _comun as comun
    from reproduccion import _isotermas as IV
    from reproduccion import _map as M_mod

    isos_hc, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    h_max_exp = max(float(np.max(iso["H_Oe"])) for iso in isos_hc)
    m_max_exp = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    noise_by_T = {iso["T_K"]: comun._empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in isos_hc}

    isos_synth = reconstruct_scenario_isos(
        B, isos_hc, h_max_exp, m_max_exp, noise_by_T, "S2a", "V-C", "G-exp", "kappa_0.05"
    )

    beta_init_ref = parse_float_exact(adm_csv_rows[TARGET_ROW_1BASED - 1]["beta"])
    gamma_init_ref = parse_float_exact(adm_csv_rows[TARGET_ROW_1BASED - 1]["gamma"])
    if not (isfinite_num(beta_init_ref) and isfinite_num(gamma_init_ref)):
        raise SystemExit("ERROR: reference row 1975 stopping point is not finite.")

    res_1975 = M_mod.fit_map_iterativo(
        isos_synth,
        T_min=B.T_MIN,
        T_max=B.T_MAX,
        H_min_Oe=20000.0,
        H_max_Oe=B.H_MAX,
        tc_mode="fijo_impreso",
        tc_fixed=21.75,
        beta_0=float(beta_init_ref),
        gamma_0=float(gamma_init_ref),
    )
    adm_1975, mot_1975 = M_mod.evaluate_admissibility(res_1975)
    mem_1975 = M_mod.soporte_members(res_1975)

    filtered_20 = B._build_filtered(isos_synth, 20000.0, B.H_MAX)
    step_chk = M_mod._map_single_step(
        filtered_20, float(res_1975["beta"]), float(res_1975["gamma"]), "fijo_impreso", 21.75, 21.75
    )
    resid_direct = (
        float(max(abs(step_chk["beta"] - float(res_1975["beta"])), abs(step_chk["gamma"] - float(res_1975["gamma"]))))
        if step_chk is not None
        else None
    )

    res_1976 = B.fit_fijo(isos_synth, 21.75, 30000.0)
    adm_1976, _ = M_mod.evaluate_admissibility(res_1976)
    mem_1976 = M_mod.soporte_members(res_1976)
    if (
        abs(float(res_1976["beta"]) - r1976["beta"]) > 1e-6
        or abs(float(res_1976["gamma"]) - r1976["gamma"]) > 1e-6
        or bool(adm_1976) != r1976["admisible"]
    ):
        raise SystemExit(
            f"ERROR: companion row 1976 recomputation does not match reference: "
            f"ref=({r1976['beta']}, {r1976['gamma']}, {r1976['admisible']}) vs "
            f"recomp=({res_1976['beta']}, {res_1976['gamma']}, {adm_1976})"
        )

    typed_rows[TARGET_ROW_1BASED - 1] = {
        "escenario": "S2a",
        "verdad": "V-C",
        "grilla": "G-exp",
        "variante": "kappa_0.05",
        "Tc": 21.75,
        "ventana": "20-40",
        "beta": float(res_1975["beta"]),
        "gamma": float(res_1975["gamma"]),
        "n_below": int(res_1975["n_below"]),
        "n_above": int(res_1975["n_above"]),
        "converged": bool(res_1975["converged"]),
        "admisible": bool(adm_1975),
        "motivos": list(mot_1975),
        "T_below_members": mem_1975["T_below_members"],
        "T_above_members": mem_1975["T_above_members"],
    }
    typed_rows[COMPANION_ROW_1BASED - 1]["T_below_members"] = mem_1976["T_below_members"]
    typed_rows[COMPANION_ROW_1BASED - 1]["T_above_members"] = mem_1976["T_above_members"]

    derived = derive_v3_from_admisibilidad(typed_rows, exp_por_nodo, control_S0=control_S0_ref)
    out_v3_dir = out_dir / "datos/v3"
    out_hashes = write_v3_outputs(out_v3_dir, derived, ref_v3_dir=ref_v3_dir)

    resumen_out_path = out_dir / "resumen_V3.json"
    resumen_out_path.write_text(
        json.dumps(json_clean(derived["resumen_V3"]), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    from reproduccion import _figuras_suplementarias as FS

    FS.figura_S2()
    cand_png = out_dir / "figuras_suplementarias/figura_S2.png"
    cand_pdf = out_dir / "figuras_suplementarias/figura_S2.pdf"
    ref_png = _find_ref_fig_s2(ref_dir, pkg_dir, args.ref_fig_s2)
    fig_s2_cmp = _compare_figure_s2(ref_v3_dir, out_v3_dir, ref_png, cand_png, cand_pdf)

    byte_cmp = compare_v3_dirs_byte_exact(ref_v3_dir, out_v3_dir, files=V3_DERIVED_CSVS)
    sc_diffs = _diff_scenarios_summary(ref_v3_dir, derived)

    new_dg = float(r1976["gamma"]) - float(res_1975["gamma"])
    report = {
        "mode": "contrafactual_1975",
        "protocol_sha256": proto_sha,
        "row_1975_ref": {
            "beta_raw": adm_csv_rows[TARGET_ROW_1BASED - 1]["beta"],
            "gamma_raw": adm_csv_rows[TARGET_ROW_1BASED - 1]["gamma"],
            "beta": beta_init_ref,
            "gamma": gamma_init_ref,
            "converged": False,
            "admisible": False,
            "motivos": adm_csv_rows[TARGET_ROW_1BASED - 1]["motivos"],
        },
        "row_1975_counterfactual": {
            "method": "fit_map_iterativo(tc_mode='fijo_impreso', tc_fixed=21.75, beta_0=beta_ref, gamma_0=gamma_ref)",
            "beta": float(res_1975["beta"]),
            "gamma": float(res_1975["gamma"]),
            "n_below": int(res_1975["n_below"]),
            "n_above": int(res_1975["n_above"]),
            "T_below_members": mem_1975["T_below_members"],
            "T_above_members": mem_1975["T_above_members"],
            "r2_map_mediana": float(res_1975["r2_map_mediana"]),
            "r2_ms": float(res_1975["r2_ms"]),
            "r2_chi": float(res_1975["r2_chi"]),
            "residual_fp": float(res_1975["residual_fp"]) if isfinite_num(res_1975.get("residual_fp")) else None,
            "residual_fp_direct_check": resid_direct,
            "tol_fp": float(M_mod.TOL_FP),
            "n_iter": int(res_1975["n_iter"]),
            "converged": bool(res_1975["converged"]),
            "admisible": bool(adm_1975),
            "estado_3": three_state_label(bool(res_1975["converged"]), bool(adm_1975)),
            "motivos": list(mot_1975),
        },
        "companion_row_1976": {
            "beta": float(r1976["beta"]),
            "gamma": float(r1976["gamma"]),
            "admisible": bool(r1976["admisible"]),
            "new_pair_D_s_21_75": new_dg,
        },
        "resumen_V3_ref": resumen_v3_ref,
        "resumen_V3_cand": derived["resumen_V3"],
        "resumen_V3_exact_equal": json_clean(derived["resumen_V3"]) == json_clean(resumen_v3_ref),
        "K_global_changed": derived["resumen_V3"]["K_global"] != resumen_v3_ref["K_global"],
        "A_pp_global_changed": derived["resumen_V3"]["A_pp_global"] != resumen_v3_ref["A_pp_global"],
        "distribucion_tamanos_cand": derived["distribucion_tamanos_map"],
        "scenario_diffs": sc_diffs,
        "byte_comparison_vs_ref": byte_cmp,
        "figure_S2_comparison": fig_s2_cmp,
        "output_hashes": out_hashes,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }

    rep_path = out_dir / "contrafactual_1975_report.json"
    rep_path.write_text(json.dumps(json_clean(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"contrafactual_1975: row1975 converged={res_1975['converged']} admisible={adm_1975} "
        f"beta={res_1975['beta']:.9f} gamma={res_1975['gamma']:.9f} residual_fp={res_1975['residual_fp']:.3e}"
    )
    print(
        f"  changed_scenarios={sc_diffs['n_changed_scenarios']} "
        f"K_global_changed={report['K_global_changed']} "
        f"fig_S2_values_identical={fig_s2_cmp['plotted_values']['all_plotted_values_identical']} "
        f"fig_S2_pixels_diff={fig_s2_cmp['pixels'].get('n_pixels_diff')}"
    )
    print(f"  wrote: {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
