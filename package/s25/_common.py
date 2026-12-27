#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared V3 reconstruction, downstream derivation, and verification helpers for S25.1.

Self-contained inside ``s25/`` within the standalone reproducibility package.
Never modifies ``reproduccion/``, solver tolerances, admissibility criteria,
``inputs/``, or ``reference/``. Requires outputs to be written to an external
directory outside read-only package folders.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import math
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

S25_DIR = Path(__file__).resolve().parent
DEFAULT_PKG_DIR = S25_DIR.parent
DEFAULT_REF_DIR = DEFAULT_PKG_DIR / "reference"
DEFAULT_PROTOCOL = S25_DIR / "PROTOCOL_S25_1.md"
DEFAULT_REFERENCE_S25 = S25_DIR / "reference_s25_1.json"

# Preregistered starts (Supplement Section S25.1)
BETA_GRID = (0.10, 0.25, 0.40, 0.65)
GAMMA_GRID = (0.40, 0.90, 1.40, 2.20)
EPS_CLUSTER = 1e-3  # matches EPS_RAIZ in reproduccion/_bloques.py

V3_DERIVED_CSVS = (
    "admisibilidad.csv",
    "perfiles_controles.csv",
    "escenarios.csv",
    "intersecciones.csv",
    "amplitudes.csv",
    "distribucion_tamanos.csv",
)

V3_PASSTHROUGH_CSVS = (
    "generadores.csv",
    "recuperacion_S0.csv",
    "perfil_D_exp.csv",
)

STATE_A = "a_ausencia_de_convergencia"
STATE_B = "b_convergida_no_admisible"
STATE_C = "c_admisible"

READONLY_PKG_SUBDIRS = ("s25", "inputs", "reproduccion", "reference", "tools", "tests")


def build_preregistered_starts(only_official: bool = False) -> List[Tuple[int, str, float, float]]:
    """Return the preregistered 17 deterministic starts (or only seed_idx=0 for control mode)."""
    starts: List[Tuple[int, str, float, float]] = [(0, "official_BETA0_GAMMA0", 0.365, 1.386)]
    if only_official:
        return starts
    idx = 1
    for b0 in BETA_GRID:
        for g0 in GAMMA_GRID:
            starts.append((idx, f"grid_b{b0:.2f}_g{g0:.2f}", float(b0), float(g0)))
            idx += 1
    return starts


def validate_external_out_dir(out_dir: Path, pkg_dir: Path) -> Path:
    """Resolve out_dir and refuse writing inside read-only package directories."""
    resolved_out = out_dir.resolve()
    resolved_pkg = pkg_dir.resolve()
    if resolved_out == resolved_pkg:
        raise SystemExit(
            f"ERROR: --out-dir must not be the package root itself ({resolved_pkg}); "
            "pass a separate output directory."
        )
    for sub in READONLY_PKG_SUBDIRS:
        ro = (resolved_pkg / sub).resolve()
        if resolved_out == ro or resolved_out.is_relative_to(ro):
            raise SystemExit(
                f"ERROR: --out-dir ({resolved_out}) must be outside read-only package directory ({ro})."
            )
    return resolved_out


def configure_pkg_env(pkg_dir: Path, output_dir: Path) -> None:
    """Configure single-threaded BLAS and package I/O environment variables before importing reproduccion."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CEI_INPUTS_DIR"] = str((pkg_dir / "inputs").resolve())
    os.environ["CEI_OUTPUT_DIR"] = str(output_dir.resolve())
    pkg_str = str(pkg_dir.resolve())
    if pkg_str not in sys.path:
        sys.path.insert(0, pkg_str)


def resolve_ref_dir(pkg_dir: Path, explicit_ref: Optional[Path]) -> Path:
    """Resolve the reference directory containing datos/v3/ and datos/resumen_ejecucion.json."""
    if explicit_ref is not None:
        return explicit_ref.resolve()
    return (pkg_dir / "reference").resolve()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_float_exact(val: Any) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if text == "":
        return float("nan")
    try:
        return float(text)
    except Exception:
        return float("nan")


def isfinite_num(x: Any) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def three_state_label(converged: bool, admisible: bool) -> str:
    if not converged:
        return STATE_A
    if not admisible:
        return STATE_B
    return STATE_C


def json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def write_csv_canonical(path: Path, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    """Write CSV identically to ``reproduccion/ejecutar.py:_write_csv``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"ERROR: required CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def canonical_scenario_specs(B_mod: Any) -> List[Tuple[str, str, str, str]]:
    """Return the 23 V3 scenario keys in exact ``v3_controles`` order."""
    specs: List[Tuple[str, str, str, str]] = []
    for verdad, grilla in (("V-A", "G-exp"), ("V-B", "G-exp"), ("V-C", "G-exp"), ("V-A", "G-unif")):
        specs.append(("S0", verdad, grilla, ""))
    for verdad in ("V-A", "V-B"):
        for seed in B_mod.SEMILLAS_S1:
            specs.append(("S1", verdad, "G-exp", f"seed_{seed}"))
    for kappa in (0.02, 0.05):
        for verdad in ("V-A", "V-B", "V-C"):
            specs.append(("S2a", verdad, "G-exp", f"kappa_{kappa}"))
        specs.append(("S2a_replica", "V-A", "G-exp", f"kappa_{kappa}_seed_202612061"))
    specs.append(("S2b", "V-A", "G-exp", "eta_0.15"))
    return specs


def reconstruct_scenario_isos(
    B_mod: Any,
    isos_hc: List[Dict[str, Any]],
    h_max_exp: float,
    m_max_exp: float,
    noise_by_T: Dict[float, float],
    escenario: str,
    verdad: str,
    grilla: str,
    variante: str,
) -> List[Dict[str, Any]]:
    """Reconstruct exact synthetic isotherms for a given V3 scenario key."""
    tv = B_mod.TRUTHS[verdad]
    if escenario == "S0":
        hm, mm = (h_max_exp, m_max_exp) if grilla == "G-exp" else (50000.0, 83.0)
        grid = isos_hc if grilla == "G-exp" else B_mod.grid_unif()
        return B_mod.make_an(grid, tv["beta"], tv["gamma"], tv["Tc"], hm, mm)
    if escenario == "S1":
        if not variante.startswith("seed_"):
            raise ValueError(f"Unexpected S1 variante: {variante!r}")
        seed = int(variante.split("_", 1)[1])
        base = B_mod.make_an(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp)
        return B_mod.add_noise(base, noise_by_T, seed)
    if escenario == "S2a":
        if not variante.startswith("kappa_"):
            raise ValueError(f"Unexpected S2a variante: {variante!r}")
        kappa = float(variante.split("_", 1)[1])
        base = B_mod.make_an(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp)
        return B_mod.apply_lowfield_dev(base, kappa)
    if escenario == "S2a_replica":
        parts = variante.split("_")
        if len(parts) != 4 or parts[0] != "kappa" or parts[2] != "seed":
            raise ValueError(f"Unexpected S2a_replica variante: {variante!r}")
        kappa = float(parts[1])
        seed = int(parts[3])
        base = B_mod.make_an(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp)
        base = B_mod.add_noise(base, noise_by_T, seed)
        return B_mod.apply_lowfield_dev(base, kappa)
    if escenario == "S2b":
        if not variante.startswith("eta_"):
            raise ValueError(f"Unexpected S2b variante: {variante!r}")
        eta = float(variante.split("_", 1)[1])
        return B_mod.make_an_curv(isos_hc, tv["beta"], tv["gamma"], tv["Tc"], h_max_exp, m_max_exp, eta)
    raise ValueError(f"Unknown escenario: {escenario!r}")


def parse_admisibilidad_rows_from_csv(
    adm_csv_rows: List[Dict[str, str]],
    perfiles_csv_rows: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, Any]]:
    """Convert raw CSV rows of ``admisibilidad.csv`` to typed dicts matching ``v3_controles``."""
    members_lookup: Dict[Tuple[str, str, str, str, float, str], Tuple[List[float], List[float]]] = {}
    if perfiles_csv_rows is not None:
        for pr in perfiles_csv_rows:
            tc = float(pr["Tc"])
            sc = (pr["escenario"], pr["verdad"], pr["grilla"], pr["variante"])
            members_lookup[(*sc, tc, "20-40")] = (
                ast.literal_eval(pr["T_below_20"]),
                ast.literal_eval(pr["T_above_20"]),
            )
            members_lookup[(*sc, tc, "30-40")] = (
                ast.literal_eval(pr["T_below_30"]),
                ast.literal_eval(pr["T_above_30"]),
            )

    typed: List[Dict[str, Any]] = []
    for r in adm_csv_rows:
        tc = float(r["Tc"])
        sc = (r["escenario"], r["verdad"], r["grilla"], r["variante"])
        key = (*sc, tc, r["ventana"])
        tb, ta = members_lookup.get(key, ([], []))
        typed.append(
            {
                "escenario": r["escenario"],
                "verdad": r["verdad"],
                "grilla": r["grilla"],
                "variante": r["variante"],
                "Tc": tc,
                "ventana": r["ventana"],
                "beta": parse_float_exact(r["beta"]),
                "gamma": parse_float_exact(r["gamma"]),
                "n_below": int(r["n_below"]),
                "n_above": int(r["n_above"]),
                "converged": r["converged"] == "True",
                "admisible": r["admisible"] == "True",
                "motivos": ast.literal_eval(r["motivos"]) if r["motivos"].startswith("[") else r["motivos"],
                "T_below_members": tb,
                "T_above_members": ta,
            }
        )
    return typed


def derive_v3_from_admisibilidad(
    adm_rows: List[Dict[str, Any]],
    exp_por_nodo: Dict[float, float],
    control_S0: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Derive all V3 downstream tables and ``resumen['V3']`` identically to ``v3_controles`` + ``v3_block``."""
    by_esc: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    esc_order: List[Tuple[str, str, str, str]] = []
    for r in adm_rows:
        key = (r["escenario"], r["verdad"], r["grilla"], r["variante"])
        if key not in by_esc:
            esc_order.append(key)
        by_esc[key].append(r)

    exp_nodes = sorted(exp_por_nodo.keys())
    exp_A_pp = float(max(exp_por_nodo.values()) - min(exp_por_nodo.values())) if len(exp_por_nodo) >= 2 else None

    escenarios: List[Dict[str, Any]] = []
    perfiles_controles: List[Dict[str, Any]] = []
    K_s_by_esc: Dict[Tuple[str, str, str, str], List[float]] = {}

    for key in esc_order:
        esc, verdad, grilla, variante = key
        rows = by_esc[key]
        by_tc: Dict[float, Dict[str, Dict[str, Any]]] = {}
        for r in rows:
            by_tc.setdefault(float(r["Tc"]), {})[r["ventana"]] = r
        pairs = []
        for tc in sorted(by_tc):
            a = by_tc[tc].get("20-40")
            b = by_tc[tc].get("30-40")
            if a and b and a["admisible"] and b["admisible"]:
                pairs.append(
                    {
                        "Tc": tc,
                        "dg": float(b["gamma"]) - float(a["gamma"]),
                        "gamma_20": float(a["gamma"]),
                        "gamma_30": float(b["gamma"]),
                        "a20": a,
                        "a30": b,
                    }
                )
        n_pares = len(pairs)
        if n_pares >= 2:
            dgs = [p["dg"] for p in pairs]
            A_pp: Optional[float] = float(max(dgs) - min(dgs))
            sign_change: Optional[bool] = bool(min(dgs) < 0.0 < max(dgs))
        else:
            A_pp = None
            sign_change = None

        escenarios.append(
            {
                "escenario": esc,
                "verdad": verdad,
                "grilla": grilla,
                "variante": variante,
                "n_pares": n_pares,
                "A_pp": A_pp,
                "sign_change": sign_change,
            }
        )
        K_s_by_esc[key] = [p["Tc"] for p in pairs]
        for p in pairs:
            a20, a30 = p["a20"], p["a30"]
            perfiles_controles.append(
                {
                    "escenario": esc,
                    "verdad": verdad,
                    "grilla": grilla,
                    "variante": variante,
                    "Tc": p["Tc"],
                    "gamma_20": p["gamma_20"],
                    "gamma_30": p["gamma_30"],
                    "D_s": p["dg"],
                    "n_below_20": int(a20["n_below"]),
                    "n_above_20": int(a20["n_above"]),
                    "n_below_30": int(a30["n_below"]),
                    "n_above_30": int(a30["n_above"]),
                    "T_below_20": a20["T_below_members"],
                    "T_above_20": a20["T_above_members"],
                    "T_below_30": a30["T_below_members"],
                    "T_above_30": a30["T_above_members"],
                }
            )

    K_global = list(exp_nodes)
    for key in esc_order:
        nodes = K_s_by_esc[key]
        K_global = [tc for tc in K_global if tc in nodes]
    K_global = sorted(K_global)

    def _app(nodes: List[float], d: Dict[float, float]) -> Optional[float]:
        vals = [d[tc] for tc in nodes if tc in d]
        return float(max(vals) - min(vals)) if len(vals) >= 2 else None

    intersecciones: List[Dict[str, Any]] = []
    amplitudes: List[Dict[str, Any]] = []
    for key in esc_order:
        esc, verdad, grilla, variante = key
        K_s = sorted(set(K_s_by_esc[key]))
        K_pair = [tc for tc in K_s if tc in exp_por_nodo]
        K_glob = [tc for tc in K_global if tc in K_s]
        dg_s = {
            p["Tc"]: p["D_s"]
            for p in perfiles_controles
            if (p["escenario"], p["verdad"], p["grilla"], p["variante"]) == key
        }
        intersecciones.append(
            {
                "escenario": esc,
                "verdad": verdad,
                "grilla": grilla,
                "variante": variante,
                "n_propio": len(K_s),
                "K_s": K_s,
                "n_pair": len(K_pair),
                "K_pair": K_pair,
                "n_global": len(K_glob),
                "K_global": K_glob,
            }
        )
        amplitudes.append(
            {
                "escenario": esc,
                "verdad": verdad,
                "grilla": grilla,
                "variante": variante,
                "A_pp_propio": _app(K_s, dg_s),
                "A_pp_ctrl_pair": _app(K_pair, dg_s),
                "A_pp_exp_pair": _app(K_pair, exp_por_nodo),
                "A_pp_ctrl_global": _app(K_glob, dg_s),
                "A_pp_exp_global": _app(K_glob, exp_por_nodo),
                "n_propio": len(K_s),
                "n_pair": len(K_pair),
                "n_global": len(K_glob),
            }
        )

    exp_global = [exp_por_nodo[tc] for tc in K_global]
    A_pp_global = float(max(exp_global) - min(exp_global)) if len(exp_global) >= 2 else None

    distribucion_tamanos_map: Dict[int, List[str]] = {}
    for e in escenarios:
        distribucion_tamanos_map.setdefault(int(e["n_pares"]), []).append(
            f"{e['escenario']}/{e['verdad']}/{e['grilla']}/{e['variante']}"
        )
    filas_dist: List[Dict[str, Any]] = []
    for n_pares in sorted(distribucion_tamanos_map.keys()):
        for desc in distribucion_tamanos_map[n_pares]:
            filas_dist.append({"n_nodos_admisibles": n_pares, "escenario_completo": desc})

    resumen_v3: Dict[str, Any] = {
        "A_pp_experimental_21nodos": exp_A_pp,
        "K_global": K_global,
        "A_pp_global": A_pp_global,
        "n_escenarios": len(escenarios),
        "control_S0": control_S0,
        "D_exp_K_global": {str(tc): exp_por_nodo[tc] for tc in K_global},
    }

    return {
        "admisibilidad": adm_rows,
        "perfiles_controles": perfiles_controles,
        "escenarios": escenarios,
        "intersecciones": intersecciones,
        "amplitudes": amplitudes,
        "distribucion_tamanos": filas_dist,
        "distribucion_tamanos_map": {str(k): v for k, v in sorted(distribucion_tamanos_map.items())},
        "resumen_V3": resumen_v3,
    }


def write_v3_outputs(
    out_v3_dir: Path,
    derived: Dict[str, Any],
    ref_v3_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Write all derived V3 CSVs (and copy unchanged passthrough CSVs if ``ref_v3_dir`` is given)."""
    out_v3_dir.mkdir(parents=True, exist_ok=True)
    write_csv_canonical(
        out_v3_dir / "perfiles_controles.csv",
        derived["perfiles_controles"],
        [
            "escenario", "verdad", "grilla", "variante", "Tc", "gamma_20", "gamma_30",
            "D_s", "n_below_20", "n_above_20", "n_below_30", "n_above_30",
            "T_below_20", "T_above_20", "T_below_30", "T_above_30",
        ],
    )
    write_csv_canonical(
        out_v3_dir / "admisibilidad.csv",
        derived["admisibilidad"],
        [
            "escenario", "verdad", "grilla", "variante", "Tc", "ventana", "beta",
            "gamma", "n_below", "n_above", "converged", "admisible", "motivos",
        ],
    )
    write_csv_canonical(
        out_v3_dir / "intersecciones.csv",
        derived["intersecciones"],
        [
            "escenario", "verdad", "grilla", "variante", "n_propio", "K_s",
            "n_pair", "K_pair", "n_global", "K_global",
        ],
    )
    write_csv_canonical(
        out_v3_dir / "amplitudes.csv",
        derived["amplitudes"],
        [
            "escenario", "verdad", "grilla", "variante", "A_pp_propio",
            "A_pp_ctrl_pair", "A_pp_exp_pair", "A_pp_ctrl_global", "A_pp_exp_global",
            "n_propio", "n_pair", "n_global",
        ],
    )
    write_csv_canonical(
        out_v3_dir / "escenarios.csv",
        derived["escenarios"],
        ["escenario", "verdad", "grilla", "variante", "n_pares", "A_pp", "sign_change"],
    )
    write_csv_canonical(
        out_v3_dir / "distribucion_tamanos.csv",
        derived["distribucion_tamanos"],
        ["n_nodos_admisibles", "escenario_completo"],
    )

    if ref_v3_dir is not None:
        for fname in V3_PASSTHROUGH_CSVS:
            src = ref_v3_dir / fname
            if not src.is_file():
                raise SystemExit(f"ERROR: missing reference passthrough CSV: {src}")
            shutil.copy2(src, out_v3_dir / fname)

    hashes: Dict[str, str] = {}
    for fname in (*V3_DERIVED_CSVS, *V3_PASSTHROUGH_CSVS):
        fp = out_v3_dir / fname
        if fp.is_file():
            hashes[fname] = sha256_file(fp)
    return hashes


def compare_v3_dirs_byte_exact(
    ref_v3_dir: Path,
    cand_v3_dir: Path,
    files: Sequence[str] = V3_DERIVED_CSVS,
) -> Dict[str, Any]:
    """Compare files byte-for-byte between reference and candidate V3 directories."""
    results: Dict[str, Any] = {}
    all_byte_identical = True
    all_eol_identical = True
    for fname in files:
        rf = ref_v3_dir / fname
        cf = cand_v3_dir / fname
        if not rf.is_file() or not cf.is_file():
            all_byte_identical = False
            all_eol_identical = False
            results[fname] = {"present_ref": rf.is_file(), "present_cand": cf.is_file(), "byte_identical": False}
            continue
        rb = rf.read_bytes()
        cb = cf.read_bytes()
        same = rb == cb
        eol_same = rb.replace(b"\r\n", b"\n") == cb.replace(b"\r\n", b"\n")
        if not same:
            all_byte_identical = False
        if not eol_same:
            all_eol_identical = False
        results[fname] = {
            "byte_identical": same,
            "eol_normalized_identical": eol_same,
            "sha256_ref": hashlib.sha256(rb).hexdigest(),
            "sha256_cand": hashlib.sha256(cb).hexdigest(),
            "bytes_ref": len(rb),
            "bytes_cand": len(cb),
        }
    return {
        "all_byte_identical": all_byte_identical,
        "all_eol_normalized_identical": all_eol_identical,
        "files": results,
    }
