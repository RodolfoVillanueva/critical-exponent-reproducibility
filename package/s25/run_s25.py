#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified cross-platform orchestrator for Supplement Section S25.1 reproduction.

Modes:
  --controls-only   Run fast byte-exact control checks (counterfactual control +
                    experimental 1-start control; add --include-synthetic-control
                    for the 2,254-row 1-start control).
  --fast            Run controls + row-1975 counterfactual + experimental 17-start
                    (42 fits) + fast reference contrast (~15 seconds).
  --full            Run the complete S25.1 pipeline end-to-end: controls,
                    row-1975 counterfactual, experimental 17-start (42 fits),
                    synthetic 17-start (2,254 rows), branch characterization,
                    synthetic truth recovery, Table S19 / C1-C6 matrices,
                    exact adversarial envelope, and full reference contrast.
  --post-only       Re-run branch characterization, truth recovery, S19/C1-C6
                    matrices, adversarial envelope, and full reference contrast
                    from an existing --out-dir.
  --compare-only    Run numerical contrast against s25/reference_s25_1.json on
                    an existing --out-dir.

All outputs are written strictly to the external directory given by --out-dir.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    DEFAULT_PKG_DIR,
    DEFAULT_PROTOCOL,
    DEFAULT_REFERENCE_S25,
    json_clean,
    resolve_ref_dir,
    validate_external_out_dir,
)


def _run_step(name: str, script: str, extra_args: List[str]) -> Dict[str, Any]:
    cmd = [sys.executable, "-B", str(SCRIPT_DIR / script), *extra_args]
    t0 = time.perf_counter()
    print(f"\n=== [{name}] {script} ===")
    proc = subprocess.run(cmd, check=False)
    elapsed = round(time.perf_counter() - t0, 3)
    rec = {
        "step": name,
        "script": script,
        "returncode": int(proc.returncode),
        "elapsed_s": elapsed,
    }
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{name}' ({script}) failed with exit code {proc.returncode}")
    return rec


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone S25.1 initialization robustness orchestrator.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls-only", action="store_true", help="Run mandatory control checks only.")
    mode.add_argument("--fast", action="store_true", help="Run controls + row-1975 counterfactual + experimental 42 fits + fast comparison.")
    mode.add_argument("--full", action="store_true", help="Run full S25.1 pipeline including 17-start over 2,254 rows.")
    mode.add_argument("--post-only", action="store_true", help="Run downstream analyses + comparison on existing --out-dir.")
    mode.add_argument("--compare-only", action="store_true", help="Run reference comparison only on existing --out-dir.")

    parser.add_argument("--out-dir", type=Path, required=True, help="External output directory (must be outside read-only package folders).")
    parser.add_argument("--pkg-dir", type=Path, default=DEFAULT_PKG_DIR, help="Root of the standalone reproducibility package.")
    parser.add_argument("--ref-dir", type=Path, default=None, help="Reference data directory (default: <pkg-dir>/reference).")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE_S25)
    parser.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 1, 8)), help="Worker processes for synthetic 2,254-row run.")
    parser.add_argument("--include-synthetic-control", action="store_true", help="Also run 1-start synthetic control in --controls-only mode.")
    parser.add_argument("--strict-compare", action="store_true", help="Use tight floating-point tolerance in reference comparison.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t_start = time.perf_counter()
    args = parse_args(argv)
    pkg_dir = args.pkg_dir.resolve()
    ref_dir = resolve_ref_dir(pkg_dir, args.ref_dir)
    out_dir = validate_external_out_dir(args.out_dir, pkg_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    common_pkg = ["--pkg-dir", str(pkg_dir), "--ref-dir", str(ref_dir), "--protocol", str(args.protocol.resolve())]
    steps_log: List[Dict[str, Any]] = []
    status = "PASS"
    error_msg: Optional[str] = None

    try:
        if args.controls_only:
            steps_log.append(_run_step("control_cf1975", "contrafactual_1975.py", ["--control-only", *common_pkg, "--out-dir", str(out_dir / "contrafactual_control")]))
            steps_log.append(_run_step("control_exp", "multiarranque_experimental.py", ["--only-official", *common_pkg, "--out-dir", str(out_dir / "exp_control")]))
            if args.include_synthetic_control:
                syn_ctrl_args = ["--only-official", "--workers", str(args.workers), *common_pkg, "--out-dir", str(out_dir / "multiarranque_control")]
                if not args.strict_compare:
                    syn_ctrl_args.append("--allow-crossplatform-control")
                steps_log.append(_run_step("control_synthetic", "multiarranque_sintetico.py", syn_ctrl_args))

        elif args.fast:
            steps_log.append(_run_step("control_cf1975", "contrafactual_1975.py", ["--control-only", *common_pkg, "--out-dir", str(out_dir / "contrafactual_control")]))
            steps_log.append(_run_step("contrafactual_1975", "contrafactual_1975.py", [*common_pkg, "--out-dir", str(out_dir / "contrafactual")]))
            steps_log.append(_run_step("control_exp", "multiarranque_experimental.py", ["--only-official", *common_pkg, "--out-dir", str(out_dir / "exp_control")]))
            steps_log.append(_run_step("multiarranque_exp", "multiarranque_experimental.py", [*common_pkg, "--out-dir", str(out_dir / "exp")]))
            cmp_args = ["--pkg-dir", str(pkg_dir), "--out-dir", str(out_dir), "--reference", str(args.reference.resolve()), "--scope", "fast"]
            if args.strict_compare:
                cmp_args.append("--strict")
            steps_log.append(_run_step("compare_fast", "compare_s25_reference.py", cmp_args))

        elif args.full:
            steps_log.append(_run_step("control_cf1975", "contrafactual_1975.py", ["--control-only", *common_pkg, "--out-dir", str(out_dir / "contrafactual_control")]))
            steps_log.append(_run_step("contrafactual_1975", "contrafactual_1975.py", [*common_pkg, "--out-dir", str(out_dir / "contrafactual")]))
            steps_log.append(_run_step("control_exp", "multiarranque_experimental.py", ["--only-official", *common_pkg, "--out-dir", str(out_dir / "exp_control")]))
            steps_log.append(_run_step("multiarranque_exp", "multiarranque_experimental.py", [*common_pkg, "--out-dir", str(out_dir / "exp")]))
            syn_ctrl_args = ["--only-official", "--workers", str(args.workers), *common_pkg, "--out-dir", str(out_dir / "multiarranque_control")]
            if not args.strict_compare:
                syn_ctrl_args.append("--allow-crossplatform-control")
            steps_log.append(_run_step("control_synthetic", "multiarranque_sintetico.py", syn_ctrl_args))
            steps_log.append(_run_step("multiarranque_synthetic", "multiarranque_sintetico.py", ["--workers", str(args.workers), *common_pkg, "--out-dir", str(out_dir / "multiarranque")]))
            steps_log.append(_run_step("caracterizar_ramas", "caracterizar_ramas.py", ["--pkg-dir", str(pkg_dir), "--ms-dir", str(out_dir / "multiarranque"), "--exp-dir", str(out_dir / "exp"), "--protocol", str(args.protocol.resolve()), "--out-dir", str(out_dir / "caracterizacion")]))
            steps_log.append(_run_step("recuperacion_verdad", "recuperacion_verdad.py", [*common_pkg, "--ms-dir", str(out_dir / "multiarranque"), "--out-dir", str(out_dir / "caracterizacion")]))
            steps_log.append(_run_step("matriz_s19_c1_c6", "matriz_s19_c1_c6.py", [*common_pkg, "--cf-dir", str(out_dir / "contrafactual"), "--ms-dir", str(out_dir / "multiarranque"), "--exp-dir", str(out_dir / "exp"), "--out-dir", str(out_dir / "caracterizacion")]))
            steps_log.append(_run_step("envolvente_robustez", "envolvente_robustez.py", [*common_pkg, "--ms-dir", str(out_dir / "multiarranque"), "--exp-dir", str(out_dir / "exp"), "--out-dir", str(out_dir / "caracterizacion")]))
            cmp_args = ["--pkg-dir", str(pkg_dir), "--out-dir", str(out_dir), "--reference", str(args.reference.resolve()), "--scope", "full"]
            if args.strict_compare:
                cmp_args.append("--strict")
            steps_log.append(_run_step("compare_full", "compare_s25_reference.py", cmp_args))

        elif args.post_only:
            steps_log.append(_run_step("caracterizar_ramas", "caracterizar_ramas.py", ["--pkg-dir", str(pkg_dir), "--ms-dir", str(out_dir / "multiarranque"), "--exp-dir", str(out_dir / "exp"), "--protocol", str(args.protocol.resolve()), "--out-dir", str(out_dir / "caracterizacion")]))
            steps_log.append(_run_step("recuperacion_verdad", "recuperacion_verdad.py", [*common_pkg, "--ms-dir", str(out_dir / "multiarranque"), "--out-dir", str(out_dir / "caracterizacion")]))
            steps_log.append(_run_step("matriz_s19_c1_c6", "matriz_s19_c1_c6.py", [*common_pkg, "--cf-dir", str(out_dir / "contrafactual"), "--ms-dir", str(out_dir / "multiarranque"), "--exp-dir", str(out_dir / "exp"), "--out-dir", str(out_dir / "caracterizacion")]))
            steps_log.append(_run_step("envolvente_robustez", "envolvente_robustez.py", [*common_pkg, "--ms-dir", str(out_dir / "multiarranque"), "--exp-dir", str(out_dir / "exp"), "--out-dir", str(out_dir / "caracterizacion")]))
            cmp_args = ["--pkg-dir", str(pkg_dir), "--out-dir", str(out_dir), "--reference", str(args.reference.resolve()), "--scope", "full"]
            if args.strict_compare:
                cmp_args.append("--strict")
            steps_log.append(_run_step("compare_full", "compare_s25_reference.py", cmp_args))

        elif args.compare_only:
            cmp_args = ["--pkg-dir", str(pkg_dir), "--out-dir", str(out_dir), "--reference", str(args.reference.resolve()), "--scope", "full"]
            if args.strict_compare:
                cmp_args.append("--strict")
            steps_log.append(_run_step("compare_full", "compare_s25_reference.py", cmp_args))

    except Exception as exc:
        status = "FAIL"
        error_msg = str(exc)

    total_elapsed = round(time.perf_counter() - t_start, 3)
    summary = {
        "schema_version": "s25_1_run_summary_v1.0",
        "status": status,
        "error": error_msg,
        "elapsed_s": total_elapsed,
        "steps": steps_log,
    }
    summary_path = out_dir / "s25_run_summary.json"
    summary_path.write_text(json.dumps(json_clean(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== S25.1 SUMMARY: {status} ({len(steps_log)} steps, {total_elapsed:.2f}s) ===")
    if error_msg:
        print(f"  error: {error_msg}")
    print(f"  summary: {summary_path}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
