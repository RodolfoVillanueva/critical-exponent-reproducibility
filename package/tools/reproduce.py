#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-platform single entry point for reproducing calculations, figures, tables, and tests.

Modes:
  --quick                  Run fast blocks (V1,V2,V4,GEOMETRIA,DOCUMENTAL,MONOTONIA)
                           offline via tools/run.py and compare against reference/.
  --figures-from-reference Copy reference/datos/ to output/datos/ (no recomputation),
                           regenerate all main figures (1-6), supplemental figures (S1-S5),
                           and tables (I, II.A, II.B, S6-S13, S22), and compare against
                           reference/{figuras,figuras_suplementarias,tablas}/.
  --full                   Run all 17 canonical blocks offline (~1.5-2 hours), compare datos/,
                           run reproduccion/verificar.py, regenerate all figures and tables,
                           and compare figures and tables against reference/.
  --tests {quick,full}     Run pytest suite ('quick' skips @pytest.mark.full tests;
                           'full' requires a completed 17-block output directory).

Standard library only. Cross-platform (Windows PowerShell, Linux, macOS). No network.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS_DIR = PACKAGE_ROOT / "inputs"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "output"
DEFAULT_REF_DIR = PACKAGE_ROOT / "reference"
REQUIREMENTS_PATH = PACKAGE_ROOT / "requirements.txt"

REQUIRED_PYTHON_MINOR: Tuple[int, int] = (3, 14)
REQUIRED_PACKAGES: Tuple[str, ...] = ("numpy", "scipy", "matplotlib", "pytest")
QUICK_BLOQUES = "V1,V2,V4,GEOMETRIA,DOCUMENTAL,MONOTONIA"


def _parse_requirements(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise RuntimeError(f"requirements.txt not found: {path}")
    pinned: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "==" in line:
            name, ver = line.split("==", 1)
            pinned[name.strip().lower()] = ver.strip()
    missing_in_req = [pkg for pkg in REQUIRED_PACKAGES if pkg not in pinned]
    if missing_in_req:
        raise RuntimeError(
            f"requirements.txt ({path}) is missing pinned versions for: "
            + ", ".join(missing_in_req)
        )
    return pinned


def _probe_environment(
    py: str,
    packages: Tuple[str, ...],
) -> Tuple[Tuple[int, int], str, Dict[str, Optional[str]]]:
    """Probe the target interpreter in isolated mode (-I -B), consistent with tools/run.py.

    Always spawns ``[py, "-I", "-B", "-c", ...]`` so user-site packages ignored by
    isolated execution are never accepted by the pre-flight check.
    """
    probe_code = (
        "import importlib.metadata, json, sys; "
        f"pkgs = {list(packages)!r}; "
        "vers = {};\n"
        "for p in pkgs:\n"
        "    try:\n"
        "        vers[p] = importlib.metadata.version(p)\n"
        "    except importlib.metadata.PackageNotFoundError:\n"
        "        vers[p] = None\n"
        "print(json.dumps({'version_info': list(sys.version_info[:3]), 'packages': vers}))"
    )
    try:
        proc = subprocess.run(
            [py, "-I", "-B", "-c", probe_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Unable to run Python interpreter '{py}': {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        first_line = detail[0] if detail else f"exit code {proc.returncode}"
        raise RuntimeError(f"Unable to inspect Python interpreter '{py}': {first_line}")
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        vi = data["version_info"]
        py_minor = (int(vi[0]), int(vi[1]))
        py_ver = f"{int(vi[0])}.{int(vi[1])}.{int(vi[2])}"
        installed = {pkg: data["packages"].get(pkg) for pkg in packages}
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected output inspecting Python interpreter '{py}'") from exc
    return py_minor, py_ver, installed


def _required_packages_for_mode(args: argparse.Namespace) -> Tuple[str, ...]:
    if args.quick:
        return ("numpy", "scipy")
    if args.figures_from_reference or args.full:
        return ("numpy", "scipy", "matplotlib")
    return ("numpy", "scipy", "matplotlib", "pytest")


def _print_install_instructions() -> None:
    print(
        "\nTo set up the reference Python 3.14 environment:\n"
        "  Windows (PowerShell):\n"
        "    py -3.14 -m venv .venv\n"
        "    .\\.venv\\Scripts\\Activate.ps1\n"
        "    python --version\n"
        "    python -m pip install -r requirements.txt\n"
        "  macOS / Linux (bash/zsh; not verified in this preparation):\n"
        "    python3.14 -m venv .venv\n"
        "    source .venv/bin/activate\n"
        "    python --version\n"
        "    python -m pip install -r requirements.txt",
        file=sys.stderr,
    )


def _check_environment(
    py: str,
    args: argparse.Namespace,
    mode_name: str,
) -> Tuple[bool, bool, Dict[str, Any], Optional[str]]:
    try:
        pinned = _parse_requirements(REQUIREMENTS_PATH)
        py_minor, py_ver, installed = _probe_environment(py, REQUIRED_PACKAGES)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return (
            False,
            False,
            {
                "error": str(exc),
                "requirements_file": str(REQUIREMENTS_PATH),
                "allow_unpinned_env": bool(args.allow_unpinned_env),
            },
            None,
        )

    py_ok = py_minor == REQUIRED_PYTHON_MINOR

    missing: List[str] = []
    mismatches: List[str] = []
    pkg_details: Dict[str, Dict[str, Any]] = {}
    for pkg in REQUIRED_PACKAGES:
        exp = pinned[pkg]
        inst = installed[pkg]
        ok = inst == exp
        pkg_details[pkg] = {"expected": exp, "installed": inst, "ok": ok}
        if inst is None:
            missing.append(pkg)
        elif not ok:
            mismatches.append(pkg)

    env_pinned = py_ok and not missing and not mismatches
    env_check: Dict[str, Any] = {
        "expected_python": f"{REQUIRED_PYTHON_MINOR[0]}.{REQUIRED_PYTHON_MINOR[1]}",
        "actual_python": py_ver,
        "python_ok": py_ok,
        "requirements_file": str(REQUIREMENTS_PATH),
        "packages": pkg_details,
        "missing": missing,
        "mismatches": mismatches,
        "allow_unpinned_env": bool(args.allow_unpinned_env),
    }

    if env_pinned:
        return True, True, env_check, None

    reasons: List[str] = []
    if not py_ok:
        reasons.append(f"Python {py_ver} (expected 3.14)")
    for pkg in missing:
        reasons.append(f"{pkg} NOT INSTALLED (expected {pinned[pkg]})")
    for pkg in mismatches:
        reasons.append(f"{pkg} {installed[pkg]} (expected {pinned[pkg]})")

    if args.allow_unpinned_env:
        missing_for_mode = [p for p in _required_packages_for_mode(args) if p in missing]
        if missing_for_mode:
            print(
                f"ERROR: Missing required package(s) in isolated mode (-I) for mode '{mode_name}': "
                + ", ".join(f"{p}=={pinned[p]}" for p in missing_for_mode)
                + " (isolated mode ignores user-site packages; install into a virtual environment).",
                file=sys.stderr,
            )
            _print_install_instructions()
            return False, False, env_check, None
        warning_msg = (
            "Unpinned environment allowed via --allow-unpinned-env ("
            + "; ".join(reasons)
            + "). Byte-for-byte identity with reference/ is not guaranteed."
        )
        print(f"WARNING: {warning_msg}", file=sys.stderr)
        print(f"WARNING: {UNOFFICIAL_NOTE}", file=sys.stderr)
        return True, False, env_check, warning_msg

    print("ERROR: Python environment does not match pinned requirements.txt:", file=sys.stderr)
    if not py_ok:
        print(
            f"  - Python: found {py_ver}, required 3.14 "
            "(pinned versions such as numpy==2.5.1 do not have wheels for Python 3.15).",
            file=sys.stderr,
        )
    for pkg in missing:
        print(f"  - {pkg}: NOT INSTALLED (required {pkg}=={pinned[pkg]})", file=sys.stderr)
    for pkg in mismatches:
        print(
            f"  - {pkg}: found {installed[pkg]}, required {pinned[pkg]}",
            file=sys.stderr,
        )
    _print_install_instructions()
    print(
        "\nTo run anyway with unpinned versions (byte-for-byte identity with reference/ "
        "is not guaranteed), install the required libraries and pass --allow-unpinned-env.",
        file=sys.stderr,
    )
    return False, False, env_check, None


UNOFFICIAL_NOTE = (
    "This run used an UNPINNED environment and is NOT an official reproduction of the "
    "paper. Differences from reference/ (byte-level or in the last digits) are expected "
    "here and are not, by themselves, evidence of a scientific error. For an official "
    "reproduction use Python 3.14 with the exact versions in requirements.txt."
)


def default_equivalence_mode() -> str:
    return "strict" if sys.platform == "win32" else "numeric"


def _clean_env(inputs_dir: Path, output_dir: Path, equivalence: str = "strict") -> Dict[str, str]:
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["CEI_INPUTS_DIR"] = str(inputs_dir.resolve())
    env["CEI_OUTPUT_DIR"] = str(output_dir.resolve())
    env["CEI_EQUIVALENCE"] = equivalence
    env["PYTHONUTF8"] = "1"
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(var, None)
    return env


def _run_step(
    name: str,
    cmd: List[str],
    env: Dict[str, str],
    cwd: Path,
) -> Dict[str, Any]:
    print(f"\n=== [{name}] ===")
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr)
    print(f"--- [{name}] rc={proc.returncode} elapsed={elapsed:.3f}s ---")
    return {
        "step": name,
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
    }


def _generate_figures_and_tables(
    py: str,
    env: Dict[str, str],
    output_dir: Path,
    inputs_dir: Path,
) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    for sub in ("figuras", "figuras_suplementarias", "tablas"):
        target = output_dir / sub
        if target.exists():
            shutil.rmtree(target)

    steps.append(
        _run_step(
            "figuras_tablas",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "reproduccion" / "figuras_tablas.py"),
                "--inputs-dir",
                str(inputs_dir),
                "--output-dir",
                str(output_dir),
            ],
            env,
            PACKAGE_ROOT,
        )
    )
    steps.append(
        _run_step(
            "figuras_suplementarias",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "reproduccion" / "figuras_suplementarias.py"),
                "--inputs-dir",
                str(inputs_dir),
                "--output-dir",
                str(output_dir),
            ],
            env,
            PACKAGE_ROOT,
        )
    )
    steps.append(
        _run_step(
            "tabla_s15",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "reproduccion" / "tabla_s15.py"),
                "--output-dir",
                str(output_dir),
            ],
            env,
            PACKAGE_ROOT,
        )
    )
    return steps


def run_quick(
    py: str,
    inputs_dir: Path,
    output_dir: Path,
    ref_dir: Path,
    equivalence: str,
) -> Dict[str, Any]:
    env = _clean_env(inputs_dir, output_dir, equivalence)
    steps: List[Dict[str, Any]] = []
    cmp_report = output_dir / "_compare_reference_quick.json"
    run_report = output_dir / "_run_quick.json"

    steps.append(
        _run_step(
            "run_quick_blocks",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "tools" / "run.py"),
                "--bloques",
                QUICK_BLOQUES,
                "--inputs-dir",
                str(inputs_dir),
                "--output-dir",
                str(output_dir),
                "--python",
                py,
                "--report",
                str(run_report),
            ],
            env,
            PACKAGE_ROOT,
        )
    )
    steps.append(
        _run_step(
            "compare_reference_quick",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "tools" / "compare_reference.py"),
                "--actual-dir",
                str(output_dir),
                "--reference-dir",
                str(ref_dir),
                "--equivalence",
                equivalence,
                "--report",
                str(cmp_report),
            ],
            env,
            PACKAGE_ROOT,
        )
    )

    counts: Dict[str, Any] = {}
    if run_report.is_file():
        r = json.loads(run_report.read_text(encoding="utf-8"))
        counts["run_violations"] = r.get("violations_count")
        run_report.unlink()
    if cmp_report.is_file():
        c = json.loads(cmp_report.read_text(encoding="utf-8"))
        counts["compare_reference"] = c.get("counts", {})
        cmp_report.unlink()

    return {"mode": "quick", "steps": steps, "counts": counts}


def run_figures_from_reference(
    py: str,
    inputs_dir: Path,
    output_dir: Path,
    ref_dir: Path,
    equivalence: str,
) -> Dict[str, Any]:
    ref_datos = ref_dir / "datos"
    if not ref_datos.is_dir():
        raise SystemExit(f"ERROR: reference datos/ directory not found: {ref_datos}")

    env = _clean_env(inputs_dir, output_dir, equivalence)
    output_dir.mkdir(parents=True, exist_ok=True)
    dst_datos = output_dir / "datos"
    if dst_datos.exists():
        shutil.rmtree(dst_datos)
    shutil.copytree(ref_datos, dst_datos)

    steps = _generate_figures_and_tables(py, env, output_dir, inputs_dir)
    cmp_out_report = output_dir / "_compare_outputs.json"
    steps.append(
        _run_step(
            "compare_outputs",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "tools" / "compare_outputs.py"),
                "--actual-dir",
                str(output_dir),
                "--reference-dir",
                str(ref_dir),
                "--equivalence",
                equivalence,
                "--report",
                str(cmp_out_report),
            ],
            env,
            PACKAGE_ROOT,
        )
    )

    counts: Dict[str, Any] = {}
    if cmp_out_report.is_file():
        c = json.loads(cmp_out_report.read_text(encoding="utf-8"))
        counts["compare_outputs"] = {
            "expected_files": c.get("expected_files"),
            "passed_count": c.get("passed_count"),
            "failed_count": c.get("failed_count"),
            "by_classification": c.get("counts_by_classification", {}),
        }
        cmp_out_report.unlink()

    return {"mode": "figures-from-reference", "steps": steps, "counts": counts}


def run_full(
    py: str,
    inputs_dir: Path,
    output_dir: Path,
    ref_dir: Path,
    equivalence: str,
) -> Dict[str, Any]:
    env = _clean_env(inputs_dir, output_dir, equivalence)
    steps: List[Dict[str, Any]] = []
    run_report = output_dir / "_run_full.json"
    cmp_ref_report = output_dir / "_compare_reference_full.json"
    cmp_out_report = output_dir / "_compare_outputs_full.json"

    steps.append(
        _run_step(
            "run_all_17_blocks",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "tools" / "run.py"),
                "--inputs-dir",
                str(inputs_dir),
                "--output-dir",
                str(output_dir),
                "--python",
                py,
                "--report",
                str(run_report),
            ],
            env,
            PACKAGE_ROOT,
        )
    )
    steps.append(
        _run_step(
            "compare_reference_full",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "tools" / "compare_reference.py"),
                "--actual-dir",
                str(output_dir),
                "--reference-dir",
                str(ref_dir),
                "--full",
                "--equivalence",
                equivalence,
                "--report",
                str(cmp_ref_report),
            ],
            env,
            PACKAGE_ROOT,
        )
    )
    steps.append(
        _run_step(
            "verificar",
            [py, "-I", "-B", "-X", "utf8", str(PACKAGE_ROOT / "reproduccion" / "verificar.py")],
            env,
            PACKAGE_ROOT,
        )
    )
    steps.extend(_generate_figures_and_tables(py, env, output_dir, inputs_dir))
    steps.append(
        _run_step(
            "compare_outputs",
            [
                py,
                "-I",
                "-B",
                "-X",
                "utf8",
                str(PACKAGE_ROOT / "tools" / "compare_outputs.py"),
                "--actual-dir",
                str(output_dir),
                "--reference-dir",
                str(ref_dir),
                "--equivalence",
                equivalence,
                "--report",
                str(cmp_out_report),
            ],
            env,
            PACKAGE_ROOT,
        )
    )

    counts: Dict[str, Any] = {}
    if run_report.is_file():
        r = json.loads(run_report.read_text(encoding="utf-8"))
        counts["run_violations"] = r.get("violations_count")
        run_report.unlink()
    if cmp_ref_report.is_file():
        c = json.loads(cmp_ref_report.read_text(encoding="utf-8"))
        counts["compare_reference"] = c.get("counts", {})
        cmp_ref_report.unlink()
    if cmp_out_report.is_file():
        c = json.loads(cmp_out_report.read_text(encoding="utf-8"))
        counts["compare_outputs"] = {
            "expected_files": c.get("expected_files"),
            "passed_count": c.get("passed_count"),
            "failed_count": c.get("failed_count"),
            "by_classification": c.get("counts_by_classification", {}),
        }
        cmp_out_report.unlink()

    return {"mode": "full", "steps": steps, "counts": counts}


def _build_pytest_cmd(
    py: str,
    tests_dir: Path,
    suite: str,
    basetemp: Path,
) -> List[str]:
    cmd = [
        py,
        "-I",
        "-B",
        "-X",
        "utf8",
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "--basetemp",
        str(basetemp),
        str(tests_dir),
    ]
    if suite == "quick":
        cmd.extend(["-m", "not full"])
    return cmd


def run_tests(
    suite: str,
    py: str,
    inputs_dir: Path,
    output_dir: Path,
    equivalence: str,
) -> Dict[str, Any]:
    tests_dir = PACKAGE_ROOT / "tests"
    if not tests_dir.is_dir():
        raise SystemExit(f"ERROR: tests directory not found: {tests_dir}")

    if suite == "full":
        resumen = output_dir / "datos" / "resumen_ejecucion.json"
        if not resumen.is_file():
            raise SystemExit(
                f"ERROR: --tests full requires a completed 17-block output directory "
                f"(missing {resumen}). Run 'python tools/reproduce.py --full' first."
            )

    env = _clean_env(inputs_dir, output_dir, equivalence)
    tmp_parent = Path(tempfile.mkdtemp(prefix=f"cei_pytest_{suite}_"))
    basetemp = tmp_parent / "basetemp"
    cmd = _build_pytest_cmd(py, tests_dir, suite, basetemp)
    try:
        step = _run_step(f"pytest_{suite}", cmd, env, PACKAGE_ROOT)
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)
    return {
        "mode": f"tests:{suite}",
        "steps": [step],
        "counts": {},
        "pytest_basetemp": str(basetemp),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified cross-platform reproduction entry point."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--quick",
        action="store_true",
        help="Run fast scientific blocks (V1,V2,V4,GEOMETRIA,DOCUMENTAL,MONOTONIA) + compare_reference.",
    )
    group.add_argument(
        "--figures-from-reference",
        action="store_true",
        help="Copy reference/datos to output/datos, regenerate all figures and tables, and compare.",
    )
    group.add_argument(
        "--full",
        action="store_true",
        help="Run all 17 blocks (~1.5-2 hours), verificar.py, figures, tables, and all comparisons.",
    )
    group.add_argument(
        "--tests",
        choices=("quick", "full"),
        default=None,
        help="Run pytest suite ('quick' skips full-output tests; 'full' runs all included tests).",
    )
    parser.add_argument(
        "--inputs-dir",
        type=Path,
        default=DEFAULT_INPUTS_DIR,
        help="Directory containing input datasets (default: <package>/inputs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where outputs are written/read (default: <package>/output).",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REF_DIR,
        help="Directory containing archived v0.21 reference/ (default: <package>/reference).",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to invoke (default: current sys.executable).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON file to write summary report.",
    )
    parser.add_argument(
        "--equivalence",
        choices=("strict", "numeric"),
        default=None,
        help=(
            "Comparison equivalence mode passed to comparators and pytest "
            "('strict' by default on Windows, 'numeric' by default on Linux/macOS)."
        ),
    )
    parser.add_argument(
        "--allow-unpinned-env",
        action="store_true",
        help=(
            "Continue even if Python is not 3.14 or package versions differ from "
            "requirements.txt. The run is labelled unofficial (env_pinned=false, "
            "run_classification=unofficial_unpinned_environment); byte-for-byte identity "
            "with reference/ is not guaranteed and differences are not, by themselves, "
            "evidence of a scientific error."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    inputs_dir = args.inputs_dir.resolve()
    output_dir = args.output_dir.resolve()
    ref_dir = args.reference_dir.resolve()
    py = args.python
    equivalence = args.equivalence if args.equivalence is not None else default_equivalence_mode()

    if args.quick:
        mode_name = "quick"
    elif args.figures_from_reference:
        mode_name = "figures-from-reference"
    elif args.full:
        mode_name = "full"
    else:
        mode_name = f"tests:{args.tests}"

    can_continue, env_pinned, env_check, env_warning = _check_environment(
        py, args, mode_name
    )
    if not can_continue:
        if args.report is not None:
            fail_summary: Dict[str, Any] = {
                "schema_version": "2.0",
                "mode": mode_name,
                "equivalence_mode": equivalence,
                "platform": sys.platform,
                "passed": False,
                "env_pinned": False,
                "env_check": env_check,
                "total_elapsed_s": 0.0,
                "steps_total": 0,
                "steps_passed": 0,
                "steps_failed": 0,
                "counts": {},
                "steps": [],
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(fail_summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return 1

    t0 = time.perf_counter()
    if args.quick:
        res = run_quick(py, inputs_dir, output_dir, ref_dir, equivalence)
    elif args.figures_from_reference:
        res = run_figures_from_reference(py, inputs_dir, output_dir, ref_dir, equivalence)
    elif args.full:
        res = run_full(py, inputs_dir, output_dir, ref_dir, equivalence)
    else:
        res = run_tests(args.tests, py, inputs_dir, output_dir, equivalence)

    total_s = round(time.perf_counter() - t0, 3)
    all_ok = all(s["returncode"] == 0 for s in res["steps"])
    summary: Dict[str, Any] = {
        "schema_version": "2.0",
        "mode": res["mode"],
        "equivalence_mode": equivalence,
        "platform": sys.platform,
        "passed": all_ok,
        "env_pinned": env_pinned,
        "env_check": env_check,
        "total_elapsed_s": total_s,
        "steps_total": len(res["steps"]),
        "steps_passed": sum(1 for s in res["steps"] if s["returncode"] == 0),
        "steps_failed": sum(1 for s in res["steps"] if s["returncode"] != 0),
        "counts": res["counts"],
        "steps": res["steps"],
    }
    summary["run_classification"] = (
        "official_pinned_environment" if env_pinned else "unofficial_unpinned_environment"
    )
    if env_warning is not None:
        summary["env_warning"] = env_warning
    if not env_pinned:
        summary["unofficial_note"] = UNOFFICIAL_NOTE
    if "pytest_basetemp" in res:
        summary["pytest_basetemp"] = res["pytest_basetemp"]

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    status = "PASS" if all_ok else "FAIL"
    if not env_pinned:
        status += " [UNOFFICIAL: unpinned environment]"
    print(
        f"\n{status} tools/reproduce.py ({summary['mode']}): "
        f"steps={summary['steps_passed']}/{summary['steps_total']} "
        f"elapsed={total_s:.3f}s"
    )
    if not env_pinned and env_warning is not None:
        print(f"WARNING (env_pinned=false): {env_warning}")
        print(f"NOTE: {UNOFFICIAL_NOTE}")
    if summary["counts"]:
        print("Summary counts:", json.dumps(summary["counts"], ensure_ascii=False))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
