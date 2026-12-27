#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline audited runner for the standalone reproducibility package.

Executes ``reproduccion/ejecutar.py`` in an isolated Python subprocess
(``python -I -B``) with:
- Network access blocked via ``sys.addaudithook`` and proxy variables removed.
- Single-threaded BLAS/OpenMP (``OPENBLAS_NUM_THREADS=1``, ``OMP_NUM_THREADS=1``).
- Filesystem audit hook recording any ``open``, ``os.listdir``, ``os.scandir``,
  or ``subprocess.Popen`` targeting paths outside the package, inputs, output
  directory, or Python runtime/stdlib/site-packages.
- Explicit enforcement that ``reference/`` is never read during calculation.

Standard library only. No network.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import runpy
import shutil
import site
import subprocess
import sys
import sysconfig
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS_DIR = PACKAGE_ROOT / "inputs"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "output"
DEFAULT_BLOQUES = (
    "V1,V2,V3,V4,MAP,V5,V6,INFLUENCIA,GEOMETRIA,MONOTONIA,"
    "COMPARACION_TC,CAMPANA,FISICA,DOCUMENTAL,DIAGNOSTICO_TERMICO,"
    "P1_REAGREGACION,APLICADO"
)

NETWORK_EVENTS = {
    "socket.connect",
    "socket.bind",
    "socket.getaddrinfo",
    "socket.getnameinfo",
    "urllib.Request",
    "http.client.connect",
}


def _norm_path_key(p: Path) -> str:
    s = p.resolve(strict=False).as_posix()
    if s.startswith("//?/"):
        s = s[4:]
    return s.lower() if os.name == "nt" else s


def _is_under_any(path: Path, allowed_keys: Sequence[str]) -> bool:
    key = _norm_path_key(path)
    for root in allowed_keys:
        if key == root or key.startswith(root.rstrip("/") + "/"):
            return True
    return False


def _redact_external_path(path: Path, pkg_root: Path) -> str:
    p_res = path.resolve(strict=False)
    try:
        return p_res.relative_to(pkg_root.resolve(strict=False)).as_posix()
    except ValueError:
        pass
    p_posix = p_res.as_posix()
    if p_posix.startswith("//?/"):
        p_posix = p_posix[4:]
    home_posix = Path.home().resolve(strict=False).as_posix()
    if os.name == "nt":
        if p_posix.lower().startswith(home_posix.lower()):
            return "<USER_HOME>" + p_posix[len(home_posix):]
    else:
        if p_posix.startswith(home_posix):
            return "<USER_HOME>" + p_posix[len(home_posix):]
    return f"<EXTERNAL>/{p_res.parent.name}/{p_res.name}" if p_res.parent.name else f"<EXTERNAL>/{p_res.name}"


def _build_allowed_roots(pkg_root: Path, inputs_dir: Path, output_dir: Path) -> List[str]:
    candidates: List[Path] = [
        pkg_root,
        inputs_dir,
        output_dir,
        Path(sys.executable).resolve(strict=False).parent,
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(sys.exec_prefix),
        Path(sys.base_exec_prefix),
        Path(os.__file__).resolve(strict=False).parent,
    ]
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        val = sysconfig.get_paths().get(key)
        if val:
            candidates.append(Path(val))
    try:
        for sp in site.getsitepackages():
            candidates.append(Path(sp))
    except Exception:
        pass
    for entry in sys.path:
        if entry:
            p = Path(entry)
            low = entry.lower()
            if "site-packages" in low or "dist-packages" in low:
                candidates.append(p)

    seen: List[str] = []
    for c in candidates:
        k = _norm_path_key(c)
        if k and k not in seen:
            seen.append(k)
    return seen


def _resolve_raw_path(raw: Any, cwd: Path) -> Optional[Path]:
    if raw is None:
        return cwd
    if isinstance(raw, int):
        return None
    raw_s = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else os.fspath(raw)
    if not raw_s:
        return None
    p = Path(raw_s)
    if not p.is_absolute():
        p = cwd / p
    return p.resolve(strict=False)


def _package_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return "not_installed"


def _runner_main(
    pkg_root: Path,
    inputs_dir: Path,
    output_dir: Path,
    bloques: str,
    meta_out: Path,
) -> int:
    pkg_res = pkg_root.resolve()
    inputs_res = inputs_dir.resolve()
    output_res = output_dir.resolve()
    ref_res = (pkg_res / "reference").resolve()
    ejecutar_py = pkg_res / "reproduccion" / "ejecutar.py"
    if not ejecutar_py.is_file():
        print(f"ERROR: missing {ejecutar_py}", file=sys.stderr)
        return 2

    allowed_keys = _build_allowed_roots(pkg_res, inputs_res, output_res)
    forbidden_ref_key = [_norm_path_key(ref_res)]
    violations: List[Dict[str, Any]] = []
    hook_active = False
    in_hook = False

    def _record_violation(event: str, target_path: Optional[Path], detail: str) -> None:
        violations.append(
            {
                "event": event,
                "path": _redact_external_path(target_path, pkg_res) if target_path is not None else "",
                "detail": detail,
            }
        )

    def _check_path(event: str, resolved: Optional[Path], detail: str) -> None:
        if resolved is None:
            return
        if _is_under_any(resolved, forbidden_ref_key):
            _record_violation(event, resolved, f"forbidden read of reference/ ({detail})")
        elif not _is_under_any(resolved, allowed_keys):
            _record_violation(event, resolved, detail)

    def _audit_hook(event: str, args: Tuple[Any, ...]) -> None:
        nonlocal in_hook
        if not hook_active or in_hook:
            return
        in_hook = True
        try:
            cwd = Path.cwd()
            if event in NETWORK_EVENTS:
                _record_violation(event, None, "network access blocked")
                raise PermissionError(f"Network access disabled in offline run ({event})")

            if event == "open":
                raw = args[0] if len(args) > 0 else None
                mode = str(args[1]) if len(args) > 1 and args[1] is not None else ""
                _check_path("open", _resolve_raw_path(raw, cwd), f"mode={mode}")
            elif event in ("os.listdir", "os.scandir"):
                raw = args[0] if len(args) > 0 else None
                _check_path(event, _resolve_raw_path(raw, cwd), "directory listing outside package")
            elif event == "subprocess.Popen":
                exe = args[0] if len(args) > 0 else None
                cmd_args = args[1] if len(args) > 1 else None
                proc_cwd = args[2] if len(args) > 2 else None
                checked = False
                for candidate in (exe, proc_cwd):
                    if candidate is not None:
                        resolved = _resolve_raw_path(candidate, cwd)
                        if resolved is not None and not _is_under_any(resolved, allowed_keys):
                            _record_violation("subprocess.Popen", resolved, "external subprocess")
                            checked = True
                if not checked and isinstance(cmd_args, (list, tuple)) and cmd_args:
                    first = _resolve_raw_path(cmd_args[0], cwd)
                    if first is not None and not _is_under_any(first, allowed_keys):
                        _record_violation("subprocess.Popen", first, "external command")
                    elif not checked:
                        _record_violation("subprocess.Popen", None, "subprocess invoked during calculation")
        finally:
            in_hook = False

    os.environ["CEI_INPUTS_DIR"] = str(inputs_res)
    os.environ["CEI_OUTPUT_DIR"] = str(output_res)
    os.chdir(pkg_res)
    sys.argv = [
        str(ejecutar_py),
        "--bloques",
        bloques,
        "--inputs-dir",
        str(inputs_res),
        "--output-dir",
        str(output_res),
    ]
    sys.addaudithook(_audit_hook)

    rc = 0
    failure_trace = ""
    failure_type = ""
    failure_message = ""
    t0 = time.perf_counter()
    hook_active = True
    try:
        runpy.run_path(str(ejecutar_py), run_name="__main__")
        rc = 0
    except SystemExit as exc:
        code = exc.code
        if code is None:
            rc = 0
        elif isinstance(code, int):
            rc = code
        else:
            rc = 1
            failure_type = "SystemExit"
            failure_message = str(code)
            print(failure_message, file=sys.stderr)
    except Exception as exc:
        # Disable audit hook before traceback formatting (harness I/O, not calculation I/O).
        hook_active = False
        rc = 1
        failure_type = type(exc).__name__
        failure_message = str(exc)
        failure_trace = traceback.format_exc()
        print(failure_trace, file=sys.stderr)
    finally:
        hook_active = False
        elapsed_s = time.perf_counter() - t0

    meta = {
        "child_returncode": rc,
        "elapsed_s": round(elapsed_s, 6),
        "versions": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
        },
        "violations": violations,
        "failure": {
            "type": failure_type,
            "message": failure_message,
            "traceback": failure_trace,
        }
        if failure_type or failure_trace
        else None,
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rc


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run scientific reproduction blocks offline with filesystem and network auditing."
    )
    parser.add_argument(
        "--bloques",
        default=DEFAULT_BLOQUES,
        help="Comma-separated block list (default: all 17 canonical blocks).",
    )
    parser.add_argument(
        "--inputs-dir",
        type=Path,
        default=DEFAULT_INPUTS_DIR,
        help="Directory containing input files (default: <package>/inputs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where datos/ and verificacion/ are written (default: <package>/output).",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not clean existing datos/ and verificacion/ inside output-dir before running.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON file to write execution metadata, timing, and audit violations.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to invoke in isolated mode -I -B (default: sys.executable).",
    )
    parser.add_argument("--_runner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_pkg", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_inputs", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_output", default="", help=argparse.SUPPRESS)
    parser.add_argument("--_meta", default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args._runner:
        return _runner_main(
            Path(args._pkg),
            Path(args._inputs),
            Path(args._output),
            args.bloques,
            Path(args._meta),
        )

    inputs_dir = args.inputs_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not inputs_dir.is_dir():
        raise SystemExit(f"ERROR: inputs directory does not exist: {inputs_dir}")
    if not (PACKAGE_ROOT / "reproduccion" / "ejecutar.py").is_file():
        raise SystemExit(f"ERROR: missing reproduccion/ejecutar.py in {PACKAGE_ROOT}")

    if not args.keep_existing:
        for sub in ("datos", "verificacion"):
            target = output_dir / sub
            if target.exists():
                shutil.rmtree(target)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_out = output_dir / "_run_audit_meta.json"

    cmd = [
        args.python,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        "--_runner",
        "--_pkg",
        str(PACKAGE_ROOT),
        "--_inputs",
        str(inputs_dir),
        "--_output",
        str(output_dir),
        "--bloques",
        args.bloques,
        "--_meta",
        str(meta_out),
    ]

    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(proxy_var, None)

    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PACKAGE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    wall_s = time.perf_counter() - t0
    finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if meta_out.is_file():
        runner_meta = json.loads(meta_out.read_text(encoding="utf-8"))
        meta_out.unlink()
    else:
        runner_meta = {
            "child_returncode": proc.returncode,
            "elapsed_s": round(wall_s, 6),
            "versions": {"python": platform.python_version(), "numpy": "unknown", "scipy": "unknown"},
            "violations": [],
            "failure": {
                "type": "SubprocessFailure",
                "message": f"Child exited with code {proc.returncode} without metadata",
                "traceback": proc.stderr,
            },
        }

    violations = runner_meta.get("violations", [])
    passed = (
        proc.returncode == 0
        and runner_meta.get("child_returncode", proc.returncode) == 0
        and len(violations) == 0
    )

    report_doc = {
        "schema_version": "1.0",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "bloques": [b.strip().upper() for b in args.bloques.split(",") if b.strip()],
        "versions": runner_meta.get("versions", {}),
        "timing_s": {
            "wall_total_s": round(wall_s, 6),
            "ejecutar_s": runner_meta.get("elapsed_s"),
        },
        "child_returncode": proc.returncode,
        "violations_count": len(violations),
        "violations": violations,
        "failure": runner_meta.get("failure"),
        "passed": passed,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr)

    status = "PASS" if passed else "FAIL"
    print(
        f"{status} tools/run.py: rc={proc.returncode} violations={len(violations)} "
        f"elapsed={wall_s:.3f}s"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
