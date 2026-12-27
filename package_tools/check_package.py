#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integrity, privacy, and hygiene checker for a built standalone package.

Reuses the pattern rules of ``selection/check_selection.py`` adapted to the
standalone package layout (``MANIFEST.sha256``):
1. Verifies exact SHA-256 of every file listed in ``MANIFEST.sha256``, and
   detects missing files, extra files, symlinks, or path escapes.
2. Enforces ZERO private local paths (Windows drive paths, ``/Users/``,
   ``/home/``, ``cei-venv314``, ``codex-runtimes``), ZERO email addresses
   (redacted without printing literal values), and ZERO third-party PDFs
   across the **entire** package.
3. Enforces ZERO legacy private-repo references (``sources/``, ``_quarantine``,
   ``proposals``, ``candidate_es_*``, ``coordination/``) across all active
   package files (``reproduccion/``, ``inputs/``, ``tools/``, top-level docs
   and licenses, ``MANIFEST.sha256``).
4. Separately audits and reports (without hiding) any legacy references
   contained solely inside the archived v0.21 reference provenance snapshots
   (``reference/datos/monotonia/procedencia_densidad.json``,
   ``reference/verificacion/procedencia.json``) and the patch diff log
   (``PATCHES.md``).

Standard library only. No network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RE_PRIVATE_WIN_PATH = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/)(?:Users|Research|Program Files|Windows|Temp|tmp|home)[^\s\"'`<>|]*",
    re.IGNORECASE,
)
RE_PRIVATE_POSIX_PATH = re.compile(
    r"(?<![A-Za-z0-9_])/(?:Users|home)/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|]*)?"
)
RE_PRIVATE_TOKENS = re.compile(r"(?:codex-runtimes|cei-venv314)", re.IGNORECASE)
RE_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)

LEGACY_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("legacy_ref_sources", re.compile(r"(?<![A-Za-z0-9_])sources[/\\]", re.IGNORECASE)),
    ("legacy_ref_quarantine", re.compile(r"_quarantine", re.IGNORECASE)),
    ("legacy_ref_proposals", re.compile(r"(?<![A-Za-z0-9_])proposals(?:[/\\]|$|\b)", re.IGNORECASE)),
    ("legacy_ref_candidate_es", re.compile(r"candidate_es_[A-Za-z0-9._-]*", re.IGNORECASE)),
    ("legacy_ref_coordination", re.compile(r"(?<![A-Za-z0-9_])coordination[/\\]", re.IGNORECASE)),
]

BINARY_EXTENSIONS = {".gz", ".png", ".jpg", ".jpeg", ".zip", ".pyc", ".pyd", ".exe", ".dll", ".pdf"}

# Own regenerated/archived figure PDFs allowed in the standalone package.
# Any other PDF (manuscript, supplement, or third-party papers) is strictly forbidden.
RE_ALLOWED_OWN_FIGURE_PDF = re.compile(
    r"^reference/(?:figuras/figura_[1-6]|figuras_suplementarias/figura_S[1-5])\.pdf$"
)

ARCHIVED_LEGACY_ALLOWLIST = {
    "PATCHES.md",
    "reference/datos/monotonia/procedencia_densidad.json",
    "reference/verificacion/procedencia.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_pdf_file(path: Path) -> bool:
    if path.suffix.lower() == ".pdf":
        return True
    try:
        with path.open("rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def _add(target: List[Dict[str, Any]], category: str, rel_path: str, line: Optional[int], detail: str) -> None:
    target.append({"category": category, "path": rel_path, "line": line, "detail": detail})


def _scan_text(
    path: Path,
    rel_path: str,
    findings: List[Dict[str, Any]],
    archived_notes: List[Dict[str, Any]],
) -> None:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return
    try:
        raw = path.read_bytes()
    except OSError as exc:
        _add(findings, "read_error", rel_path, None, str(exc))
        return
    if b"\x00" in raw[:8192]:
        return
    text = raw.decode("utf-8", errors="replace")
    is_archived_allow = rel_path in ARCHIVED_LEGACY_ALLOWLIST

    for lineno, line in enumerate(text.splitlines(), 1):
        if (
            RE_PRIVATE_WIN_PATH.search(line)
            or RE_PRIVATE_POSIX_PATH.search(line)
            or RE_PRIVATE_TOKENS.search(line)
        ):
            _add(findings, "private_path", rel_path, lineno, "private or local runtime path detected [REDACTED]")
        if RE_EMAIL.search(line):
            _add(findings, "email", rel_path, lineno, "email address detected [REDACTED]")
        for category, pattern in LEGACY_PATTERNS:
            if pattern.search(line):
                if is_archived_allow:
                    _add(archived_notes, category, rel_path, lineno, f"archived v0.21 audit reference ({category})")
                else:
                    _add(findings, category, rel_path, lineno, f"forbidden legacy reference ({category})")


def parse_manifest_sha256(manifest_path: Path) -> Dict[str, str]:
    expected: Dict[str, str] = {}
    for idx, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise SystemExit(f"ERROR: invalid line {idx} in {manifest_path}: {line!r}")
        expected[parts[1]] = parts[0].lower()
    return expected


def check_package(dest: Path) -> Dict[str, Any]:
    if not dest.is_dir():
        raise SystemExit(f"ERROR: package directory not found: {dest}")
    manifest_path = dest / "MANIFEST.sha256"
    if not manifest_path.is_file():
        raise SystemExit(f"ERROR: MANIFEST.sha256 not found in {dest}")

    dest_res = dest.resolve()
    expected = parse_manifest_sha256(manifest_path)
    findings: List[Dict[str, Any]] = []
    archived_notes: List[Dict[str, Any]] = []

    # 1. Verify all files declared in MANIFEST.sha256
    for rel, exp_sha in sorted(expected.items()):
        target = dest_res / rel
        if target.is_symlink():
            _add(findings, "symlink", rel, None, "symlink not allowed")
            continue
        if not target.is_file():
            _add(findings, "missing_file", rel, None, "file missing from package")
            continue
        if not target.resolve().is_relative_to(dest_res):
            _add(findings, "path_escape", rel, None, "file resolves outside package")
            continue
        act_sha = sha256_file(target)
        if act_sha != exp_sha:
            _add(
                findings,
                "hash_mismatch",
                rel,
                None,
                f"expected={exp_sha[:12]}... actual={act_sha[:12]}...",
            )

    # 2. Walk entire tree for extra files, symlinks, PDFs, private paths, emails, legacy refs
    scanned = 0
    for p in sorted(dest_res.rglob("*")):
        rel = p.relative_to(dest_res).as_posix()
        if p.is_symlink():
            _add(findings, "symlink", rel, None, "symlink detected in package")
            continue
        if p.is_file():
            scanned += 1
            if rel != "MANIFEST.sha256" and rel not in expected:
                _add(findings, "extra_file", rel, None, "file not declared in MANIFEST.sha256")
            if is_pdf_file(p):
                if not RE_ALLOWED_OWN_FIGURE_PDF.match(rel):
                    _add(findings, "third_party_pdf", rel, None, "Disallowed PDF file present in package")
            for category, pattern in LEGACY_PATTERNS:
                if pattern.search(rel):
                    _add(findings, category, rel, None, f"path contains forbidden legacy token ({category})")
            _scan_text(p, rel, findings, archived_notes)

    counts: Dict[str, int] = {}
    for f in findings:
        counts[f["category"]] = counts.get(f["category"], 0) + 1

    archived_counts: Dict[str, int] = {}
    for n in archived_notes:
        archived_counts[n["category"]] = archived_counts.get(n["category"], 0) + 1

    return {
        "schema_version": "1.0",
        "package_name": dest_res.name,
        "expected_files": len(expected),
        "scanned_files": scanned,
        "passed": len(findings) == 0,
        "total_findings": len(findings),
        "counts_by_category": dict(sorted(counts.items())),
        "findings": findings,
        "archived_v021_audit_notes_count": len(archived_notes),
        "archived_v021_audit_notes_by_category": dict(sorted(archived_counts.items())),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify MANIFEST.sha256 integrity and privacy/hygiene of a built package."
    )
    parser.add_argument("destino", type=Path, help="Built package directory to check.")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report output path.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    dest = args.destino if args.destino.is_absolute() else (Path.cwd() / args.destino).resolve()
    report = check_package(dest)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if report["passed"]:
        print(
            f"PASS check_package: {report['expected_files']} files verified, 0 findings "
            f"(archived_v021_audit_notes={report['archived_v021_audit_notes_count']})."
        )
        return 0

    print(
        f"FAIL check_package: {report['total_findings']} findings across "
        f"{report['scanned_files']} scanned files."
    )
    for cat, cnt in report["counts_by_category"].items():
        print(f"  - {cat}: {cnt}")
    for f in report["findings"][:30]:
        loc = f"{f['path']}:{f['line']}" if f["line"] is not None else f["path"]
        print(f"    [{f['category']}] {loc} -- {f['detail']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
