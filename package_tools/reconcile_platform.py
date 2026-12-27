#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-platform reconciliation tool for package outputs against v0.21 reference.

Produces a complete UTF-8 CSV listing every compared file (and every differing
field/column/JSON key) with its classification, tolerance family, max |Delta|,
max relative diff, and applied rule, using the package's own comparators
(``package/tools/compare_reference.py`` and ``compare_outputs.py``).

Usage (from dev repository root):
    python package_tools/reconcile_platform.py ^
        --actual scratch/work/ci_51827927851/linux-reports/out_full ^
        --reference package/reference ^
        --out docs/crossplatform/reconciliation_linux.csv

Standard library only (PyMuPDF optional for PDF render verification). No network.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEV_ROOT = Path(__file__).resolve().parents[1]
PKG_TOOLS_DIR = DEV_ROOT / "package" / "tools"
if str(PKG_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_TOOLS_DIR))

import compare_outputs as _cmp_out
import compare_reference as _cmp_ref


def _fmt_num(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "inf"
        if val == 0.0:
            return "0"
        return f"{val:.6e}"
    return str(val)


def _assert_discrepancy_row_consistency(
    file_summary: Dict[str, str],
    rows: List[Dict[str, str]],
) -> None:
    """Assert that summary discrepancia_real files match distinct files with discrepancia_real CSV rows."""
    summary_real_files = {
        rel for rel, cls in file_summary.items() if cls == "discrepancia_real"
    }
    csv_real_files = {
        r["file"] for r in rows if r.get("classification") == "discrepancia_real"
    }
    if summary_real_files != csv_real_files:
        missing_in_csv = sorted(summary_real_files - csv_real_files)
        extra_in_csv = sorted(csv_real_files - summary_real_files)
        raise AssertionError(
            f"Inconsistent discrepancia_real reporting between summary ({len(summary_real_files)} files) "
            f"and CSV rows ({len(csv_real_files)} distinct files): "
            f"missing_in_csv={missing_in_csv}, extra_in_csv={extra_in_csv}"
        )


def reconcile_platform(
    actual_dir: Path,
    ref_dir: Path,
    tolerances_path: Optional[Path] = None,
    known_discrepancies_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if not actual_dir.is_dir():
        raise SystemExit(f"ERROR: --actual directory not found: {actual_dir}")
    if not ref_dir.is_dir():
        raise SystemExit(f"ERROR: --reference directory not found: {ref_dir}")

    tol_path = tolerances_path if tolerances_path is not None else (PKG_TOOLS_DIR / "tolerances.json")
    tol_cfg = _cmp_ref.load_tolerances(tol_path)
    kpd_path = (
        known_discrepancies_path
        if known_discrepancies_path is not None
        else (PKG_TOOLS_DIR / "known_platform_discrepancies.json")
    )
    known_disc = _cmp_ref.load_known_discrepancies(kpd_path)
    fig_cfg = tol_cfg.get("figures", {})

    rows: List[Dict[str, str]] = []
    file_summary: Dict[str, str] = {}
    file_documented: Dict[str, bool] = {}
    documented_cells: List[Dict[str, Any]] = []
    sibling_status_cache: Dict[str, tuple[str, bool]] = {}
    strict_equiv_count = 0
    resumen_diff_blocks = 0

    # 1. datos/
    actual_datos = actual_dir / "datos"
    ref_datos = ref_dir / "datos"
    if actual_datos.is_dir() and ref_datos.is_dir():
        actual_files = sorted(
            p.relative_to(actual_dir).as_posix()
            for p in actual_datos.rglob("*")
            if p.is_file()
        )
        for rel in actual_files:
            p_act = actual_dir / rel
            p_ref = ref_dir / rel

            if not p_ref.is_file():
                file_summary[rel] = "discrepancia_real"
                rows.append(
                    {
                        "file": rel,
                        "field": "*",
                        "classification": "discrepancia_real",
                        "family": "exacta",
                        "max_abs": "",
                        "max_rel": "",
                        "rule": "missing_reference",
                        "n_diff": "1",
                        "detail": "Extra file not present in reference/datos/.",
                    }
                )
                continue

            if rel == _cmp_ref.PROC_DENSIDAD_REL:
                pdiffs = _cmp_ref._compare_procedencia_densidad(p_act, p_ref)
                has_real = any(d["classification"] == "discrepancia_real" for d in pdiffs)
                file_summary[rel] = "discrepancia_real" if has_real else "administrativo"
                for d in pdiffs:
                    rows.append(
                        {
                            "file": rel,
                            "field": d.get("field", "*"),
                            "classification": d["classification"],
                            "family": "administrativo" if d["classification"] != "discrepancia_real" else "exacta",
                            "max_abs": "",
                            "max_rel": "",
                            "rule": "procedencia_densidad_field_rule",
                            "n_diff": "1",
                            "detail": d["detail"],
                        }
                    )
                continue

            if rel == _cmp_ref.RESUMEN_REL:
                j_act = json.loads(p_act.read_text(encoding="utf-8"))
                j_ref = json.loads(p_ref.read_text(encoding="utf-8"))
                act_res = j_act.get("resumen", {})
                ref_res = j_ref.get("resumen", {})
                any_real = False
                any_undoc_real = False
                any_doc_real = False
                any_num = False
                for blk in sorted(act_res.keys()):
                    if blk not in ref_res:
                        any_real = True
                        any_undoc_real = True
                        resumen_diff_blocks += 1
                        rows.append(
                            {
                                "file": rel,
                                "field": f"resumen.{blk}",
                                "classification": "discrepancia_real",
                                "documentada": "false",
                                "family": "exacta",
                                "max_abs": "",
                                "max_rel": "",
                                "rule": "extra_block",
                                "n_diff": "1",
                                "detail": f"Extra block '{blk}' not in reference resumen_ejecucion.json.",
                            }
                        )
                    elif act_res[blk] == ref_res[blk]:
                        continue
                    else:
                        resumen_diff_blocks += 1
                        fstats: Dict[Any, Dict[str, Any]] = {}
                        bdiscs: List[Dict[str, Any]] = []
                        bdoc_discs: List[Dict[str, Any]] = []
                        bfams: set[str] = set()
                        _cmp_ref._compare_json_values(
                            rel, f"resumen.{blk}", act_res[blk], ref_res[blk], tol_cfg,
                            fstats, bdiscs, bfams,
                            actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
                            sibling_status_cache=sibling_status_cache,
                            documented_discrepancies=bdoc_discs,
                        )
                        b_max_abs = max((s["max_abs"] for s in fstats.values() if math.isfinite(s["max_abs"])), default=0.0)
                        b_max_rel = max((s["max_rel"] for s in fstats.values() if math.isfinite(s["max_rel"])), default=0.0)
                        if bdiscs:
                            any_real = True
                            bundoc = [d for d in bdiscs if d.get("documentada") is not True]
                            if bundoc:
                                any_undoc_real = True
                            if bdoc_discs:
                                any_doc_real = True
                                documented_cells.extend(bdoc_discs)
                            emitted_real_fields: set[str] = set()
                            if fstats:
                                for fd in fstats.values():
                                    fd_cls = "equivalencia_numerica" if fd.get("passed", True) else "discrepancia_real"
                                    fd_field = str(fd.get("field", f"resumen.{blk}"))
                                    fd_doc = ""
                                    if fd_cls == "discrepancia_real":
                                        fd_doc = "true" if fd.get("documentada") is True else "false"
                                        emitted_real_fields.add(fd_field)
                                    rows.append(
                                        {
                                            "file": rel,
                                            "field": fd_field,
                                            "classification": fd_cls,
                                            "documentada": fd_doc,
                                            "family": str(fd.get("family", "exacta")),
                                            "max_abs": _fmt_num(fd.get("max_abs")),
                                            "max_rel": _fmt_num(fd.get("max_rel")),
                                            "rule": str(fd.get("rule", "")),
                                            "n_diff": str(fd.get("n_diff", 1)),
                                            "detail": str(fd.get("detail") or fd.get("note") or bdiscs[0]["detail"]),
                                        }
                                    )
                            for bd in bdiscs:
                                bd_field = str(bd.get("field", f"resumen.{blk}"))
                                if bd_field in emitted_real_fields:
                                    continue
                                emitted_real_fields.add(bd_field)
                                rows.append(
                                    {
                                        "file": rel,
                                        "field": bd_field,
                                        "classification": "discrepancia_real",
                                        "documentada": "true" if bd.get("documentada") is True else "false",
                                        "family": str(bd.get("family") or ",".join(sorted(bfams)) or "exacta"),
                                        "max_abs": _fmt_num(bd.get("abs_diff", b_max_abs)),
                                        "max_rel": _fmt_num(bd.get("rel_diff", b_max_rel)),
                                        "rule": str(bd.get("rule", "discrepancia_real")),
                                        "n_diff": "1",
                                        "detail": str(bd.get("detail", "JSON block discrepancy.")),
                                    }
                                )
                        else:
                            any_num = True
                            for fd in fstats.values():
                                rows.append(
                                    {
                                        "file": rel,
                                        "field": str(fd.get("field", f"resumen.{blk}")),
                                        "classification": "equivalencia_numerica",
                                        "documentada": "",
                                        "family": str(fd.get("family", "exponentes_y_parametros")),
                                        "max_abs": _fmt_num(fd.get("max_abs")),
                                        "max_rel": _fmt_num(fd.get("max_rel")),
                                        "rule": str(fd.get("rule", "tolerances.json")),
                                        "n_diff": str(fd.get("n_diff", 1)),
                                        "detail": str(fd.get("note") or f"Block '{blk}' key numerically equivalent."),
                                    }
                                )
                if any_real:
                    file_summary[rel] = "discrepancia_real"
                    if any_doc_real and not any_undoc_real:
                        file_documented[rel] = True
                elif any_num:
                    file_summary[rel] = "equivalencia_numerica"
                elif p_act.read_bytes() == p_ref.read_bytes():
                    file_summary[rel] = "identidad_binaria"
                    rows.append(
                        {
                            "file": rel,
                            "field": "*",
                            "classification": "identidad_binaria",
                            "family": "exacta",
                            "max_abs": "0",
                            "max_rel": "0",
                            "rule": "sha256_exact",
                            "n_diff": "0",
                            "detail": "Byte-for-byte identical.",
                        }
                    )
                else:
                    file_summary[rel] = "igualdad_normalizada"
                    rows.append(
                        {
                            "file": rel,
                            "field": "*",
                            "classification": "igualdad_normalizada",
                            "family": "exacta",
                            "max_abs": "0",
                            "max_rel": "0",
                            "rule": "eol_crlf_lf",
                            "n_diff": "0",
                            "detail": "Identical parsed blocks (EOL/formatting only).",
                        }
                    )
                continue

            res = _cmp_ref.compare_data_file(
                rel, p_act, p_ref, tol_cfg, known_disc=known_disc,
                actual_dir=actual_dir, ref_dir=ref_dir,
                sibling_status_cache=sibling_status_cache,
            )
            cls = res["classification"]
            file_summary[rel] = cls
            sibling_status_cache[rel] = (cls, bool(res.get("documentada") is True))
            if cls == "discrepancia_real" and res.get("documentada") is True:
                file_documented[rel] = True
                documented_cells.extend(res.get("documented_discrepancies", []))
            if cls != "identidad_binaria":
                strict_equiv_count += 1
            fdiffs = res.get("field_diffs", [])
            emitted_real_for_file = False
            if fdiffs:
                for fd in fdiffs:
                    fd_cls = "equivalencia_numerica" if fd.get("passed", True) else "discrepancia_real"
                    fd_doc = ""
                    if fd_cls == "discrepancia_real":
                        fd_doc = "true" if fd.get("documentada") is True else "false"
                        emitted_real_for_file = True
                    rows.append(
                        {
                            "file": rel,
                            "field": str(fd.get("field", "*")),
                            "classification": fd_cls,
                            "documentada": fd_doc,
                            "family": str(fd.get("family", res.get("family", ""))),
                            "max_abs": _fmt_num(fd.get("max_abs")),
                            "max_rel": _fmt_num(fd.get("max_rel")),
                            "rule": str(fd.get("rule", "")),
                            "n_diff": str(fd.get("n_diff", 1)),
                            "detail": str(fd.get("detail") or fd.get("note") or res["detail"]),
                        }
                    )
                if cls == "discrepancia_real" and not emitted_real_for_file:
                    res_discs = res.get("discrepancies") or []
                    if res_discs:
                        for rd in res_discs:
                            rows.append(
                                {
                                    "file": rel,
                                    "field": str(rd.get("field", "*")),
                                    "classification": "discrepancia_real",
                                    "documentada": "true" if rd.get("documentada") is True else "false",
                                    "family": str(rd.get("family", res.get("family", "exacta"))),
                                    "max_abs": _fmt_num(rd.get("abs_diff")),
                                    "max_rel": _fmt_num(rd.get("rel_diff")),
                                    "rule": str(rd.get("rule", res.get("rule", "discrepancia_real"))),
                                    "n_diff": "1",
                                    "detail": str(rd.get("detail") or res["detail"]),
                                }
                            )
                    else:
                        rows.append(
                            {
                                "file": rel,
                                "field": "*",
                                "classification": "discrepancia_real",
                                "documentada": "true" if res.get("documentada") is True else "false",
                                "family": str(res.get("family", "exacta")),
                                "max_abs": _fmt_num(res.get("max_abs")),
                                "max_rel": _fmt_num(res.get("max_rel")),
                                "rule": str(res.get("rule", "discrepancia_real")),
                                "n_diff": "1",
                                "detail": res["detail"],
                            }
                        )
            else:
                doc_s = ""
                if cls == "discrepancia_real":
                    doc_s = "true" if res.get("documentada") is True else "false"
                rows.append(
                    {
                        "file": rel,
                        "field": "*",
                        "classification": cls,
                        "documentada": doc_s,
                        "family": str(res.get("family", "")),
                        "max_abs": _fmt_num(res.get("max_abs")),
                        "max_rel": _fmt_num(res.get("max_rel")),
                        "rule": str(res.get("rule", "")),
                        "n_diff": "0" if cls in ("identidad_binaria", "igualdad_normalizada") else "1",
                        "detail": res["detail"],
                    }
                )

    # 2. verificacion/procedencia.json (if present)
    p_vp_act = actual_dir / _cmp_ref.PROC_VERIF_REL
    p_vp_ref = ref_dir / _cmp_ref.PROC_VERIF_REL
    if p_vp_act.is_file() and p_vp_ref.is_file():
        vdiffs = _cmp_ref._compare_verif_procedencia(p_vp_act, p_vp_ref)
        has_real = any(d["classification"] == "discrepancia_real" for d in vdiffs)
        file_summary[_cmp_ref.PROC_VERIF_REL] = "discrepancia_real" if has_real else "administrativo"
        for d in vdiffs:
            rows.append(
                {
                    "file": _cmp_ref.PROC_VERIF_REL,
                    "field": d.get("field", "*"),
                    "classification": d["classification"],
                    "family": "administrativo" if d["classification"] != "discrepancia_real" else "exacta",
                    "max_abs": "",
                    "max_rel": "",
                    "rule": "verif_procedencia_field_rule",
                    "n_diff": "1",
                    "detail": d["detail"],
                }
            )

    # 3. tablas/, figuras/, figuras_suplementarias/ (whichever exist under actual_dir)
    for sub in ("tablas", "figuras", "figuras_suplementarias"):
        asub = actual_dir / sub
        if not asub.is_dir():
            continue
        for p_act in sorted(asub.rglob("*")):
            if not p_act.is_file():
                continue
            rel = p_act.relative_to(actual_dir).as_posix()
            p_ref = ref_dir / rel
            if not p_ref.is_file():
                file_summary[rel] = "discrepancia_real"
                rows.append(
                    {
                        "file": rel,
                        "field": "*",
                        "classification": "discrepancia_real",
                        "family": "exacta",
                        "max_abs": "",
                        "max_rel": "",
                        "rule": "missing_reference",
                        "n_diff": "1",
                        "detail": f"Extra file not present in reference/{sub}/.",
                    }
                )
                continue

            act_b = p_act.read_bytes()
            ref_b = p_ref.read_bytes()
            ext = p_act.suffix.lower()
            if ext == ".png":
                r = _cmp_out.compare_png(rel, act_b, ref_b, "numeric", fig_cfg)
            elif ext == ".pdf":
                r = _cmp_out.compare_pdf(rel, act_b, ref_b, "numeric", fig_cfg)
            else:
                r = _cmp_out.compare_table(rel, act_b, ref_b, "numeric", tol_cfg)

            cls = r["classification"]
            file_summary[rel] = cls
            rows.append(
                {
                    "file": rel,
                    "field": "*",
                    "classification": cls,
                    "family": str(r.get("family", "")),
                    "max_abs": _fmt_num(r.get("max_abs", r.get("max_channel_diff"))),
                    "max_rel": _fmt_num(r.get("max_rel", r.get("diff_pixel_fraction", r.get("max_diff_pixel_fraction")))),
                    "rule": "compare_outputs:numeric",
                    "n_diff": str(r.get("different_pixels", 0 if cls in ("identidad_binaria", "igualdad_normalizada") else 1)),
                    "detail": r["detail"],
                }
            )

    counts_by_file_class: Dict[str, int] = {}
    for cls in file_summary.values():
        counts_by_file_class[cls] = counts_by_file_class.get(cls, 0) + 1

    n_real = counts_by_file_class.get("discrepancia_real", 0)
    n_doc_files = sum(
        1 for rel, cls in file_summary.items()
        if cls == "discrepancia_real" and file_documented.get(rel) is True
    )
    n_undoc_files = n_real - n_doc_files
    n_unverif = counts_by_file_class.get("no_verificado_render", 0)
    passed = (n_undoc_files == 0 and n_unverif == 0 and len(file_summary) > 0)
    if not passed:
        overall_status = "FAIL"
    elif n_doc_files > 0:
        overall_status = "PASS_CON_DISCREPANCIAS_DOCUMENTADAS"
    else:
        overall_status = "PASS"

    for r in rows:
        if "documentada" not in r:
            r["documentada"] = "false" if r.get("classification") == "discrepancia_real" else ""

    _assert_discrepancy_row_consistency(file_summary, rows)

    return {
        "status": overall_status,
        "actual_dir": str(actual_dir),
        "reference_dir": str(ref_dir),
        "tolerances_file": str(tol_path),
        "known_discrepancies_file": str(kpd_path),
        "total_files": len(file_summary),
        "total_rows": len(rows),
        "counts_by_file_class": dict(sorted(counts_by_file_class.items())),
        "discrepancia_real_files": sorted(
            rel for rel, cls in file_summary.items() if cls == "discrepancia_real"
        ),
        "discrepancia_real_documentada_files": n_doc_files,
        "discrepancia_real_no_documentada_files": n_undoc_files,
        "documented_discrepancies": documented_cells,
        "strict_non_identical_datos_files": strict_equiv_count,
        "resumen_differing_blocks": resumen_diff_blocks,
        "strict_compare_reference_entries_equivalent": strict_equiv_count + resumen_diff_blocks,
        "passed": passed,
        "rows": rows,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconcile platform outputs against v0.21 reference and write per-file/per-field CSV."
    )
    parser.add_argument("--actual", type=Path, required=True, help="Platform output directory.")
    parser.add_argument("--reference", type=Path, required=True, help="Archived v0.21 reference directory.")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path.")
    parser.add_argument("--tolerances", type=Path, default=None, help="Optional tolerances.json override.")
    parser.add_argument("--known-discrepancies", type=Path, default=None, help="Optional known_platform_discrepancies.json override.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional summary JSON output path.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    res = reconcile_platform(
        args.actual.resolve(),
        args.reference.resolve(),
        tolerances_path=args.tolerances.resolve() if args.tolerances is not None else None,
        known_discrepancies_path=(
            args.known_discrepancies.resolve() if args.known_discrepancies is not None else None
        ),
    )

    out_csv = args.out if args.out.is_absolute() else (Path.cwd() / args.out).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "field",
        "classification",
        "documentada",
        "family",
        "max_abs",
        "max_rel",
        "rule",
        "n_diff",
        "detail",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in res["rows"]:
            w.writerow(row)

    if args.summary_json is not None:
        sjson = args.summary_json if args.summary_json.is_absolute() else (Path.cwd() / args.summary_json).resolve()
        sjson.parent.mkdir(parents=True, exist_ok=True)
        summary_out = {k: v for k, v in res.items() if k != "rows"}
        sjson.write_text(json.dumps(summary_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = res["status"]
    print(
        f"{status} reconcile_platform: total_files={res['total_files']} "
        f"total_csv_rows={res['total_rows']} "
        f"strict_non_identical_datos={res['strict_non_identical_datos_files']} "
        f"resumen_diff_blocks={res['resumen_differing_blocks']} "
        f"(strict_entries={res['strict_compare_reference_entries_equivalent']}) "
        f"counts={res['counts_by_file_class']} "
        f"doc_files={res['discrepancia_real_documentada_files']} "
        f"undoc_files={res['discrepancia_real_no_documentada_files']}"
    )
    if not res["passed"]:
        for row in res["rows"]:
            if row["classification"] in ("discrepancia_real", "no_verificado_render") and row.get("documentada") != "true":
                print(f"  [{row['classification']}] {row['file']}:{row['field']} -- {row['detail']}")
    doc_cells = res.get("documented_discrepancies", [])
    if doc_cells:
        print("--- Discrepancias reales documentadas (known_platform_discrepancies.json) ---")
        for dc in doc_cells:
            rkey_s = ",".join(f"{k}={v}" for k, v in dc.get("row_key", {}).items())
            col_or_field = dc.get("column", dc.get("field", "*"))
            print(
                f"  [discrepancia_real, documentada=true, id={dc.get('discrepancy_id', '')}] "
                f"{dc['file']}:{col_or_field} ({rkey_s}): actual={dc['actual']!r} vs ref={dc['ref']!r}"
            )
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
