#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare regenerated figures and tables against archived v0.21 references.

Supports two explicit equivalence modes via ``--equivalence {strict,numeric}``:
- ``strict`` (default on Windows, ``sys.platform == "win32"``):
  - Tables: ``identidad_binaria`` or ``igualdad_normalizada`` (CRLF->LF only) pass.
  - PNG: ``identidad_binaria`` or ``igualdad_normalizada`` (0 differing pixels) pass.
  - PDF: ``identidad_binaria`` or ``igualdad_normalizada`` (declared date/ID/producer
    metadata stripped, optional xref offset shift only) pass.
  - ``equivalencia_numerica`` and ``discrepancia_real`` FAIL in ``strict`` mode.
- ``numeric`` (default on Linux/macOS):
  - Passes ``identidad_binaria``, ``igualdad_normalizada``, and
    ``equivalencia_numerica`` governed by ``tolerances.json``:
    - Auditable table CSVs (``tablas/*.csv``): family tolerances from
      ``tolerances.json`` (integers remain ``exacta``).
    - Printed tables (``tablas/*.md``, ``tablas/*.tex``): exact printed tokens,
      except explicitly declared machine-noise-floor bounds (e.g. Control S0
      footnote in ``table_S22.md``), reported separately.
    - PNG figures: identical dimensions/color mode, ``max_channel_diff <= tol``
      and ``diff_pixel_fraction <= tol`` from ``tolerances.json``.
    - PDF figures: rasterized per page via ``render_pdf_compare.py`` (PyMuPDF)
      at fixed DPI using the same PNG pixel thresholds. If PyMuPDF is not
      installed, classified as ``no_verificado_render`` (FAIL).
  - ``discrepancia_real`` and ``no_verificado_render`` always FAIL.

Standard library only (PyMuPDF optional for PDF render verification). No network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import compare_reference as _cmp_ref
import render_pdf_compare as _pdf_cmp

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

PACKAGE_ROOT = _TOOLS_DIR.parent
DEFAULT_ACTUAL_DIR = PACKAGE_ROOT / "output"
DEFAULT_REF_DIR = PACKAGE_ROOT / "reference"
DEFAULT_TOLERANCES_PATH = _TOOLS_DIR / "tolerances.json"

TABLE_EOL_NORMALIZATION = "CRLF->LF"

PDF_STRIPPED_METADATA_FIELDS = (
    "/CreationDate",
    "/ModDate",
    "/Producer",
    "/Creator",
    "/ID",
)
PDF_METADATA_PATTERNS: Tuple[Tuple[str, re.Pattern[bytes], bytes], ...] = (
    ("/CreationDate", re.compile(rb"/CreationDate\s*\((?:\\.|[^\\)])*\)"), b"/CreationDate ()"),
    ("/ModDate", re.compile(rb"/ModDate\s*\((?:\\.|[^\\)])*\)"), b"/ModDate ()"),
    ("/Producer", re.compile(rb"/Producer\s*\((?:\\.|[^\\)])*\)"), b"/Producer ()"),
    ("/Creator", re.compile(rb"/Creator\s*\((?:\\.|[^\\)])*\)"), b"/Creator ()"),
    (
        "/ID",
        re.compile(rb"/ID\s*\[\s*<[0-9A-Fa-f]+>\s*<[0-9A-Fa-f]+>\s*\]"),
        b"/ID [<> <>]",
    ),
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_COLOR_CHANNELS = {
    0: 1,
    2: 3,
    3: 1,
    4: 2,
    6: 4,
}

SUBDIRS_BY_SCOPE = {
    "all": ("figuras", "figuras_suplementarias", "tablas"),
    "figuras": ("figuras",),
    "figuras_suplementarias": ("figuras_suplementarias",),
    "tablas": ("tablas",),
}


def default_equivalence_mode() -> str:
    return "strict" if sys.platform == "win32" else "numeric"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Pure-stdlib PNG decoder (zlib + struct, no Pillow)
# ---------------------------------------------------------------------------

def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_stdlib(data: bytes) -> Dict[str, Any]:
    """Decode an 8-bit non-interlaced PNG into raw unfiltered scanline bytes."""
    if len(data) < 8 or data[:8] != PNG_SIGNATURE:
        raise ValueError("Invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = compression = filter_method = interlace = -1
    idat_parts: List[bytes] = []
    plte_bytes: Optional[bytes] = None
    ihdr_seen = False

    while pos + 8 <= len(data):
        length, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {chunk_type!r}")
        chunk_data = data[pos : pos + length]
        pos += length + 4  # skip CRC

        if chunk_type == b"IHDR":
            if length != 13:
                raise ValueError(f"Invalid IHDR length: {length}")
            width, height, bit_depth, color_type, compression, filter_method, interlace = (
                struct.unpack(">IIBBBBB", chunk_data)
            )
            ihdr_seen = True
        elif chunk_type == b"PLTE":
            plte_bytes = chunk_data
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if not ihdr_seen:
        raise ValueError("Missing IHDR chunk")
    if compression != 0 or filter_method != 0:
        raise ValueError(f"Unsupported PNG compression/filter ({compression}, {filter_method})")
    if interlace != 0:
        raise ValueError(f"Interlaced PNG (interlace={interlace}) is not supported")
    if bit_depth != 8:
        raise ValueError(f"Unsupported PNG bit_depth={bit_depth} (expected 8)")
    if color_type not in PNG_COLOR_CHANNELS:
        raise ValueError(f"Unsupported PNG color_type={color_type}")

    channels = PNG_COLOR_CHANNELS[color_type]
    bpp = channels
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    expected_len = height * (stride + 1)
    if len(raw) != expected_len:
        raise ValueError(
            f"Unexpected decompressed PNG size: got {len(raw)}, expected {expected_len}"
        )

    pixels = bytearray(height * stride)
    prev_row = bytes(stride)
    raw_pos = 0

    for y in range(height):
        filt = raw[raw_pos]
        raw_pos += 1
        scan = raw[raw_pos : raw_pos + stride]
        raw_pos += stride
        row = bytearray(stride)

        if filt == 0:
            row[:] = scan
        elif filt == 1:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (scan[i] + left) & 0xFF
        elif filt == 2:
            for i in range(stride):
                row[i] = (scan[i] + prev_row[i]) & 0xFF
        elif filt == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                row[i] = (scan[i] + ((left + up) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                row[i] = (scan[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unknown PNG filter type {filt} at scanline {y}")

        row_start = y * stride
        pixels[row_start : row_start + stride] = row
        prev_row = bytes(row)

    return {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "channels": channels,
        "plte": plte_bytes,
        "pixels": bytes(pixels),
    }


def _diff_pixel_buffers(
    p_act: bytes,
    p_ref: bytes,
    width: int,
    height: int,
    channels: int,
) -> Tuple[int, int]:
    if p_act == p_ref:
        return 0, 0
    if _np is not None:
        arr_a = _np.frombuffer(p_act, dtype=_np.uint8).reshape((height, width, channels))
        arr_r = _np.frombuffer(p_ref, dtype=_np.uint8).reshape((height, width, channels))
        diff = _np.abs(arr_a.astype(_np.int16) - arr_r.astype(_np.int16))
        return int(_np.any(diff > 0, axis=2).sum()), int(diff.max())

    diff_pixels = 0
    max_diff = 0
    for idx in range(0, len(p_act), channels):
        pix_diff = False
        for c in range(channels):
            d = abs(p_act[idx + c] - p_ref[idx + c])
            if d:
                pix_diff = True
                if d > max_diff:
                    max_diff = d
        if pix_diff:
            diff_pixels += 1
    return diff_pixels, max_diff


def compare_png(
    rel: str,
    act_bytes: bytes,
    ref_bytes: bytes,
    eq_mode: str,
    fig_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    if act_bytes == ref_bytes:
        return {
            "file": rel,
            "kind": "png",
            "classification": "identidad_binaria",
            "family": "figuras_raster",
            "passed": True,
            "detail": "Byte-for-byte identical PNG.",
        }

    try:
        act_img = decode_png_stdlib(act_bytes)
        ref_img = decode_png_stdlib(ref_bytes)
    except Exception as exc:
        return {
            "file": rel,
            "kind": "png",
            "classification": "discrepancia_real",
            "family": "figuras_raster",
            "passed": False,
            "detail": f"PNG decode error: {exc}",
        }

    for key in ("width", "height", "bit_depth", "color_type", "plte"):
        if act_img[key] != ref_img[key]:
            return {
                "file": rel,
                "kind": "png",
                "classification": "discrepancia_real",
                "family": "figuras_raster",
                "passed": False,
                "detail": (
                    f"PNG header/palette mismatch on '{key}': "
                    f"actual={act_img[key]!r} vs ref={ref_img[key]!r}"
                ),
            }

    total_pixels = act_img["width"] * act_img["height"]
    channels = act_img["channels"]
    diff_pixels, max_diff = _diff_pixel_buffers(
        act_img["pixels"], ref_img["pixels"], act_img["width"], act_img["height"], channels
    )
    diff_frac = (diff_pixels / total_pixels) if total_pixels > 0 else 0.0

    if diff_pixels == 0:
        return {
            "file": rel,
            "kind": "png",
            "classification": "igualdad_normalizada",
            "family": "figuras_raster",
            "passed": True,
            "total_pixels": total_pixels,
            "different_pixels": 0,
            "diff_pixel_fraction": 0.0,
            "max_channel_diff": 0,
            "detail": (
                f"Decoded pixels identical ({act_img['width']}x{act_img['height']}x{channels}); "
                "container/compression bytes differed."
            ),
        }

    tol_ch = int(fig_cfg.get("max_channel_diff", 5))
    tol_frac = float(fig_cfg.get("max_diff_pixel_fraction", 0.001))
    within_numeric = (max_diff <= tol_ch) and (diff_frac <= tol_frac)

    if within_numeric:
        cls = "equivalencia_numerica"
        passed = (eq_mode == "numeric")
    else:
        cls = "discrepancia_real"
        passed = False

    return {
        "file": rel,
        "kind": "png",
        "classification": cls,
        "family": "figuras_raster",
        "passed": passed,
        "total_pixels": total_pixels,
        "different_pixels": diff_pixels,
        "diff_pixel_fraction": diff_frac,
        "max_channel_diff": max_diff,
        "tol_max_channel_diff": tol_ch,
        "tol_max_diff_pixel_fraction": tol_frac,
        "detail": (
            f"PNG pixel difference ({act_img['width']}x{act_img['height']}x{channels}): "
            f"different_pixels={diff_pixels}/{total_pixels} (frac={diff_frac:.6f}, tol={tol_frac}), "
            f"max_channel_diff={max_diff} (tol={tol_ch}, mode={eq_mode})."
        ),
    }


# ---------------------------------------------------------------------------
# PDF comparator (byte identity -> metadata strip -> PyMuPDF render in numeric)
# ---------------------------------------------------------------------------

def _strip_pdf_metadata(data: bytes) -> Tuple[bytes, List[str]]:
    stripped = data
    matched_fields: List[str] = []
    for name, pat, repl in PDF_METADATA_PATTERNS:
        new_data, n = pat.subn(repl, stripped)
        if n > 0:
            matched_fields.append(name)
            stripped = new_data
    return stripped, matched_fields


def _split_pdf_xref(data: bytes) -> Optional[Tuple[bytes, bytes]]:
    xref_idx = data.rfind(b"\nxref\n")
    if xref_idx < 0:
        xref_idx = data.rfind(b"\r\nxref\r\n")
    if xref_idx < 0:
        return None
    trailer_idx = data.find(b"trailer", xref_idx)
    if trailer_idx < 0:
        return None
    startxref_idx = data.find(b"startxref", trailer_idx)
    if startxref_idx < 0:
        return None
    return data[:xref_idx], data[trailer_idx:startxref_idx].strip()


def compare_pdf(
    rel: str,
    act_bytes: bytes,
    ref_bytes: bytes,
    eq_mode: str,
    fig_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    if act_bytes == ref_bytes:
        return {
            "file": rel,
            "kind": "pdf",
            "classification": "identidad_binaria",
            "family": "figuras_raster",
            "passed": True,
            "detail": "Byte-for-byte identical PDF.",
        }

    act_s, act_fields = _strip_pdf_metadata(act_bytes)
    ref_s, ref_fields = _strip_pdf_metadata(ref_bytes)
    stripped_fields = sorted(set(act_fields) | set(ref_fields))

    if act_s == ref_s:
        return {
            "file": rel,
            "kind": "pdf",
            "classification": "igualdad_normalizada",
            "family": "figuras_raster",
            "passed": True,
            "stripped_metadata_fields": stripped_fields,
            "xref_offset_shift_only": False,
            "detail": (
                f"PDF identical after stripping declared metadata fields {stripped_fields}."
            ),
        }

    act_parts = _split_pdf_xref(act_s)
    ref_parts = _split_pdf_xref(ref_s)
    if act_parts is not None and ref_parts is not None and act_parts == ref_parts:
        return {
            "file": rel,
            "kind": "pdf",
            "classification": "igualdad_normalizada",
            "family": "figuras_raster",
            "passed": True,
            "stripped_metadata_fields": stripped_fields,
            "xref_offset_shift_only": True,
            "detail": (
                f"PDF object body and trailer identical after stripping declared "
                f"metadata fields {stripped_fields} (only xref byte offsets shifted)."
            ),
        }

    if eq_mode == "numeric":
        dpi = int(fig_cfg.get("pdf_render_dpi", 150))
        tol_ch = int(fig_cfg.get("max_channel_diff", 5))
        tol_frac = float(fig_cfg.get("max_diff_pixel_fraction", 0.001))
        render_res = _pdf_cmp.compare_pdf_rendered(
            act_bytes,
            ref_bytes,
            rel=rel,
            dpi=dpi,
            max_channel_diff_tol=tol_ch,
            max_diff_pixel_fraction_tol=tol_frac,
        )
        render_res["stripped_metadata_fields"] = stripped_fields
        return render_res

    return {
        "file": rel,
        "kind": "pdf",
        "classification": "discrepancia_real",
        "family": "figuras_raster",
        "passed": False,
        "stripped_metadata_fields": stripped_fields,
        "detail": (
            f"PDF content differs in strict mode even after stripping declared metadata fields "
            f"{list(PDF_STRIPPED_METADATA_FIELDS)} (actual_sha={sha256_bytes(act_bytes)[:12]}..., "
            f"ref_sha={sha256_bytes(ref_bytes)[:12]}...)."
        ),
    }


# ---------------------------------------------------------------------------
# Table comparator (byte -> CRLF->LF -> CSV numeric / MD-TeX printed + noise floor)
# ---------------------------------------------------------------------------

def compare_table(
    rel: str,
    act_bytes: bytes,
    ref_bytes: bytes,
    eq_mode: str,
    tol_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    if act_bytes == ref_bytes:
        return {
            "file": rel,
            "kind": "table",
            "classification": "identidad_binaria",
            "family": "tablas_impresas" if Path(rel).suffix.lower() in (".md", ".tex") else "exacta",
            "passed": True,
            "eol_normalized": False,
            "detail": "Byte-for-byte identical table.",
        }

    act_norm = act_bytes.replace(b"\r\n", b"\n")
    ref_norm = ref_bytes.replace(b"\r\n", b"\n")
    if act_norm == ref_norm:
        return {
            "file": rel,
            "kind": "table",
            "classification": "igualdad_normalizada",
            "family": "tablas_impresas" if Path(rel).suffix.lower() in (".md", ".tex") else "exacta",
            "passed": True,
            "eol_normalized": True,
            "detail": f"Table identical after {TABLE_EOL_NORMALIZATION} normalization.",
        }

    ext = Path(rel).suffix.lower()
    if ext == ".csv":
        res = _cmp_ref._compare_csv_bytes(rel, act_bytes, ref_bytes, tol_cfg)
        cls = res["classification"]
        passed = (cls == "equivalencia_numerica" and eq_mode == "numeric") or (
            cls == "igualdad_normalizada"
        )
        return {
            "file": rel,
            "kind": "table",
            "classification": cls,
            "family": res.get("family"),
            "max_abs": res.get("max_abs"),
            "max_rel": res.get("max_rel"),
            "passed": passed,
            "eol_normalized": True,
            "detail": res["detail"],
        }

    # Printed tables (.md, .tex): strict token match except declared noise-floor bounds
    res = _cmp_ref.compare_markdown_with_tolerances(rel, act_bytes, ref_bytes, tol_cfg)
    cls = res["classification"]
    nf_exc = res.get("noise_floor_exceptions", [])
    passed = (cls == "equivalencia_numerica" and eq_mode == "numeric") or (
        cls == "igualdad_normalizada"
    )
    out: Dict[str, Any] = {
        "file": rel,
        "kind": "table",
        "classification": cls,
        "family": res.get("family"),
        "max_abs": res.get("max_abs"),
        "max_rel": res.get("max_rel"),
        "passed": passed,
        "eol_normalized": True,
        "detail": res["detail"],
    }
    if nf_exc:
        out["noise_floor_exceptions"] = nf_exc
    return out


# ---------------------------------------------------------------------------
# Directory-level comparison
# ---------------------------------------------------------------------------

def compare_outputs(
    actual_dir: Path,
    ref_dir: Path,
    only: str = "all",
    equivalence: Optional[str] = None,
    tolerances_path: Optional[Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    if not actual_dir.is_dir():
        raise SystemExit(f"ERROR: actual output directory not found: {actual_dir}")
    if not ref_dir.is_dir():
        raise SystemExit(f"ERROR: reference directory not found: {ref_dir}")

    eq_mode = equivalence if equivalence is not None else default_equivalence_mode()
    if eq_mode not in ("strict", "numeric"):
        raise SystemExit(f"ERROR: invalid equivalence mode: {eq_mode!r}")

    tol_path = tolerances_path if tolerances_path is not None else DEFAULT_TOLERANCES_PATH
    tol_cfg = _cmp_ref.load_tolerances(tol_path)
    fig_cfg = tol_cfg.get("figures", {})

    subdirs = SUBDIRS_BY_SCOPE[only]
    ref_files: List[str] = []
    act_files: List[str] = []

    for sub in subdirs:
        rsub = ref_dir / sub
        if not rsub.is_dir():
            raise SystemExit(f"ERROR: missing reference subdirectory: {rsub}")
        for p in sorted(rsub.rglob("*")):
            if p.is_file():
                ref_files.append(p.relative_to(ref_dir).as_posix())
        asub = actual_dir / sub
        if asub.is_dir():
            for p in sorted(asub.rglob("*")):
                if p.is_file():
                    act_files.append(p.relative_to(actual_dir).as_posix())

    ref_set = set(ref_files)
    act_set = set(act_files)

    results: List[Dict[str, Any]] = []
    noise_floor_table_exceptions: List[Dict[str, Any]] = []

    for rel in sorted(ref_set | act_set):
        if rel not in act_set:
            results.append(
                {
                    "file": rel,
                    "kind": "missing",
                    "classification": "discrepancia_real",
                    "passed": False,
                    "detail": "Expected reference output missing from actual output directory.",
                }
            )
            continue
        if rel not in ref_set:
            results.append(
                {
                    "file": rel,
                    "kind": "extra",
                    "classification": "discrepancia_real",
                    "passed": False,
                    "detail": "Unexpected extra output file not present in reference directory.",
                }
            )
            continue

        act_bytes = (actual_dir / rel).read_bytes()
        ref_bytes = (ref_dir / rel).read_bytes()
        ext = Path(rel).suffix.lower()

        if ext == ".png":
            r = compare_png(rel, act_bytes, ref_bytes, eq_mode, fig_cfg)
        elif ext == ".pdf":
            r = compare_pdf(rel, act_bytes, ref_bytes, eq_mode, fig_cfg)
        else:
            r = compare_table(rel, act_bytes, ref_bytes, eq_mode, tol_cfg)
            if r.get("noise_floor_exceptions"):
                noise_floor_table_exceptions.append(
                    {"file": rel, "exceptions": r["noise_floor_exceptions"]}
                )
        results.append(r)

    counts: Dict[str, int] = {}
    for r in results:
        c = r["classification"]
        counts[c] = counts.get(c, 0) + 1

    failed_items = [r for r in results if not r["passed"]]
    passed = len(failed_items) == 0 and len(ref_files) > 0

    report = {
        "schema_version": "2.0",
        "equivalence_mode": eq_mode,
        "platform": sys.platform,
        "tolerances_file": str(tol_path),
        "scope": only,
        "constants": {
            "table_eol_normalization": TABLE_EOL_NORMALIZATION,
            "png_max_channel_diff_tol": fig_cfg.get("max_channel_diff", 5),
            "png_max_diff_pixel_fraction": fig_cfg.get("max_diff_pixel_fraction", 0.001),
            "pdf_render_dpi": fig_cfg.get("pdf_render_dpi", 150),
            "pdf_stripped_metadata_fields": list(PDF_STRIPPED_METADATA_FIELDS),
        },
        "expected_files": len(ref_files),
        "actual_files": len(act_files),
        "counts_by_classification": dict(sorted(counts.items())),
        "noise_floor_table_exceptions": noise_floor_table_exceptions,
        "passed_count": sum(1 for r in results if r["passed"]),
        "failed_count": len(failed_items),
        "passed": passed,
        "results": results,
    }
    return (0 if passed else 1), report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare regenerated figures and tables against archived v0.21 references."
    )
    parser.add_argument(
        "--actual-dir",
        type=Path,
        default=DEFAULT_ACTUAL_DIR,
        help="Directory containing generated figuras/, figuras_suplementarias/, tablas/.",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REF_DIR,
        help="Directory containing archived v0.21 reference/.",
    )
    parser.add_argument(
        "--only",
        choices=tuple(SUBDIRS_BY_SCOPE.keys()),
        default="all",
        help="Restrict comparison to a subset of output directories (default: all).",
    )
    parser.add_argument(
        "--equivalence",
        choices=("strict", "numeric"),
        default=None,
        help=(
            "Comparison equivalence mode: 'strict' (default on Windows) or "
            "'numeric' (declarative tolerances + PDF render verification, default on Linux/macOS)."
        ),
    )
    parser.add_argument(
        "--tolerances",
        type=Path,
        default=None,
        help="Optional path to tolerances.json (default: sibling tools/tolerances.json).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON path to write detailed comparison report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    rc, report = compare_outputs(
        args.actual_dir.resolve(),
        args.reference_dir.resolve(),
        only=args.only,
        equivalence=args.equivalence,
        tolerances_path=args.tolerances.resolve() if args.tolerances is not None else None,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    c = report["counts_by_classification"]
    summary_parts = [f"{k}={v}" for k, v in c.items()]
    status = "PASS" if rc == 0 else "FAIL"
    print(
        f"{status} compare_outputs ({args.only}, mode={report['equivalence_mode']}, "
        f"platform={report['platform']}): "
        f"passed={report['passed_count']}/{report['expected_files']} "
        f"failed={report['failed_count']} " + " ".join(summary_parts)
    )
    for r in report["results"]:
        if not r["passed"]:
            print(f"  [{r['classification']}] {r['file']} -- {r['detail']}")
    if report["noise_floor_table_exceptions"]:
        print(
            f"  [note] noise_floor_table_exceptions={len(report['noise_floor_table_exceptions'])}: "
            + ", ".join(x["file"] for x in report["noise_floor_table_exceptions"])
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
