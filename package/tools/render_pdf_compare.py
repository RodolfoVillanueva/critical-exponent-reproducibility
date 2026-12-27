#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render-based cross-platform PDF figure comparator using PyMuPDF (fitz).

Renders each page of an actual PDF and a reference PDF at a fixed DPI (default
150 DPI) into RGB bitmaps and applies the exact same pixel-level equivalence
criterion used for PNG figures (identical page count, dimensions, color mode,
``max_channel_diff <= tol_channel``, and ``diff_pixel_fraction <= tol_frac``).

PyMuPDF (``fitz``) is an optional verification-only dependency listed in
``requirements-verify.txt`` (never required for scientific reproduction). If
PyMuPDF is not installed, this comparator reports ``no_verificado_render`` and
exits with non-zero status (never silently passing).

No network.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_DPI = 150
DEFAULT_MAX_CHANNEL_DIFF = 5
DEFAULT_MAX_DIFF_PIXEL_FRACTION = 0.001

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None


def _import_fitz() -> Tuple[Optional[Any], Optional[str]]:
    try:
        import fitz  # type: ignore

        return fitz, getattr(fitz, "__doc__", None) or getattr(fitz, "VersionBind", None)
    except ImportError:
        return None, None


def _compare_rgb_buffers(
    buf_a: bytes,
    buf_r: bytes,
    width: int,
    height: int,
    channels: int,
) -> Tuple[int, int]:
    """Return ``(different_pixels, max_channel_diff)`` for two equal-size buffers."""
    if buf_a == buf_r:
        return 0, 0
    if _np is not None:
        arr_a = _np.frombuffer(buf_a, dtype=_np.uint8).reshape((height, width, channels))
        arr_r = _np.frombuffer(buf_r, dtype=_np.uint8).reshape((height, width, channels))
        diff = _np.abs(arr_a.astype(_np.int16) - arr_r.astype(_np.int16))
        max_diff = int(diff.max())
        diff_pixels = int(_np.any(diff > 0, axis=2).sum())
        return diff_pixels, max_diff

    diff_pixels = 0
    max_diff = 0
    for idx in range(0, len(buf_a), channels):
        pix_diff = False
        for c in range(channels):
            d = abs(buf_a[idx + c] - buf_r[idx + c])
            if d:
                pix_diff = True
                if d > max_diff:
                    max_diff = d
        if pix_diff:
            diff_pixels += 1
    return diff_pixels, max_diff


def compare_pdf_rendered(
    actual: Union[Path, bytes],
    reference: Union[Path, bytes],
    rel: str = "",
    dpi: int = DEFAULT_DPI,
    max_channel_diff_tol: int = DEFAULT_MAX_CHANNEL_DIFF,
    max_diff_pixel_fraction_tol: float = DEFAULT_MAX_DIFF_PIXEL_FRACTION,
) -> Dict[str, Any]:
    """Compare two PDFs by rasterizing every page with PyMuPDF (fitz)."""
    fitz, _ = _import_fitz()
    if fitz is None:
        return {
            "file": rel or (str(actual) if isinstance(actual, Path) else "<bytes>"),
            "kind": "pdf",
            "classification": "no_verificado_render",
            "family": "figuras_raster",
            "passed": False,
            "dpi": dpi,
            "detail": (
                "PyMuPDF (fitz) is not installed; PDF render verification cannot run. "
                "Install optional verification dependencies with: "
                "python -m pip install -r requirements-verify.txt"
            ),
        }

    act_bytes = actual.read_bytes() if isinstance(actual, Path) else actual
    ref_bytes = reference.read_bytes() if isinstance(reference, Path) else reference
    file_label = rel or (actual.as_posix() if isinstance(actual, Path) else "<bytes>")

    try:
        doc_a = fitz.open(stream=act_bytes, filetype="pdf")
        doc_r = fitz.open(stream=ref_bytes, filetype="pdf")
    except Exception as exc:
        return {
            "file": file_label,
            "kind": "pdf",
            "classification": "discrepancia_real",
            "family": "figuras_raster",
            "passed": False,
            "dpi": dpi,
            "detail": f"PyMuPDF failed to open PDF: {exc}",
        }

    try:
        if doc_a.page_count != doc_r.page_count:
            return {
                "file": file_label,
                "kind": "pdf",
                "classification": "discrepancia_real",
                "family": "figuras_raster",
                "passed": False,
                "dpi": dpi,
                "actual_pages": doc_a.page_count,
                "reference_pages": doc_r.page_count,
                "detail": (
                    f"PDF page count mismatch: actual={doc_a.page_count} "
                    f"vs ref={doc_r.page_count}."
                ),
            }

        page_results: List[Dict[str, Any]] = []
        worst_max_diff = 0
        worst_frac = 0.0
        total_diff_pixels = 0
        total_pixels_all = 0
        any_dim_mismatch = False

        for pno in range(doc_a.page_count):
            pix_a = doc_a[pno].get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
            pix_r = doc_r[pno].get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
            if (pix_a.width, pix_a.height, pix_a.n) != (pix_r.width, pix_r.height, pix_r.n):
                any_dim_mismatch = True
                page_results.append(
                    {
                        "page": pno + 1,
                        "actual_size": [pix_a.width, pix_a.height, pix_a.n],
                        "reference_size": [pix_r.width, pix_r.height, pix_r.n],
                        "passed": False,
                        "detail": "Rendered page dimension/channel mismatch.",
                    }
                )
                continue

            total_px = pix_a.width * pix_a.height
            diff_px, max_d = _compare_rgb_buffers(
                pix_a.samples, pix_r.samples, pix_a.width, pix_a.height, pix_a.n
            )
            frac = (diff_px / total_px) if total_px > 0 else 0.0
            p_ok = max_d <= max_channel_diff_tol and frac <= max_diff_pixel_fraction_tol
            worst_max_diff = max(worst_max_diff, max_d)
            worst_frac = max(worst_frac, frac)
            total_diff_pixels += diff_px
            total_pixels_all += total_px
            page_results.append(
                {
                    "page": pno + 1,
                    "width": pix_a.width,
                    "height": pix_a.height,
                    "channels": pix_a.n,
                    "total_pixels": total_px,
                    "different_pixels": diff_px,
                    "diff_pixel_fraction": frac,
                    "max_channel_diff": max_d,
                    "passed": p_ok,
                }
            )

        all_ok = (not any_dim_mismatch) and all(pr["passed"] for pr in page_results)
        if not all_ok:
            classification = "discrepancia_real"
        elif total_diff_pixels == 0:
            classification = "igualdad_normalizada"
        else:
            classification = "equivalencia_numerica"

        return {
            "file": file_label,
            "kind": "pdf",
            "classification": classification,
            "family": "figuras_raster",
            "passed": all_ok,
            "dpi": dpi,
            "pages": doc_a.page_count,
            "total_pixels": total_pixels_all,
            "different_pixels": total_diff_pixels,
            "max_diff_pixel_fraction": worst_frac,
            "max_channel_diff": worst_max_diff,
            "tol_max_channel_diff": max_channel_diff_tol,
            "tol_max_diff_pixel_fraction": max_diff_pixel_fraction_tol,
            "page_results": page_results,
            "detail": (
                f"Rendered PDF comparison ({doc_a.page_count} page(s) @ {dpi} DPI): "
                f"different_pixels={total_diff_pixels}/{total_pixels_all} "
                f"(max_frac={worst_frac:.6f} <= {max_diff_pixel_fraction_tol}), "
                f"max_channel_diff={worst_max_diff} (<= {max_channel_diff_tol})."
                if not any_dim_mismatch
                else f"Rendered PDF dimension mismatch on one or more pages @ {dpi} DPI."
            ),
        }
    finally:
        doc_a.close()
        doc_r.close()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two PDF figures by rasterizing each page with PyMuPDF (fitz)."
    )
    parser.add_argument("actual_pdf", type=Path, help="Path to generated PDF.")
    parser.add_argument("reference_pdf", type=Path, help="Path to archived reference PDF.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help=f"Render DPI (default: {DEFAULT_DPI}).")
    parser.add_argument(
        "--max-channel-diff",
        type=int,
        default=DEFAULT_MAX_CHANNEL_DIFF,
        help=f"Max allowed per-channel pixel diff 0-255 (default: {DEFAULT_MAX_CHANNEL_DIFF}).",
    )
    parser.add_argument(
        "--max-diff-fraction",
        type=float,
        default=DEFAULT_MAX_DIFF_PIXEL_FRACTION,
        help=f"Max allowed fraction of differing pixels (default: {DEFAULT_MAX_DIFF_PIXEL_FRACTION}).",
    )
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report output path.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.actual_pdf.is_file():
        raise SystemExit(f"ERROR: actual PDF not found: {args.actual_pdf}")
    if not args.reference_pdf.is_file():
        raise SystemExit(f"ERROR: reference PDF not found: {args.reference_pdf}")

    res = compare_pdf_rendered(
        args.actual_pdf.resolve(),
        args.reference_pdf.resolve(),
        rel=args.actual_pdf.name,
        dpi=args.dpi,
        max_channel_diff_tol=args.max_channel_diff,
        max_diff_pixel_fraction_tol=args.max_diff_fraction,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if res["passed"] else "FAIL"
    print(f"{status} render_pdf_compare [{res['classification']}]: {res['detail']}")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
