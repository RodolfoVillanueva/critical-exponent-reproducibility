#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic extractor for EuIn2P2 magnetization isotherms from Zenodo 19040387.

Reconstructs ``isotermas_fig1.csv`` from the ``Fig1-EuIn2P2 MH`` worksheet of
``EuIn2X2-critical-exponents_Zenodo_data.xlsx`` (Ul Ain et al., Zenodo DOI
10.5281/zenodo.19040387, CC BY 4.0) using the Python standard library only
(``zipfile`` + ``xml.etree.ElementTree``; no openpyxl, no network).

Verifies the extracted CSV against:
1. The expected SHA-256 digest (``2a49b796978ac95f14369ebf51d5ce7b2f56a9d1f1a69abd31ef910d750ad254``).
2. Byte-for-byte equality with ``inputs/isotermas_fig1.csv`` (when present).

Usage:
    python tools/extract_fig1.py <path/to/Zenodo.xlsx> <output_csv>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF_CSV = PACKAGE_ROOT / "inputs" / "isotermas_fig1.csv"

TARGET_SHEET = "Fig1-EuIn2P2 MH"
DECLARED_XLSX_BYTES = 2921089
DECLARED_XLSX_MD5 = "ac15fccccab8f9bcdd894f250c6b3de4"
DECLARED_XLSX_SHA256 = "b16913faa3d19698c4450163386813862bc4c1cc5ea41948e24026e8a6c5f465"
DECLARED_CSV_SHA256 = "2a49b796978ac95f14369ebf51d5ce7b2f56a9d1f1a69abd31ef910d750ad254"
DECLARED_N_HC = 13524
DECLARED_N_HAB = 12526
DEFAULT_MIN_COLS = 10

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL_DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_REL_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"

_CELL_REF_RE = re.compile(r"^([A-Z]+)([0-9]+)$")
_DIM_RE = re.compile(r"^([A-Z]+)([0-9]+):([A-Z]+)([0-9]+)$")


def file_hashes(path: Path) -> Dict[str, Any]:
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h_sha.update(chunk)
            h_md5.update(chunk)
            size += len(chunk)
    return {"bytes": size, "md5": h_md5.hexdigest(), "sha256": h_sha.hexdigest()}


def col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _load_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    out: List[str] = []
    for si in root.findall(f"{{{NS_MAIN}}}si"):
        parts = [t.text or "" for t in si.iter(f"{{{NS_MAIN}}}t")]
        out.append("".join(parts))
    return out


def _list_sheets(zf: zipfile.ZipFile) -> List[Dict[str, str]]:
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_map: Dict[str, str] = {}
    for rel in rels.findall(f"{{{NS_REL_PKG}}}Relationship"):
        rid = rel.attrib.get("Id", "")
        target = rel.attrib.get("Target", "")
        if target.startswith("/"):
            target = target.lstrip("/")
        elif not target.startswith("xl/"):
            target = f"xl/{target}"
        rel_map[rid] = target

    sheets: List[Dict[str, str]] = []
    sheets_el = wb.find(f"{{{NS_MAIN}}}sheets")
    if sheets_el is None:
        return sheets
    for sh in sheets_el.findall(f"{{{NS_MAIN}}}sheet"):
        name = sh.attrib.get("name", "")
        rid = sh.attrib.get(f"{{{NS_REL_DOC}}}id", "")
        sheets.append({"name": name, "target": rel_map.get(rid, "")})
    return sheets


def _parse_sheet(
    zf: zipfile.ZipFile, target: str, shared_strings: List[str]
) -> Tuple[Dict[int, Dict[int, str]], int, int, int]:
    root = ET.fromstring(zf.read(target))
    dim_el = root.find(f"{{{NS_MAIN}}}dimension")
    dim_max_col = DEFAULT_MIN_COLS - 1
    dim_max_row = 0
    if dim_el is not None:
        ref_str = dim_el.attrib.get("ref", "")
        dm = _DIM_RE.match(ref_str)
        if dm:
            dim_max_col = max(dim_max_col, col_letters_to_index(dm.group(3)))
            dim_max_row = max(dim_max_row, int(dm.group(4)))

    sheet_data = root.find(f"{{{NS_MAIN}}}sheetData")
    rows: Dict[int, Dict[int, str]] = {}
    max_col_seen = dim_max_col
    max_row_seen = dim_max_row
    formula_count = 0
    if sheet_data is None:
        return rows, max_row_seen, max_col_seen + 1, formula_count

    for row_el in sheet_data.findall(f"{{{NS_MAIN}}}row"):
        r_attr = row_el.attrib.get("r")
        row_num = int(r_attr) if r_attr else (max(rows) + 1 if rows else 1)
        row_dict: Dict[int, str] = {}
        for c_el in row_el.findall(f"{{{NS_MAIN}}}c"):
            ref = c_el.attrib.get("r", "")
            m = _CELL_REF_RE.match(ref)
            if not m:
                continue
            col_idx = col_letters_to_index(m.group(1))
            cell_row = int(m.group(2))
            ctype = c_el.attrib.get("t", "n")
            if c_el.find(f"{{{NS_MAIN}}}f") is not None:
                formula_count += 1
            v_el = c_el.find(f"{{{NS_MAIN}}}v")
            val_str = ""
            if ctype == "s":
                if v_el is not None and v_el.text is not None:
                    s_idx = int(v_el.text)
                    val_str = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
            elif ctype == "inlineStr":
                is_el = c_el.find(f"{{{NS_MAIN}}}is")
                if is_el is not None:
                    val_str = "".join(t.text or "" for t in is_el.iter(f"{{{NS_MAIN}}}t"))
            else:
                val_str = v_el.text if (v_el is not None and v_el.text is not None) else ""
            row_dict[col_idx] = val_str
            row_num = cell_row
            if col_idx > max_col_seen:
                max_col_seen = col_idx
        rows[row_num] = row_dict
        if row_num > max_row_seen:
            max_row_seen = row_num

    return rows, max_row_seen, max_col_seen + 1, formula_count


def _count_numeric_triples(
    rows: Dict[int, Dict[int, str]], max_row: int, cols: Tuple[int, int, int]
) -> int:
    count = 0
    for r in range(4, max_row + 1):
        rd = rows.get(r, {})
        ok = True
        for c in cols:
            s = rd.get(c, "").strip()
            if not s:
                ok = False
                break
            try:
                v = float(s)
                if not math.isfinite(v):
                    ok = False
                    break
            except ValueError:
                ok = False
                break
        if ok:
            count += 1
    return count


def extract_fig1(
    xlsx_path: Path,
    csv_out: Path,
    reference_csv: Optional[Path] = DEFAULT_REF_CSV,
    allow_unverified_xlsx: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    if not xlsx_path.is_file():
        raise SystemExit(f"ERROR: XLSX file not found: {xlsx_path}")

    xlsx_info = file_hashes(xlsx_path)
    matches_zenodo_bytes = xlsx_info["bytes"] == DECLARED_XLSX_BYTES
    matches_zenodo_md5 = xlsx_info["md5"] == DECLARED_XLSX_MD5
    matches_zenodo_sha256 = xlsx_info["sha256"] == DECLARED_XLSX_SHA256
    xlsx_verified = (
        matches_zenodo_bytes and matches_zenodo_md5 and matches_zenodo_sha256
    )

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        sheets = _list_sheets(zf)
        target_entries = [s for s in sheets if s["name"] == TARGET_SHEET]
        if not target_entries or not target_entries[0]["target"]:
            raise SystemExit(f"ERROR: worksheet '{TARGET_SHEET}' not found in {xlsx_path}")
        shared_strings = _load_shared_strings(zf)
        rows, max_row, num_cols, formula_count = _parse_sheet(
            zf, target_entries[0]["target"], shared_strings
        )

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        for r in range(1, max_row + 1):
            rd = rows.get(r, {})
            writer.writerow([rd.get(c, "") for c in range(num_cols)])

    out_info = file_hashes(csv_out)
    n_hc = _count_numeric_triples(rows, max_row, (0, 1, 2))
    n_hab = _count_numeric_triples(rows, max_row, (4, 5, 6))

    sha_ok = out_info["sha256"] == DECLARED_CSV_SHA256
    bytes_match: Optional[bool] = None
    ref_sha: Optional[str] = None
    if reference_csv is not None:
        if not reference_csv.is_file():
            raise SystemExit(f"ERROR: reference CSV not found: {reference_csv}")
        ref_bytes = reference_csv.read_bytes()
        out_bytes = csv_out.read_bytes()
        bytes_match = out_bytes == ref_bytes
        ref_sha = hashlib.sha256(ref_bytes).hexdigest()

    csv_ok = (
        sha_ok
        and formula_count == 0
        and n_hc == DECLARED_N_HC
        and n_hab == DECLARED_N_HAB
        and (bytes_match is True if reference_csv is not None else True)
    )
    passed = csv_ok and xlsx_verified
    allowed_unverified = csv_ok and (not xlsx_verified) and allow_unverified_xlsx
    if passed:
        status = "PASS"
        rc = 0
    elif allowed_unverified:
        status = "PASS_UNVERIFIED_XLSX"
        rc = 0
    else:
        status = "FAIL"
        rc = 1

    report = {
        "worksheet": TARGET_SHEET,
        "status": status,
        "xlsx_verified": xlsx_verified,
        "allow_unverified_xlsx": allow_unverified_xlsx,
        "xlsx_integrity": {
            **xlsx_info,
            "matches_zenodo_bytes": matches_zenodo_bytes,
            "matches_zenodo_md5": matches_zenodo_md5,
            "matches_zenodo_sha256": matches_zenodo_sha256,
            "xlsx_verified": xlsx_verified,
        },
        "extracted_csv": {
            "bytes": out_info["bytes"],
            "sha256": out_info["sha256"],
            "expected_sha256": DECLARED_CSV_SHA256,
            "sha256_match": sha_ok,
            "rows": max_row,
            "columns": num_cols,
            "formula_cells": formula_count,
            "triples_H_parallel_c": n_hc,
            "triples_H_parallel_ab": n_hab,
        },
        "reference_comparison": {
            "compared": reference_csv is not None,
            "byte_for_byte_identical": bytes_match,
            "reference_sha256": ref_sha,
        },
        "passed": passed,
    }
    return rc, report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministically extract 'Fig1-EuIn2P2 MH' from the Zenodo 19040387 "
            "XLSX workbook and verify byte-for-byte identity against inputs/isotermas_fig1.csv."
        )
    )
    parser.add_argument("xlsx", type=Path, help="Path to EuIn2X2-critical-exponents_Zenodo_data.xlsx")
    parser.add_argument("csv_salida", type=Path, help="Output CSV path to write.")
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=DEFAULT_REF_CSV,
        help="Reference CSV for byte-for-byte comparison (default: inputs/isotermas_fig1.csv).",
    )
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="Skip byte-for-byte comparison against inputs/isotermas_fig1.csv (still verifies SHA-256).",
    )
    parser.add_argument(
        "--allow-unverified-xlsx",
        action="store_true",
        help=(
            "Allow extraction to succeed (exit code 0) if the XLSX workbook bytes/MD5/SHA-256 "
            "do not match the Zenodo 19040387 record, provided the extracted CSV matches exactly; "
            "reports xlsx_verified=false and never prints an unqualified PASS."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional JSON path to save the extraction report.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    ref = None if args.no_reference else args.reference_csv
    rc, report = extract_fig1(
        args.xlsx,
        args.csv_salida,
        reference_csv=ref,
        allow_unverified_xlsx=args.allow_unverified_xlsx,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    status = report["status"]
    ex = report["extracted_csv"]
    rcmp = report["reference_comparison"]
    xv = "true" if report["xlsx_verified"] else "false"
    print(
        f"{status} extract_fig1: rows={ex['rows']} cols={ex['columns']} "
        f"H||c={ex['triples_H_parallel_c']} H||ab={ex['triples_H_parallel_ab']} "
        f"sha256_match={ex['sha256_match']} byte_identical={rcmp['byte_for_byte_identical']} "
        f"xlsx_verified={xv}"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
