#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare generated outputs against archived v0.21 reference outputs.

Supports two explicit equivalence modes via ``--equivalence {strict,numeric}``:
- ``strict`` (default on Windows, ``sys.platform == "win32"``): byte-for-byte
  reference verification. Only ``identidad_binaria`` and the three documented
  administrative provenance classifications (``eliminado_administrativo``,
  ``ruta_reubicada``, ``agregado_calculo_densidad``) pass.
- ``numeric`` (default on Linux/macOS): cross-platform numerical equivalence
  governed by declarative family tolerances in ``tolerances.json``. Passes
  ``identidad_binaria``, ``igualdad_normalizada`` (EOL-only),
  ``equivalencia_numerica`` (every numeric token within its family tolerance
  ``|a - r| <= atol + rtol * |r|`` and every non-numeric token identical), and
  the administrative provenance classifications. ``discrepancia_real`` always
  fails.

Standard library only. No network.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import gzip
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ACTUAL_DIR = PACKAGE_ROOT / "output"
DEFAULT_REF_DIR = PACKAGE_ROOT / "reference"
DEFAULT_TOLERANCES_PATH = Path(__file__).resolve().parent / "tolerances.json"
DEFAULT_KNOWN_DISCREPANCIES_PATH = Path(__file__).resolve().parent / "known_platform_discrepancies.json"

PROC_DENSIDAD_REL = "datos/monotonia/procedencia_densidad.json"
PROC_VERIF_REL = "verificacion/procedencia.json"
RESUMEN_REL = "datos/resumen_ejecucion.json"

RHO_RECORDED = 5.77862
RHO_TOL = 5e-6

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$"
)
_COMPOUND_SLASH_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)\s*/\s*"
    r"([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)\s*$"
)
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)"
)


def default_equivalence_mode() -> str:
    return "strict" if sys.platform == "win32" else "numeric"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tolerances(path: Optional[Path] = None) -> Dict[str, Any]:
    tol_path = path if path is not None else DEFAULT_TOLERANCES_PATH
    if not tol_path.is_file():
        raise SystemExit(f"ERROR: tolerances.json not found: {tol_path}")
    data = json.loads(tol_path.read_text(encoding="utf-8"))
    if "families" not in data or "por_defecto" not in data["families"]:
        raise SystemExit(f"ERROR: invalid tolerances.json (missing families/por_defecto): {tol_path}")
    return data


def load_known_discrepancies(path: Optional[Path] = None) -> Dict[str, Any]:
    kpd_path = path if path is not None else DEFAULT_KNOWN_DISCREPANCIES_PATH
    if not kpd_path.is_file():
        if path is not None:
            raise SystemExit(f"ERROR: known_platform_discrepancies.json not found: {kpd_path}")
        return {"entries": []}
    data = json.loads(kpd_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise SystemExit(f"ERROR: invalid known_platform_discrepancies.json: {kpd_path}")
    return data


def _match_known_csv_discrepancy(
    rel: str,
    row_dict_a: Dict[str, str],
    row_dict_r: Dict[str, str],
    col_name: str,
    va: str,
    vr: str,
    known_disc: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Return matching known-discrepancy entry ONLY on exact row_key + exact ref/actual values."""
    if not known_disc:
        return None
    for entry in known_disc.get("entries", []):
        if entry.get("file") != rel:
            continue
        rkey = entry.get("row_key")
        if not isinstance(rkey, dict) or not rkey:
            continue
        if not all(
            row_dict_r.get(k) == str(v) and row_dict_a.get(k) == str(v)
            for k, v in rkey.items()
        ):
            continue
        cols = entry.get("columns", {})
        if col_name not in cols:
            continue
        cspec = cols[col_name]
        if cspec.get("reference_windows") != vr:
            continue
        if "actual_linux" in cspec and cspec.get("actual_linux") == va:
            return entry
        actual_vals = cspec.get("actual_values")
        if isinstance(actual_vals, dict) and va in actual_vals.values():
            return entry
    return None


_IDX_BRACKET_RE = re.compile(r"\[\d+\]")


def _glob_match_path(col_or_key: str, pattern: str) -> bool:
    """Match a column name or JSON path against a glob pattern, treating ``[*]`` as any ``[digits]``."""
    if "[*]" in pattern:
        norm_key = _IDX_BRACKET_RE.sub("__IDX__", col_or_key)
        norm_pat = pattern.replace("[*]", "__IDX__")
        if fnmatch.fnmatch(norm_key, norm_pat):
            return True
    return fnmatch.fnmatch(col_or_key, pattern)


def _row_filter_matches(rfilter: Dict[str, Any], row_dict: Dict[str, str]) -> bool:
    for rk, rv in rfilter.items():
        val = row_dict.get(rk)
        if val is None:
            return False
        if isinstance(rv, list):
            if not any(val == item or fnmatch.fnmatch(val, str(item)) for item in rv):
                return False
        else:
            s_rv = str(rv)
            if not (val == s_rv or fnmatch.fnmatch(val, s_rv)):
                return False
    return True


def _match_rule(
    rel_file: str,
    col_or_key: str,
    tol_cfg: Dict[str, Any],
    row_dict: Optional[Dict[str, str]] = None,
    is_integer: bool = False,
) -> Tuple[str, Dict[str, Any], str]:
    """Resolve ``(family_name, family_spec, rule_desc)`` for a field."""
    families = tol_cfg["families"]
    leaf_key = col_or_key.split(".")[-1]
    if "[" in leaf_key:
        leaf_key = leaf_key.split("[", 1)[0]

    for idx, rule in enumerate(tol_cfg.get("rules", [])):
        fpat = rule.get("file_pattern", "*")
        cpat = rule.get("column_pattern", "*")
        if not fnmatch.fnmatch(rel_file, fpat):
            continue
        if not (_glob_match_path(col_or_key, cpat) or _glob_match_path(leaf_key, cpat)):
            continue
        rfilter = rule.get("row_filter")
        if rfilter:
            if row_dict is None or not _row_filter_matches(rfilter, row_dict):
                continue
        fam_name = rule["family"]
        fam_spec = families[fam_name]
        if (
            is_integer
            and not fam_spec.get("allow_integer_tolerance", False)
            and fam_spec.get("kind") not in ("converged_status", "tie_break")
            and fam_name != "exacta"
        ):
            return "exacta", families["exacta"], "integer_exact_invariant"
        return fam_name, fam_spec, f"rule[{idx}]:{fpat}:{cpat}->{fam_name}"

    if is_integer:
        return "exacta", families["exacta"], "integer_exact_invariant"
    return "por_defecto", families["por_defecto"], "fallback:por_defecto"


def _to_float_opt(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if _is_int_token(s) or _is_float_token(s):
            return float(s)
    return None


def _check_tie_break_pair(
    rel: str,
    rec_a: Dict[str, Any],
    rec_r: Dict[str, Any],
    criterion_field: str,
    solution_fields: List[str],
    tol_cfg: Dict[str, Any],
) -> Tuple[bool, float, float, str]:
    """Verify (a) criterion tie within tie_atol/tie_rtol AND (b) solution field equivalence."""
    tb_spec = tol_cfg["families"].get("desempate_arranques", {})
    tie_atol = float(tb_spec.get("tie_atol", 1e-9))
    tie_rtol = float(tb_spec.get("tie_rtol", 1e-9))

    ca = _to_float_opt(rec_a.get(criterion_field))
    cr = _to_float_opt(rec_r.get(criterion_field))
    if ca is None or cr is None:
        return (
            False,
            float("inf"),
            float("inf"),
            f"tie_break missing/non-numeric criterion '{criterion_field}': {rec_a.get(criterion_field)!r} vs {rec_r.get(criterion_field)!r}",
        )
    ok_c, diff_c, rel_c = _within_tol(ca, cr, tie_atol, tie_rtol)
    if not ok_c:
        return (
            False,
            diff_c,
            rel_c,
            f"tie_break criterion '{criterion_field}' exceeds tie tolerance "
            f"(actual={ca}, ref={cr}, |d|={diff_c:.3e}, rel={rel_c:.3e}, tie_atol={tie_atol:.1e}, tie_rtol={tie_rtol:.1e})",
        )

    row_dict_r_str = {str(k): str(v) for k, v in rec_r.items()}
    for sf in solution_fields:
        if sf not in rec_a or sf not in rec_r:
            continue
        va, vr = rec_a[sf], rec_r[sf]
        if va == vr:
            continue
        fa = _to_float_opt(va)
        fr = _to_float_opt(vr)
        if fa is None or fr is None:
            return (
                False,
                float("inf"),
                float("inf"),
                f"tie_break solution field '{sf}' non-numeric mismatch: {va!r} vs {vr!r}",
            )
        fam_name, fam_spec, _ = _match_rule(
            rel, sf, tol_cfg, row_dict=row_dict_r_str, is_integer=False
        )
        ok_s, diff_s, rel_s = _within_tol(
            fa, fr, float(fam_spec["atol"]), float(fam_spec["rtol"])
        )
        if not ok_s:
            return (
                False,
                diff_s,
                rel_s,
                f"tie_break solution field '{sf}' outside {fam_name} tolerance "
                f"(actual={va}, ref={vr}, |d|={diff_s:.3e}, rel={rel_s:.3e})",
            )

    return (
        True,
        diff_c,
        rel_c,
        f"tie_break_verified({criterion_field}: |d|={diff_c:.3e}, rel={rel_c:.3e})",
    )


def _within_tol(a: float, r: float, atol: float, rtol: float) -> Tuple[bool, float, float]:
    if math.isnan(a) and math.isnan(r):
        return True, 0.0, 0.0
    if not (math.isfinite(a) and math.isfinite(r)):
        ok = (a == r)
        return ok, (0.0 if ok else float("inf")), (0.0 if ok else float("inf"))
    diff = abs(a - r)
    rel = diff / abs(r) if r != 0.0 else (0.0 if diff == 0.0 else float("inf"))
    ok = diff <= atol + rtol * abs(r)
    return ok, diff, rel


def _is_int_token(s: str) -> bool:
    return bool(_INT_RE.match(s))


def _is_float_token(s: str) -> bool:
    if not s or s.lower() in ("nan", "inf", "-inf", "+inf"):
        return False
    return bool(_FLOAT_RE.match(s))


def _record_field_stat(
    field_stats: Dict[Any, Dict[str, Any]],
    key: Any,
    field_label: str,
    fam_name: str,
    rule_desc: str,
    diff_abs: float,
    diff_rel: float,
    passed: bool,
    detail: Optional[str] = None,
    note: Optional[str] = None,
    documentada: Optional[bool] = None,
) -> Dict[str, Any]:
    st = field_stats.setdefault(
        key,
        {
            "field": field_label,
            "family": fam_name,
            "rule": rule_desc,
            "n_diff": 0,
            "max_abs": 0.0,
            "max_rel": 0.0,
            "passed": True,
        },
    )
    st["n_diff"] += 1
    if math.isfinite(diff_abs):
        st["max_abs"] = max(st["max_abs"], diff_abs)
    if math.isfinite(diff_rel):
        st["max_rel"] = max(st["max_rel"], diff_rel)
    if not passed:
        st["passed"] = False
        if detail and "detail" not in st:
            st["detail"] = detail
        if documentada is True:
            if "documentada" not in st:
                st["documentada"] = True
        elif documentada is False:
            st["documentada"] = False
    if note and "note" not in st:
        st["note"] = note
    return st


def _verify_csv_tie_break(
    rel: str,
    col_name: str,
    va: str,
    vr: str,
    row_dict_a: Dict[str, str],
    row_dict_r: Dict[str, str],
    tb_cfg: Dict[str, Any],
    groups_a: Optional[Dict[Tuple[str, ...], List[Dict[str, str]]]],
    groups_r: Optional[Dict[Tuple[str, ...], List[Dict[str, str]]]],
    tol_cfg: Dict[str, Any],
) -> Optional[Tuple[bool, float, float, str]]:
    """Return ``(ok, diff_abs, diff_rel, note)`` if ``col_name`` is governed by tie_break_configs, else None."""
    mode = tb_cfg.get("mode")
    if mode == "summary_row":
        if col_name not in tb_cfg.get("selection_fields", []):
            return None
        return _check_tie_break_pair(
            rel, row_dict_a, row_dict_r, tb_cfg["criterion_field"], tb_cfg["solution_fields"], tol_cfg
        )

    if mode == "summary_row_suffixed":
        for g in tb_cfg.get("groups", []):
            if col_name == g["selection_field"]:
                return _check_tie_break_pair(
                    rel, row_dict_a, row_dict_r, g["criterion_field"], g["solution_fields"], tol_cfg
                )
        return None

    if mode == "grouped_winner_bool":
        if col_name != tb_cfg["selection_field"]:
            return None
        assert groups_a is not None and groups_r is not None
        gkey = tuple(row_dict_r.get(k, "") for k in tb_cfg["group_keys"])
        sel_field = tb_cfg["selection_field"]
        conv_field = tb_cfg.get("converged_field", "converged")
        est_field = tb_cfg.get("estado_field", "estado")
        crit_field = tb_cfg["criterion_field"]

        winners_a = [r for r in groups_a.get(gkey, []) if r.get(sel_field) == "True"]
        winners_r = [r for r in groups_r.get(gkey, []) if r.get(sel_field) == "True"]
        if len(winners_a) != 1 or len(winners_r) != 1:
            return (
                False,
                float("inf"),
                float("inf"),
                f"tie_break group {gkey} does not have unique winner (actual={len(winners_a)}, ref={len(winners_r)})",
            )
        wa, wr = winners_a[0], winners_r[0]
        for label, rec in (("winner_actual", wa), ("winner_ref", wr), ("row_actual", row_dict_a), ("row_ref", row_dict_r)):
            if rec.get(conv_field) != "True" or (est_field in rec and rec.get(est_field) != "ok"):
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"tie_break {label} not converged/ok in group {gkey}",
                )
        # Also verify the flipped row's own criterion ties the reference winner
        tb_spec = tol_cfg["families"].get("desempate_arranques", {})
        tie_atol = float(tb_spec.get("tie_atol", 1e-9))
        tie_rtol = float(tb_spec.get("tie_rtol", 1e-9))
        c_row = _to_float_opt(row_dict_a.get(crit_field) if va == "True" else row_dict_r.get(crit_field))
        c_wr = _to_float_opt(wr.get(crit_field))
        if c_row is None or c_wr is None:
            return (False, float("inf"), float("inf"), f"tie_break non-numeric criterion in group {gkey}")
        ok_rc, d_rc, r_rc = _within_tol(c_row, c_wr, tie_atol, tie_rtol)
        if not ok_rc:
            return (
                False,
                d_rc,
                r_rc,
                f"tie_break flipped row criterion {c_row} does not tie ref winner {c_wr} (|d|={d_rc:.3e})",
            )
        return _check_tie_break_pair(rel, wa, wr, crit_field, tb_cfg["solution_fields"], tol_cfg)

    if mode == "grouped_winner_tags":
        if col_name != tb_cfg["selection_field"]:
            return None
        assert groups_a is not None and groups_r is not None
        gkey = tuple(row_dict_r.get(k, "") for k in tb_cfg["group_keys"])
        sel_field = tb_cfg["selection_field"]
        sep = tb_cfg.get("tag_separator", ";")
        conv_field = tb_cfg.get("converged_field", "success")
        crit_field = tb_cfg["criterion_field"]

        tags_a = {t for t in va.split(sep) if t}
        tags_r = {t for t in vr.split(sep) if t}
        sym = sorted(tags_a ^ tags_r)
        if not sym:
            return (True, 0.0, 0.0, "tie_break_tag_order_only")

        max_d = 0.0
        max_r = 0.0
        for tag in sym:
            wa_list = [r for r in groups_a.get(gkey, []) if tag in {t for t in r.get(sel_field, "").split(sep) if t}]
            wr_list = [r for r in groups_r.get(gkey, []) if tag in {t for t in r.get(sel_field, "").split(sep) if t}]
            if len(wa_list) != 1 or len(wr_list) != 1:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"tie_break tag '{tag}' in group {gkey} lacks unique holder (actual={len(wa_list)}, ref={len(wr_list)})",
                )
            wa, wr = wa_list[0], wr_list[0]
            if wa.get(conv_field) != "True" or wr.get(conv_field) != "True":
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    f"tie_break tag '{tag}' holder not converged in group {gkey}",
                )
            ok_t, d_t, r_t, msg_t = _check_tie_break_pair(
                rel, wa, wr, crit_field, tb_cfg["solution_fields"], tol_cfg
            )
            if not ok_t:
                return (False, d_t, r_t, f"tag '{tag}': {msg_t}")
            if math.isfinite(d_t):
                max_d = max(max_d, d_t)
            if math.isfinite(r_t):
                max_r = max(max_r, r_t)
        return (True, max_d, max_r, f"tie_break_tags_verified({','.join(sym)}: |d|={max_d:.3e})")

    return None


def _compare_csv_bytes(
    rel: str,
    act_bytes: bytes,
    ref_bytes: bytes,
    tol_cfg: Dict[str, Any],
    known_disc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare two CSV byte payloads cell-by-cell under family tolerances."""
    act_norm = act_bytes.replace(b"\r\n", b"\n")
    ref_norm = ref_bytes.replace(b"\r\n", b"\n")
    if act_norm == ref_norm:
        return {
            "file": rel,
            "classification": "igualdad_normalizada",
            "family": "exacta",
            "max_abs": 0.0,
            "max_rel": 0.0,
            "rule": "eol_crlf_lf",
            "field_diffs": [],
            "detail": "Identical after CRLF->LF line-ending normalization.",
        }

    act_text = act_norm.decode("utf-8", errors="replace")
    ref_text = ref_norm.decode("utf-8", errors="replace")
    act_reader = list(csv.reader(io.StringIO(act_text)))
    ref_reader = list(csv.reader(io.StringIO(ref_text)))

    if not act_reader or not ref_reader:
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "family": "exacta",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "rule": "csv_empty",
            "field_diffs": [],
            "detail": "Empty CSV in actual or reference.",
        }

    if act_reader[0] != ref_reader[0]:
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "family": "exacta",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "rule": "csv_header_mismatch",
            "field_diffs": [],
            "detail": f"CSV header mismatch: actual={act_reader[0]!r} vs ref={ref_reader[0]!r}",
        }

    if len(act_reader) != len(ref_reader):
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "family": "exacta",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "rule": "csv_row_count_mismatch",
            "field_diffs": [],
            "detail": f"CSV row count mismatch: actual={len(act_reader)} vs ref={len(ref_reader)}",
        }

    header = ref_reader[0]
    field_stats: Dict[Any, Dict[str, Any]] = {}
    discrepancies: List[Dict[str, Any]] = []
    documented_discrepancies: List[Dict[str, Any]] = []
    undocumented_discrepancies: List[Dict[str, Any]] = []
    overall_max_abs = 0.0
    overall_max_rel = 0.0
    families_used: set[str] = set()

    def _register_csv_discrepancy(
        r_idx: int,
        r_dict_a: Dict[str, str],
        r_dict_r: Dict[str, str],
        c_name: str,
        v_a: str,
        v_r: str,
        f_name: str,
        r_desc: str,
        d_abs: float,
        d_rel: float,
        d_detail: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> bool:
        kpd = _match_known_csv_discrepancy(rel, r_dict_a, r_dict_r, c_name, v_a, v_r, known_disc)
        is_doc = kpd is not None
        rec: Dict[str, Any] = {
            "file": rel,
            "field": f"{c_name}[row={r_idx}]",
            "column": c_name,
            "row": r_idx,
            "family": f_name,
            "rule": r_desc,
            "actual": v_a,
            "ref": v_r,
            "abs_diff": d_abs,
            "rel_diff": d_rel,
            "classification": "discrepancia_real",
            "documentada": is_doc,
            "detail": d_detail,
        }
        if extra:
            rec.update(extra)
        if is_doc:
            assert kpd is not None
            rec["discrepancy_id"] = kpd["id"]
            rec["row_key"] = kpd["row_key"]
            documented_discrepancies.append(rec)
            _record_field_stat(
                field_stats,
                (c_name, f_name, "documented"),
                c_name,
                f_name,
                f"known_discrepancy:{kpd['id']}",
                d_abs,
                d_rel,
                passed=False,
                detail=d_detail,
                documentada=True,
            )
        else:
            if len(undocumented_discrepancies) < 50:
                undocumented_discrepancies.append(rec)
            _record_field_stat(
                field_stats,
                (c_name, f_name),
                c_name,
                f_name,
                r_desc,
                d_abs,
                d_rel,
                passed=False,
                detail=d_detail,
                documentada=False,
            )
        return is_doc

    tb_cfg = tol_cfg.get("tie_break_configs", {}).get(rel)
    guard_cfg = tol_cfg.get("unselected_row_guards", {}).get(rel)

    groups_a: Optional[Dict[Tuple[str, ...], List[Dict[str, str]]]] = None
    groups_r: Optional[Dict[Tuple[str, ...], List[Dict[str, str]]]] = None
    if tb_cfg and tb_cfg.get("mode") in ("grouped_winner_bool", "grouped_winner_tags"):
        gkeys = tb_cfg["group_keys"]
        groups_a = {}
        groups_r = {}
        for r_idx in range(1, len(ref_reader)):
            ra = act_reader[r_idx]
            rr = ref_reader[r_idx]
            if len(ra) == len(header) and len(rr) == len(header):
                da = dict(zip(header, ra))
                dr = dict(zip(header, rr))
                ka = tuple(da.get(k, "") for k in gkeys)
                kr = tuple(dr.get(k, "") for k in gkeys)
                groups_a.setdefault(ka, []).append(da)
                groups_r.setdefault(kr, []).append(dr)

    for row_idx in range(1, len(ref_reader)):
        row_a = act_reader[row_idx]
        row_r = ref_reader[row_idx]
        if len(row_a) != len(row_r):
            detail_msg = f"Row {row_idx} column count mismatch: {len(row_a)} vs {len(row_r)}"
            undocumented_discrepancies.append(
                {
                    "file": rel,
                    "field": f"row[{row_idx}]",
                    "family": "exacta",
                    "rule": "csv_col_count_mismatch",
                    "classification": "discrepancia_real",
                    "documentada": False,
                    "detail": detail_msg,
                }
            )
            _record_field_stat(
                field_stats,
                (f"row[{row_idx}]", "exacta"),
                f"row[{row_idx}]",
                "exacta",
                "csv_col_count_mismatch",
                float("inf"),
                float("inf"),
                passed=False,
                detail=detail_msg,
                documentada=False,
            )
            continue
        if row_a == row_r:
            continue

        row_dict_a = dict(zip(header, row_a))
        row_dict_r = dict(zip(header, row_r))

        row_unselected_guarded = False
        if guard_cfg is not None:
            req = guard_cfg.get("require_both_actual_and_ref", {})
            if req and all(
                row_dict_a.get(rk) == str(rv) and row_dict_r.get(rk) == str(rv)
                for rk, rv in req.items()
            ):
                row_unselected_guarded = True

        for col_idx, col_name in enumerate(header):
            va = row_a[col_idx]
            vr = row_r[col_idx]
            if va == vr:
                continue

            both_int = _is_int_token(va) and _is_int_token(vr)
            both_num = both_int or (_is_float_token(va) and _is_float_token(vr))

            # 1. Explicit non-admissible row guard (only when BOTH actual & ref are non-admissible)
            if row_unselected_guarded and guard_cfg is not None:
                gfam = guard_cfg["family"]
                families_used.add(gfam)
                d_abs, d_rel = 0.0, 0.0
                if both_num:
                    _, d_abs, d_rel = _within_tol(float(va), float(vr), 0.0, 0.0)
                _record_field_stat(
                    field_stats,
                    (col_name, gfam),
                    col_name,
                    gfam,
                    f"unselected_row_guard:{rel}->{gfam}",
                    d_abs,
                    d_rel,
                    passed=True,
                    note="unselected_or_nonadmissible_row_both_platforms",
                )
                continue

            # 2. Conditional multi-start tie-breaking (desempate_arranques)
            if tb_cfg is not None:
                tb_res = _verify_csv_tie_break(
                    rel, col_name, va, vr, row_dict_a, row_dict_r, tb_cfg, groups_a, groups_r, tol_cfg
                )
                if tb_res is not None:
                    tb_ok, tb_abs, tb_rel, tb_msg = tb_res
                    fam_name = "desempate_arranques"
                    families_used.add(fam_name)
                    if math.isfinite(tb_abs):
                        overall_max_abs = max(overall_max_abs, tb_abs)
                    if math.isfinite(tb_rel):
                        overall_max_rel = max(overall_max_rel, tb_rel)
                    disc_detail = (
                        f"{col_name} row {row_idx}: actual={va!r} vs ref={vr!r} -- {tb_msg}"
                    )
                    if tb_ok:
                        _record_field_stat(
                            field_stats,
                            (col_name, fam_name),
                            col_name,
                            fam_name,
                            f"tie_break:{tb_cfg.get('mode')}",
                            tb_abs,
                            tb_rel,
                            passed=True,
                            note=tb_msg,
                        )
                    else:
                        _register_csv_discrepancy(
                            row_idx, row_dict_a, row_dict_r, col_name, va, vr,
                            fam_name, f"tie_break:{tb_cfg.get('mode')}", tb_abs, tb_rel, disc_detail,
                        )
                    continue

            # 3. Standard numeric cells (and converged_status integer codes)
            if both_num:
                fam_name, fam_spec, rule_desc = _match_rule(
                    rel, col_name, tol_cfg, row_dict=row_dict_r, is_integer=both_int
                )
                if fam_spec.get("kind") == "converged_status":
                    allowed = set(int(x) for x in fam_spec.get("allowed_values", []))
                    req_conv = bool(fam_spec.get("require_converged", True))
                    conv_ok = (
                        (not req_conv)
                        or (
                            row_dict_a.get("converged") == "True"
                            and row_dict_r.get("converged") == "True"
                            and row_dict_a.get("estado") == "ok"
                            and row_dict_r.get("estado") == "ok"
                        )
                    )
                    ok = both_int and (int(va) in allowed) and (int(vr) in allowed) and conv_ok
                    diff_abs, diff_rel = (0.0, 0.0) if ok else (abs(float(va) - float(vr)), float("inf"))
                    families_used.add(fam_name)
                    disc_detail = (
                        f"{col_name} row {row_idx}: status={va} vs {vr} "
                        f"(allowed={sorted(allowed)}, conv_ok={conv_ok})"
                    )
                    if ok:
                        _record_field_stat(
                            field_stats,
                            (col_name, fam_name),
                            col_name,
                            fam_name,
                            rule_desc,
                            diff_abs,
                            diff_rel,
                            passed=True,
                            note="converged_status_code_diff_allowed",
                        )
                    else:
                        _register_csv_discrepancy(
                            row_idx, row_dict_a, row_dict_r, col_name, va, vr,
                            fam_name, rule_desc, diff_abs, diff_rel, disc_detail,
                        )
                    continue

                fa, fr = float(va), float(vr)
                eff_atol = float(fam_spec["atol"])
                eff_rtol = float(fam_spec["rtol"])
                if fam_spec.get("kind") == "operand_scaled":
                    op_col = str(fam_spec.get("operand_column", ""))
                    op_rtol = float(fam_spec.get("operand_rtol", 0.0))
                    op_val = _to_float_opt(row_dict_r.get(op_col))
                    if op_val is not None and math.isfinite(op_val):
                        eff_atol = eff_atol + op_rtol * abs(op_val)
                ok, diff_abs, diff_rel = _within_tol(fa, fr, eff_atol, eff_rtol)
                families_used.add(fam_name)
                if math.isfinite(diff_abs):
                    overall_max_abs = max(overall_max_abs, diff_abs)
                if math.isfinite(diff_rel):
                    overall_max_rel = max(overall_max_rel, diff_rel)

                disc_detail = (
                    f"{col_name} row {row_idx}: actual={va} vs ref={vr} "
                    f"(|d|={diff_abs:.3e}, rel={diff_rel:.3e}, family={fam_name})"
                )
                if ok:
                    _record_field_stat(
                        field_stats,
                        (col_name, fam_name),
                        col_name,
                        fam_name,
                        rule_desc,
                        diff_abs,
                        diff_rel,
                        passed=True,
                    )
                else:
                    _register_csv_discrepancy(
                        row_idx, row_dict_a, row_dict_r, col_name, va, vr,
                        fam_name, rule_desc, diff_abs, diff_rel, disc_detail,
                        extra={"atol": eff_atol, "rtol": eff_rtol},
                    )
                continue

            # 4. Compound "a / b" numeric cells (e.g. tablas/tabla_suplemento_S13.csv)
            m_a = _COMPOUND_SLASH_RE.match(va)
            m_r = _COMPOUND_SLASH_RE.match(vr)
            if m_a and m_r:
                fam_name, fam_spec, rule_desc = _match_rule(
                    rel, col_name, tol_cfg, row_dict=row_dict_r, is_integer=False
                )
                atol = float(fam_spec["atol"])
                rtol = float(fam_spec["rtol"])
                ok1, d1, r1 = _within_tol(float(m_a.group(1)), float(m_r.group(1)), atol, rtol)
                ok2, d2, r2 = _within_tol(float(m_a.group(2)), float(m_r.group(2)), atol, rtol)
                ok = ok1 and ok2
                diff_abs = max(d1, d2)
                diff_rel = max(r1, r2)
                families_used.add(fam_name)
                if math.isfinite(diff_abs):
                    overall_max_abs = max(overall_max_abs, diff_abs)
                if math.isfinite(diff_rel):
                    overall_max_rel = max(overall_max_rel, diff_rel)
                disc_detail = (
                    f"{col_name} row {row_idx} (compound a/b): actual={va!r} vs ref={vr!r} "
                    f"(|d|={diff_abs:.3e}, rel={diff_rel:.3e}, family={fam_name})"
                )
                if ok:
                    _record_field_stat(
                        field_stats,
                        (col_name, fam_name),
                        col_name,
                        fam_name,
                        f"{rule_desc}:compound_slash",
                        diff_abs,
                        diff_rel,
                        passed=True,
                        note="compound_slash_pair",
                    )
                else:
                    _register_csv_discrepancy(
                        row_idx, row_dict_a, row_dict_r, col_name, va, vr,
                        fam_name, f"{rule_desc}:compound_slash", diff_abs, diff_rel, disc_detail,
                    )
                continue

            # 5. JSON-encoded strings inside CSV cells (inicio_punto, intentos_fallidos, reopt_vs_libre)
            if (va.startswith("{") and vr.startswith("{")) or (va.startswith("[") and vr.startswith("[")):
                try:
                    ja = json.loads(va)
                    jr = json.loads(vr)
                except Exception:
                    ja = jr = None
                if ja is not None and jr is not None:
                    nested_stats: Dict[Any, Dict[str, Any]] = {}
                    nested_discs: List[Dict[str, Any]] = []
                    nested_fams: set[str] = set()
                    _compare_json_values(
                        rel, col_name, ja, jr, tol_cfg, nested_stats, nested_discs, nested_fams
                    )
                    families_used.update(nested_fams)
                    for n_st in nested_stats.values():
                        n_key = (n_st["field"], n_st["family"])
                        if math.isfinite(n_st["max_abs"]):
                            overall_max_abs = max(overall_max_abs, n_st["max_abs"])
                        if math.isfinite(n_st["max_rel"]):
                            overall_max_rel = max(overall_max_rel, n_st["max_rel"])
                        _record_field_stat(
                            field_stats,
                            n_key,
                            n_st["field"],
                            n_st["family"],
                            n_st["rule"],
                            n_st["max_abs"],
                            n_st["max_rel"],
                            passed=n_st["passed"],
                            detail=n_st.get("detail"),
                            note=n_st.get("note", "json_in_csv"),
                        )
                    for nd in nested_discs:
                        if len(undocumented_discrepancies) < 50:
                            nd_copy = dict(nd)
                            nd_copy["file"] = rel
                            nd_copy["field"] = f"{nd['field']}[row={row_idx}]"
                            nd_copy["classification"] = "discrepancia_real"
                            nd_copy["documentada"] = False
                            nd_copy["detail"] = f"row {row_idx} {nd['detail']}"
                            undocumented_discrepancies.append(nd_copy)
                    continue

            # 6. Non-numeric tokens
            fam_name, fam_spec, rule_desc = _match_rule(
                rel, col_name, tol_cfg, row_dict=row_dict_r, is_integer=False
            )
            if fam_spec.get("kind") == "diagnostic_hash" and fam_spec.get("allow_mismatch", False):
                families_used.add(fam_name)
                _record_field_stat(
                    field_stats,
                    (col_name, fam_name),
                    col_name,
                    fam_name,
                    rule_desc,
                    0.0,
                    0.0,
                    passed=True,
                    note="diagnostic_hash_mismatch_allowed",
                )
            else:
                disc_detail = f"Non-numeric token mismatch in {col_name} row {row_idx}: {va!r} vs {vr!r}"
                _register_csv_discrepancy(
                    row_idx, row_dict_a, row_dict_r, col_name, va, vr,
                    "exacta", "non_numeric_exact", float("inf"), float("inf"), disc_detail,
                )

    discrepancies = undocumented_discrepancies + documented_discrepancies
    if discrepancies:
        all_documented = (len(undocumented_discrepancies) == 0 and len(documented_discrepancies) > 0)
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "documentada": all_documented,
            "family": sorted(families_used)[0] if len(families_used) == 1 else ",".join(sorted(families_used)) or "exacta",
            "max_abs": overall_max_abs,
            "max_rel": overall_max_rel,
            "rule": discrepancies[0].get("rule", "discrepancia_real"),
            "field_diffs": list(field_stats.values()),
            "discrepancies": discrepancies,
            "documented_discrepancies": documented_discrepancies,
            "undocumented_discrepancies": undocumented_discrepancies,
            "detail": discrepancies[0]["detail"],
        }

    return {
        "file": rel,
        "classification": "equivalencia_numerica",
        "family": ",".join(sorted(families_used)) if families_used else "por_defecto",
        "max_abs": overall_max_abs,
        "max_rel": overall_max_rel,
        "rule": "tolerances.json",
        "field_diffs": list(field_stats.values()),
        "detail": (
            f"All differing cells within family tolerances "
            f"(fields={len(field_stats)}, max_abs={overall_max_abs:.3e}, max_rel={overall_max_rel:.3e})."
        ),
    }


def _resolve_embedded_hash_sibling(
    rel: str,
    key_path: str,
    tol_cfg: Dict[str, Any],
) -> Optional[str]:
    """Resolve sibling relative output path for an embedded SHA-256 key, or None."""
    emb_cfg = tol_cfg.get("embedded_hash_configs", {}).get(rel)
    if not isinstance(emb_cfg, dict):
        return None
    for pfx, target_dir in emb_cfg.items():
        if key_path.startswith(pfx + "."):
            filename = key_path[len(pfx) + 1 :]
            if not filename or "/" in filename or "\\" in filename or ".." in filename:
                return None
            return f"{str(target_dir).rstrip('/')}/{filename}"
    return None


def _verify_embedded_output_hash(
    rel: str,
    key_path: str,
    act_val: str,
    ref_val: str,
    tol_cfg: Dict[str, Any],
    field_stats: Dict[Any, Dict[str, Any]],
    discrepancies: List[Dict[str, Any]],
    families_used: set[str],
    actual_dir: Optional[Path] = None,
    ref_dir: Optional[Path] = None,
    known_disc: Optional[Dict[str, Any]] = None,
    sibling_status_cache: Optional[Dict[str, Tuple[str, bool]]] = None,
    _visiting: Optional[set[str]] = None,
    documented_discrepancies: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Verify an embedded SHA-256 key against the sibling output file produced in the same run.

    Passes as ``equivalencia_numerica`` ONLY if:
      (a) sibling output path resolves from ``key_path``, exists, and ``act_val`` equals
          ``sha256_file(actual_dir / sib_rel)`` exactly; AND
      (b) sibling file is NOT an undocumented ``discrepancia_real`` (if sibling is a
          documented ``discrepancia_real``, this key inherits ``documentada=True``).
    """
    fam_name = "hash_embebido_de_salida"
    families_used.add(fam_name)

    def _fail(rule_name: str, detail_msg: str, is_doc: bool = False) -> None:
        _record_field_stat(
            field_stats,
            (key_path, fam_name, "documented" if is_doc else "undocumented"),
            key_path,
            fam_name,
            rule_name,
            float("inf"),
            float("inf"),
            passed=False,
            detail=detail_msg,
            documentada=is_doc,
        )
        rec = {
            "file": rel,
            "field": key_path,
            "column": key_path,
            "family": fam_name,
            "rule": rule_name,
            "actual": act_val,
            "ref": ref_val,
            "classification": "discrepancia_real",
            "documentada": is_doc,
            "detail": detail_msg,
        }
        discrepancies.append(rec)
        if is_doc and documented_discrepancies is not None:
            documented_discrepancies.append(rec)

    sib_rel = _resolve_embedded_hash_sibling(rel, key_path, tol_cfg)
    if sib_rel is None or actual_dir is None or ref_dir is None:
        _fail(
            "embedded_hash_unresolved",
            f"JSON '{key_path}': could not resolve sibling output file for embedded SHA-256 "
            f"(actual={act_val!r} vs ref={ref_val!r}).",
        )
        return

    sib_act = actual_dir / sib_rel
    sib_ref = ref_dir / sib_rel
    if not sib_act.is_file():
        _fail(
            "embedded_hash_missing_sibling",
            f"JSON '{key_path}': sibling output file '{sib_rel}' not found in actual output.",
        )
        return
    if not sib_ref.is_file():
        _fail(
            "embedded_hash_missing_ref_sibling",
            f"JSON '{key_path}': sibling reference file '{sib_rel}' not found in reference.",
        )
        return

    real_sha = sha256_file(sib_act)
    if act_val != real_sha:
        _fail(
            "embedded_hash_mismatch_actual",
            f"JSON '{key_path}': embedded sha256={act_val!r} does not match actual sibling "
            f"'{sib_rel}' sha256={real_sha!r}.",
        )
        return

    cache = sibling_status_cache if sibling_status_cache is not None else {}
    visiting = set(_visiting) if _visiting is not None else set()
    if sib_rel in cache:
        sib_cls, sib_doc = cache[sib_rel]
    else:
        if sib_rel in visiting:
            _fail(
                "embedded_hash_cycle",
                f"JSON '{key_path}': cyclic embedded hash dependency involving '{sib_rel}'.",
            )
            return
        sib_res = compare_data_file(
            sib_rel,
            sib_act,
            sib_ref,
            tol_cfg,
            known_disc=known_disc,
            actual_dir=actual_dir,
            ref_dir=ref_dir,
            sibling_status_cache=cache,
            _visiting=visiting | {rel, sib_rel},
        )
        sib_cls = str(sib_res["classification"])
        sib_doc = bool(sib_res.get("documentada") is True)
        cache[sib_rel] = (sib_cls, sib_doc)

    if sib_cls == "discrepancia_real":
        if sib_doc:
            _fail(
                f"embedded_hash_sibling_documented:{sib_rel}",
                f"JSON '{key_path}': embedded sha256 matches actual '{sib_rel}', which is a "
                f"documented discrepancia_real (inherited documentada=true).",
                is_doc=True,
            )
        else:
            _fail(
                f"embedded_hash_sibling_discrepancy:{sib_rel}",
                f"JSON '{key_path}': embedded sha256 matches actual '{sib_rel}', but sibling "
                f"'{sib_rel}' is an undocumented discrepancia_real.",
                is_doc=False,
            )
        return

    _record_field_stat(
        field_stats,
        (key_path, fam_name),
        key_path,
        fam_name,
        f"embedded_hash_verified:{sib_rel}",
        0.0,
        0.0,
        passed=True,
        note=f"embedded_sha256_matches_sibling({sib_rel}, sibling_class={sib_cls})",
    )


def _compare_json_candidatos_list(
    rel: str,
    key_path: str,
    act_list: List[Dict[str, Any]],
    ref_list: List[Dict[str, Any]],
    tb_cfg: Dict[str, Any],
    tol_cfg: Dict[str, Any],
    field_stats: Dict[Any, Dict[str, Any]],
    discrepancies: List[Dict[str, Any]],
    families_used: set[str],
    actual_dir: Optional[Path] = None,
    ref_dir: Optional[Path] = None,
    known_disc: Optional[Dict[str, Any]] = None,
    sibling_status_cache: Optional[Dict[str, Tuple[str, bool]]] = None,
    _visiting: Optional[set[str]] = None,
    documented_discrepancies: Optional[List[Dict[str, Any]]] = None,
) -> None:
    gkey_name = tb_cfg["group_key"]
    sel_field = tb_cfg["selection_field"]
    conv_field = tb_cfg.get("converged_field", "success")
    crit_field = tb_cfg["criterion_field"]
    sol_fields = tb_cfg["solution_fields"]

    groups_a: Dict[Any, List[Dict[str, Any]]] = {}
    groups_r: Dict[Any, List[Dict[str, Any]]] = {}
    for item in act_list:
        groups_a.setdefault(item.get(gkey_name), []).append(item)
    for item in ref_list:
        groups_r.setdefault(item.get(gkey_name), []).append(item)

    for idx, (va, vr) in enumerate(zip(act_list, ref_list)):
        item_path = f"{key_path}[{idx}]"
        if va == vr:
            continue
        if not (isinstance(va, dict) and isinstance(vr, dict)):
            _compare_json_values(
                rel, item_path, va, vr, tol_cfg, field_stats, discrepancies, families_used,
                actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
                sibling_status_cache=sibling_status_cache, _visiting=_visiting,
                documented_discrepancies=documented_discrepancies,
            )
            continue

        all_keys = sorted(set(va.keys()) | set(vr.keys()))
        for k in all_keys:
            sub_path = f"{item_path}.{k}"
            if k not in va:
                detail_msg = f"Missing JSON key '{sub_path}' in actual."
                discrepancies.append(
                    {"field": sub_path, "family": "exacta", "rule": "json_missing_key", "documentada": False, "detail": detail_msg}
                )
                _record_field_stat(
                    field_stats, (sub_path, "exacta"), sub_path, "exacta", "json_missing_key",
                    float("inf"), float("inf"), passed=False, detail=detail_msg, documentada=False,
                )
            elif k not in vr:
                detail_msg = f"Unexpected extra JSON key '{sub_path}' in actual."
                discrepancies.append(
                    {"field": sub_path, "family": "exacta", "rule": "json_extra_key", "documentada": False, "detail": detail_msg}
                )
                _record_field_stat(
                    field_stats, (sub_path, "exacta"), sub_path, "exacta", "json_extra_key",
                    float("inf"), float("inf"), passed=False, detail=detail_msg, documentada=False,
                )
            elif k == sel_field and va[k] != vr[k]:
                tags_a = set(va[k]) if isinstance(va[k], list) else {str(va[k])}
                tags_r = set(vr[k]) if isinstance(vr[k], list) else {str(vr[k])}
                sym = sorted(tags_a ^ tags_r)
                gval = vr.get(gkey_name)
                ok_all = True
                max_d = 0.0
                max_r = 0.0
                fail_msg = ""
                for tag in sym:
                    wa_list = [c for c in groups_a.get(gval, []) if tag in (c.get(sel_field) or [])]
                    wr_list = [c for c in groups_r.get(gval, []) if tag in (c.get(sel_field) or [])]
                    if len(wa_list) != 1 or len(wr_list) != 1:
                        ok_all = False
                        fail_msg = f"tag '{tag}' at {gkey_name}={gval} lacks unique holder (actual={len(wa_list)}, ref={len(wr_list)})"
                        break
                    wa, wr = wa_list[0], wr_list[0]
                    if wa.get(conv_field) is not True or wr.get(conv_field) is not True:
                        ok_all = False
                        fail_msg = f"tag '{tag}' holder not converged at {gkey_name}={gval}"
                        break
                    ok_t, d_t, r_t, msg_t = _check_tie_break_pair(rel, wa, wr, crit_field, sol_fields, tol_cfg)
                    if not ok_t:
                        ok_all = False
                        fail_msg = f"tag '{tag}': {msg_t}"
                        break
                    if math.isfinite(d_t):
                        max_d = max(max_d, d_t)
                    if math.isfinite(r_t):
                        max_r = max(max_r, r_t)
                fam_name = "desempate_arranques"
                families_used.add(fam_name)
                disc_detail = f"JSON '{sub_path}': {va[k]!r} vs {vr[k]!r} -- {fail_msg}"
                _record_field_stat(
                    field_stats,
                    (sub_path, fam_name),
                    sub_path,
                    fam_name,
                    "tie_break:json_candidatos_tags",
                    max_d if ok_all else float("inf"),
                    max_r if ok_all else float("inf"),
                    passed=ok_all,
                    detail=None if ok_all else disc_detail,
                    note=f"tie_break_tags_verified({','.join(sym)}: |d|={max_d:.3e})" if ok_all else None,
                    documentada=None if ok_all else False,
                )
                if not ok_all and len(discrepancies) < 25:
                    discrepancies.append(
                        {
                            "field": sub_path,
                            "family": fam_name,
                            "rule": "tie_break:json_candidatos_tags",
                            "documentada": False,
                            "detail": disc_detail,
                        }
                    )
            else:
                _compare_json_values(
                    rel, sub_path, va[k], vr[k], tol_cfg, field_stats, discrepancies, families_used,
                    actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
                    sibling_status_cache=sibling_status_cache, _visiting=_visiting,
                    documented_discrepancies=documented_discrepancies,
                )


def _compare_json_values(
    rel: str,
    key_path: str,
    act_val: Any,
    ref_val: Any,
    tol_cfg: Dict[str, Any],
    field_stats: Dict[Any, Dict[str, Any]],
    discrepancies: List[Dict[str, Any]],
    families_used: set[str],
    actual_dir: Optional[Path] = None,
    ref_dir: Optional[Path] = None,
    known_disc: Optional[Dict[str, Any]] = None,
    sibling_status_cache: Optional[Dict[str, Tuple[str, bool]]] = None,
    _visiting: Optional[set[str]] = None,
    documented_discrepancies: Optional[List[Dict[str, Any]]] = None,
) -> None:
    if act_val == ref_val and type(act_val) is type(ref_val):
        return

    tb_cfg = tol_cfg.get("tie_break_configs", {}).get(rel)

    if isinstance(act_val, dict) and isinstance(ref_val, dict):
        all_keys = sorted(set(act_val.keys()) | set(ref_val.keys()))
        for k in all_keys:
            sub_path = f"{key_path}.{k}" if key_path else k
            if k not in act_val:
                detail_msg = f"Missing JSON key '{sub_path}' in actual."
                discrepancies.append(
                    {
                        "field": sub_path,
                        "family": "exacta",
                        "rule": "json_missing_key",
                        "documentada": False,
                        "detail": detail_msg,
                    }
                )
                _record_field_stat(
                    field_stats, (sub_path, "exacta"), sub_path, "exacta", "json_missing_key",
                    float("inf"), float("inf"), passed=False, detail=detail_msg, documentada=False,
                )
            elif k not in ref_val:
                detail_msg = f"Unexpected extra JSON key '{sub_path}' in actual."
                discrepancies.append(
                    {
                        "field": sub_path,
                        "family": "exacta",
                        "rule": "json_extra_key",
                        "documentada": False,
                        "detail": detail_msg,
                    }
                )
                _record_field_stat(
                    field_stats, (sub_path, "exacta"), sub_path, "exacta", "json_extra_key",
                    float("inf"), float("inf"), passed=False, detail=detail_msg, documentada=False,
                )
            elif (
                tb_cfg is not None
                and tb_cfg.get("mode") == "json_summary_dict"
                and k == tb_cfg["selection_field"]
                and act_val[k] != ref_val[k]
                and tb_cfg["criterion_field"] in act_val
                and tb_cfg["criterion_field"] in ref_val
            ):
                tb_ok, tb_abs, tb_rel, tb_msg = _check_tie_break_pair(
                    rel, act_val, ref_val, tb_cfg["criterion_field"], tb_cfg["solution_fields"], tol_cfg
                )
                fam_name = "desempate_arranques"
                families_used.add(fam_name)
                disc_detail = f"JSON '{sub_path}': {act_val[k]!r} vs {ref_val[k]!r} -- {tb_msg}"
                _record_field_stat(
                    field_stats,
                    (sub_path, fam_name),
                    sub_path,
                    fam_name,
                    "tie_break:json_summary_dict",
                    tb_abs,
                    tb_rel,
                    passed=tb_ok,
                    detail=None if tb_ok else disc_detail,
                    note=tb_msg if tb_ok else None,
                    documentada=None if tb_ok else False,
                )
                if not tb_ok and len(discrepancies) < 25:
                    discrepancies.append(
                        {
                            "field": sub_path,
                            "family": fam_name,
                            "rule": "tie_break:json_summary_dict",
                            "documentada": False,
                            "detail": disc_detail,
                        }
                    )
            else:
                _compare_json_values(
                    rel, sub_path, act_val[k], ref_val[k], tol_cfg, field_stats, discrepancies, families_used,
                    actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
                    sibling_status_cache=sibling_status_cache, _visiting=_visiting,
                    documented_discrepancies=documented_discrepancies,
                )
        return

    if isinstance(act_val, list) and isinstance(ref_val, list):
        if len(act_val) != len(ref_val):
            detail_msg = f"JSON list length mismatch at '{key_path}': {len(act_val)} vs {len(ref_val)}."
            discrepancies.append(
                {
                    "field": key_path,
                    "family": "exacta",
                    "rule": "json_list_len_mismatch",
                    "documentada": False,
                    "detail": detail_msg,
                }
            )
            _record_field_stat(
                field_stats, (key_path, "exacta"), key_path, "exacta", "json_list_len_mismatch",
                float("inf"), float("inf"), passed=False, detail=detail_msg, documentada=False,
            )
            return
        if (
            tb_cfg is not None
            and tb_cfg.get("mode") == "json_candidatos_tags"
            and (key_path == tb_cfg["list_key"] or key_path.endswith("." + tb_cfg["list_key"]))
            and all(isinstance(x, dict) for x in act_val)
            and all(isinstance(x, dict) for x in ref_val)
        ):
            _compare_json_candidatos_list(
                rel, key_path, act_val, ref_val, tb_cfg, tol_cfg, field_stats, discrepancies, families_used,
                actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
                sibling_status_cache=sibling_status_cache, _visiting=_visiting,
                documented_discrepancies=documented_discrepancies,
            )
            return
        for idx, (va, vr) in enumerate(zip(act_val, ref_val)):
            _compare_json_values(
                rel, f"{key_path}[{idx}]", va, vr, tol_cfg, field_stats, discrepancies, families_used,
                actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
                sibling_status_cache=sibling_status_cache, _visiting=_visiting,
                documented_discrepancies=documented_discrepancies,
            )
        return

    if isinstance(act_val, bool) or isinstance(ref_val, bool):
        if act_val != ref_val or type(act_val) is not type(ref_val):
            detail_msg = f"Boolean mismatch at '{key_path}': {act_val!r} vs {ref_val!r}."
            discrepancies.append(
                {
                    "field": key_path,
                    "family": "exacta",
                    "rule": "json_bool_mismatch",
                    "documentada": False,
                    "detail": detail_msg,
                }
            )
            _record_field_stat(
                field_stats, (key_path, "exacta"), key_path, "exacta", "json_bool_mismatch",
                float("inf"), float("inf"), passed=False, detail=detail_msg, documentada=False,
            )
        return

    if isinstance(act_val, (int, float)) and isinstance(ref_val, (int, float)):
        both_int = isinstance(act_val, int) and isinstance(ref_val, int)
        fam_name, fam_spec, rule_desc = _match_rule(
            rel, key_path, tol_cfg, row_dict=None, is_integer=both_int
        )
        ok, diff_abs, diff_rel = _within_tol(
            float(act_val), float(ref_val), float(fam_spec["atol"]), float(fam_spec["rtol"])
        )
        families_used.add(fam_name)
        disc_detail = (
            f"JSON '{key_path}': actual={act_val} vs ref={ref_val} "
            f"(|d|={diff_abs:.3e}, rel={diff_rel:.3e}, family={fam_name})"
        )
        _record_field_stat(
            field_stats,
            (key_path, fam_name),
            key_path,
            fam_name,
            rule_desc,
            diff_abs,
            diff_rel,
            passed=ok,
            detail=None if ok else disc_detail,
            documentada=None if ok else False,
        )
        if not ok and len(discrepancies) < 25:
            discrepancies.append(
                {
                    "field": key_path,
                    "family": fam_name,
                    "rule": rule_desc,
                    "actual": act_val,
                    "ref": ref_val,
                    "abs_diff": diff_abs,
                    "rel_diff": diff_rel,
                    "documentada": False,
                    "detail": disc_detail,
                }
            )
        return

    if isinstance(act_val, str) and isinstance(ref_val, str):
        fam_name, fam_spec, rule_desc = _match_rule(
            rel, key_path, tol_cfg, row_dict=None, is_integer=False
        )
        if fam_spec.get("kind") == "diagnostic_hash" and fam_spec.get("allow_mismatch", False):
            families_used.add(fam_name)
            _record_field_stat(
                field_stats,
                (key_path, fam_name),
                key_path,
                fam_name,
                rule_desc,
                0.0,
                0.0,
                passed=True,
                note="diagnostic_hash_mismatch_allowed",
            )
            return
        if fam_spec.get("kind") == "embedded_output_hash":
            _verify_embedded_output_hash(
                rel,
                key_path,
                act_val,
                ref_val,
                tol_cfg,
                field_stats,
                discrepancies,
                families_used,
                actual_dir=actual_dir,
                ref_dir=ref_dir,
                known_disc=known_disc,
                sibling_status_cache=sibling_status_cache,
                _visiting=_visiting,
                documented_discrepancies=documented_discrepancies,
            )
            return

    detail_msg = f"JSON value mismatch at '{key_path}': {act_val!r} vs {ref_val!r}."
    discrepancies.append(
        {
            "field": key_path,
            "family": "exacta",
            "rule": "json_value_mismatch",
            "documentada": False,
            "detail": detail_msg,
        }
    )
    _record_field_stat(
        field_stats, (key_path, "exacta"), key_path, "exacta", "json_value_mismatch",
        float("inf"), float("inf"), passed=False, detail=detail_msg, documentada=False,
    )


def _compare_json_bytes(
    rel: str,
    act_bytes: bytes,
    ref_bytes: bytes,
    tol_cfg: Dict[str, Any],
    actual_dir: Optional[Path] = None,
    ref_dir: Optional[Path] = None,
    known_disc: Optional[Dict[str, Any]] = None,
    sibling_status_cache: Optional[Dict[str, Tuple[str, bool]]] = None,
    _visiting: Optional[set[str]] = None,
) -> Dict[str, Any]:
    act_norm = act_bytes.replace(b"\r\n", b"\n")
    ref_norm = ref_bytes.replace(b"\r\n", b"\n")
    if act_norm == ref_norm:
        return {
            "file": rel,
            "classification": "igualdad_normalizada",
            "family": "exacta",
            "max_abs": 0.0,
            "max_rel": 0.0,
            "rule": "eol_crlf_lf",
            "field_diffs": [],
            "detail": "Identical after CRLF->LF line-ending normalization.",
        }

    try:
        j_act = json.loads(act_norm.decode("utf-8"))
        j_ref = json.loads(ref_norm.decode("utf-8"))
    except Exception as exc:
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "family": "exacta",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "rule": "json_parse_error",
            "field_diffs": [],
            "detail": f"JSON parse error: {exc}",
        }

    field_stats: Dict[Any, Dict[str, Any]] = {}
    discrepancies: List[Dict[str, Any]] = []
    documented_discrepancies: List[Dict[str, Any]] = []
    families_used: set[str] = set()
    _compare_json_values(
        rel, "", j_act, j_ref, tol_cfg, field_stats, discrepancies, families_used,
        actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
        sibling_status_cache=sibling_status_cache, _visiting=_visiting,
        documented_discrepancies=documented_discrepancies,
    )

    max_abs = max((s["max_abs"] for s in field_stats.values() if math.isfinite(s["max_abs"])), default=0.0)
    max_rel = max((s["max_rel"] for s in field_stats.values() if math.isfinite(s["max_rel"])), default=0.0)

    if discrepancies:
        undoc_discs = [d for d in discrepancies if d.get("documentada") is not True]
        all_documented = (len(undoc_discs) == 0 and len(documented_discrepancies) > 0)
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "documentada": all_documented,
            "family": ",".join(sorted(families_used)) or "exacta",
            "max_abs": max_abs,
            "max_rel": max_rel,
            "rule": discrepancies[0].get("rule", "discrepancia_real"),
            "field_diffs": list(field_stats.values()),
            "discrepancies": discrepancies,
            "documented_discrepancies": documented_discrepancies,
            "undocumented_discrepancies": undoc_discs,
            "detail": discrepancies[0]["detail"],
        }
    if not field_stats:
        return {
            "file": rel,
            "classification": "igualdad_normalizada",
            "family": "exacta",
            "max_abs": 0.0,
            "max_rel": 0.0,
            "rule": "json_equivalent_formatting",
            "field_diffs": [],
            "detail": "Parsed JSON objects are identical.",
        }
    return {
        "file": rel,
        "classification": "equivalencia_numerica",
        "family": ",".join(sorted(families_used)),
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rule": "tolerances.json",
        "field_diffs": list(field_stats.values()),
        "detail": (
            f"All differing JSON fields within family tolerances "
            f"(fields={len(field_stats)}, max_abs={max_abs:.3e}, max_rel={max_rel:.3e})."
        ),
    }


def _printed_ulp(tok: str) -> float:
    """Return 1 unit in the last printed digit of a numeric string token."""
    s = tok.strip().lstrip("+-")
    if "e" in s or "E" in s:
        mant, exp_s = re.split(r"[eE]", s, maxsplit=1)
        exp = int(exp_s)
    else:
        mant = s
        exp = 0
    if "." in mant:
        decimals = len(mant.split(".", 1)[1])
    else:
        decimals = 0
    return float(10.0 ** (exp - decimals))


def _load_sibling_json(parent: Optional[Path], name: str, cache: Dict[str, Any]) -> Optional[Any]:
    if parent is None:
        return None
    if name in cache:
        return cache[name]
    p = parent / name
    if not p.is_file():
        cache[name] = None
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        data = None
    cache[name] = data
    return data


def _load_sibling_csv(parent: Optional[Path], name: str, cache: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    if parent is None:
        return None
    if name in cache:
        return cache[name]
    p = parent / name
    if not p.is_file():
        cache[name] = None
        return None
    try:
        text = p.read_bytes().replace(b"\r\n", b"\n").decode("utf-8", errors="replace")
        rows = list(csv.DictReader(io.StringIO(text)))
    except Exception:
        rows = None
    cache[name] = rows
    return rows


def _resolve_md_sibling_token(
    rel: str,
    parser_name: str,
    section: str,
    line_r: str,
    tok_start: int,
    actual_parent: Optional[Path],
    ref_parent: Optional[Path],
    cache_a: Dict[str, Any],
    cache_r: Dict[str, Any],
) -> Optional[Tuple[str, str, float, float]]:
    """Locate ``(sib_rel, sib_key, raw_a, raw_r)`` for a printed numeric token in ``datos/*.md``."""
    if not rel.startswith("datos/"):
        return None
    if actual_parent is None or ref_parent is None:
        return None

    if parser_name == "pareados_resumen_md":
        ja = _load_sibling_json(actual_parent, "resumen.json", cache_a)
        jr = _load_sibling_json(ref_parent, "resumen.json", cache_r)
        if not isinstance(ja, dict) or not isinstance(jr, dict):
            return None
        sec_m = re.match(r"^##\s+(P1|E1|E2)\b", section)
        if not sec_m:
            return None
        sec_key = sec_m.group(1)

        prefix = line_r[:tok_start]
        km = re.search(r"([A-Za-z0-9_]+)=\s*$", prefix)
        if not km:
            return None
        raw_field = km.group(1)
        jkey = "error_mc" if raw_field == "errMC" else raw_field

        stripped = line_r.strip()
        # Case A: standard summary line ("D_gamma_global  media=... desv=... q05=...")
        m_std = re.match(r"^([A-Za-z0-9_]+)\s+", stripped)
        if m_std and not stripped.startswith("["):
            metric = m_std.group(1)
            ra = ja.get("resumenes", {}).get(sec_key, {}).get(metric, {}).get(jkey)
            rr = jr.get("resumenes", {}).get(sec_key, {}).get(metric, {}).get(jkey)
            if isinstance(ra, (int, float)) and isinstance(rr, (int, float)):
                return (
                    "datos/pareados/resumen.json",
                    f"resumenes.{sec_key}.{metric}.{jkey}",
                    float(ra),
                    float(rr),
                )

        # Case B: population line ("[pop n=...] contraste_D_gamma media=... | contraste_D_beta media=...")
        m_pop = re.match(r"^\[([A-Za-z0-9_]+)\s+n=", stripped)
        if m_pop:
            pop = m_pop.group(1)
            seg = prefix.split("|")[-1]
            m_met = re.search(r"\b(contraste_D_(?:gamma|beta))\b", seg)
            if m_met:
                metric = m_met.group(1)
                ra = ja.get("resumenes", {}).get(sec_key, {}).get("poblaciones", {}).get(pop, {}).get(metric, {}).get(jkey)
                rr = jr.get("resumenes", {}).get(sec_key, {}).get("poblaciones", {}).get(pop, {}).get(metric, {}).get(jkey)
                if isinstance(ra, (int, float)) and isinstance(rr, (int, float)):
                    return (
                        "datos/pareados/resumen.json",
                        f"resumenes.{sec_key}.poblaciones.{pop}.{metric}.{jkey}",
                        float(ra),
                        float(rr),
                    )
        return None

    if parser_name == "v15_tabla_suplementaria_md":
        if not line_r.lstrip().startswith("|"):
            return None
        # Locate which pipe-delimited column (0-based) contains tok_start
        pipe_positions = [m.start() for m in re.finditer(r"\|", line_r)]
        if len(pipe_positions) < 2:
            return None
        col_idx = -1
        for i in range(len(pipe_positions) - 1):
            if pipe_positions[i] < tok_start < pipe_positions[i + 1]:
                col_idx = i
                break
        if col_idx < 0:
            return None
        cells = [
            line_r[pipe_positions[i] + 1 : pipe_positions[i + 1]].strip()
            for i in range(len(pipe_positions) - 1)
        ]

        ja = _load_sibling_json(actual_parent, "resumen.json", cache_a)
        jr = _load_sibling_json(ref_parent, "resumen.json", cache_r)

        if "Diferencias ascendente" in section and isinstance(ja, dict) and isinstance(jr, dict):
            col_map = {1: "max_abs_diff_gamma", 2: "max_abs_diff_beta", 3: "max_abs_diff_rss"}
            jkey = col_map.get(col_idx)
            if jkey and cells:
                clave = cells[0]
                ra = ja.get("recorridos_resumen", {}).get(clave, {}).get(jkey)
                rr = jr.get("recorridos_resumen", {}).get(clave, {}).get(jkey)
                if isinstance(ra, (int, float)) and isinstance(rr, (int, float)):
                    return (
                        "datos/v15_diagnostico_termico/resumen.json",
                        f"recorridos_resumen.{clave}.{jkey}",
                        float(ra),
                        float(rr),
                    )

        if "Mínimos discretos" in section and isinstance(ja, dict) and isinstance(jr, dict):
            col_map = {
                1: "Tc_min_discreto",
                2: "rss_min_discreto",
                3: "Tc_optimo_continuo",
                4: "rss_optimo_continuo",
            }
            jkey = col_map.get(col_idx)
            m_cfg = re.match(r"^N=([0-9.]+),\s*([0-9-]+)$", cells[0]) if cells else None
            if jkey and m_cfg:
                clave = f"Hc/10-38/N={m_cfg.group(1)}/{m_cfg.group(2)}"
                ra = ja.get("por_ventana", {}).get(clave, {}).get(jkey)
                rr = jr.get("por_ventana", {}).get(clave, {}).get(jkey)
                if isinstance(ra, (int, float)) and isinstance(rr, (int, float)):
                    return (
                        "datos/v15_diagnostico_termico/resumen.json",
                        f"por_ventana.{clave}.{jkey}",
                        float(ra),
                        float(rr),
                    )

        if "Cambios de signo" in section and isinstance(ja, dict) and isinstance(jr, dict):
            col_map = {2: "D_gamma_izq", 3: "D_gamma_der"}
            jkey = col_map.get(col_idx)
            if jkey and cells:
                nk = f"N={cells[0]}"
                ca = ja.get("por_N", {}).get(nk, {}).get("cambios_final", {}).get("cambios_signo", [])
                cr = jr.get("por_N", {}).get(nk, {}).get("cambios_final", {}).get("cambios_signo", [])
                if ca and cr:
                    ra, rr = ca[0].get(jkey), cr[0].get(jkey)
                    if isinstance(ra, (int, float)) and isinstance(rr, (int, float)):
                        return (
                            "datos/v15_diagnostico_termico/resumen.json",
                            f"por_N.{nk}.cambios_final.cambios_signo[0].{jkey}",
                            float(ra),
                            float(rr),
                        )

        if "Coincidencia a 24 K" in section:
            col_map = {1: "delta_gamma", 2: "delta_beta", 3: "delta_rss_rel"}
            jkey = col_map.get(col_idx)
            m_cfg = re.match(r"^N=([0-9.]+),\s*([0-9-]+)$", cells[0]) if cells else None
            if jkey and m_cfg:
                rows_a = _load_sibling_csv(actual_parent, "coincidencia_24K.csv", cache_a)
                rows_r = _load_sibling_csv(ref_parent, "coincidencia_24K.csv", cache_r)
                if rows_a and rows_r:
                    n_target = float(m_cfg.group(1))
                    w_target = m_cfg.group(2)
                    ra_row = next(
                        (r for r in rows_a if abs(float(r.get("N", -999)) - n_target) < 1e-6 and r.get("ventana") == w_target),
                        None,
                    )
                    rr_row = next(
                        (r for r in rows_r if abs(float(r.get("N", -999)) - n_target) < 1e-6 and r.get("ventana") == w_target),
                        None,
                    )
                    if ra_row is not None and rr_row is not None:
                        fa = _to_float_opt(ra_row.get(jkey))
                        fr = _to_float_opt(rr_row.get(jkey))
                        if fa is not None and fr is not None:
                            return (
                                "datos/v15_diagnostico_termico/coincidencia_24K.csv",
                                jkey,
                                fa,
                                fr,
                            )

        if "Coste descriptivo" in section and isinstance(ja, dict) and isinstance(jr, dict):
            col_map = {2: "Tc_min_discreto", 3: "R_w_24K"}
            jkey = col_map.get(col_idx)
            if jkey and len(cells) >= 2:
                n_target = _to_float_opt(cells[0])
                w_target = cells[1]
                if n_target is not None:
                    ra_item = next(
                        (r for r in ja.get("rw_24K", []) if abs(float(r.get("N", -999)) - n_target) < 1e-6 and r.get("ventana") == w_target),
                        None,
                    )
                    rr_item = next(
                        (r for r in jr.get("rw_24K", []) if abs(float(r.get("N", -999)) - n_target) < 1e-6 and r.get("ventana") == w_target),
                        None,
                    )
                    if ra_item is not None and rr_item is not None:
                        ra, rr = ra_item.get(jkey), rr_item.get(jkey)
                        if isinstance(ra, (int, float)) and isinstance(rr, (int, float)):
                            return (
                                "datos/v15_diagnostico_termico/resumen.json",
                                f"rw_24K.{jkey}",
                                float(ra),
                                float(rr),
                            )
        return None

    return None


def compare_markdown_with_tolerances(
    rel: str,
    act_bytes: bytes,
    ref_bytes: bytes,
    tol_cfg: Dict[str, Any],
    actual_parent: Optional[Path] = None,
    ref_parent: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare Markdown/text files: EOL -> declared noise-floor bounds -> sibling-verified (datos/ only) -> token-level."""
    act_norm = act_bytes.replace(b"\r\n", b"\n")
    ref_norm = ref_bytes.replace(b"\r\n", b"\n")
    if act_norm == ref_norm:
        return {
            "file": rel,
            "classification": "igualdad_normalizada",
            "family": "exacta",
            "max_abs": 0.0,
            "max_rel": 0.0,
            "rule": "eol_crlf_lf",
            "field_diffs": [],
            "detail": "Identical after CRLF->LF line-ending normalization.",
        }

    la = act_norm.decode("utf-8", errors="replace").splitlines()
    lr = ref_norm.decode("utf-8", errors="replace").splitlines()
    if len(la) != len(lr):
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "family": "tablas_impresas",
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "rule": "line_count_mismatch",
            "field_diffs": [],
            "detail": f"Line count mismatch: actual={len(la)} vs ref={len(lr)}.",
        }

    nf_patterns = [
        p for p in tol_cfg.get("table_noise_floor_patterns", [])
        if fnmatch.fnmatch(rel, p.get("file_pattern", ""))
    ]
    md_sib_cfg = (
        tol_cfg.get("markdown_sibling_sources", {}).get(rel)
        if rel.startswith("datos/")
        else None
    )
    sib_cache_a: Dict[str, Any] = {}
    sib_cache_r: Dict[str, Any] = {}

    field_diffs: List[Dict[str, Any]] = []
    discrepancies: List[Dict[str, Any]] = []
    noise_floor_exceptions: List[Dict[str, Any]] = []
    max_abs = 0.0
    max_rel = 0.0
    families_used: set[str] = set()
    current_section = ""

    for lineno, (sa, sr) in enumerate(zip(la, lr), 1):
        if sr.startswith("## "):
            current_section = sr.strip()
        if sa == sr:
            continue

        # Check declared noise-floor line pattern first (e.g., S22 / tabla_s15 S0 footnote)
        matched_nf = None
        for nfp in nf_patterns:
            if nfp["line_contains"] in sr and nfp["line_contains"] in sa:
                matched_nf = nfp
                break

        toks_a = _NUM_TOKEN_RE.split(sa)
        toks_r = _NUM_TOKEN_RE.split(sr)
        matches_a = list(_NUM_TOKEN_RE.finditer(sa))
        matches_r = list(_NUM_TOKEN_RE.finditer(sr))
        nums_a = [float(m.group(0)) for m in matches_a]
        nums_r = [float(m.group(0)) for m in matches_r]

        if toks_a != toks_r or len(nums_a) != len(nums_r):
            detail_msg = f"Non-numeric text mismatch at line {lineno}: {sa[:100]!r} vs {sr[:100]!r}"
            discrepancies.append(
                {
                    "field": f"line[{lineno}]",
                    "family": "exacta",
                    "rule": "text_token_mismatch",
                    "detail": detail_msg,
                }
            )
            field_diffs.append(
                {
                    "field": f"line[{lineno}]",
                    "family": "exacta",
                    "rule": "text_token_mismatch",
                    "max_abs": float("inf"),
                    "max_rel": float("inf"),
                    "passed": False,
                    "detail": detail_msg,
                }
            )
            continue

        if matched_nf is not None:
            bounds = matched_nf.get("bounds", [])
            if len(nums_a) == len(bounds):
                all_nf_ok = True
                for b_idx, (va, vr, bspec) in enumerate(zip(nums_a, nums_r, bounds)):
                    scale = float(bspec["scale"])
                    atol = float(bspec["atol"])
                    scaled_a, scaled_r = va * scale, vr * scale
                    diff_abs = abs(scaled_a - scaled_r)
                    diff_rel = diff_abs / abs(scaled_r) if scaled_r != 0.0 else 0.0
                    ok = diff_abs <= atol
                    max_abs = max(max_abs, diff_abs)
                    max_rel = max(max_rel, diff_rel)
                    families_used.add(matched_nf["family"])
                    detail_msg = (
                        f"Noise-floor bound '{bspec['name']}' at line {lineno}: "
                        f"actual={scaled_a:.3e} vs ref={scaled_r:.3e} (atol={atol:.1e})"
                    )
                    rec = {
                        "field": f"line[{lineno}].{bspec['name']}",
                        "family": matched_nf["family"],
                        "rule": f"table_noise_floor:{rel}",
                        "actual": scaled_a,
                        "ref": scaled_r,
                        "max_abs": diff_abs,
                        "max_rel": diff_rel,
                        "passed": ok,
                        "detail": detail_msg,
                    }
                    field_diffs.append(rec)
                    if ok:
                        noise_floor_exceptions.append(rec)
                    else:
                        all_nf_ok = False
                        discrepancies.append(
                            {
                                "field": rec["field"],
                                "family": matched_nf["family"],
                                "rule": rec["rule"],
                                "detail": detail_msg,
                            }
                        )
                if all_nf_ok:
                    continue

        fam_name_default, fam_spec_default, rule_desc_default = _match_rule(rel, f"line[{lineno}]", tol_cfg)
        for n_idx, (ma, mr) in enumerate(zip(matches_a, matches_r)):
            tok_a_str = ma.group(0)
            tok_r_str = mr.group(0)
            va = float(tok_a_str)
            vr = float(tok_r_str)
            if va == vr and tok_a_str == tok_r_str:
                continue

            # Sibling-verified boundary rounding / family check (strictly datos/*.md only; NEVER tablas/)
            if md_sib_cfg is not None:
                sib = _resolve_md_sibling_token(
                    rel,
                    str(md_sib_cfg.get("parser", "")),
                    current_section,
                    sr,
                    mr.start(),
                    actual_parent,
                    ref_parent,
                    sib_cache_a,
                    sib_cache_r,
                )
                if sib is None:
                    diff_abs = abs(va - vr)
                    diff_rel = diff_abs / abs(vr) if vr != 0.0 else (0.0 if diff_abs == 0.0 else float("inf"))
                    detail_msg = (
                        f"Line {lineno} token {n_idx}: actual={tok_a_str} vs ref={tok_r_str} "
                        f"-- unrounded sibling source not located (discrepancia_real)"
                    )
                    families_used.add("redondeo_frontera_md")
                    field_diffs.append(
                        {
                            "field": f"line[{lineno}].num[{n_idx}]",
                            "family": "redondeo_frontera_md",
                            "rule": "md_sibling_not_found",
                            "max_abs": diff_abs,
                            "max_rel": diff_rel,
                            "passed": False,
                            "detail": detail_msg,
                        }
                    )
                    discrepancies.append(
                        {
                            "field": f"line[{lineno}].num[{n_idx}]",
                            "family": "redondeo_frontera_md",
                            "rule": "md_sibling_not_found",
                            "detail": detail_msg,
                        }
                    )
                    continue

                sib_rel, sib_key, raw_a, raw_r = sib
                sib_fam_name, sib_fam_spec, _ = _match_rule(
                    sib_rel, sib_key, tol_cfg, row_dict=None, is_integer=False
                )
                sib_atol = float(sib_fam_spec["atol"])
                sib_rtol = float(sib_fam_spec["rtol"])
                raw_ok, raw_abs, raw_rel = _within_tol(raw_a, raw_r, sib_atol, sib_rtol)
                ulp_a = _printed_ulp(tok_a_str)
                ulp_r = _printed_ulp(tok_r_str)
                round_a_ok = abs(va - raw_a) <= 0.55 * ulp_a + 1e-14 * max(1.0, abs(raw_a))
                round_r_ok = abs(vr - raw_r) <= 0.55 * ulp_r + 1e-14 * max(1.0, abs(raw_r))
                diff_abs = abs(va - vr)
                diff_rel = diff_abs / abs(vr) if vr != 0.0 else (0.0 if diff_abs == 0.0 else float("inf"))
                is_1ulp = diff_abs <= 1.01 * max(ulp_a, ulp_r)
                within_sib_fam, _, _ = _within_tol(va, vr, sib_atol, sib_rtol)
                ok = bool(raw_ok and round_a_ok and round_r_ok and (is_1ulp or within_sib_fam))
                used_fam = "redondeo_frontera_md" if (ok and is_1ulp) else sib_fam_name
                used_rule = f"md_sibling_verified:{sib_rel}:{sib_key}"
                families_used.add(used_fam)
                if math.isfinite(diff_abs):
                    max_abs = max(max_abs, diff_abs)
                if math.isfinite(diff_rel):
                    max_rel = max(max_rel, diff_rel)
                detail_msg = (
                    f"Line {lineno} token {n_idx}: actual={tok_a_str} vs ref={tok_r_str} "
                    f"(|d|={diff_abs:.3e}, rel={diff_rel:.3e}, sibling={sib_rel}:{sib_key} "
                    f"raw_a={raw_a!r} raw_r={raw_r!r} raw_ok={raw_ok} round_ok={round_a_ok and round_r_ok} "
                    f"is_1ulp={is_1ulp} family={used_fam})"
                )
                field_diffs.append(
                    {
                        "field": f"line[{lineno}].num[{n_idx}]",
                        "family": used_fam,
                        "rule": used_rule,
                        "max_abs": diff_abs,
                        "max_rel": diff_rel,
                        "passed": ok,
                        "detail": detail_msg,
                    }
                )
                if not ok:
                    discrepancies.append(
                        {
                            "field": f"line[{lineno}].num[{n_idx}]",
                            "family": used_fam,
                            "rule": used_rule,
                            "detail": detail_msg,
                        }
                    )
                continue

            atol = float(fam_spec_default["atol"])
            rtol = float(fam_spec_default["rtol"])
            ok, diff_abs, diff_rel = _within_tol(va, vr, atol, rtol)
            families_used.add(fam_name_default)
            if math.isfinite(diff_abs):
                max_abs = max(max_abs, diff_abs)
            if math.isfinite(diff_rel):
                max_rel = max(max_rel, diff_rel)
            detail_msg = (
                f"Line {lineno} token {n_idx}: actual={tok_a_str} vs ref={tok_r_str} "
                f"(|d|={diff_abs:.3e}, rel={diff_rel:.3e}, family={fam_name_default})"
            )
            field_diffs.append(
                {
                    "field": f"line[{lineno}].num[{n_idx}]",
                    "family": fam_name_default,
                    "rule": rule_desc_default,
                    "max_abs": diff_abs,
                    "max_rel": diff_rel,
                    "passed": ok,
                    "detail": detail_msg,
                }
            )
            if not ok:
                discrepancies.append(
                    {
                        "field": f"line[{lineno}].num[{n_idx}]",
                        "family": fam_name_default,
                        "rule": rule_desc_default,
                        "detail": detail_msg,
                    }
                )

    if discrepancies:
        return {
            "file": rel,
            "classification": "discrepancia_real",
            "family": ",".join(sorted(families_used)) or "tablas_impresas",
            "max_abs": max_abs,
            "max_rel": max_rel,
            "rule": discrepancies[0].get("rule", "discrepancia_real"),
            "field_diffs": field_diffs,
            "discrepancies": discrepancies,
            "noise_floor_exceptions": noise_floor_exceptions,
            "detail": discrepancies[0]["detail"],
        }

    return {
        "file": rel,
        "classification": "equivalencia_numerica",
        "family": ",".join(sorted(families_used)) or "por_defecto",
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rule": "tolerances.json",
        "field_diffs": field_diffs,
        "noise_floor_exceptions": noise_floor_exceptions,
        "detail": (
            f"Markdown numeric tokens within declared family tolerances "
            f"(diffs={len(field_diffs)}, max_abs={max_abs:.3e}, max_rel={max_rel:.3e})."
        ),
    }


def compare_data_file(
    rel: str,
    p_act: Path,
    p_ref: Path,
    tol_cfg: Dict[str, Any],
    known_disc: Optional[Dict[str, Any]] = None,
    actual_dir: Optional[Path] = None,
    ref_dir: Optional[Path] = None,
    sibling_status_cache: Optional[Dict[str, Tuple[str, bool]]] = None,
    _visiting: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Compare a single data file against reference and classify into one of 4 classes."""
    act_raw = p_act.read_bytes()
    ref_raw = p_ref.read_bytes()
    if act_raw == ref_raw:
        return {
            "file": rel,
            "classification": "identidad_binaria",
            "family": "exacta",
            "max_abs": 0.0,
            "max_rel": 0.0,
            "rule": "sha256_exact",
            "field_diffs": [],
            "detail": "Byte-for-byte identical.",
        }

    if rel.endswith(".csv.gz"):
        try:
            act_dec = gzip.decompress(act_raw)
            ref_dec = gzip.decompress(ref_raw)
        except Exception as exc:
            return {
                "file": rel,
                "classification": "discrepancia_real",
                "family": "exacta",
                "max_abs": float("inf"),
                "max_rel": float("inf"),
                "rule": "gzip_error",
                "field_diffs": [],
                "detail": f"Gzip decompress error: {exc}",
            }
        if act_dec == ref_dec:
            return {
                "file": rel,
                "classification": "igualdad_normalizada",
                "family": "exacta",
                "max_abs": 0.0,
                "max_rel": 0.0,
                "rule": "gzip_stream_identical",
                "field_diffs": [],
                "detail": "Decompressed CSV payload identical (gzip header/compression bytes differ).",
            }
        return _compare_csv_bytes(rel, act_dec, ref_dec, tol_cfg, known_disc=known_disc)

    ext = Path(rel).suffix.lower()
    if ext == ".csv":
        return _compare_csv_bytes(rel, act_raw, ref_raw, tol_cfg, known_disc=known_disc)
    if ext == ".json":
        return _compare_json_bytes(
            rel, act_raw, ref_raw, tol_cfg,
            actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
            sibling_status_cache=sibling_status_cache, _visiting=_visiting,
        )
    if ext in (".md", ".tex", ".txt"):
        return compare_markdown_with_tolerances(
            rel, act_raw, ref_raw, tol_cfg, actual_parent=p_act.parent, ref_parent=p_ref.parent
        )

    return {
        "file": rel,
        "classification": "discrepancia_real",
        "family": "exacta",
        "max_abs": float("inf"),
        "max_rel": float("inf"),
        "rule": "binary_mismatch",
        "field_diffs": [],
        "detail": (
            f"Binary file mismatch: actual={sha256_file(p_act)[:12]}... "
            f"ref={sha256_file(p_ref)[:12]}..."
        ),
    }


def _compare_procedencia_densidad(
    actual_path: Path, ref_path: Path
) -> List[Dict[str, Any]]:
    diffs: List[Dict[str, Any]] = []
    act = json.loads(actual_path.read_text(encoding="utf-8"))
    ref = json.loads(ref_path.read_text(encoding="utf-8"))

    all_keys = sorted(set(act.keys()) | set(ref.keys()))
    for k in all_keys:
        if k in ref and k not in act:
            if k == "recibo_promocion":
                diffs.append(
                    {
                        "file": PROC_DENSIDAD_REL,
                        "field": k,
                        "classification": "eliminado_administrativo",
                        "detail": "Private quarantine receipt check removed from public package.",
                    }
                )
            else:
                diffs.append(
                    {
                        "file": PROC_DENSIDAD_REL,
                        "field": k,
                        "classification": "discrepancia_real",
                        "detail": f"Missing expected key '{k}' in actual output.",
                    }
                )
        elif k in act and k not in ref:
            if k == "calculo_densidad" and isinstance(act[k], dict):
                cd = act[k]
                rho_calc = cd.get("densidad_calculada_g_cm3")
                ok_flag = cd.get("coincide_con_registrada")
                if (
                    isinstance(rho_calc, (int, float))
                    and ok_flag is True
                    and abs(float(rho_calc) - RHO_RECORDED) <= RHO_TOL
                ):
                    diffs.append(
                        {
                            "file": PROC_DENSIDAD_REL,
                            "field": k,
                            "classification": "agregado_calculo_densidad",
                            "detail": (
                                f"Reproducible density calculation added: "
                                f"rho_calc={rho_calc:.8f} g/cm^3 "
                                f"(|diff|={abs(float(rho_calc) - RHO_RECORDED):.2e} <= {RHO_TOL:.1e})."
                            ),
                        }
                    )
                else:
                    diffs.append(
                        {
                            "file": PROC_DENSIDAD_REL,
                            "field": k,
                            "classification": "discrepancia_real",
                            "detail": f"Invalid or out-of-tolerance calculo_densidad: {cd!r}",
                        }
                    )
            else:
                diffs.append(
                    {
                        "file": PROC_DENSIDAD_REL,
                        "field": k,
                        "classification": "discrepancia_real",
                        "detail": f"Unexpected added key '{k}' in actual output.",
                    }
                )
        else:
            if act[k] != ref[k]:
                diffs.append(
                    {
                        "file": PROC_DENSIDAD_REL,
                        "field": k,
                        "classification": "discrepancia_real",
                        "detail": f"Value mismatch for '{k}': actual={act[k]!r} vs ref={ref[k]!r}",
                    }
                )
    return diffs


def _compare_verif_procedencia(
    actual_path: Path, ref_path: Path
) -> List[Dict[str, Any]]:
    diffs: List[Dict[str, Any]] = []
    act = json.loads(actual_path.read_text(encoding="utf-8"))
    ref = json.loads(ref_path.read_text(encoding="utf-8"))

    all_keys = sorted(set(act.keys()) | set(ref.keys()))
    for k in all_keys:
        if k in ref and k not in act:
            if k == "cota_secante_demag.json":
                diffs.append(
                    {
                        "file": PROC_VERIF_REL,
                        "field": k,
                        "classification": "eliminado_administrativo",
                        "detail": "Unused legacy file cota_secante_demag.json excluded from package.",
                    }
                )
            else:
                diffs.append(
                    {
                        "file": PROC_VERIF_REL,
                        "field": k,
                        "classification": "discrepancia_real",
                        "detail": f"Missing input provenance entry '{k}'.",
                    }
                )
        elif k in act and k not in ref:
            diffs.append(
                {
                    "file": PROC_VERIF_REL,
                    "field": k,
                    "classification": "discrepancia_real",
                    "detail": f"Unexpected added input provenance entry '{k}'.",
                }
            )
        else:
            a_entry = act[k]
            r_entry = ref[k]
            if not isinstance(a_entry, dict) or not isinstance(r_entry, dict):
                diffs.append(
                    {
                        "file": PROC_VERIF_REL,
                        "field": k,
                        "classification": "discrepancia_real",
                        "detail": f"Malformed entry for '{k}'.",
                    }
                )
                continue
            if a_entry.get("sha256") != r_entry.get("sha256"):
                diffs.append(
                    {
                        "file": PROC_VERIF_REL,
                        "field": f"{k}.sha256",
                        "classification": "discrepancia_real",
                        "detail": (
                            f"SHA-256 mismatch for '{k}': "
                            f"actual={a_entry.get('sha256')} vs ref={r_entry.get('sha256')}"
                        ),
                    }
                )
            a_ruta = a_entry.get("ruta", "")
            r_ruta = r_entry.get("ruta", "")
            if a_ruta != r_ruta:
                expected_reloc = f"inputs/{Path(r_ruta).name}"
                if a_ruta == expected_reloc:
                    diffs.append(
                        {
                            "file": PROC_VERIF_REL,
                            "field": f"{k}.ruta",
                            "classification": "ruta_reubicada",
                            "detail": f"Relocated input path to '{a_ruta}' (identical SHA-256).",
                        }
                    )
                else:
                    diffs.append(
                        {
                            "file": PROC_VERIF_REL,
                            "field": f"{k}.ruta",
                            "classification": "discrepancia_real",
                            "detail": f"Unexpected path '{a_ruta}' (expected '{expected_reloc}').",
                        }
                    )
    return diffs


def compare_reference(
    actual_dir: Path,
    ref_dir: Path,
    full_expected: bool = False,
    equivalence: Optional[str] = None,
    tolerances_path: Optional[Path] = None,
    known_discrepancies_path: Optional[Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    if not actual_dir.is_dir():
        raise SystemExit(f"ERROR: actual output directory not found: {actual_dir}")
    if not ref_dir.is_dir():
        raise SystemExit(f"ERROR: reference directory not found: {ref_dir}")

    eq_mode = equivalence if equivalence is not None else default_equivalence_mode()
    if eq_mode not in ("strict", "numeric"):
        raise SystemExit(f"ERROR: invalid equivalence mode: {eq_mode!r}")

    tol_path = tolerances_path if tolerances_path is not None else DEFAULT_TOLERANCES_PATH
    tol_cfg = load_tolerances(tol_path)
    known_disc = (
        load_known_discrepancies(known_discrepancies_path)
        if eq_mode == "numeric"
        else None
    )

    actual_datos = actual_dir / "datos"
    ref_datos = ref_dir / "datos"
    if not actual_datos.is_dir():
        raise SystemExit(f"ERROR: no datos/ directory found under {actual_dir}")
    if not ref_datos.is_dir():
        raise SystemExit(f"ERROR: no datos/ directory found under {ref_dir}")

    actual_files = sorted(
        p.relative_to(actual_dir).as_posix()
        for p in actual_datos.rglob("*")
        if p.is_file()
    )
    ref_files = sorted(
        p.relative_to(ref_dir).as_posix()
        for p in ref_datos.rglob("*")
        if p.is_file()
    )
    ref_set = set(ref_files)

    byte_identical: List[str] = []
    normalized_files: List[Dict[str, Any]] = []
    numeric_equiv_files: List[Dict[str, Any]] = []
    field_diffs: List[Dict[str, Any]] = []
    documented_discrepancy_files: List[Dict[str, Any]] = []
    documented_discrepancy_cells: List[Dict[str, Any]] = []
    unexpected_files: List[Dict[str, Any]] = []
    resumen_checked_blocks: Dict[str, Any] = {}
    sibling_status_cache: Dict[str, Tuple[str, bool]] = {}

    for rel in actual_files:
        p_act = actual_dir / rel
        p_ref = ref_dir / rel

        if rel == PROC_DENSIDAD_REL:
            if not p_ref.is_file():
                unexpected_files.append(
                    {
                        "file": rel,
                        "classification": "discrepancia_real",
                        "detail": "Missing reference file for procedencia_densidad.json",
                    }
                )
            else:
                field_diffs.extend(_compare_procedencia_densidad(p_act, p_ref))
            continue

        if rel == RESUMEN_REL:
            if not p_ref.is_file():
                unexpected_files.append(
                    {
                        "file": rel,
                        "classification": "discrepancia_real",
                        "detail": "Missing reference resumen_ejecucion.json",
                    }
                )
                continue

            j_act = json.loads(p_act.read_text(encoding="utf-8"))
            j_ref = json.loads(p_ref.read_text(encoding="utf-8"))
            if not isinstance(j_act, dict) or not isinstance(j_ref, dict):
                unexpected_files.append(
                    {
                        "file": rel,
                        "classification": "discrepancia_real",
                        "detail": "Malformed resumen_ejecucion.json (top-level object is not a dict).",
                    }
                )
                continue

            if full_expected:
                top_keys = sorted((set(j_act.keys()) | set(j_ref.keys())) - {"resumen"})
                for tk in top_keys:
                    if tk not in j_act:
                        unexpected_files.append(
                            {
                                "file": rel,
                                "field": tk,
                                "classification": "discrepancia_real",
                                "detail": f"Missing top-level metadata key '{tk}' in resumen_ejecucion.json.",
                            }
                        )
                    elif tk not in j_ref:
                        unexpected_files.append(
                            {
                                "file": rel,
                                "field": tk,
                                "classification": "discrepancia_real",
                                "detail": f"Unexpected extra top-level metadata key '{tk}' in resumen_ejecucion.json.",
                            }
                        )
                    elif j_act[tk] != j_ref[tk]:
                        unexpected_files.append(
                            {
                                "file": rel,
                                "field": tk,
                                "classification": "discrepancia_real",
                                "detail": (
                                    f"Top-level metadata mismatch for '{tk}' in resumen_ejecucion.json: "
                                    f"actual={j_act[tk]!r} vs ref={j_ref[tk]!r}"
                                ),
                            }
                        )

            act_res = j_act.get("resumen")
            ref_res = j_ref.get("resumen")
            if not isinstance(act_res, dict) or not isinstance(ref_res, dict):
                unexpected_files.append(
                    {
                        "file": rel,
                        "field": "resumen",
                        "classification": "discrepancia_real",
                        "detail": "Missing or malformed 'resumen' mapping in resumen_ejecucion.json.",
                    }
                )
                continue

            blocks_to_check = (
                sorted(set(act_res.keys()) | set(ref_res.keys()))
                if full_expected
                else sorted(act_res.keys())
            )
            any_block_numeric = False
            any_block_failed = False
            for blk in blocks_to_check:
                if blk not in act_res:
                    resumen_checked_blocks[blk] = False
                    any_block_failed = True
                    unexpected_files.append(
                        {
                            "file": rel,
                            "field": f"resumen.{blk}",
                            "classification": "discrepancia_real",
                            "detail": f"Expected block '{blk}' missing from resumen_ejecucion.json in full run.",
                        }
                    )
                elif blk not in ref_res:
                    resumen_checked_blocks[blk] = False
                    any_block_failed = True
                    unexpected_files.append(
                        {
                            "file": rel,
                            "field": f"resumen.{blk}",
                            "classification": "discrepancia_real",
                            "detail": f"Unexpected extra block '{blk}' in resumen_ejecucion.json.",
                        }
                    )
                elif act_res[blk] == ref_res[blk]:
                    resumen_checked_blocks[blk] = True
                else:
                    if eq_mode == "numeric":
                        fstats: Dict[Any, Dict[str, Any]] = {}
                        bdiscs: List[Dict[str, Any]] = []
                        bdoc_discs: List[Dict[str, Any]] = []
                        bfams: set[str] = set()
                        _compare_json_values(
                            rel, f"resumen.{blk}", act_res[blk], ref_res[blk], tol_cfg,
                            fstats, bdiscs, bfams,
                            actual_dir=actual_dir, ref_dir=ref_dir, known_disc=known_disc,
                            sibling_status_cache=sibling_status_cache,
                            documented_discrepancies=bdoc_discs,
                        )
                        if not bdiscs:
                            resumen_checked_blocks[blk] = "equivalencia_numerica"
                            any_block_numeric = True
                        else:
                            bundoc = [d for d in bdiscs if d.get("documentada") is not True]
                            if not bundoc and bdoc_discs:
                                resumen_checked_blocks[blk] = "discrepancia_real_documentada"
                                any_block_failed = True
                                documented_discrepancy_cells.extend(bdoc_discs)
                                documented_discrepancy_files.append(
                                    {
                                        "file": rel,
                                        "field": bdoc_discs[0].get("field", f"resumen.{blk}"),
                                        "classification": "discrepancia_real",
                                        "documentada": True,
                                        "family": ",".join(sorted(bfams)) or "exacta",
                                        "discrepancies": bdoc_discs,
                                        "detail": bdoc_discs[0]["detail"],
                                    }
                                )
                            else:
                                resumen_checked_blocks[blk] = False
                                any_block_failed = True
                                first_disc = bundoc[0] if bundoc else bdiscs[0]
                                unexpected_files.append(
                                    {
                                        "file": rel,
                                        "field": first_disc.get("field", f"resumen.{blk}"),
                                        "classification": "discrepancia_real",
                                        "documentada": False,
                                        "family": first_disc.get("family", ",".join(sorted(bfams)) or "exacta"),
                                        "discrepancies": bundoc or bdiscs,
                                        "detail": first_disc["detail"],
                                    }
                                )
                    else:
                        resumen_checked_blocks[blk] = False
                        any_block_failed = True
                        unexpected_files.append(
                            {
                                "file": rel,
                                "field": f"resumen.{blk}",
                                "classification": "discrepancia_real",
                                "detail": f"resumen_ejecucion.json block '{blk}' differs from reference.",
                            }
                        )

            if full_expected and not any_block_failed:
                if sha256_file(p_act) == sha256_file(p_ref):
                    byte_identical.append(rel)
                elif eq_mode == "numeric":
                    if any_block_numeric:
                        numeric_equiv_files.append(
                            {
                                "file": rel,
                                "classification": "equivalencia_numerica",
                                "detail": "resumen_ejecucion.json blocks numerically equivalent within family tolerances.",
                            }
                        )
                    else:
                        normalized_files.append(
                            {
                                "file": rel,
                                "classification": "igualdad_normalizada",
                                "detail": "resumen_ejecucion.json identical after EOL normalization.",
                            }
                        )
            continue

        if rel not in ref_set:
            unexpected_files.append(
                {
                    "file": rel,
                    "classification": "discrepancia_real",
                    "detail": "Extra output file not present in reference/datos/.",
                }
            )
            continue

        res = compare_data_file(
            rel, p_act, p_ref, tol_cfg, known_disc=known_disc,
            actual_dir=actual_dir, ref_dir=ref_dir,
            sibling_status_cache=sibling_status_cache,
        )
        cls = res["classification"]
        sibling_status_cache[rel] = (cls, bool(res.get("documentada") is True))
        if cls == "identidad_binaria":
            byte_identical.append(rel)
        elif cls == "igualdad_normalizada":
            if eq_mode == "numeric":
                normalized_files.append(res)
            else:
                unexpected_files.append(
                    {
                        "file": rel,
                        "classification": "igualdad_normalizada",
                        "strict_failed": True,
                        "detail": f"EOL/normalized match rejected in strict mode: {res['detail']}",
                    }
                )
        elif cls == "equivalencia_numerica":
            if eq_mode == "numeric":
                numeric_equiv_files.append(res)
            else:
                unexpected_files.append(
                    {
                        "file": rel,
                        "classification": "equivalencia_numerica",
                        "strict_failed": True,
                        "family": res.get("family"),
                        "max_abs": res.get("max_abs"),
                        "max_rel": res.get("max_rel"),
                        "detail": f"Numerical equivalence rejected in strict mode: {res['detail']}",
                    }
                )
        else:
            if eq_mode == "numeric" and res.get("documentada") is True:
                doc_cells = res.get("documented_discrepancies", [])
                documented_discrepancy_cells.extend(doc_cells)
                documented_discrepancy_files.append(
                    {
                        "file": rel,
                        "classification": "discrepancia_real",
                        "documentada": True,
                        "family": res.get("family"),
                        "max_abs": res.get("max_abs"),
                        "max_rel": res.get("max_rel"),
                        "n_documented_cells": len(doc_cells),
                        "discrepancy_ids": sorted({c["discrepancy_id"] for c in doc_cells if "discrepancy_id" in c}),
                        "detail": res["detail"],
                    }
                )
            else:
                res_discs = res.get("undocumented_discrepancies") or res.get("discrepancies") or []
                first_field = res_discs[0].get("field") if res_discs else None
                entry_u: Dict[str, Any] = {
                    "file": rel,
                    "classification": "discrepancia_real",
                    "documentada": False,
                    "family": res.get("family"),
                    "max_abs": res.get("max_abs"),
                    "max_rel": res.get("max_rel"),
                    "detail": res["detail"],
                }
                if first_field:
                    entry_u["field"] = first_field
                if res_discs:
                    entry_u["discrepancies"] = res_discs
                unexpected_files.append(entry_u)

    missing_files: List[str] = []
    if full_expected:
        missing_files = sorted(ref_set - set(actual_files))
        for rel in missing_files:
            unexpected_files.append(
                {
                    "file": rel,
                    "classification": "discrepancia_real",
                    "detail": "Expected reference file missing in full run.",
                }
            )

    # Field-by-field comparison for verificacion/procedencia.json
    p_verif_act = actual_dir / PROC_VERIF_REL
    p_verif_ref = ref_dir / PROC_VERIF_REL
    if p_verif_act.is_file() and p_verif_ref.is_file():
        field_diffs.extend(_compare_verif_procedencia(p_verif_act, p_verif_ref))
    else:
        if full_expected and not p_verif_act.is_file():
            unexpected_files.append(
                {
                    "file": PROC_VERIF_REL,
                    "classification": "discrepancia_real",
                    "detail": "Actual verificacion/procedencia.json is missing in full run.",
                }
            )
        if (p_verif_act.is_file() or full_expected) and not p_verif_ref.is_file():
            unexpected_files.append(
                {
                    "file": PROC_VERIF_REL,
                    "classification": "discrepancia_real",
                    "detail": "Reference verificacion/procedencia.json is missing.",
                }
            )

    all_classified = field_diffs + normalized_files + numeric_equiv_files + documented_discrepancy_files + unexpected_files
    n_admin_elim = sum(1 for d in field_diffs if d["classification"] == "eliminado_administrativo")
    n_admin_reloc = sum(1 for d in field_diffs if d["classification"] == "ruta_reubicada")
    n_admin_dens = sum(1 for d in field_diffs if d["classification"] == "agregado_calculo_densidad")
    n_field_disc = sum(1 for d in field_diffs if d["classification"] == "discrepancia_real")
    n_unexp_disc = sum(1 for d in unexpected_files if d["classification"] == "discrepancia_real")
    n_doc_disc = len(documented_discrepancy_files)
    n_strict_reject = sum(1 for d in unexpected_files if d.get("strict_failed"))
    n_undoc_disc = n_field_disc + n_unexp_disc
    n_discrepancia_real = n_undoc_disc + n_doc_disc
    n_failing = n_undoc_disc + n_strict_reject

    # Internal consistency invariant: every discrepancia_real counted in summary
    # must appear in classified_differences with a non-empty detail.
    classified_real = [d for d in all_classified if d.get("classification") == "discrepancia_real"]
    if len(classified_real) != n_discrepancia_real:
        raise AssertionError(
            f"Inconsistent discrepancia_real count: summary={n_discrepancia_real} "
            f"vs classified_differences={len(classified_real)}"
        )
    for d in classified_real:
        if not str(d.get("detail") or "").strip():
            raise AssertionError(
                f"discrepancia_real entry missing detail for {d.get('file')}:{d.get('field', '*')}"
            )

    counts = {
        "identidad_binaria": len(byte_identical),
        "identical_byte_for_byte": len(byte_identical),
        "igualdad_normalizada": len(normalized_files) + sum(
            1 for d in unexpected_files if d["classification"] == "igualdad_normalizada"
        ),
        "equivalencia_numerica": len(numeric_equiv_files) + sum(
            1 for d in unexpected_files if d["classification"] == "equivalencia_numerica"
        ),
        "discrepancia_real": n_discrepancia_real,
        "discrepancia_real_documentada": n_doc_disc,
        "discrepancia_real_no_documentada": n_undoc_disc,
        "eliminado_administrativo": n_admin_elim,
        "ruta_reubicada": n_admin_reloc,
        "agregado_calculo_densidad": n_admin_dens,
        "diferencia_inesperada": n_failing,
        "missing_files": len(missing_files),
    }
    passed = n_failing == 0 and counts["missing_files"] == 0 and len(actual_files) > 0
    if not passed:
        overall_status = "FAIL"
    elif n_doc_disc > 0:
        overall_status = "PASS_CON_DISCREPANCIAS_DOCUMENTADAS"
    else:
        overall_status = "PASS"

    report = {
        "schema_version": "2.1",
        "status": overall_status,
        "equivalence_mode": eq_mode,
        "platform": sys.platform,
        "tolerances_file": str(tol_path),
        "known_discrepancies_file": str(known_discrepancies_path or DEFAULT_KNOWN_DISCREPANCIES_PATH) if eq_mode == "numeric" else None,
        "full_expected": full_expected,
        "actual_datos_files": len(actual_files),
        "counts": counts,
        "resumen_checked_blocks": resumen_checked_blocks,
        "documented_discrepancies": documented_discrepancy_cells,
        "classified_differences": all_classified,
        "byte_identical_files": byte_identical,
        "passed": passed,
    }
    return (0 if passed else 1), report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare generated package outputs against archived v0.21 reference outputs."
    )
    parser.add_argument(
        "--actual-dir",
        type=Path,
        default=DEFAULT_ACTUAL_DIR,
        help="Directory containing generated datos/ and verificacion/ (default: <package>/output).",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REF_DIR,
        help="Directory containing archived v0.21 reference/ (default: <package>/reference).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Require all archived reference/datos/ files to be present (for full 17-block runs).",
    )
    parser.add_argument(
        "--equivalence",
        choices=("strict", "numeric"),
        default=None,
        help=(
            "Comparison equivalence mode: 'strict' (byte-for-byte, default on Windows) or "
            "'numeric' (declarative family tolerances, default on Linux/macOS)."
        ),
    )
    parser.add_argument(
        "--tolerances",
        type=Path,
        default=None,
        help="Optional path to tolerances.json (default: sibling tools/tolerances.json).",
    )
    parser.add_argument(
        "--known-discrepancies",
        type=Path,
        default=None,
        help="Optional path to known_platform_discrepancies.json (used only in numeric mode).",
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
    rc, report = compare_reference(
        args.actual_dir.resolve(),
        args.reference_dir.resolve(),
        full_expected=args.full,
        equivalence=args.equivalence,
        tolerances_path=args.tolerances.resolve() if args.tolerances is not None else None,
        known_discrepancies_path=(
            args.known_discrepancies.resolve() if args.known_discrepancies is not None else None
        ),
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    c = report["counts"]
    status = report.get("status", "PASS" if rc == 0 else "FAIL")
    print(
        f"{status} compare_reference: mode={report['equivalence_mode']} platform={report['platform']} "
        f"identidad_binaria={c['identidad_binaria']} "
        f"igualdad_normalizada={c['igualdad_normalizada']} "
        f"equivalencia_numerica={c['equivalencia_numerica']} "
        f"discrepancia_real={c['discrepancia_real']} "
        f"(documentada={c['discrepancia_real_documentada']}, no_documentada={c['discrepancia_real_no_documentada']}) "
        f"eliminado_administrativo={c['eliminado_administrativo']} "
        f"ruta_reubicada={c['ruta_reubicada']} "
        f"agregado_calculo_densidad={c['agregado_calculo_densidad']} "
        f"diferencia_inesperada={c['diferencia_inesperada']}"
    )
    for d in report["classified_differences"]:
        if d.get("documentada") is True:
            continue
        loc = f"{d['file']}:{d['field']}" if "field" in d else d["file"]
        print(f"  [{d['classification']}] {loc} -- {d['detail']}")
    doc_cells = report.get("documented_discrepancies", [])
    if doc_cells:
        print("--- Discrepancias reales documentadas (known_platform_discrepancies.json) ---")
        for dc in doc_cells:
            rkey_s = ",".join(f"{k}={v}" for k, v in dc.get("row_key", {}).items())
            col_or_field = dc.get("column", dc.get("field", "*"))
            print(
                f"  [discrepancia_real, documentada=true, id={dc.get('discrepancy_id', '')}] "
                f"{dc['file']}:{col_or_field} ({rkey_s}): actual={dc['actual']!r} vs ref={dc['ref']!r}"
            )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
