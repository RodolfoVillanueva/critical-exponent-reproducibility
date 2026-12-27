#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast unit, integration, and negative tests for the optional standalone S25.1 module.

Runs without the heavy 17-start x 2,254-row synthetic sweep (~15 s total).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

S25_DIR = Path(__file__).resolve().parents[1]
if str(S25_DIR) not in sys.path:
    sys.path.insert(0, str(S25_DIR))

import _common as s25_common
import compare_s25_reference as cmp_mod
import contrafactual_1975 as cf_mod
import envolvente_robustez as env_mod
import multiarranque_experimental as exp_mod
import multiarranque_sintetico as syn_mod


def _detect_pkg_dir() -> Path | None:
    env_pkg = os.environ.get("CEI_S25_PKG_DIR")
    candidates = [Path(env_pkg).resolve()] if env_pkg else []
    candidates.append(S25_DIR.parent.resolve())
    for c in candidates:
        if (c / "reproduccion/_bloques.py").is_file() and (c / "inputs/isotermas_fig1.csv").is_file() and (c / "reference/datos/v3/admisibilidad.csv").is_file():
            return c
    return None


PKG_DIR = _detect_pkg_dir()
REQUIRES_PKG = pytest.mark.skipif(
    PKG_DIR is None,
    reason="Standalone package parent (reproduccion/, inputs/, reference/) not present at S25_DIR.parent or CEI_S25_PKG_DIR.",
)


# ---------------------------------------------------------------------------
# 1. Autonomy, hygiene, and external output-directory guard
# ---------------------------------------------------------------------------

def test_no_private_paths_or_legacy_tokens_in_s25() -> None:
    re_win = re.compile(
        r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/)(?:Users|Research|Program Files|Windows|Temp|tmp|home)[^\s\"'`<>|]*",
        re.IGNORECASE,
    )
    re_posix = re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|]*)?")
    forbidden_tokens = (
        "codex" + "-runtimes",
        "cei" + "-venv314",
        "_" + "quarantine",
        "candidate" + "_es_",
        "coord" + "ination/",
        "coord" + "ination\\",
    )
    re_tok = re.compile("|".join(re.escape(t) for t in forbidden_tokens), re.IGNORECASE)
    re_email = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9._%+-])")

    checked = 0
    for p in sorted(S25_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".py", ".md", ".json"}:
            continue
        if p.resolve() == Path(__file__).resolve():
            continue
        checked += 1
        text = p.read_text(encoding="utf-8")
        assert not re_win.search(text), f"Private Windows path found in {p.name}"
        assert not re_posix.search(text), f"Private POSIX path found in {p.name}"
        assert not re_tok.search(text), f"Private/legacy token found in {p.name}"
        assert not re_email.search(text), f"Email found in {p.name}"
    assert checked >= 10


def test_validate_external_out_dir_blocks_readonly_package_dirs(tmp_path: Path) -> None:
    fake_pkg = tmp_path / "pkg"
    (fake_pkg / "s25").mkdir(parents=True)
    (fake_pkg / "inputs").mkdir(parents=True)
    (fake_pkg / "reference").mkdir(parents=True)

    for forbidden in (fake_pkg, fake_pkg / "s25", fake_pkg / "s25/sub", fake_pkg / "inputs", fake_pkg / "reference/datos"):
        with pytest.raises(SystemExit):
            s25_common.validate_external_out_dir(forbidden, fake_pkg)

    allowed = s25_common.validate_external_out_dir(tmp_path / "external_out", fake_pkg)
    assert allowed == (tmp_path / "external_out").resolve()


# ---------------------------------------------------------------------------
# 2. Preregistered protocol invariants: 17 starts, clustering, P1 vs P2
# ---------------------------------------------------------------------------

def test_preregistered_starts_count_and_values() -> None:
    starts_all = s25_common.build_preregistered_starts(only_official=False)
    assert len(starts_all) == 17
    assert starts_all[0] == (0, "official_BETA0_GAMMA0", 0.365, 1.386)
    assert starts_all[1] == (1, "grid_b0.10_g0.40", 0.10, 0.40)
    assert starts_all[-1] == (16, "grid_b0.65_g2.20", 0.65, 2.20)

    starts_off = s25_common.build_preregistered_starts(only_official=True)
    assert len(starts_off) == 1
    assert starts_off[0][0] == 0


def test_clustering_is_order_independent_and_respects_p1_p2() -> None:
    # Two distinct fixed points separated by > 1e-3:
    # Cluster A (seed 0, 2): lower residual_fp (1e-12) but worse rss_norm (2e-2), admisible=False
    # Cluster B (seed 1, 3): slightly higher residual_fp (1e-10) but 10x better rss_norm (2e-3), admisible=True
    runs = [
        {"seed_idx": 0, "beta": 0.2274, "gamma": 2.1986, "residual_fp": 1.0e-12, "rss_norm": 2.0e-2, "admisible": False, "motivos": ["r2_ms_bajo"]},
        {"seed_idx": 1, "beta": 0.1987, "gamma": 1.6796, "residual_fp": 1.0e-10, "rss_norm": 2.0e-3, "admisible": True, "motivos": []},
        {"seed_idx": 2, "beta": 0.2275, "gamma": 2.1985, "residual_fp": 5.0e-12, "rss_norm": 2.1e-2, "admisible": False, "motivos": ["r2_ms_bajo"]},
        {"seed_idx": 3, "beta": 0.1988, "gamma": 1.6795, "residual_fp": 2.0e-10, "rss_norm": 2.1e-3, "admisible": True, "motivos": []},
    ]
    c_fwd = syn_mod._cluster_converged_runs(runs, eps=1e-3)
    c_rev = syn_mod._cluster_converged_runs(list(reversed(runs)), eps=1e-3)
    assert len(c_fwd) == 2
    assert len(c_rev) == 2
    assert c_fwd[0]["rep"]["seed_idx"] == c_rev[0]["rep"]["seed_idx"] == 0  # P1 picks min residual_fp (ignoring admisible)

    p1, p2 = exp_mod._cluster_converged_runs_dual(runs, eps=1e-3)
    assert p1[0]["rep_p1"]["seed_idx"] == 0  # P1 selects cluster A (min residual_fp)
    assert p2[0]["rep_p2"]["seed_idx"] == 1  # P2 selects cluster B (min rss_norm)


# ---------------------------------------------------------------------------
# 3. Exact envelope math unit tests
# ---------------------------------------------------------------------------

def test_exact_min_and_max_span() -> None:
    opts = {
        22.5: [(0.0, {"id": "a"}), (0.5, {"id": "b"})],
        22.75: [(0.4, {"id": "c"}), (1.0, {"id": "d"})],
        23.0: [(0.6, {"id": "e"})],
    }
    min_span, _ = env_mod._exact_min_span(opts)
    # Picking 0.5, 0.4, 0.6 gives span 0.6 - 0.4 = 0.2
    assert abs(min_span - 0.2) < 1e-12

    max_span, wit = env_mod._exact_max_span(opts)
    # Picking 1.0 at 22.75 and 0.0 at 22.5 gives span 1.0
    assert abs(max_span - 1.0) < 1e-12
    assert wit["Tc_max"] == 22.75 and wit["Tc_min"] == 22.5


# ---------------------------------------------------------------------------
# 4. Reference comparator negative tests (never fakes calculations)
# ---------------------------------------------------------------------------

def test_comparator_fails_on_missing_or_perturbed_outputs(tmp_path: Path) -> None:
    empty_out = tmp_path / "empty_out"
    empty_out.mkdir()
    rep_empty = cmp_mod.compare_s25_outputs(empty_out, scope="fast")
    assert rep_empty["passed"] is False
    assert rep_empty["n_failed"] >= 2

    # Build a valid fast output payload matching reference_s25_1.json, then perturb one value
    ref = json.loads((S25_DIR / "reference_s25_1.json").read_text(encoding="utf-8"))
    rcf = ref["row_1975_counterfactual"]
    rexp = ref["multiarranque_experimental"]

    (empty_out / "contrafactual").mkdir()
    (empty_out / "exp").mkdir()
    cf_payload = {
        "row_1975_counterfactual": {
            "converged": rcf["converged"],
            "admisible": rcf["admisible"],
            "n_below": rcf["n_below"],
            "n_above": rcf["n_above"],
            "beta": rcf["beta"],
            "gamma": rcf["gamma"],
            "residual_fp": rcf["residual_fp"],
        },
        "scenario_diffs": {"n_changed_scenarios": rcf["n_changed_scenarios"]},
        "resumen_V3_cand": {"K_global": rcf["K_global"], "A_pp_global": rcf["A_pp_global"]},
        "figure_S2_comparison": {"plotted_values": {"all_plotted_values_identical": True}},
    }
    exp_payload = {
        "n_nodes_grid": rexp["n_nodes_grid"],
        "n_rows_total": rexp["n_rows_total"],
        "totals": {
            "n_rows_with_multiplicity_ge_2": rexp["n_rows_with_multiplicity_ge_2"],
            "n_pairs_p1": rexp["n_pairs_p1"],
            "n_pairs_p2": rexp["n_pairs_p2"],
        },
        "A_pp_21nodos": {"p1": rexp["A_pp_21nodos_p1"]},
        "A_pp_on_ref_K_global_22_5_23_0": {
            "p1": rexp["A_pp_on_ref_K_global_p1"],
            "p2": rexp["A_pp_on_ref_K_global_p2"],
        },
    }
    (empty_out / "contrafactual/contrafactual_1975_report.json").write_text(json.dumps(cf_payload), encoding="utf-8")
    (empty_out / "exp/exp_resumen.json").write_text(json.dumps(exp_payload), encoding="utf-8")

    rep_ok = cmp_mod.compare_s25_outputs(empty_out, scope="fast")
    assert rep_ok["passed"] is True

    # Perturb beta beyond tolerance -> must FAIL
    cf_payload["row_1975_counterfactual"]["beta"] = rcf["beta"] + 0.05
    (empty_out / "contrafactual/contrafactual_1975_report.json").write_text(json.dumps(cf_payload), encoding="utf-8")
    rep_bad = cmp_mod.compare_s25_outputs(empty_out, scope="fast")
    assert rep_bad["passed"] is False
    assert any(fc["name"] == "beta" for fc in rep_bad["failed_checks"])


# ---------------------------------------------------------------------------
# 5. Fast live integration tests against the standalone package (~15 s)
# ---------------------------------------------------------------------------

@REQUIRES_PKG
def test_live_controls_and_fast_s25_pipeline(tmp_path: Path) -> None:
    assert PKG_DIR is not None

    # 1. Counterfactual control (byte-exact on all 6 V3 CSVs)
    rc_cf_ctrl = cf_mod.main(["--control-only", "--pkg-dir", str(PKG_DIR), "--out-dir", str(tmp_path / "cf_ctrl")])
    assert rc_cf_ctrl == 0
    ctrl_rep = json.loads((tmp_path / "cf_ctrl/control_report.json").read_text(encoding="utf-8"))
    assert ctrl_rep["resumen_V3_exact_equal"] is True
    assert ctrl_rep["all_v3_csv_eol_identical"] is True

    # 2. Counterfactual row 1975
    rc_cf = cf_mod.main(["--pkg-dir", str(PKG_DIR), "--out-dir", str(tmp_path / "contrafactual")])
    assert rc_cf == 0

    # 3. Experimental 1-start control (perfil_D_exp.csv)
    rc_exp_ctrl = exp_mod.main(["--only-official", "--pkg-dir", str(PKG_DIR), "--out-dir", str(tmp_path / "exp_ctrl")])
    assert rc_exp_ctrl == 0

    # 4. Experimental 17-start (42 fits)
    rc_exp = exp_mod.main(["--pkg-dir", str(PKG_DIR), "--out-dir", str(tmp_path / "exp")])
    assert rc_exp == 0

    # 5. Fast reference comparison against s25/reference_s25_1.json
    rc_cmp = cmp_mod.main(["--pkg-dir", str(PKG_DIR), "--out-dir", str(tmp_path), "--scope", "fast"])
    assert rc_cmp == 0
    cmp_rep = json.loads((tmp_path / "s25_reference_comparison.json").read_text(encoding="utf-8"))
    assert cmp_rep["passed"] is True
