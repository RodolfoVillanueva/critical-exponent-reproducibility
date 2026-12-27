# -*- coding: utf-8 -*-
"""Regression tests for the two PR 270 findings (synthetic controls v3), adapted for v0.21."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest
from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"

MANUSCRIPT_MD = (CAND / "MANUSCRIPT.md").read_text(encoding="utf-8") if (CAND / "MANUSCRIPT.md").is_file() else None
SUPPLEMENT_MD = (CAND / "SUPPLEMENT.md").read_text(encoding="utf-8") if (CAND / "SUPPLEMENT.md").is_file() else None


def _escenarios() -> list[dict]:
    with (DATOS / "v3" / "escenarios.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _amplitudes() -> list[dict]:
    with (DATOS / "v3" / "amplitudes.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _tamanos() -> list[dict]:
    with (DATOS / "v3" / "distribucion_tamanos.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def test_csv_23_escenarios_14_con_12_nodos():
    esc = _escenarios()
    assert len(esc) == 23
    assert sum(1 for r in esc if r["n_pares"] == "12") == 14


def test_csv_distribucion_tamanos_completa():
    from collections import Counter

    dis = _tamanos()
    assert len(dis) == 23
    dist = Counter(r["n_nodos_admisibles"] for r in dis)
    assert set(dist) == {"8", "10", "12", "13", "15", "16", "18"}
    assert dist["12"] == 14


def test_csv_s1_va_cinco_amplitudes_047_056():
    amp = _amplitudes()
    vals = sorted(
        float(r["A_pp_propio"])
        for r in amp
        if r["escenario"] == "S1" and r["verdad"] == "V-A"
    )
    assert len(vals) == 5
    assert round(min(vals), 3) == 0.047
    assert round(max(vals), 3) == 0.056


def test_csv_s1_vb_cinco_amplitudes_028_102():
    amp = _amplitudes()
    vals = sorted(
        float(r["A_pp_propio"])
        for r in amp
        if r["escenario"] == "S1" and r["verdad"] == "V-B"
    )
    assert len(vals) == 5
    assert round(min(vals), 3) == 0.028
    assert round(max(vals), 3) == 0.102


def test_csv_s1_soportes_propios_pueden_diferir():
    esc = _escenarios()
    va = [r["n_pares"] for r in esc
          if r["escenario"] == "S1" and r["verdad"] == "V-A"]
    vb = [r["n_pares"] for r in esc
          if r["escenario"] == "S1" and r["verdad"] == "V-B"]
    assert va == ["12"] * 5
    assert vb.count("8") == 1
    assert vb.count("12") == 4


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_prosa_suplemento_14_de_23():
    assert "14 of the 23 scenarios at 12 nodes" in SUPPLEMENT_MD
    assert "12 of the 23 scenarios" not in SUPPLEMENT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_prosa_suplemento_sin_insinuacion_12_o_16():
    assert "12 or 16 nodes" not in SUPPLEMENT_MD
    assert "12 or 16 admissible nodes" not in SUPPLEMENT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_prosa_suplemento_amplitudes_distinguidas():
    assert re.search(r"\$?0\.047\$?\s+to\s+\$?0\.056\$?", SUPPLEMENT_MD)
    assert re.search(r"\$?0\.028\$?\s+to\s+\$?0\.102\$?", SUPPLEMENT_MD)
    assert "S1/V-A" in SUPPLEMENT_MD and "S1/V-B" in SUPPLEMENT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_prosa_suplemento_no_igual_soporte():
    assert "not a matched-support comparison" in SUPPLEMENT_MD
    assert "far below the experimental amplitude of 0.4130" not in SUPPLEMENT_MD


@pytest.mark.skipif(MANUSCRIPT_MD is None, reason="MANUSCRIPT.md is private editorial")
def test_prosa_manuscrito_amplitudes_distinguidas():
    assert re.search(r"0\.028(?:\\text\{–\}|–|-)0\.102", MANUSCRIPT_MD)
    assert "0.047" not in MANUSCRIPT_MD and "0.056" not in MANUSCRIPT_MD
    assert "S1/V-A" not in MANUSCRIPT_MD and "S1/V-B" not in MANUSCRIPT_MD


@pytest.mark.skipif(MANUSCRIPT_MD is None, reason="MANUSCRIPT.md is private editorial")
def test_prosa_manuscrito_no_igual_soporte():
    assert "not an equal-support comparison" in MANUSCRIPT_MD
    assert "three nodes" in MANUSCRIPT_MD
    assert "far below the experimental amplitude of 0.4130" not in MANUSCRIPT_MD
