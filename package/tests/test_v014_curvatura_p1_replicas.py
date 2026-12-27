# -*- coding: utf-8 -*-
"""Curvatura firmada de P1 sobre las 86 réplicas comparables (validacion_2.md §2).

La curvatura del experimento es sistemática (12/14 y 13/14 isotermas negativas);
la de P1, regenerando las innovaciones y verificando su hash contra el CSV de
campaña sin re-ejecutar el MAP, debe ser equilibrada (fracción negativa próxima a
1/2), lo que separa la curvatura sistemática del ruido. Toda cifra se recomputa o
se lee de los artefactos materializados; no se escribe ninguna constante a mano.

Ejecución (desde la raíz del repositorio):

    python -m pytest manuscript/candidate_en_v0.21/tests/test_v014_curvatura_p1_replicas.py -p no:cacheprovider
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from reproduccion import _curvatura as CURV
from reproduccion import _isotermas as IV
from reproduccion import _campana as CA

from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS_FISICA = CAND / "datos" / "fisica"


@pytest.fixture(scope="module")
def isos_linea():
    isos, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def resumen():
    p = DATOS_FISICA / "curvatura_p1_replicas_resumen.json"
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def filas():
    with (DATOS_FISICA / "curvatura_p1_replicas.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_poblacion_y_hash_verificado(resumen):
    assert resumen["disponible"] is True
    assert resumen["poblacion"] == "principal_soporte_exacto"
    assert resumen["n_intentadas"] == 128
    assert resumen["n_comparables"] == 86
    assert resumen["hash_innovaciones_verificado_todas"] is True
    assert resumen["n_hash_no_verificado"] == 0


def test_filas_completas_por_replica_ventana_isoterma(filas):
    """86 réplicas × 2 ventanas × 14 isotermas = 2408 filas."""
    assert len(filas) == 2408
    assert len({(r["r"], r["ventana"]) for r in filas}) == 172
    for wn in ("20-40", "30-40"):
        sub = [r for r in filas if r["ventana"] == wn]
        assert len({r["r"] for r in sub}) == 86
        for r in {int(r["r"]) for r in sub}:
            assert len([x for x in sub if x["r"] == str(r)]) == 14


def test_resumen_por_ventana(resumen):
    for wn in ("20-40", "30-40"):
        d = resumen["por_ventana"][wn]
        assert d["n_comparables"] == 86
        assert d["n_iso"] == 14
        assert len(d["por_isoterma"]) == 14
        assert len(d["por_replica"]) == 86
        assert d["agregado"]["n"] == 1204
        assert d["agregado"]["n_zero"] == 0


def test_signo_equilibrado_frente_al_experimento(resumen):
    """P1 (ruido) tiene signo equilibrado; el experimento es sistemáticamente
    negativo (12/14 y 13/14). La curvatura de P1 no reproduce la del experimento."""
    exp = json.loads((DATOS_FISICA / "curvatura.json").read_text(encoding="utf-8"))
    exp_neg = {
        "20-40": exp["experimento"]["20-40"]["resumen"]["n_neg"] / exp["experimento"]["20-40"]["resumen"]["n_iso"],
        "30-40": exp["experimento"]["30-40"]["resumen"]["n_neg"] / exp["experimento"]["30-40"]["resumen"]["n_iso"],
    }
    p1_neg = {
        wn: resumen["por_ventana"][wn]["agregado"]["fraccion_neg"]
        for wn in ("20-40", "30-40")
    }
    assert exp_neg["20-40"] > 0.80
    assert exp_neg["30-40"] > 0.80
    assert p1_neg["20-40"] < 0.70
    assert p1_neg["30-40"] < 0.60
    assert p1_neg["20-40"] < exp_neg["20-40"]
    assert p1_neg["30-40"] < exp_neg["30-40"]


def test_reduccion_relativa_referencia(resumen):
    """La reducción relativa mediana del RSS de P1 es pequeña (adimensional)."""
    assert resumen["por_ventana"]["20-40"]["agregado"]["median_reduccion_rel"] == pytest.approx(0.0070869, abs=1e-6)
    assert resumen["por_ventana"]["30-40"]["agregado"]["median_reduccion_rel"] == pytest.approx(0.0052191, abs=1e-6)
    for wn in ("20-40", "30-40"):
        assert resumen["por_ventana"][wn]["agregado"]["q05_reduccion_rel"] >= 0.0
        assert resumen["por_ventana"][wn]["agregado"]["q95_reduccion_rel"] <= 0.20


def test_magnitudes_normalizadas_presentes(resumen, filas):
    """La curvatura de P1 materializa las magnitudes normalizadas reproducibles
    (sqrt(RSS/SST) y componente cuadrática normalizada) además de la reducción
    relativa, para TODAS las 86 réplicas comparables (validacion_3.md §3.2)."""
    # la falta de ajuste de P1 es material: sqrt(RSS/SST) mediano en el rango 1e-2
    for wn in ("20-40", "30-40"):
        agg = resumen["por_ventana"][wn]["agregado"]
        assert agg["median_sqrt_rss_line_sst"] > 1e-3
        assert agg["median_magnitud_cuadratica_norm"] > 1e-4
        assert agg["n_zero"] == 0  # ninguna réplica queda clasificada como recta exacta
    # todas las filas materializan los campos nuevos
    campos = {"rss_linea", "reduccion_rss", "sqrt_rss_line_sst",
              "magnitud_cuadratica_norm", "reduccion_rss_rel"}
    assert campos <= set(filas[0].keys())
    for r in filas:
        assert r["sqrt_rss_line_sst"] not in ("", None)
        assert float(r["sqrt_rss_line_sst"]) >= 0.0


def test_replica0_coincide_con_ejemplo(isos_linea):
    """La réplica r=0 conserva su papel de ejemplo: coincide con el diagnóstico
    P1 de ``diagnostico_curvatura`` (10 negativas / 4 positivas en 20-40 kOe)."""
    curv = CURV.diagnostico_curvatura(isos_linea)
    r0 = curv["P1"]["20-40"]["resumen"]
    assert r0["n_neg"] == 10
    assert r0["n_pos"] == 4


def test_hash_innovaciones_recomputado_coincide(isos_linea):
    """El hash de las innovaciones de una réplica se regenera y coincide con el
    almacenado en el CSV de campaña (sin re-ejecutar el MAP)."""
    with (CA.DATOS_PAREADOS / "p1_replicas_map.csv").open(encoding="utf-8", newline="") as f:
        mp = list(csv.DictReader(f))
    for r in (0, 41, 127):
        stored = next(x for x in mp if x["r"] == str(r) and x["ventana"] == "20-40")["hash_innovaciones"]
        hz = CURV._hash_innovaciones_p1(isos_linea, r)
        assert hz == stored, f"hash de innovaciones de r={r} no coincide"
