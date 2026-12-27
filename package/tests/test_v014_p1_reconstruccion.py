# -*- coding: utf-8 -*-
"""Reconstrucción de P1 desde los CSV individuales y pruebas de mutación
(validacion_2.md §1).

La verificación debe reconstruir diferencias, medias, errores MC y RMSE desde
`p1_replicas_map.csv` y `p1_replicas_global.csv` —sin usar `contrastes.csv` ni
`resumen.json`— comprobando claves únicas y correspondencia de semillas. Una
modificación de un CSV individual (β/γ, bandera, hash o error cuadrático) debe
ser detectada por esa reconstrucción, aunque los contrastes agregados
permanecieran intactos.

Ninguna cifra se escribe a mano: los valores de referencia se contrastan con la
reconstrucción real.
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import pytest

from reproduccion import _campana as CA


def _leer(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def filas_p1():
    mp = _leer(CA.DATOS_PAREADOS / "p1_replicas_map.csv")
    gl = _leer(CA.DATOS_PAREADOS / "p1_replicas_global.csv")
    return mp, gl


# ---------------------------------------------------------------------------
# Reconstrucción basal (sin mutación): coincide con las referencias auditadas
# ---------------------------------------------------------------------------

def test_reconstruccion_baseline(filas_p1):
    mp, gl = filas_p1
    r = CA.reconstruir_p1_desde_filas(mp, gl)
    assert r["claves_unicas"] is True
    assert r["semillas_corresponden"] is True
    assert r["n_replicas"] == 128
    assert r["n_convergentes"] == 127
    assert r["n_admisible_historica"] == 121
    assert r["n_principal"] == 86
    assert r["n_admisible_soporte"] == 84
    assert r["n_perdida_soporte"] == 41
    m = r["medias"]["principal_soporte_exacto"]["contraste_D_gamma"]
    assert m["media"] == pytest.approx(-0.010636, abs=2e-4)
    assert m["error_mc"] == pytest.approx(0.002410, abs=2e-4)
    rc = r["rmse_comunes"]
    assert rc["map"]["20-40"]["gamma"] == pytest.approx(0.006701, abs=1e-4)
    assert rc["map"]["30-40"]["gamma"] == pytest.approx(0.028100, abs=1e-4)
    assert rc["global"]["20-40"]["gamma"] == pytest.approx(0.0000250, abs=1e-7)
    assert rc["global"]["30-40"]["gamma"] == pytest.approx(0.0000368, abs=1e-7)


# ---------------------------------------------------------------------------
# Pruebas de mutación: una modificación de un CSV individual debe detectarse
# ---------------------------------------------------------------------------

def test_mutacion_gamma_detectada(filas_p1):
    """Cambiar un β/γ del MAP altera el contraste reconstruido (media y RMSE)."""
    mp, gl = filas_p1
    base = CA.reconstruir_p1_desde_filas(mp, gl)
    mp_m = copy.deepcopy(mp)
    for row in mp_m:
        if row["r"] == "0" and row["ventana"] == "20-40":
            row["gamma"] = str(float(row["gamma"]) + 0.5)
    mut = CA.reconstruir_p1_desde_filas(mp_m, gl)
    base_mean = base["medias"]["convergentes"]["contraste_D_gamma"]["media"]
    mut_mean = mut["medias"]["convergentes"]["contraste_D_gamma"]["media"]
    assert mut_mean != pytest.approx(base_mean, abs=1e-9)
    # el mutado ya no coincide con la referencia auditada de la población
    assert mut_mean != pytest.approx(-0.006596, abs=2e-4)


def test_mutacion_err_cuad_detectada(filas_p1):
    """Cambiar un error cuadrático altera el RMSE sobre índices comunes."""
    mp, gl = filas_p1
    mp_m = copy.deepcopy(mp)
    for row in mp_m:
        if row["r"] == "0" and row["ventana"] == "20-40":
            row["err_gamma_cuad"] = str(float(row["err_gamma_cuad"]) + 0.01)
    r = CA.reconstruir_p1_desde_filas(mp_m, gl)
    rmse = r["rmse_comunes"]["map"]["20-40"]["gamma"]
    assert rmse != pytest.approx(0.006701, abs=1e-4)


def test_mutacion_semilla_detectada(filas_p1):
    """Una semilla distinta entre métodos rompe la correspondencia de semillas."""
    mp, gl = filas_p1
    gl_m = copy.deepcopy(gl)
    for row in gl_m:
        if row["r"] == "0" and row["ventana"] == "20-40":
            row["hash_innovaciones"] = "0" * 64
    r = CA.reconstruir_p1_desde_filas(mp, gl_m)
    assert r["semillas_corresponden"] is False


def test_mutacion_clave_duplicada_detectada(filas_p1):
    """Una fila duplicada rompe la unicidad de claves (r, ventana)."""
    mp, gl = filas_p1
    mp_m = copy.deepcopy(mp)
    mp_m.append(copy.deepcopy(mp_m[0]))
    r = CA.reconstruir_p1_desde_filas(mp_m, gl)
    assert r["claves_unicas"] is False


def test_mutacion_admisible_historica_detectada(filas_p1):
    """Falsificar una bandera de admisibilidad histórica altera su conteo (121)."""
    mp, gl = filas_p1
    mp_m = copy.deepcopy(mp)
    for row in mp_m:
        if row["r"] == "0" and row["ventana"] == "20-40":
            row["admisible_historica"] = "False"
    r = CA.reconstruir_p1_desde_filas(mp_m, gl)
    assert r["n_admisible_historica"] != 121
