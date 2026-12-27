# -*- coding: utf-8 -*-
"""Pruebas específicas de pareados y campaña (oleada 2D, validacion_1.md §1–§2).

Cubre, sin re-ejecutar la campaña completa (los artefactos se leen de
``datos/pareados/``, regenerados en la oleada 2D):

- P1: denominadores conjuntos 127/128 convergentes, 86/128 principal con soporte
  focal exacto, 84/128 admisibles y 41/128 con pérdida de soporte; 43 celdas de
  pérdida; identificadores efectivamente omitidos (bloque 18 ×40, bloque 17 ×3).
- Réplicas 5 (pérdida de soporte) y 41 (fallo numérico) conservadas sin rescate.
- E1/E2: escala empírica, respaldo y número de tripletas materializados por
  isoterma; innovaciones compartidas y reinicio AR(1); conservación de filas
  anidadas.

Los invariantes de generación se recomputan con las funciones deterministas de
``_pareados``; ninguna cifra se escribe a mano.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from reproduccion import _campana as CA
from reproduccion import _comun as C
from reproduccion import _isotermas as IV
from reproduccion import _pareados as PA


DATOS = CA.DATOS_PAREADOS
FOCAL_WINDOW = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)


@pytest.fixture(scope="module")
def isos_hc():
    isos, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def resumen():
    return json.loads((DATOS / "resumen.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def p1_map_rows():
    with (DATOS / "p1_replicas_map.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def contrastes_rows():
    with (DATOS / "contrastes.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def escala_rows():
    with (DATOS / "escala_ruido.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# P1 — denominadores y poblaciones separadas (validacion_1.md §1)
# ---------------------------------------------------------------------------

def test_p1_denominadores_poblaciones(resumen):
    p1 = resumen["resumenes"]["P1"]
    assert p1["n_replicas"] == 128
    assert p1["n_convergentes"] == 127
    assert p1["n_admisibles_historica"] == 121
    assert p1["n_principal"] == 86
    assert p1["n_admisibles"] == 84
    assert p1["n_perdida_soporte"] == 41
    # 127 - 86 = 41 (la pérdida es selectiva, no se reemplazan semillas)
    assert p1["n_convergentes"] - p1["n_principal"] == p1["n_perdida_soporte"]


def test_p1_contraste_principal_media(resumen):
    """La media del contraste D_gamma^MAP − D_gamma^global por población."""
    pob = resumen["resumenes"]["P1"]["poblaciones"]
    casos = {
        "convergentes": (-0.006596, 0.002279),
        "admisible_historica": (-0.005124, 0.000979),
        "principal_soporte_exacto": (-0.010636, 0.002410),
        "admisible_historica_soporte_exacto": (-0.007899, 0.001185),
        "perdida_soporte": (0.001879, 0.004705),
    }
    for nombre, (media_ref, err_ref) in casos.items():
        d = pob[nombre]["contraste_D_gamma"]
        assert d["media"] == pytest.approx(media_ref, rel=2e-3, abs=2e-4), nombre
        assert d["error_mc"] == pytest.approx(err_ref, rel=2e-3, abs=2e-4), nombre


def test_p1_rmse_indices_comunes(resumen):
    """El RMSE se calcula sobre los 86 índices comunes, no sobre los marginales."""
    ec = resumen["resumenes"]["P1"]["errores_comunes"]
    assert ec["n_comunes"] == 86
    assert ec["poblacion"] == "principal_soporte_exacto"
    casos = {
        "map_20-40_rmse_gamma": 0.006701,
        "map_30-40_rmse_gamma": 0.028100,
        "global_20-40_rmse_gamma": 0.0000250,
        "global_30-40_rmse_gamma": 0.0000368,
    }
    for clave, ref in casos.items():
        got = ec[clave]
        assert got == pytest.approx(ref, rel=2e-3, abs=2e-4), clave


def test_p1_poblaciones_usan_indices_comunes(resumen):
    """El denominador de cada población es 128 y n_valido = tamaño del subconjunto."""
    pob = resumen["resumenes"]["P1"]["poblaciones"]
    for nombre in ("convergentes", "admisible_historica",
                   "principal_soporte_exacto",
                   "admisible_historica_soporte_exacto", "perdida_soporte"):
        b = pob[nombre]
        assert b["denominador"] == 128
        for campo in ("D_beta_map", "D_gamma_map", "D_beta_global", "D_gamma_global",
                      "contraste_D_beta", "contraste_D_gamma"):
            assert b[campo]["n_intento"] == 128
            assert b[campo]["n_valido"] == b["n"], f"{nombre}/{campo}"


def test_p1_43_perdidas_y_identificadores_perdidos(p1_map_rows):
    """43 celdas de pérdida de soporte; bloque 18 ×40 y bloque 17 ×3."""
    from collections import Counter

    falt_above = Counter()
    falt_below = Counter()
    n_sop_false = 0
    n_conv_false = 0
    rep_perdida = set()
    for r in p1_map_rows:
        falt_below.update(eval(r["bloques_faltantes_below"]))
        falt_above.update(eval(r["bloques_faltantes_above"]))
        if r["soporte_exacto"] == "False":
            n_sop_false += 1
        if r["converged"] == "False":
            n_conv_false += 1
        if r["soporte_exacto"] == "False" and r["converged"] == "True":
            rep_perdida.add(r["r"])
    assert n_sop_false == 43
    assert n_conv_false == 1
    assert dict(falt_above) == {18: 40, 17: 3}
    assert dict(falt_below) == {}
    assert len(rep_perdida) == 41


def test_p1_replica_5_perdida_soporte(contrastes_rows):
    r5 = [r for r in contrastes_rows if r["escenario"] == "P1" and r["r"] == "5"][0]
    assert r5["convergente"] == "True"
    assert r5["soporte_exacto_ambos"] == "False"
    assert r5["perdida_soporte"] == "True"
    assert r5["disponible"] == "False"


def test_p1_replica_41_fallo_numerico(p1_map_rows, contrastes_rows):
    """La réplica 41 conserva su fallo numérico original (sin rescate)."""
    r41 = [r for r in p1_map_rows if r["r"] == "41" and r["ventana"] == "20-40"][0]
    assert r41["converged"] == "False"
    assert "residuo_punto_fijo_excesivo" in eval(r41["motivos"])
    assert float(r41["residual_fp"]) > CA.TOL_FP
    c41 = [r for r in contrastes_rows if r["escenario"] == "P1" and r["r"] == "41"][0]
    assert c41["convergente"] == "False"
    assert c41["disponible"] == "False"
    assert c41["perdida_soporte"] == "False"


# ---------------------------------------------------------------------------
# E1/E2 — escala, respaldo y tripletas materializados (validacion_1.md §2)
# ---------------------------------------------------------------------------

def test_escala_ruido_materializada_por_isoterma(escala_rows, resumen):
    bloques = [int(r["bloque"]) for r in escala_rows]
    assert bloques == list(range(1, 22))  # 21 isotermas del archivo completo
    focales = {int(r["bloque"]): r for r in escala_rows if int(r["bloque"]) in FOCAL_WINDOW}
    assert set(focales) == set(FOCAL_WINDOW)
    sigmas = [float(r["sigma"]) for r in focales.values()]
    assert min(sigmas) >= 0.0085
    assert max(sigmas) <= 0.0137
    for blk, r in focales.items():
        assert r["respaldo"] == "campos_ge_10000", f"bloque {blk}"
        assert int(r["n_tripletas"]) >= 5, f"bloque {blk}"
    # el resumen JSON materializa la misma tabla
    assert len(resumen["escala_ruido"]) == 21


def test_ruido_detalle_coincide_con_canonico(isos_hc):
    """El sigma/respaldo de `_ruido_detalle` coincide con el estimador canónico."""
    for iso in isos_hc:
        blk = iso.get("bloque")
        if blk not in FOCAL_WINDOW:
            continue
        s_ref, r_ref = C._empirical_second_diff_noise_detailed(
            np.asarray(iso["H_Oe"], dtype=np.float64),
            np.asarray(iso["M"], dtype=np.float64),
        )
        s, r, n_trip = PA._ruido_detalle(
            np.asarray(iso["H_Oe"], dtype=np.float64),
            np.asarray(iso["M"], dtype=np.float64),
        )
        assert s == pytest.approx(s_ref, rel=0.0, abs=0.0)
        assert r == r_ref
        assert n_trip >= 5


# ---------------------------------------------------------------------------
# E1/E2 — innovaciones compartidas, reinicio AR(1) y filas anidadas
# ---------------------------------------------------------------------------

def test_innovaciones_compartidas_y_ar1(isos_hc):
    emp = PA.realizar_observadas_emparejadas(isos_hc, 0)
    assert emp["E1"]["hash_innovaciones"] == emp["E2"]["hash_innovaciones"]
    assert emp["hash_innovaciones"] == emp["E1"]["hash_innovaciones"]
    sig = PA.sigma_empirica(isos_hc)
    e1 = {int(d["bloque"]): d for d in emp["E1"]["isos"]}
    e2 = {int(d["bloque"]): d for d in emp["E2"]["isos"]}
    for iso in isos_hc:
        blk = int(iso["bloque"])
        s = sig[float(iso["T_K"])][0]
        M0 = np.asarray(iso["M"], dtype=np.float64)
        z = (np.asarray(e1[blk]["M"], dtype=np.float64) - M0) / s
        u = (np.asarray(e2[blk]["M"], dtype=np.float64) - M0) / s
        # E2 es AR(1, rho) sobre las MISMAS innovaciones z de E1
        np.testing.assert_allclose(u, PA._ar1(z, PA.RHO_E2), rtol=1e-10, atol=1e-12)
        # reinicio AR(1): primera innovación idéntica
        assert u[0] == pytest.approx(z[0], rel=0.0, abs=1e-12)
        # conservación de identificadores y de filas anidadas
        np.testing.assert_array_equal(np.asarray(e1[blk]["H_Oe"]), np.asarray(iso["H_Oe"]))
        np.testing.assert_array_equal(np.asarray(e2[blk]["H_Oe"]), np.asarray(iso["H_Oe"]))
        np.testing.assert_array_equal(np.asarray(e1[blk]["linea"]), np.asarray(iso["linea"]))
        np.testing.assert_array_equal(np.asarray(e2[blk]["linea"]), np.asarray(iso["linea"]))


def test_semillas_e1e2_distintas_por_replica(isos_hc):
    """Cada réplica usa su propia clave SeedSequence (hash de innovaciones distinto)."""
    h0 = PA.realizar_observadas_emparejadas(isos_hc, 0)["hash_innovaciones"]
    h1 = PA.realizar_observadas_emparejadas(isos_hc, 1)["hash_innovaciones"]
    assert h0 != h1
    assert len(h0) == 64
