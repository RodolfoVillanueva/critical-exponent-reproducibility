# -*- coding: utf-8 -*-
"""Pruebas focales de los dos cierres de v0.15 de esta sesión:

1. Identificadores explícitos de filas del ajuste global Tc (y su hash).
2. Diagnóstico de curvatura firmada §5 (experimento, P0_emparejado,
   P0_generador, P1), con el contraejemplo de reducción relativa no interpretable.

Toda cifra se recomputa; no se reutiliza la salida del generador.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from reproduccion import _comparacion_tc as CTC
from reproduccion import _curvatura as CURV
from reproduccion import _isotermas as IV
from reproduccion._comun import INPUTS_DIR


@pytest.fixture(scope="module")
def isos():
    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def isos_linea():
    isos, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def rho_m():
    rho_j = json.loads((INPUTS_DIR / "rho_euin2p2.json").read_text(encoding="utf-8"))
    return float(rho_j["density"]["rho_m_g_cm3"])


# ---------------------------------------------------------------------------
# Identificadores explícitos de filas Tc (y hash)
# ---------------------------------------------------------------------------

def test_dataset_identidad_ids_y_hash(isos):
    ds = CTC._dataset_con_identidad(isos, 0.0, None, 10.0, 38.0, 20000.0)
    assert ds["n_pts"] == 3425
    assert len(ds["ids"]) == 3425
    assert len(ds["hash_ids"]) == 64
    # la secuencia es determinista y sensible a un cambio
    assert CTC._hash_ints(ds["ids"]) == ds["hash_ids"]
    ds2 = CTC._dataset_con_identidad(isos, 0.0, None, 10.0, 38.0, 30000.0)
    assert ds2["n_pts"] == 1703
    assert ds2["hash_ids"] != ds["hash_ids"]


def test_comparacion_global_identificadores_reducido(isos, rho_m):
    """La comparación global materializa la secuencia explícita de identificadores."""
    r = CTC.comparacion_global(isos, rho_m, n_vals=[0.0],
                               h_windows=[("20-40", 20000.0)],
                               tc_grid_contraste=CTC.TC_GRID_CONTRASTE_REDUCIDO)
    assert "identificadores" in r
    ids = [x for x in r["identificadores"] if x["ventana"] == "20-40"]
    assert len(ids) == 3425
    assert all(x["N"] == 0.0 for x in ids)
    assert len({x["linea"] for x in ids}) == 3425  # únicos
    combo = r["por_combinacion"]["N=0.000000"]["20-40"]
    assert len(combo["hash_ids"]) == 64
    assert len(combo["hash_datos"]) == 64


# ---------------------------------------------------------------------------
# Curvatura firmada §5
# ---------------------------------------------------------------------------

def test_curvatura_estructura_y_signo(isos_linea):
    curv = CURV.diagnostico_curvatura(isos_linea)
    # igualdad de filas entre las fuentes (hash de identificadores)
    for wn in ("20-40", "30-40"):
        assert curv["igualdad_filas"][wn]["P0_filas_identicas"] is True
        assert curv["igualdad_filas"][wn]["P1_filas_identicas"] is True
        assert curv["igualdad_filas"][wn]["n_pts"] == (3425 if wn == "20-40" else 1703)
    # experimento: curvatura sistemática negativa
    e20 = curv["experimento"]["20-40"]["resumen"]
    assert e20["n_iso"] == 14
    assert e20["n_neg"] == 12
    assert curv["experimento"]["20-40"]["filas"][0]["signo_c2"] == -1  # bloque 5, T≈10 K
    # P0_generador (coordenadas generadoras): recta esencialmente exacta
    assert curv["P0_generador"]["20-40"]["resumen"]["median_rss_linea"] < 1e-6
    assert curv["P0_generador"]["20-40"]["resumen"]["n_rel_interpretable"] == 0
    # P1: sin patrón sistemático (balanceado en 30-40)
    assert curv["P1"]["30-40"]["resumen"]["n_neg"] == 7
    assert curv["P1"]["30-40"]["resumen"]["n_pos"] == 7
    assert curv["P1_poblacion"]["soporte_exacto"] is True


def test_curvatura_contraejemplo_reduccion_relativa(isos_linea):
    """Contraejemplo de validacion_3.md §3.2: en el control exacto P0, la reducción
    relativa del RSS es no interpretable (None) con RSS inicial diminuto; la
    magnitud normalizada sqrt(RSS/SST) es diminuta y reproducible. En las
    coordenadas recuperadas del MAP emparejado (β≈0.2570033), la reducción
    relativa se vuelve grande si se computara, pero la magnitud normalizada sigue
    siendo diminuta, mostrando que la reducción relativa por sí sola no separa al
    generador exacto del experimento."""
    curv = CURV.diagnostico_curvatura(isos_linea)
    for wn in ("20-40", "30-40"):
        gen = curv["P0_generador"][wn]["resumen"]
        emp = curv["P0_emparejado"][wn]["resumen"]
        # generador exacto: recta esencialmente exacta (R² → 1), reducción relativa
        # no interpretable (0 de 14 isotermas con rel definida).
        assert gen["n_rel_interpretable"] == 0
        assert gen["median_sqrt_rss_line_sst"] < 1e-6
        # recuperado: sqrt(RSS/SST) sigue diminuto (desviación de la recta en el
        # nivel del error de recuperación de exponentes), lejos de la magnitud
        # experimental (orden 1e-2).
        assert emp["median_sqrt_rss_line_sst"] < 1e-4
        assert emp["n_rel_interpretable"] == 0
        # el experimento sí tiene desviación material de la recta
        assert curv["experimento"][wn]["resumen"]["median_sqrt_rss_line_sst"] > 1e-3
        # β recuperado difiere de la verdad generadora (error de recuperación)
        assert abs(curv["P0_emparejado"][wn]["beta"] - curv["P0_generador"][wn]["beta"]) > 1e-6


def test_curvatura_iso_degenerada():
    """Una isoterma con < 4 puntos no produce diagnóstico (None)."""
    d = {"T_K": 20.0, "H": np.array([20000.0, 25000.0, 30000.0]),
         "M": np.array([50.0, 55.0, 60.0]), "linea": np.array([1, 2, 3])}
    assert CURV._curvatura_iso(d, 0.30, 0.90) is None
    d2 = {"T_K": 20.0, "H": np.linspace(20000.0, 40000.0, 8),
          "M": np.linspace(50.0, 70.0, 8), "linea": np.arange(1, 9)}
    r = CURV._curvatura_iso(d2, 0.30, 0.90)
    assert r is not None
    assert set(r) >= {"c2", "signo_c2", "rss_linea", "reduccion_rss", "rms_residual"}
