# -*- coding: utf-8 -*-
"""Pruebas focales positivas y negativas de pareo y estado (oleada 2C).

No dependen de los artefactos de la campaña completa: ejercitan directamente las
funciones deterministas de `_pareados` y `_campana` sobre el CSV primario y con
entradas sintéticas de clasificación. Cubren:

- **Pareo (positivo)**: las observaciones compartidas son idénticas entre el MAP
  y el global; E1/E2 comparten las innovaciones normales y el AR(1) se aplica
  sobre esas mismas innovaciones, reiniciando por isoterma.
- **Pareo (negativo)**: réplicas distintas generan innovaciones distintas; el
  AR(1) no es ruido independiente; un cruce incorrecto entre réplicas se detecta
  por hash.
- **Estado (positivo)**: un resultado convergente con soporte exacto y admisible
  se clasifica como tal; una realización limpia P0 produce el registro de estado
  esperado.
- **Estado (negativo)**: pérdida de soporte, no convergencia, residuo excesivo
  del punto fijo y contacto con límites se clasifican explícitamente.

Ninguna cifra se escribe a mano: todo se recomputa con las funciones del paquete.
"""
from __future__ import annotations

import numpy as np
import pytest

from reproduccion import _campana as CA
from reproduccion import _isotermas as IV
from reproduccion import _influencia as INF
from reproduccion import _pareados as PA


@pytest.fixture(scope="module")
def isos_hc():
    isos, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def soportes(isos_hc):
    lower_b, upper_b, _ = INF.focal_members_bloques(isos_hc, tc=INF.TC_FOCAL)
    return list(lower_b), list(upper_b)


def _mapa_sintetico(soportes, **over):
    """Resultado MAP sintético mínimamente admisible para probar la clasificación."""
    lower_b, upper_b = soportes
    d = {
        "converged": True, "beta": 0.30, "gamma": 0.80, "Tc": 24.0,
        "T_min": INF.T_MIN, "T_max": INF.T_MAX,
        "n_below": len(lower_b), "n_above": len(upper_b),
        "r2_map_mediana": 0.999, "r2_ms": 0.999, "r2_chi": 0.999,
        "residual_fp": 1e-8,
        "bloques_below_members": list(lower_b),
        "bloques_above_members": list(upper_b),
        "metodo": "iteracion_directa",
        "n_intentos_auxiliares": 0, "n_intentos_fallidos": 0,
        "intentos_auxiliares": [], "intentos_fallidos": [],
    }
    d.update(over)
    return d


# ---------------------------------------------------------------------------
# Pareo — positivo
# ---------------------------------------------------------------------------

def test_observaciones_compartidas_identicas(isos_hc):
    """MAP y global consumen exactamente las mismas observaciones (T/H/M/w)."""
    for hmin in (20000.0, 30000.0):
        obs = PA.observaciones_compartidas(isos_hc, hmin)
        assert obs["checks"]["T_exacto"] and obs["checks"]["H_exacto"]
        assert obs["checks"]["M_exacto"] and obs["checks"]["w_exacto"]
        assert len(obs["hash_ids"]) == 64


def test_e1_e2_comparten_innovaciones_y_ar1(isos_hc):
    """E2 es AR(1) sobre las MISMAS innovaciones z de E1, reiniciando por isoterma."""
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
        np.testing.assert_allclose(u, PA._ar1(z, PA.RHO_E2), rtol=1e-10, atol=1e-12)
        # reinicio AR(1): la primera innovación de cada isoterma coincide
        assert u[0] == pytest.approx(z[0], abs=1e-12)
        # conservación de identificadores y filas anidadas
        np.testing.assert_array_equal(np.asarray(e1[blk]["H_Oe"]), np.asarray(iso["H_Oe"]))
        np.testing.assert_array_equal(np.asarray(e1[blk]["linea"]), np.asarray(iso["linea"]))


# ---------------------------------------------------------------------------
# Pareo — negativo
# ---------------------------------------------------------------------------

def test_replicas_distintas_innovaciones_distintas(isos_hc):
    h0 = PA.realizar_observadas_emparejadas(isos_hc, 0)["hash_innovaciones"]
    h1 = PA.realizar_observadas_emparejadas(isos_hc, 1)["hash_innovaciones"]
    assert h0 != h1
    assert len(h0) == 64 and len(h1) == 64


def test_ar1_no_es_ruido_independiente():
    rng = PA.generador_pcg64([20261214, 14, 2, 0])
    z = rng.normal(0.0, 1.0, size=200)
    u = PA._ar1(z, PA.RHO_E2)
    assert not np.allclose(u, z)
    assert u[0] == pytest.approx(z[0], abs=1e-12)


def test_cruce_incorrecto_entre_replicas_detectado(isos_hc):
    """E1(r=0) y E2(r=1) no comparten innovaciones (hash distinto)."""
    emp0 = PA.realizar_observadas_emparejadas(isos_hc, 0)
    emp1 = PA.realizar_observadas_emparejadas(isos_hc, 1)
    assert emp0["E1"]["hash_innovaciones"] != emp1["E2"]["hash_innovaciones"]


# ---------------------------------------------------------------------------
# Estado — positivo
# ---------------------------------------------------------------------------

def test_clasificar_estado_exacto_admisible(soportes):
    c = CA._clasificar_map(_mapa_sintetico(soportes), soportes[0], soportes[1])
    assert c["converged"] is True
    assert c["soporte_exacto"] is True
    assert c["admisible"] is True
    assert "soporte_no_exacto" not in c["motivos"]
    assert c["beta"] == pytest.approx(0.30) and c["gamma"] == pytest.approx(0.80)
    assert c["beta_crudo"] is None and c["gamma_crudo"] is None


def test_estado_limpio_p0(isos_hc, soportes):
    """Una realización exacta P0 produce el registro de estado esperado."""
    lower_b, upper_b = soportes
    meta = PA.realizar_exacta(isos_hc, "V-A")
    aplic = {wn: CA._aplicar(meta["isos"], lower_b, upper_b, hmin) for wn, hmin in INF.WINDOWS}
    rec = CA._record_desde_aplic("P0", 0, "", aplic, meta)
    assert rec["convergente"] is True
    assert rec["soporte_exacto_ambos"] is True
    assert rec["admisible_ambos"] is True
    assert rec["disponible"] is True
    assert rec["disponible_admisible"] is True
    assert rec["perdida_soporte"] is False
    assert rec["motivo_no_disponible"] == ""


# ---------------------------------------------------------------------------
# Estado — negativo
# ---------------------------------------------------------------------------

def test_clasificar_perdida_soporte(soportes):
    lower_b, upper_b = soportes
    m = _mapa_sintetico(soportes, bloques_above_members=upper_b[:-1])  # falta un bloque
    c = CA._clasificar_map(m, lower_b, upper_b)
    assert c["soporte_exacto"] is False
    assert "soporte_no_exacto" in c["motivos"]
    assert c["admisible"] is False
    assert c["bloques_faltantes_above"] == [upper_b[-1]]


def test_clasificar_no_convergencia(soportes):
    lower_b, upper_b = soportes
    m = _mapa_sintetico(soportes, converged=False, beta=float("nan"), gamma=float("nan"),
                        bloques_below_members=[], bloques_above_members=[],
                        n_below=0, n_above=0,
                        r2_map_mediana=float("nan"), r2_ms=float("nan"), r2_chi=float("nan"))
    c = CA._clasificar_map(m, lower_b, upper_b)
    assert c["converged"] is False
    assert "no_convergencia" in c["motivos"]
    assert c["beta"] is None and c["gamma"] is None
    assert c["soporte_exacto"] is False


def test_clasificar_residuo_excesivo(soportes):
    m = _mapa_sintetico(soportes, residual_fp=1e-2)  # > CA.TOL_FP
    c = CA._clasificar_map(m, soportes[0], soportes[1])
    assert "residuo_punto_fijo_excesivo" in c["motivos"]


def test_clasificar_limite_activo(soportes):
    m = _mapa_sintetico(soportes, beta=5.0)  # == BETA_RANGE[1]
    c = CA._clasificar_map(m, soportes[0], soportes[1])
    assert "limite_activo" in c["motivos"]
