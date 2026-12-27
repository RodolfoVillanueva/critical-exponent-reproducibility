# -*- coding: utf-8 -*-
"""Pruebas de campo interno, secantes, linealidad y comparación v0.13 (§9–§10).

Verifican la secante a 10 K (completa y adyacentes, con la cota N < ΔH/(4πρΔM)),
la monotonicidad del campo interno antes de ordenar, el contraste mediana vs
mínimo de linealidad y la comparación con la Tabla 1 de Ul Ain et al. (2025).

Ejecución (desde la raíz del repositorio):

    python -m pytest manuscript/candidate_en_v0.21/tests/test_v013_monotonia.py -p no:cacheprovider
"""
from __future__ import annotations

import json
from pathlib import Path

from reproduccion import _isotermas as IV
from reproduccion import _monotonia as MT

CAND = Path(__file__).resolve().parents[1]
DATOS = CAND / "datos"


def _isos():
    isos, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


def _rho():
    j = json.loads((IV.RHO_JSON).read_text(encoding="utf-8"))
    return float(j["density"]["rho_m_g_cm3"])


# ---------------------------------------------------------------------------
# Secantes
# ---------------------------------------------------------------------------

def test_secante_completa_y_min_adyacente():
    sec = MT.secante_extendida(_rho())
    assert abs(sec["secante_completa_Nc"] - 0.7915884025) < 1e-9
    assert abs(sec["min_adyacente_Nc"] - 0.5806145767) < 1e-9


def test_secante_cinco_filas_y_cuatro_adyacentes():
    sec = MT.secante_extendida(_rho())
    assert sec["filas_primarias_1_indexadas"] == [4161, 4162, 4163, 4164, 4165]
    assert len(sec["adyacentes"]) == 4
    assert sec["secante_completa"]["i"] == 1 and sec["secante_completa"]["j"] == 5


def test_secante_diferencias_con_signo():
    sec = MT.secante_extendida(_rho())
    # recorrido descendente en campo aplicado: ΔH_apl < 0 y ΔM < 0
    assert sec["secante_completa"]["DeltaH_apl_Oe"] < 0
    assert sec["secante_completa"]["DeltaM_emu_g"] < 0
    # cota N_c = ΔH/(4π ρ ΔM) > 0 (positiva)
    assert sec["secante_completa"]["N_c"] > 0


def test_secante_cota_formula():
    """N_c = ΔH_apl/(4π ρ_m ΔM) reproduce la cota del par completo."""
    sec = MT.secante_extendida(_rho())
    import math
    dh = sec["secante_completa"]["DeltaH_apl_Oe"]
    dm = sec["secante_completa"]["DeltaM_emu_g"]
    nc = dh / (4.0 * math.pi * _rho() * dm)
    assert abs(nc - sec["secante_completa"]["N_c"]) < 1e-12


def test_secante_unidades_chi_masa_vs_volumen():
    """χ_v (volumétrica, adimensional) = ρ_m·χ_m (másica, emu/g/Oe)."""
    sec = MT.secante_extendida(_rho())
    c = sec["secante_completa"]
    assert abs(float(c["chi_v_ext"]) - _rho() * float(c["chi_m_ext_emu_g_Oe"])) < 1e-12
    assert c["N_c"] > 0


def test_secante_desigualdad_estricta_estres_N07():
    """El estrés N=0.7 cumple la cota completa pero viola la mínima adyacente."""
    sec = MT.secante_extendida(_rho())
    assert sec["secante_completa_Nc"] > 0.7
    assert sec["min_adyacente_Nc"] < 0.7
    assert sec["estres_N07_viola_min_adyacente"] is True


# ---------------------------------------------------------------------------
# Monotonicidad del campo interno
# ---------------------------------------------------------------------------

def test_monotonia_cero_inversiones_alto_campo():
    """En N=0 (focal) los pares de alto campo (≥ 20 kOe) no se invierten."""
    mon = MT.monotonia_campo_interno(_isos(), _rho())
    filas_n0 = [f for f in mon["filas"] if abs(float(f["N"])) < 1e-12]
    assert filas_n0
    # la serie H aplicado es descendente: H_int = H_apl (N=0) también lo es
    for f in filas_n0:
        assert int(f["pares_invertidos"]) == 0
        assert int(f["empates"]) == 0


def test_monotonia_conserva_orden_adquisicion():
    """El diagnóstico parte del orden de adquisición (H aplicado descendente)."""
    mon = MT.monotonia_campo_interno(_isos(), _rho())
    filas = mon["filas"]
    # 21 isotermas H||c × 3 escenarios (N=0, 1/3, 0.7) = 63 filas
    assert len(filas) == 63


def test_monotonia_resumen_valida_direccion():
    """Tabla de dominio (validación 1 §3): N=0 (0/0/0), N=1/3 (2/2/0), N=0.7 (29/23/1)."""
    mon = MT.monotonia_campo_interno(_isos(), _rho())
    r = mon["resumen"]
    assert r["0"]["inversiones_totales"] == 0
    assert r["0"]["inversiones_10_38"] == 0
    assert r["0"]["campos_no_positivos"] == 0
    assert r["0.333333"]["inversiones_totales"] == 2
    assert r["0.333333"]["inversiones_10_38"] == 2
    assert r["0.333333"]["campos_no_positivos"] == 0
    assert r["0.7"]["inversiones_totales"] == 29
    assert r["0.7"]["inversiones_10_38"] == 23
    assert r["0.7"]["campos_no_positivos"] == 1
    assert r["0.7"]["lineas_no_positivas"] == [5485]


def test_monotonia_estres_N07_alto_campo_sin_inversiones():
    """El estrés N=0.7 no introduce inversiones en las ventanas de alto campo."""
    mon = MT.monotonia_campo_interno(_isos(), _rho())
    r = mon["resumen"]
    assert r["0.7"]["inversiones_alto_campo_apl"] == 0
    assert r["0.7"]["inversiones_alto_campo_int"] == 0


def test_monotonia_no_reemplaza_argumento():
    """El argumento recibido se usa tal cual: las medianas se conservan."""
    isos = _isos()
    mon = MT.monotonia_campo_interno(isos, _rho())
    ts = sorted(round(float(f["T_K"]), 5) for f in mon["filas"] if abs(float(f["N"])) < 1e-12)
    assert ts == sorted(round(float(i["T_K"]), 5) for i in isos)


# ---------------------------------------------------------------------------
# Linealidad (mediana vs mínimo)
# ---------------------------------------------------------------------------

def test_linealidad_mediana_vs_minimo():
    lin = MT.linealidad_isotermas(_isos())
    r20 = lin["resumen"]["20-40"]
    r30 = lin["resumen"]["30-40"]
    assert abs(r20["mediana_MAP_materializada"] - 0.996147) < 1e-5
    assert abs(r20["minimo_individual"] - 0.941876) < 1e-4
    assert abs(r30["mediana_MAP_materializada"] - 0.999339) < 1e-5
    assert abs(r30["minimo_individual"] - 0.993423) < 1e-4
    # el mínimo queda por debajo del umbral 0.995 aunque la mediana lo supere
    assert r20["minimo_individual"] < 0.995
    assert r20["mediana_MAP_materializada"] >= 0.995


# ---------------------------------------------------------------------------
# Comparación Ul Ain
# ---------------------------------------------------------------------------

def test_comparacion_ul_ain_tabla_1():
    cmp_ = MT.comparacion_ul_ain(_isos())
    metodos = [t["metodo"] for t in cmp_["tabla_1_publicada"]]
    assert "MAP" in metodos
    assert "Kouvel-Fisher" in metodos
    # la fuente documental está citada
    assert cmp_["doi"] == "10.1038/s41598-025-25086-1"
    # el reanálisis focal tiene ambas ventanas
    assert "20-40" in cmp_["reanalisis_focal"]
    assert "30-40" in cmp_["reanalisis_focal"]
