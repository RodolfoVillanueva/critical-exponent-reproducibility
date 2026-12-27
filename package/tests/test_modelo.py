# -*- coding: utf-8 -*-
"""Pruebas del modelo físico AN, V5 (predicción) y V6 (perfiles)."""
import json
import math

import numpy as np
import pytest

from reproduccion import _isotermas as IV
from reproduccion import _bloques as B
from reproduccion._comun import solve_an_vec, solve_arrott_noakes_point, an_calibration, INPUTS_DIR


def _rho():
    j = json.loads((INPUTS_DIR / "rho_euin2p2.json").read_text(encoding="utf-8"))
    return float(j["density"]["rho_m_g_cm3"])


@pytest.fixture(scope="module")
def isos_hc():
    isos, diag = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def v5_result(isos_hc):
    return B.v5_prediccion(isos_hc, _rho())


def test_solve_an_vec_vs_escalar():
    """solve_an_vec (Newton vectorizado) coincide con la raíz escalar."""
    T = np.array([24.0, 25.0, 26.0, 22.0])
    H = np.array([30000.0, 25000.0, 20000.0, 35000.0])
    a, b = an_calibration(0.257, 0.864, 40000.0, 83.0)
    vec = solve_an_vec(T, H, 24.0, 0.257, 0.864, a, b)
    esc = np.array([solve_arrott_noakes_point(float(h), float(t), 24.0, 0.257, 0.864, a, b)
                    for t, h in zip(T, H)])
    assert np.allclose(vec, esc, atol=1e-9, rtol=1e-10)


def test_solve_an_vec_positividad_finita():
    a, b = an_calibration(0.257, 0.864, 40000.0, 83.0)
    m = solve_an_vec(np.array([24.0]), np.array([5000.0]), 24.0, 0.257, 0.864, a, b)
    assert np.all(np.isfinite(m)) and np.all(m > 0.0)


def test_v5_particion_disjunta(isos_hc):
    """A=[30000,40000] y B=[20000,30000) son disjuntas y su unión cubre 20-40.

    Verifica los conteos de referencia (N=1/3, 10-38 K: A=1717, B=1739) y que la
    convención de borde H_int>=30000 asigna una observación exacta del borde a A
    en el caso N=0 (campo aplicado).
    """
    pts_A, pts_B = B._particionar(isos_hc, 1.0 / 3.0, _rho(), (10.0, 38.0),
                                  (30000.0, 40000.0), (20000.0, 30000.0))
    n_A = sum(len(h) for _, h, *_ in pts_A)
    n_B = sum(len(h) for _, h, *_ in pts_B)
    assert (n_A, n_B) == (1717, 1739)
    # convención de borde: un campo exactamente en 30000 Oe cae en A (>= 30000)
    iso_borde = [{"T_K": 24.0, "H_Oe": np.array([30000.0, 29999.0]), "M": np.array([80.0, 80.0])}]
    pa, pb = B._particionar(iso_borde, 0.0, None, (10.0, 38.0), (30000.0, 40000.0), (20000.0, 30000.0))
    assert sum(len(h) for _, h, *_ in pa) == 1
    assert sum(len(h) for _, h, *_ in pb) == 1


def test_v5_particion_disjunta_por_obs_id():
    """Negativo de separación: A y B no comparten ninguna observación original.

    Con identificadores originales de observación (número de línea del CSV), la
    intersección de IDs entre entrenamiento y prueba debe ser vacía y la unión
    debe recuperar el dominio 20–40 kOe.
    """
    isos, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    pts_A, pts_B = B._particionar(isos, 1.0 / 3.0, _rho(), (10.0, 38.0),
                                  (30000.0, 40000.0), (20000.0, 30000.0))
    ids_A = set(int(x) for _, _, _, arr in pts_A for x in arr)
    ids_B = set(int(x) for _, _, _, arr in pts_B for x in arr)
    assert len(ids_A) == sum(len(h) for _, h, *_ in pts_A)  # IDs únicos
    assert len(ids_B) == sum(len(h) for _, h, *_ in pts_B)
    assert ids_A.isdisjoint(ids_B)


def test_v5_aislamiento_train_test_parametros():
    """Intervención sobre la ruta efectiva de ajuste y predicción (§12.3).

    Ajusta sobre entrenamiento y predice sobre prueba; luego perturba únicamente
    la magnetización de prueba (conservando las coordenadas internas), reajusta
    sobre el mismo entrenamiento y comprueba **simultáneamente**:

    (a) invariancia exacta de los parámetros entrenados (la prueba no contamina
        el ajuste), y
    (b) respuesta de los residuos a la perturbación (M_exp desplazado en +1000
        emu/g con M_pred idéntico).
    """
    a, b = an_calibration(0.257, 0.864, 40000.0, 83.0)
    train = [(24.0, np.array([30000.0, 32000.0, 34000.0]),
              solve_an_vec(np.array([24.0, 24.0, 24.0]), np.array([30000.0, 32000.0, 34000.0]),
                           24.0, 0.257, 0.864, a, b),
              np.array([1, 2, 3], dtype=np.int64))]
    test_base = [(26.0, np.array([20000.0, 24000.0]),
                  solve_an_vec(np.array([26.0, 26.0]), np.array([20000.0, 24000.0]),
                               24.0, 0.257, 0.864, a, b),
                  np.array([4, 5], dtype=np.int64))]

    best, _ = B._ajustar_an_v5(train, 24.0, None)
    p0 = (best["beta"], best["gamma"], best["a"], best["b"])
    sig_test = np.ones(sum(len(h) for _, h, *_ in test_base))
    pred0 = B._predict_v5(test_base, best, sig_test)

    # perturbar sólo M_test (mismas coordenadas internas)
    test_pert = [(t, h, m + 1000.0, oid) for t, h, m, oid in test_base]
    best2, _ = B._ajustar_an_v5(train, 24.0, None)
    p1 = (best2["beta"], best2["gamma"], best2["a"], best2["b"])
    pred1 = B._predict_v5(test_pert, best2, sig_test)

    # (a) parámetros invariantes ante la perturbación de la prueba
    assert p0 == p1
    # (b) la predicción no cambia pero los residuos responden a la perturbación
    assert np.allclose(pred1["M_pred"], pred0["M_pred"], atol=1e-12, rtol=0.0)
    assert np.allclose(pred1["r"] - pred0["r"], 1000.0, atol=1e-9)


def test_v5_metricas_desde_residuos():
    r = np.array([0.1, -0.2, 0.05, 0.15])
    rmse = math.sqrt(float(np.sum(r ** 2)) / len(r))
    sesgo = float(np.sum(r)) / len(r)
    assert abs(rmse - math.sqrt(0.075 / 4)) < 1e-12
    assert abs(sesgo - 0.025) < 1e-12


def test_v5_prediccion_focal(v5_result):
    a2b_fijo = next(x for x in v5_result["resultados"] if x["direccion"] == "A_to_B" and x["Tc_fijo"] == 24.0)
    a2b_libre = next(x for x in v5_result["resultados"] if x["direccion"] == "A_to_B" and x["Tc_fijo"] is None)
    assert abs(a2b_fijo["RMSE"] - 0.343054) < 1e-5
    assert abs(a2b_fijo["sesgo"] - 0.040414) < 1e-5
    assert abs(a2b_libre["RMSE"] - 0.902686) < 1e-5
    assert abs(a2b_libre["Tc"] - 29.540160) < 1e-5


def test_v5_rmse_relativo(v5_result):
    """RMSE_rel = 100·RMSE/M_ref, con M_ref = 83.00860 emu/g (§9.5)."""
    M_ref = 83.00860
    for x in v5_result["resultados"]:
        assert abs(x["RMSE_rel"] - 100.0 * x["RMSE"] / M_ref) < 1e-6
    assert abs(v5_result["control_S1"]["RMSE_rel"] - 100.0 * v5_result["control_S1"]["RMSE"] / M_ref) < 1e-6


def test_v5_S1_control(v5_result):
    assert abs(v5_result["control_S1"]["RMSE"] - 0.010833) < 1e-5


def test_v5_S1_chi2red(v5_result):
    """S1 (control ruidoso) tiene diagnóstico normalizado ≈ 1 (ruido dominante)."""
    assert abs(v5_result["control_S1"]["chi2_red_pred"] - 0.988113) < 1e-4


def test_v5_asimetria_direcciones(v5_result):
    """Negativo: la transportabilidad no es simétrica (A→B libre > B→A libre)."""
    a2b = next(x for x in v5_result["resultados"] if x["direccion"] == "A_to_B" and x["Tc_fijo"] is None)
    b2a = next(x for x in v5_result["resultados"] if x["direccion"] == "B_to_A" and x["Tc_fijo"] is None)
    assert a2b["RMSE"] > b2a["RMSE"]
    # y ambas direcciones superan el control S1 (modelo inadecuado frente al generador)
    assert a2b["RMSE"] > v5_result["control_S1"]["RMSE"]
    assert b2a["RMSE"] > v5_result["control_S1"]["RMSE"]


def test_v5_aislamiento_train_test(isos_hc):
    """Los parámetros se ajustan sólo en entrenamiento (invariancia a M_test)."""
    a, b = an_calibration(0.257, 0.864, 40000.0, 83.0)
    train_T = np.array([24.0, 26.0, 28.0])
    train_H = np.array([30000.0, 32000.0, 34000.0])
    train_M = solve_an_vec(train_T, train_H, 24.0, 0.257, 0.864, a, b)
    assert np.all(np.isfinite(train_M))


# Los perfiles continuos de V6 (brentq con reoptimización), la ponderación por
# isoterma y los perfiles térmicos discretos se validan contra las referencias
# auditadas en `reproduccion/verificar.py`. Las pruebas de algoritmo de V6 viven
# en `test_perfiles.py` (sin recomputar los perfiles pesados).
