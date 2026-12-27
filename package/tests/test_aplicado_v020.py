# -*- coding: utf-8 -*-
"""Pruebas científicas de la predicción autoconsistente, v0.20.

T-20261218-v20p. Los ajustes focales usan exclusivamente entrenamiento.
Las comprobaciones de artefactos leen las salidas ya materializadas.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from reproduccion import _aplicado as A
from reproduccion import _bloques as B
from reproduccion import _comun as C
from reproduccion import _isotermas as IV
from reproduccion import _diagnostico_termico as DT
from reproduccion import verificar as V


CAND = C.OUTPUT_DIR
BASE = CAND / "datos/aplicado"
V5 = CAND / "datos/v5"
VENTANAS = (("10-38", 10.0, 38.0), ("15.5-32.5", 15.5, 32.5))
SENTIDOS = ("A_to_B", "B_to_A")
FACTORES = (0.0, 1.0 / 3.0)
TRATAMIENTOS = (24.0, None)
TIPOS = ("experimento", "S0", "S1")
PARAM = ("beta", "gamma", "a", "b", "Tc")


def leer_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def llave(r):
    return (
        r["datos"], float(r["N"]), r["ventana_T"], r["direccion"],
        None if not r["Tc_fijo"] else float(r["Tc_fijo"]),
    )


@pytest.fixture(scope="module")
def primario():
    originales, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    assert sha(IV.ISO_CSV) == IV.ISO_SHA
    ds = A._aplanar(originales)
    assert len(np.unique(ds["id"])) == len(ds["id"])
    return ds


@pytest.fixture(scope="module")
def referencias():
    matriz = leer_csv(V5 / "prediccion_bidireccional.csv")
    por_clave = {llave(x): x for x in matriz}
    assert len(por_clave) == len(matriz) == 48
    puntos = {}
    for x in leer_csv(V5 / "residuos_predictivos.csv"):
        k = llave(x)
        obs = int(x["obs_id"])
        grupo = puntos.setdefault(k, {})
        assert obs not in grupo
        grupo[obs] = x
    assert set(puntos) == set(por_clave)
    return por_clave, puntos


def theta_control():
    a, b = C.an_calibration(A.BETA_TRUE, A.GAMMA_TRUE, 40000.0, 75.0)
    return np.array([A.BETA_TRUE, A.GAMMA_TRUE, np.log(a), np.log(b), A.TC_TRUE])


def raiz_independiente(t, h, theta, k):
    beta, gamma, la, lb, tc = theta
    a, b = np.exp(la), np.exp(lb)

    def f(m):
        return a * (t - tc) / tc + b * m ** (1 / beta) - (h / m - k) ** (1 / gamma)

    lo = 1e-6
    if k:
        hi = np.nextafter(h / k, 0.0)
    else:
        hi = 1.0
        while f(hi) <= 0.0:
            hi *= 2.0
    assert f(lo) < 0 < f(hi)
    return brentq(f, lo, hi, xtol=1e-12, rtol=1e-14)


@pytest.mark.parametrize("N", FACTORES)
def test_raiz_fisica_cierre_y_referencia_independiente(N):
    T = np.array([10.0, 15.5, 22.0, 24.0, 27.0, 32.5, 38.0])
    H = np.array([20000., 23000., 29999., 30000., 32000., 39000., 40000.])
    theta = theta_control()
    k = 4 * np.pi * V.RHO_M * N
    m, estado, F, cierre = A.resolver(T, H, theta, k)
    esperado = np.array([raiz_independiente(t, h, theta, k) for t, h in zip(T, H)])
    assert np.all(estado == "ok")
    assert np.all(np.isfinite(m)) and np.all(m > 0)
    assert np.all(H - k * m > 0)
    np.testing.assert_allclose(m, esperado, rtol=2e-12, atol=2e-11)
    np.testing.assert_array_equal(A.predecir(T, H, theta, k), m)
    be, ga, la, lb, tc = theta
    at = np.exp(la) * (T - tc) / tc
    bm = np.exp(lb) * m ** (1 / be)
    uq = (H / m - k) ** (1 / ga)
    escala = np.maximum(1, np.abs(at) + bm + uq)
    np.testing.assert_allclose(F / escala, (at + bm - uq) / escala, atol=2e-14)
    np.testing.assert_allclose(cierre, np.abs(at + bm - uq) / escala, atol=2e-14)
    assert np.max(cierre) <= A.TOL_CIERRE
    if N == 0:
        original = C.solve_an_vec(T, H, tc, be, ga, np.exp(la), np.exp(lb))
        np.testing.assert_allclose(m, original, rtol=5e-13, atol=5e-12)


def test_raiz_ausente_extremo_abierto_y_entradas_invalidas():
    # Con beta=gamma=a=b=1, Tc=2 y k=1, el límite es (T-2)/2+Ha.
    theta = np.array([1., 1., 0., 0., 2.])
    T = np.array([1., 1., 1., 2., np.nan, 2., 2., 2.])
    H = np.array([0.25, 0.5, 0.75, 1., 1., 0., -1., np.inf])
    m, estado, F, cierre = A.resolver(T, H, theta, 1.)
    assert estado.tolist() == [
        "sin_raiz_fisica", "sin_raiz_fisica", "ok", "ok",
        "entrada_no_valida", "entrada_no_valida",
        "entrada_no_valida", "entrada_no_valida",
    ]
    malos = estado != "ok"
    assert np.all(np.isnan(m[malos]))
    assert np.all(np.isnan(F[malos])) and np.all(np.isnan(cierre[malos]))
    assert np.all((m[~malos] > 0) & (m[~malos] < H[~malos]))
    for j in (2, 3):
        assert m[j] == pytest.approx(
            raiz_independiente(T[j], H[j], theta, 1.), abs=1e-12
        )
    with pytest.raises(A._RaizInvalida) as exc:
        A.residual_jac_aplicado(theta, T[:3], H[:3], np.ones(3), 1.)
    assert exc.value.detalle == {"sin_raiz_fisica": 2}
    with pytest.raises(ValueError):
        A.resolver(T, H, theta, -1.)
    for j in (0, 1, 4):
        invalida = theta.copy()
        invalida[j] = 0
        with pytest.raises(ValueError):
            A.resolver(T, H, invalida, 1.)
    for n, rho in ((-1., 1.), (0., 0.), (np.nan, 1.), (0., np.inf)):
        with pytest.raises(ValueError):
            A._k(n, rho)


@pytest.mark.parametrize("N", FACTORES)
def test_jacobiano_implicito_cinco_columnas(N):
    T = np.array([11., 16., 20., 23.8, 24., 24.2, 30., 35.])
    H = np.array([20000., 22000., 25000., 29000., 30000., 31000., 35000., 40000.])
    M = np.linspace(55., 78., len(T))
    theta = theta_control()
    k = 4 * np.pi * V.RHO_M * N
    r, J = A.residual_jac_aplicado(theta, T, H, M, k)
    assert J.shape == (len(T), 5)
    assert np.all(np.isfinite(J))
    np.testing.assert_allclose(r, M - A.predecir(T, H, theta, k), atol=1e-14)
    for j in range(5):
        paso = 1e-6 * max(1., abs(theta[j]))
        d = np.eye(5)[j] * paso
        mas = np.array([raiz_independiente(t, h, theta + d, k) for t, h in zip(T, H)])
        menos = np.array([raiz_independiente(t, h, theta - d, k) for t, h in zip(T, H)])
        central = (menos - mas) / (2 * paso)
        np.testing.assert_allclose(J[:, j], central, rtol=3e-6, atol=2e-7)
    contraste = A.verificar_jacobiano(theta, T, H, M, k)
    assert set(contraste["por_columna"]) == {"beta", "gamma", "log_a", "log_b", "Tc"}
    assert contraste["max_rel_escalado"] < 1e-6
    _, J2 = A.residual_jac_aplicado(theta, T, H, M + 50., k)
    np.testing.assert_array_equal(J, J2)
    for tc in TRATAMIENTOS:
        ev = A._Evaluador({"T": T, "Ha": H, "M": M}, k, tc)
        x = theta if tc is None else theta[:4]
        np.testing.assert_array_equal(ev.fun(x), r)
        np.testing.assert_array_equal(ev.jac(x), J[:, :len(x)])


@pytest.mark.parametrize("ventana,tmin,tmax", VENTANAS)
def test_fronteras_aplicadas_y_temperatura(ventana, tmin, tmax):
    H = np.array([
        np.nextafter(20000., -np.inf), 20000.,
        np.nextafter(30000., -np.inf), 30000.,
        np.nextafter(30000., np.inf), 40000.,
        np.nextafter(40000., np.inf), np.nan, np.inf,
    ])
    T = np.full(len(H), 24.)
    d = A.particionar(T, H, tmin, tmax)
    assert d["A"].tolist() == [False, False, False, True, True, True, False, False, False]
    assert d["B"].tolist() == [False, True, True, False, False, False, False, False, False]
    assert not np.any(d["A"] & d["B"])
    T = np.array([
        np.nextafter(tmin, -np.inf), tmin, tmax,
        np.nextafter(tmax, np.inf), np.nan, np.inf,
    ])
    for h, banda in ((20000., "B"), (30000., "A"), (40000., "A")):
        d = A.particionar(T, h, tmin, tmax)
        assert d[banda].tolist() == [False, True, True, False, False, False]
        assert not np.any(d["B" if banda == "A" else "A"])


def test_identificadores_repetidos_vacios_y_solapamiento():
    def ds(ids):
        return {"id": np.asarray(ids, np.int64)}

    assert A._comprobar_particion(ds([1, 2]), ds([3, 4])) == 0
    for x, y in (([1, 2], [2, 3]), ([1, 1], [3]), ([1], [3, 3]), ([], [2]), ([1], [])):
        with pytest.raises(ValueError):
            A._comprobar_particion(ds(x), ds(y))
    with pytest.raises(ValueError):
        A._reordenar(ds([1, 2]), ds([1, 3]))
    with pytest.raises(ValueError):
        A._reordenar(ds([1, 1]), ds([1, 2]))


def test_estados_sin_ajuste_y_penalizacion_no_admisible(monkeypatch):
    ds = {
        "id": np.array([1, 2]),
        "T": np.array([1., 1.]),
        "Ha": np.array([0.25, 0.5]),
        "M": np.ones(2),
    }
    pred = A._prediccion(ds, None, 1.)
    assert np.all(pred["estado"] == "sin_ajuste")
    for p in ("m", "r", "H_pred", "F", "cierre"):
        assert np.all(np.isnan(pred[p]))
    theta = np.array([1., 1., 0., 0., 2.])
    ev = A._Evaluador(ds, 1., None)
    r, J = ev.evaluar(theta)
    assert np.all(np.isfinite(r)) and np.all(r > 0)
    assert np.all(J == 0)
    assert ev.n_invalidas == 1
    assert dict(ev.fallos) == {"sin_raiz_fisica": 2}
    ev.jac(theta.copy())
    assert ev.n_invalidas == 1
    assert A._metricas([]) == {"rss": None, "RMSE": None, "sesgo": None}
    assert A._metricas([1., np.nan]) == {"rss": None, "RMSE": None, "sesgo": None}
    with pytest.raises(ValueError):
        A.ajustar({**ds, "M": np.array([1., np.nan])}, 1., 24.)

    # Un optimizador que declare éxito en una solución sin raíz física
    # debe quedar rechazado por la reevaluación sin penalización.
    from types import SimpleNamespace

    monkeypatch.setattr(A, "_inicios", lambda train, tc: iter([theta.copy()]))

    def falso_exito(fun, x0, **kwargs):
        fun(x0)
        return SimpleNamespace(
            x=x0, nfev=1, optimality=0., status=1, success=True,
        )

    monkeypatch.setattr(A, "least_squares", falso_exito)
    mejor, registros = A.ajustar(ds, 1., None)
    assert mejor is None and len(registros) == 1
    assert registros[0]["converged"] is False
    assert registros[0]["seleccionado"] is False
    assert registros[0]["rss_train"] is None
    assert registros[0]["ensayos_invalidos"] == 1
    assert json.loads(registros[0]["fallos_raiz"]) == {"sin_raiz_fisica": 2}


@pytest.mark.parametrize("ventana,tmin,tmax", VENTANAS)
@pytest.mark.parametrize("direccion", SENTIDOS)
@pytest.mark.parametrize("N", FACTORES)
def test_invariancia_particion_controles_y_escalas(
    primario, ventana, tmin, tmax, direccion, N,
):
    k = 4 * np.pi * V.RHO_M * N
    original = {c: x.copy() for c, x in primario.items()}
    m = A.particionar(original["T"], original["Ha"], tmin, tmax)
    banda_test = "B" if direccion == "A_to_B" else "A"
    retenidas = m[banda_test]
    alterado = {c: x.copy() for c, x in original.items()}
    alterado["M"][retenidas] = (
        -1000. - np.arange(int(retenidas.sum()), dtype=float)
    )
    assert np.all(alterado["M"][retenidas] != original["M"][retenidas])
    assert np.array_equal(alterado["M"][~retenidas], original["M"][~retenidas])
    antes, meta, escalas = A.preparar_prospectiva(original, tmin, tmax, direccion, k)
    despues, meta2, escalas2 = A.preparar_prospectiva(alterado, tmin, tmax, direccion, k)
    assert meta == meta2 and escalas == escalas2
    assert set(antes) == set(despues) == set(TIPOS)
    for tipo in TIPOS:
        tr, te = antes[tipo]
        tr2, te2 = despues[tipo]
        assert set(tr) == set(tr2) and set(te) == set(te2)
        for c in tr:
            np.testing.assert_array_equal(tr[c], tr2[c])
        for c in te:
            if tipo == "experimento" and c == "M":
                assert np.all(te[c] != te2[c])
            else:
                np.testing.assert_array_equal(te[c], te2[c])
        assert A._comprobar_particion(tr, te) == 0
        np.testing.assert_array_equal(np.sort(te["id"]), np.sort(original["id"][retenidas]))
        for tc in TRATAMIENTOS:
            np.testing.assert_array_equal(
                np.stack(list(A._inicios(tr, tc))),
                np.stack(list(A._inicios(tr2, tc))),
            )
    # Una alteración de entrenamiento sí debe poder afectar la calibración.
    train_mask = m["A" if direccion == "A_to_B" else "B"]
    cambiado = {c: x.copy() for c, x in original.items()}
    cambiado["M"][train_mask] *= 1.1
    _, meta3, _ = A.preparar_prospectiva(cambiado, tmin, tmax, direccion, k)
    assert meta3["Mmax_train"] != meta["Mmax_train"]
    assert meta3["b_true"] != meta["b_true"]


@pytest.mark.parametrize("direccion", SENTIDOS)
@pytest.mark.parametrize("N", FACTORES)
@pytest.mark.parametrize("tc", TRATAMIENTOS)
def test_invariancia_ajuste_y_prediccion_al_alterar_M_retenida(
    primario, direccion, N, tc,
):
    # Dos ajustes efectivos con la misma receta multiarrranque.
    # Se acota el soporte por muestreo determinista de campos en cada bloque.
    k = 4 * np.pi * V.RHO_M * N
    tmin, tmax = 15.5, 32.5
    mascaras = A.particionar(primario["T"], primario["Ha"], tmin, tmax)
    indices = []
    for bloque in np.unique(primario["bloque"]):
        for banda in ("A", "B"):
            idx = np.flatnonzero((primario["bloque"] == bloque) & mascaras[banda])
            if idx.size:
                orden = idx[np.argsort(primario["Ha"][idx], kind="stable")]
                indices.extend(orden[np.linspace(0, len(orden) - 1, min(18, len(orden)),
                                                 dtype=int)])
    ds = A._tomar(primario, np.asarray(indices, dtype=int))
    mascara = A.particionar(ds["T"], ds["Ha"], tmin, tmax)
    retenidas = mascara["B" if direccion == "A_to_B" else "A"]
    cambio = {c: v.copy() for c, v in ds.items()}
    cambio["M"][retenidas] += 1000. + np.arange(int(retenidas.sum()))
    resultados = []
    for fuente in (ds, cambio):
        pares, meta, escalas = A.preparar_prospectiva(fuente, tmin, tmax, direccion, k)
        train, test = pares["experimento"]
        mejor, intentos = A.ajustar(train, k, tc)
        assert mejor is not None and mejor["converged"]
        assert len(intentos) == len(B.INITS_V5) * (
            1 if tc is not None else 1 + len(B.TC_GRID_LIBRE)
        )
        assert sum(x["seleccionado"] for x in intentos) == 1
        pred = A._prediccion(test, mejor, k)
        assert np.all(pred["estado"] == "ok")
        resultados.append((train, test, mejor, intentos, pred, meta, escalas))
    tr1, te1, a1, i1, p1, meta1, esc1 = resultados[0]
    tr2, te2, a2, i2, p2, meta2, esc2 = resultados[1]
    assert meta1 == meta2 and esc1 == esc2
    for c in tr1:
        np.testing.assert_array_equal(tr1[c], tr2[c])
    for c in ("id", "bloque", "T", "Ha"):
        np.testing.assert_array_equal(te1[c], te2[c])
    assert np.all(te1["M"] != te2["M"])
    assert a1["inicio"] == a2["inicio"]
    for c in (*PARAM, "rss_train"):
        assert a1[c] == a2[c]
    for x, y in zip(i1, i2):
        assert x["inicio"] == y["inicio"]
        assert x["converged"] == y["converged"]
        assert x["seleccionado"] == y["seleccionado"]
        assert x["rss_train"] == y["rss_train"]
    for c in ("m", "H_pred", "estado", "F", "cierre"):
        np.testing.assert_array_equal(p1[c], p2[c])
    np.testing.assert_allclose(p2["r"] - p1["r"], te2["M"] - te1["M"],
                               rtol=1e-14, atol=1e-12)
    assert np.all(p1["r"] != p2["r"])


@pytest.mark.parametrize("ventana,tmin,tmax", VENTANAS)
@pytest.mark.parametrize("direccion", SENTIDOS)
@pytest.mark.parametrize("tc", TRATAMIENTOS)
def test_N0_reajuste_independiente_equivalente_a_V5(
    primario, referencias, ventana, tmin, tmax, direccion, tc, monkeypatch,
):
    matriz, puntos = referencias
    clave = ("experimento", 0., ventana, direccion, tc)
    inversa = "B_to_A" if direccion == "A_to_B" else "A_to_B"
    opuesta = ("experimento", 0., ventana, inversa, tc)
    ref = matriz[clave]
    pares, _, _ = A.preparar_prospectiva(primario, tmin, tmax, direccion, 0.)
    train, test = pares["experimento"]
    assert set(map(int, train["id"])) == set(puntos[opuesta])
    assert set(map(int, test["id"])) == set(puntos[clave])
    for muestra, kk in ((train, opuesta), (test, clave)):
        v = [puntos[kk][int(i)] for i in muestra["id"]]
        np.testing.assert_array_equal(muestra["M"], [float(x["M_exp"]) for x in v])
        np.testing.assert_array_equal(muestra["Ha"], [float(x["H_int_Oe"]) for x in v])
        np.testing.assert_array_equal(muestra["T"], [float(x["isoterma_T"]) for x in v])

    def prohibido(*args, **kwargs):
        pytest.fail("El reajuste independiente intentó reutilizar la solución histórica")

    monkeypatch.setattr(A, "_arranques_v5", prohibido)
    monkeypatch.setattr(A, "_referencia_v5", prohibido)
    monkeypatch.setattr(A, "_mismo_entrenamiento", prohibido)
    optimizador = A.least_squares
    llamadas = []

    def contar(fun, x0, **kwargs):
        llamadas.append(np.array(x0, copy=True))
        return optimizador(fun, x0, **kwargs)

    monkeypatch.setattr(A, "least_squares", contar)
    mejor, inicios = A.ajustar(train, 0., tc)
    assert mejor is not None and mejor["converged"]
    esperados = len(B.INITS_V5) * (1 if tc is not None else 1 + len(B.TC_GRID_LIBRE))
    assert len(llamadas) == len(inicios) == esperados
    assert sum(x["seleccionado"] for x in inicios) == 1
    assert mejor["rss_train"] == min(
        x["rss_train"] for x in inicios if x["converged"]
    )
    theta = A._theta(mejor)
    theta_ref = A._theta(ref)
    # La tolerancia corresponde al reajuste de un problema no lineal.
    # La reevaluación a parámetros fijos se contrasta por separado.
    np.testing.assert_allclose(theta, theta_ref, rtol=2e-5, atol=2e-6)
    r_ref = train["M"] - C.solve_an_vec(
        train["T"], train["Ha"], float(ref["Tc"]), float(ref["beta"]),
        float(ref["gamma"]), float(ref["a"]), float(ref["b"]),
    )
    assert mejor["rss_train"] == pytest.approx(float(r_ref @ r_ref), rel=1e-8, abs=1e-10)
    p = A._prediccion(test, mejor, 0.)
    esperado = np.array([float(puntos[clave][int(i)]["M_pred"]) for i in test["id"]])
    assert np.all(p["estado"] == "ok")
    np.testing.assert_allclose(p["m"], esperado, rtol=2e-7, atol=2e-6)
    metricas = A._metricas(p["r"])
    for nombre in ("RMSE", "sesgo", "rss"):
        assert metricas[nombre] == pytest.approx(float(ref[nombre]), rel=3e-5, abs=2e-6)
    pred_fija = A.predecir(test["T"], test["Ha"], theta_ref, 0.)
    np.testing.assert_allclose(pred_fija, esperado, rtol=5e-13, atol=5e-12)


@pytest.mark.parametrize("N", FACTORES)
@pytest.mark.parametrize("direccion", SENTIDOS)
def test_generacion_S0_S1_exclusivamente_desde_entrenamiento(primario, N, direccion):
    k = 4 * np.pi * V.RHO_M * N
    pares, meta, escalas = A.preparar_prospectiva(primario, 10., 38., direccion, k)
    train, _ = pares["experimento"]
    hmax = np.max(train["Ha"])
    mmax = np.max(np.abs(train["M"]))
    a, b = C.an_calibration(A.BETA_TRUE, A.GAMMA_TRUE, hmax, mmax)
    assert meta["a_true"] == a and meta["b_true"] == b
    assert meta["Hmax_train"] == hmax and meta["Mmax_train"] == mmax
    assert meta["seed"] == A.SEMILLA_S1
    theta = A._theta({p: meta[p + "_true"] for p in PARAM})
    for bloque in np.unique(train["bloque"]):
        sel = train["bloque"] == bloque
        sigma, respaldo = C._empirical_second_diff_noise_detailed(
            train["Ha"][sel], train["M"][sel]
        )
        assert escalas[int(bloque)]["sigma"] == sigma > 0
        assert escalas[int(bloque)]["respaldo"] == respaldo
        assert escalas[int(bloque)]["n_train_bloque"] == int(sel.sum())
    for s0, s1 in zip(pares["S0"], pares["S1"]):
        for c in ("id", "T", "Ha", "bloque"):
            np.testing.assert_array_equal(s0[c], s1[c])
        esperado = A.predecir(s0["T"], s0["Ha"], theta, k)
        np.testing.assert_allclose(s0["M"], esperado, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(s1["M_sin_ruido"], s0["M"])
        assert np.all(s0["ruido"] == 0) and np.all(s0["sigma"] == 0)
        assert np.all(s1["sigma"] > 0) and np.any(s1["ruido"] != 0)
        np.testing.assert_array_equal(s1["M"], s0["M"] + s1["ruido"])
        for bloque in np.unique(s1["bloque"]):
            sel = s1["bloque"] == bloque
            ids = s1["id"][sel]
            rng = np.random.default_rng(
                np.random.SeedSequence([A.SEMILLA_S1, int(bloque)])
            )
            z = rng.standard_normal(int(ids.max()) + 1)[ids]
            sigma = escalas[int(bloque)]["sigma"]
            np.testing.assert_array_equal(s1["ruido"][sel], sigma * z)


@pytest.mark.parametrize("N", FACTORES)
@pytest.mark.parametrize("tc", TRATAMIENTOS)
def test_recuperacion_ajuste_real_S0_y_control_S1(primario, N, tc):
    k = 4 * np.pi * V.RHO_M * N
    pares, meta, _ = A.preparar_prospectiva(primario, 15.5, 32.5, "A_to_B", k)
    verdad = A._theta({p: meta[p + "_true"] for p in PARAM})
    for tipo in ("S0", "S1"):
        train, test = pares[tipo]
        mejor, inicios = A.ajustar(train, k, tc)
        assert mejor is not None and mejor["converged"]
        assert sum(x["seleccionado"] for x in inicios) == 1
        assert mejor["rss_train"] == min(
            x["rss_train"] for x in inicios if x["converged"]
        )
        pred = A._prediccion(test, mejor, k)
        assert np.all(pred["estado"] == "ok")
        assert np.max(pred["cierre"]) <= A.TOL_CIERRE
        if tipo == "S0":
            np.testing.assert_allclose(A._theta(mejor), verdad, rtol=1e-9, atol=1e-10)
            assert np.max(np.abs(pred["r"])) < 1e-9
            assert mejor["rss_train"] < 1e-16
        else:
            assert mejor["rss_train"] > 0
            assert abs(mejor["beta"] - meta["beta_true"]) < 1e-3
            assert abs(mejor["gamma"] - meta["gamma_true"]) < 1e-3
            assert abs(mejor["Tc"] - meta["Tc_true"]) < 1e-2
            for p in ("a", "b"):
                assert abs(mejor[p] / meta[p + "_true"] - 1) < 0.01
            rmse = np.sqrt(np.mean(pred["r"] ** 2))
            escala = np.sqrt(np.mean(test["sigma"] ** 2))
            assert 0.5 * escala < rmse < 2.0 * escala


def test_remuestreo_pareado_referencia_por_expansion(monkeypatch):
    # Bloques deliberadamente desiguales. La expansión explícita distingue
    # ponderación por observación, promedio de bloques y remuestreo no pareado.
    bloques = np.array([7, 7, 8, 9, 9, 9, 9, 12, 12])
    fijo = np.array([1., -1., 3., -4., 2., 1., 0., 6., -2.])
    libre = np.array([2., -3., 0., -1., 1., 7., 2., 4., -5.])
    monkeypatch.setattr(A, "N_BOOT", 401)
    resultado = A._remuestreo(bloques, fijo, libre)
    assert resultado == A._remuestreo(bloques, fijo, libre)
    assert resultado["estado"] == "ok"
    assert resultado["n_pares"] == len(fijo)
    grupos = np.unique(bloques)
    assert resultado["n_isotermas"] == len(grupos)
    assert resultado["semilla"] == A.SEMILLA_BOOT
    assert resultado["n_boot"] == A.N_BOOT
    rng = np.random.default_rng(A.SEMILLA_BOOT)
    sorteos = rng.integers(0, len(grupos), size=(A.N_BOOT, len(grupos)))
    valores = {c: [] for c in (
        "RMSE_fijo", "RMSE_libre", "sesgo_fijo", "sesgo_libre",
        "delta_RMSE", "delta_sesgo",
    )}
    for sorteo in sorteos:
        idx = np.concatenate([np.flatnonzero(bloques == grupos[j]) for j in sorteo])
        f, l = fijo[idx], libre[idx]
        rf, rl = np.sqrt(np.mean(f ** 2)), np.sqrt(np.mean(l ** 2))
        sf, sl = np.mean(f), np.mean(l)
        for campo, valor in (
            ("RMSE_fijo", rf), ("RMSE_libre", rl),
            ("sesgo_fijo", sf), ("sesgo_libre", sl),
            ("delta_RMSE", rl - rf), ("delta_sesgo", sl - sf),
        ):
            valores[campo].append(valor)
    for campo, x in valores.items():
        li, ls = np.quantile(x, [A.ALFA / 2, 1 - A.ALFA / 2], method="linear")
        assert resultado[campo + "_inf"] == pytest.approx(li, abs=1e-13)
        assert resultado[campo + "_sup"] == pytest.approx(ls, abs=1e-13)
    assert resultado["delta_RMSE"] == pytest.approx(
        np.sqrt(np.mean(libre ** 2)) - np.sqrt(np.mean(fijo ** 2)), abs=1e-14
    )
    assert resultado["delta_sesgo"] == pytest.approx(
        np.mean(libre) - np.mean(fijo), abs=1e-14
    )
    identico = A._remuestreo(bloques, fijo, fijo)
    for campo in ("delta_RMSE", "delta_sesgo"):
        for sufijo in ("", "_inf", "_sup"):
            assert identico[campo + sufijo] == 0.


@pytest.mark.parametrize("modo", ("un_bloque", "nan_fijo", "inf_libre", "vacio"))
def test_remuestreo_incompleto_no_publica_intervalos(modo):
    bloques = np.array([1, 1, 2, 2])
    fijo = np.array([1., 2., 3., 4.])
    libre = fijo.copy()
    if modo == "un_bloque":
        bloques[:] = 1
    elif modo == "nan_fijo":
        fijo[0] = np.nan
    elif modo == "inf_libre":
        libre[1] = np.inf
    else:
        bloques, fijo, libre = bloques[:0], fijo[:0], libre[:0]
    res = A._remuestreo(bloques, fijo, libre)
    assert res["estado"] == "incompleto"
    assert res["delta_RMSE"] is None and res["delta_sesgo"] is None
    assert all(v is None for c, v in res.items() if c.endswith(("_inf", "_sup")))


def test_matriz_cartesiana_y_estados_materializados():
    matriz = leer_csv(BASE / "matriz.csv")
    partes = leer_csv(BASE / "particiones.csv")
    pares = leer_csv(BASE / "contrastes_termicos.csv")
    equivalencias = leer_csv(BASE / "equivalencia_N0.csv")
    esperadas = set(itertools.product(
        ("historica", "reevaluacion", "prospectiva"),
        TIPOS, FACTORES, (v[0] for v in VENTANAS), SENTIDOS, TRATAMIENTOS,
    ))
    assert len(esperadas) == 144

    def clave(x):
        return (x["evaluacion"], *llave(x))

    assert len(matriz) == len(partes) == len(esperadas)
    assert {clave(x) for x in matriz} == {clave(x) for x in partes} == esperadas
    assert len(pares) == 72
    assert {
        (x["evaluacion"], x["datos"], float(x["N"]), x["ventana_T"], x["direccion"])
        for x in pares
    } == {k[:-1] for k in esperadas}
    assert all(x["estado"] == "ok" for x in matriz + pares)
    assert all(int(x["n_solapamiento"]) == 0 for x in partes + matriz)
    assert all(int(x["n_evaluado"]) == int(x["n_test"]) > 0 for x in matriz)
    assert all(int(x["n_fallos_train"]) == int(x["n_fallos_test"]) == 0 for x in matriz)
    assert not leer_csv(BASE / "fallos_numericos.csv")
    esperadas_eq = {
        k for k in esperadas if k[2] == 0 and (
            k[0] == "reevaluacion" or k[:2] == ("prospectiva", "experimento")
        )
    }
    assert len(equivalencias) == len(esperadas_eq) == 32
    assert {clave(x) for x in equivalencias} == esperadas_eq
    assert all(0 <= float(x["max_abs_M"]) <= 5e-11 for x in equivalencias)
    for x in matriz:
        if x["evaluacion"] == "prospectiva" and x["datos"] == "experimento":
            assert x["origen_ajuste"] == (
                "V5_N0_entrenamiento_identico" if float(x["N"]) == 0
                else "implicito_train"
            )


def test_gzip_integridad_hashes_y_cobertura():
    resumen = json.loads((BASE / "resumen.json").read_text(encoding="utf-8"))
    general = json.loads(
        (CAND / "verificacion/manifiesto_sha256.json").read_text(encoding="utf-8")
    )
    integral = json.loads(
        (CAND / "datos/resumen_ejecucion.json").read_text(encoding="utf-8")
    )
    assert integral["resumen"]["APLICADO"] == resumen
    archivo = BASE / "predicciones_por_fila.csv.gz"
    ruta = archivo.relative_to(CAND).as_posix()
    calculado = sha(archivo)
    assert calculado == resumen["sha256_salidas"][archivo.name] == general[ruta]
    for nombre, h in resumen["sha256_salidas"].items():
        p = BASE / nombre
        assert p.is_file() and not p.is_symlink()
        assert sha(p) == h == general[p.relative_to(CAND).as_posix()]
    with archivo.open("rb") as f:
        cab = f.read(10)
        assert cab[:3] == b"\x1f\x8b\x08"
        assert cab[3] & 8 == 0
        assert int.from_bytes(cab[4:8], "little") == 0
    with gzip.open(archivo, "rt", encoding="utf-8", newline="") as f:
        lector = csv.reader(f)
        assert next(lector) == list(A.COLUMNAS_FILAS)
        n = sum(1 for _ in lector)
    assert n == resumen["n_filas_exportadas"]
    assert n == sum(
        int(x["n_train"]) + int(x["n_test"]) for x in leer_csv(BASE / "matriz.csv")
    )


def test_rw_24K_minimo_discreto_y_cruce_con_ajuste_fijo():
    diag = CAND / "datos/v15_diagnostico_termico"
    nodos = leer_csv(CAND / "datos/v6/perfil_tc_nodos.csv")
    materializados = leer_csv(diag / "rw_24K.csv")
    coincidencia = leer_csv(diag / "coincidencia_24K.csv")

    def clave(x):
        return float(x["N"]), x["ventana"]

    esperado = set(itertools.product(FACTORES, ("20-40", "30-40")))
    assert len(materializados) == len(coincidencia) == 4
    assert set(map(clave, materializados)) == set(map(clave, coincidencia)) == esperado
    calculados = DT.calcular_rw_24k()
    assert len(calculados) == 4 and set(map(clave, calculados)) == esperado
    for n, ventana in esperado:
        key = (n, ventana)
        config = f"Hc/10-38/N={n:.6f}/{ventana}"
        seleccion = [x for x in nodos if x["config"] == config
                     and x["success"].lower() in ("true", "1")]
        assert seleccion
        assert len({float(x["Tc"]) for x in seleccion}) == len(seleccion)
        minimo = min(seleccion, key=lambda x: float(x["rss"]))
        a24 = [x for x in seleccion if float(x["Tc"]) == 24.]
        assert len(a24) == 1
        rss24 = float(a24[0]["rss"])
        rssmin = float(minimo["rss"])
        assert 0 < rssmin <= rss24
        for tabla in (materializados, calculados):
            fila = next(x for x in tabla if clave(x) == key)
            assert int(fila["n_nodos_convergentes"]) == len(seleccion)
            assert float(fila["Tc_min_discreto"]) == float(minimo["Tc"])
            assert float(fila["rss_min_discreto"]) == pytest.approx(rssmin, rel=1e-13)
            assert float(fila["rss_24K"]) == pytest.approx(rss24, rel=1e-13)
            assert float(fila["R_w_24K"]) == pytest.approx(rss24 / rssmin, rel=1e-13)
            assert str(fila["coincidencia_24K"]).lower() == "true"
        c = next(x for x in coincidencia if clave(x) == key)
        assert all(c[p] == "True" for p in ("beta_ok", "gamma_ok", "rss_ok"))
        assert float(c["rss_nodo"]) == pytest.approx(rss24, rel=1e-13)
        assert float(c["rss_fijo"]) == pytest.approx(rss24, rel=1e-9)


def test_verificar_integra_ambos_bloques_cientificos():
    import inspect

    src = inspect.getsource(V.verificar)
    assert src.count("checks.extend(_aplicado_v020_checks())") == 1
    assert src.count("checks.extend(_rw_24k_v020_checks())") == 1
    assert src.index("checks.extend(_aplicado_v020_checks())") < src.rindex("return checks")
    assert src.index("checks.extend(_rw_24k_v020_checks())") < src.rindex("return checks")


def test_verificacion_cientifica_sobre_salidas_reales():
    controles = V._aplicado_v020_checks()
    assert controles
    assert len({x["control"] for x in controles}) == len(controles)
    fallos = [x for x in controles if not x["ok"]]
    assert not fallos, json.dumps(fallos, ensure_ascii=False, indent=2)
    assert {
        "APLICADO_integridad_cientifica",
        "APLICADO_configuraciones",
        "APLICADO_contrastes_recomputados",
        "APLICADO_filas_gzip",
        "APLICADO_solapamiento",
        "APLICADO_equivalencia_maxima_N0",
        "APLICADO_cierre_maximo",
        "APLICADO_fallos_numericos",
    } <= {x["control"] for x in controles}
    rw = V._rw_24k_v020_checks()
    assert rw
    assert len({x["control"] for x in rw}) == len(rw)
    assert not [x for x in rw if not x["ok"]], rw
    assert sum(x["control"].endswith("_rw_R_w_24K") for x in rw) == 4


def test_verificador_rechaza_sha_gzip_inconsistente(monkeypatch):
    original = hashlib.file_digest
    nombre = "predicciones_por_fila.csv.gz"

    def alterado(f, algoritmo, *args, **kwargs):
        if Path(f.name).name == nombre:
            return hashlib.sha256(b"prueba negativa de integridad")
        return original(f, algoritmo, *args, **kwargs)

    monkeypatch.setattr(hashlib, "file_digest", alterado)
    fallos = [x for x in V._aplicado_v020_checks() if not x["ok"]]
    assert fallos
    assert any(nombre in str(x["got"]) for x in fallos)


def test_verificador_detecta_metricas_alteradas_en_memoria(monkeypatch):
    # Se altera exclusivamente la lectura. Ningún CSV se escribe.
    original = csv.DictReader

    class LectorAlterado(original):
        def __init__(self, f, *args, **kwargs):
            self.es_matriz = Path(getattr(f, "name", "")).name == "matriz.csv"
            self.alterada = False
            super().__init__(f, *args, **kwargs)

        def __next__(self):
            fila = super().__next__()
            if self.es_matriz and not self.alterada:
                fila["RMSE"] = str(float(fila["RMSE"]) + 1.)
                self.alterada = True
            return fila

    monkeypatch.setattr(csv, "DictReader", LectorAlterado)
    fallos = [x for x in V._aplicado_v020_checks() if not x["ok"]]
    assert fallos
    assert any("RMSE" in str(x["got"]) for x in fallos)


def test_verificador_detecta_rw_alterado_en_memoria(monkeypatch):
    original = DT.calcular_rw_24k

    def alterado():
        filas = [dict(x) for x in original()]
        filas[0]["R_w_24K"] += 0.1
        return filas

    monkeypatch.setattr(DT, "calcular_rw_24k", alterado)
    fallos = [x for x in V._rw_24k_v020_checks() if not x["ok"]]
    assert fallos
    assert any("calculo_R_w_24K" in x["control"] for x in fallos)
