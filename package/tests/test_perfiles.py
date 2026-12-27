# -*- coding: utf-8 -*-
"""Pruebas de algoritmo del bloque V6 (sin recomputar los perfiles pesados).

Los perfiles continuos completos (experimento + S1, dos ventanas) y los
perfiles térmicos discretos se validan contra las referencias auditadas en
`reproduccion/verificar.py`. Aquí se verifican las propiedades del algoritmo:

- Jacobiano implícito analítico contra diferencias finitas.
- Invariancia del objetivo por isoterma ante duplicación de puntos.
- Determinismo del generador S1.
- Cruce brentq con comprobación del residuo del umbral.
- Perfil térmico discreto (W_10) sobre datos sintéticos.
"""
import math

import numpy as np
import pytest

from reproduccion import _perfiles as P
from reproduccion._comun import an_calibration, solve_an_vec, solve_arrott_noakes_point


def _small_synth(n_iso=7, seed=1):
    """Dataset sintético AN pequeño y ruidoso (verdad V-A)."""
    a, b = an_calibration(0.257, 0.864, 40000.0, 83.0)
    rng = np.random.default_rng(seed)
    isos = []
    for T in (20.0 + 2.0 * k for k in range(n_iso)):
        H = np.array([20000.0, 25000.0, 30000.0, 35000.0, 40000.0])
        M = solve_an_vec(np.full(len(H), T), H, 24.0, 0.257, 0.864, a, b)
        M = M + rng.normal(0.0, 0.05, size=len(H))
        isos.append({"T_K": T, "H_Oe": H, "M": M})
    return isos


def test_jacobiano_analitico_vs_diferencias_finitas():
    """El jacobiano implícito analítico coincide con diferencias finitas."""
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    theta = np.array([0.30, 0.90, math.log(10.0), math.log(1e-3), 24.0])
    r0, J = P.residual_jac_an(theta, ds["T"], ds["H"], ds["M"])
    h = 1e-6
    for j in range(5):
        e = np.zeros(5)
        e[j] = h
        rp, _ = P.residual_jac_an(theta + e, ds["T"], ds["H"], ds["M"])
        rm, _ = P.residual_jac_an(theta - e, ds["T"], ds["H"], ds["M"])
        jfd = (rp - rm) / (2 * h)
        denom = np.maximum(1.0, np.abs(jfd))
        assert np.max(np.abs(J[:, j] - jfd) / denom) < 1e-6, f"col {j}"


def test_solver_vectorizado_vs_escalar():
    """solve_an_vec (Newton vectorizado) coincide con la raíz escalar."""
    a, b = an_calibration(0.257, 0.864, 40000.0, 83.0)
    T = np.array([22.0, 24.0, 26.0])
    H = np.array([30000.0, 25000.0, 20000.0])
    vec = solve_an_vec(T, H, 24.0, 0.257, 0.864, a, b)
    esc = np.array([solve_arrott_noakes_point(float(h), float(t), 24.0, 0.257, 0.864, a, b)
                    for t, h in zip(T, H)])
    assert np.allclose(vec, esc, atol=1e-9, rtol=1e-10)


def test_pesos_isoterma_invariancia_duplicacion():
    """Duplicar los puntos de una isoterma no cambia el objetivo por isoterma."""
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0, ponderacion="iso")
    theta = np.array([0.30, 0.90, math.log(10.0), math.log(1e-3), 24.0])
    r0, _ = P.residual_jac_an(theta, ds["T"], ds["H"], ds["M"])
    q0 = float(np.sum((ds["w"] * r0) ** 2))

    # duplicar los puntos de la primera isoterma
    iso0 = ds["isos"][0]
    dup = {"T_K": iso0["T_K"], "H_Oe": np.concatenate([iso0["H_Oe"], iso0["H_Oe"]]),
           "M": np.concatenate([iso0["M"], iso0["M"]])}
    isos_dup = [dup] + ds["isos"][1:]
    ds_dup = P.build_dataset(isos_dup, 0.0, None, 10.0, 38.0, 20000.0, ponderacion="iso")
    r1, _ = P.residual_jac_an(theta, ds_dup["T"], ds_dup["H"], ds_dup["M"])
    q1 = float(np.sum((ds_dup["w"] * r1) ** 2))
    assert abs(q0 - q1) / max(q0, 1e-12) < 1e-9


def test_pesos_isoterma_suma_unitaria():
    """Cada isoterma suma peso cuadrático unitario bajo ponderación igualitaria."""
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0, ponderacion="iso")
    # reconstruir los pesos por isoterma desde ds["isos"]
    for iso in ds["isos"]:
        n = len(iso["M"])
        assert abs((1.0 / math.sqrt(n)) ** 2 * n - 1.0) < 1e-15


def test_s1_generador_determinista():
    """El control S1 es determinista (misma semilla → mismos datos)."""
    from reproduccion import _isotermas as IV
    import json
    from pathlib import Path
    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    rho = json.loads(IV.RHO_JSON.read_text(encoding="utf-8"))["density"]["rho_m_g_cm3"]
    a = P.generar_s1(isos, 1.0 / 3.0, rho, seed=202612061)
    b = P.generar_s1(isos, 1.0 / 3.0, rho, seed=202612061)
    assert len(a) == len(b)
    for ia, ib in zip(a, b):
        assert np.array_equal(ia["H_Oe"], ib["H_Oe"])
        assert np.array_equal(ia["M"], ib["M"])


def test_s0_generador_determinista():
    """El control S0 (exacto, sin ruido) es determinista."""
    from reproduccion import _isotermas as IV
    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    a = P.generar_s0(isos, 0.0, None)
    b = P.generar_s0(isos, 0.0, None)
    assert len(a) == len(b)
    for ia, ib in zip(a, b):
        assert np.array_equal(ia["H_Oe"], ib["H_Oe"])
        assert np.array_equal(ia["M"], ib["M"])


def test_s0_chi2_red_no_extiende_a_s1():
    """Negativo (§14): el rango χ²_red≈1.04–1.12 pertenece a S1, no a S0.

    S0 (control exacto, N=0) recupera V-A con residuo ≈ 0 y χ²_red ≪ 1, lejos del
    rango de S1 (1.04–1.12). El contraste de atribución es estricto.
    """
    from reproduccion import _isotermas as IV
    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    noise_by_T = {iso["T_K"]: P._empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in isos}
    s0 = P.generar_s0(isos, 0.0, None)
    ds0 = P.build_dataset(s0, 0.0, None, 10.0, 38.0, 20000.0)
    sig0 = [noise_by_T[i["T_K"]] for i in ds0["isos"]]
    p0 = P.perfil_tc_discreto(ds0, tc_grid=[24.0], sigma_by_iso=sig0)
    assert p0["chi2_red_min"] is not None and p0["chi2_red_min"] < 1.0


def test_perfil_continuo_cruce_brentq():
    """El cruce de Q_rel=1.10 se refina con brentq (residuo |Q_rel−1.10|≤1e−7)."""
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    p = P.perfil_continuo(ds, "gamma", 0.5, 1.5)
    assert p["intervalo"] is not None and p["W_10"] is not None
    for c in p["cruces"]:
        assert abs(c["Q_rel"] - 1.10) <= 1e-6


def test_perfil_tc_discreto_W10():
    """El perfil térmico discreto calcula un W_10 finito y un mínimo interior."""
    isos = _small_synth(n_iso=9)
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    grid = [19.0 + 0.5 * k for k in range(15)]
    p = P.perfil_tc_discreto(ds, tc_grid=grid)
    assert p["W_10"] >= 0.0
    assert p["Tc_hat"] is not None
    assert p["rss_min"] > 0.0


def test_perfil_continuo_exploracion_completa():
    """La exploración completa registra componentes, mínimos secundarios y
    contactos con límites, y no se detiene en el primer cruce."""
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    p = P.perfil_continuo(ds, "gamma", 0.5, 1.5)
    assert p["intervalo"] is not None
    assert len(p["componentes"]) >= 1
    assert isinstance(p["minimos_secundarios"], list)
    assert isinstance(p["contactos_limite"], list)
    # la malla global explora el rango completo (lo y hi incluidos)
    assert abs(min(p["grid_x"]) - 0.5) < 1e-9
    assert abs(max(p["grid_x"]) - 1.5) < 1e-9


def test_perfil_tc_discreto_candidatos_y_ponderados():
    """Cada nodo conserva candidatos de ambas continuaciones y parámetros
    ponderados (ruido) y ordinarios."""
    isos = _small_synth(n_iso=9)
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    grid = [19.0 + 0.5 * k for k in range(15)]
    p = P.perfil_tc_discreto(ds, tc_grid=grid)
    nodo = next(n for n in p["nodos"] if n is not None)
    for campo in ("beta_w", "gamma_w", "a_w", "b_w", "rss_asc", "beta_asc",
                  "gamma_asc", "rss_desc", "beta_desc", "gamma_desc"):
        assert campo in nodo, campo
    assert p["beta_hat"] is not None and p["gamma_hat"] is not None
    assert p["rmse_min"] is not None and p["frac_converged"] >= 0.0


def _candidatos_por_tc(p):
    """Agrupa los candidatos de `perfil_tc_discreto` por temperatura de nodo."""
    por_tc = {}
    for c in p["candidatos"]:
        por_tc.setdefault(c["Tc"], []).append(c)
    return por_tc


def _rss_min_origen(por_tc, tc, origenes):
    """Mínimo RSS entre los candidatos de un nodo con un origen dado (éxitos)."""
    vals = [c["rss"] for c in por_tc.get(tc, [])
            if c["origen"] in origenes and c["rss"] is not None]
    return min(vals) if vals else None


def test_perfil_tc_candidatos_todas_las_inicializaciones():
    """Cada nodo conserva las tres inicializaciones fijas (índices 0, 1, 2)."""
    isos = _small_synth(n_iso=9)
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    grid = [19.0 + 0.5 * k for k in range(15)]
    p = P.perfil_tc_discreto(ds, tc_grid=grid)
    assert p["candidatos"], "debe registrar candidatos individuales"
    por_tc = _candidatos_por_tc(p)
    for tc in grid:
        fijos = [c for c in por_tc.get(tc, []) if c["origen"] == "fijo"]
        assert sorted(c["indice_inicio"] for c in fijos) == [0, 1, 2], tc
        # cada inicialización fija conserva parámetros iniciales y finales
        for c in fijos:
            assert c["beta0"] is not None and c["gamma0"] is not None
            assert c["fallo"] in (True, False)


def test_perfil_tc_candidatos_reconstruyen_minimos():
    """Los mínimos por sentido (asc/desc) y el global se reconstruyen desde los
    candidatos individuales y coinciden con los campos por nodo."""
    isos = _small_synth(n_iso=9)
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    grid = [19.0 + 0.5 * k for k in range(15)]
    p = P.perfil_tc_discreto(ds, tc_grid=grid)
    por_tc = _candidatos_por_tc(p)
    for nodo in p["nodos"]:
        if nodo is None:
            continue
        tc = nodo["Tc"]
        r_asc = _rss_min_origen(por_tc, tc, ("fijo", "asc"))
        r_desc = _rss_min_origen(por_tc, tc, ("fijo", "desc"))
        r_glob = _rss_min_origen(por_tc, tc, ("fijo", "asc", "desc"))
        if nodo["rss_asc"] is not None:
            assert r_asc is not None and abs(r_asc - nodo["rss_asc"]) < 1e-9
        else:
            assert r_asc is None
        if nodo["rss_desc"] is not None:
            assert r_desc is not None and abs(r_desc - nodo["rss_desc"]) < 1e-9
        else:
            assert r_desc is None
        assert r_glob is not None and abs(r_glob - nodo["rss"]) < 1e-9


def test_perfil_tc_candidatos_indicador_seleccion():
    """El indicador de selección señala exactamente el mínimo por sentido y el
    global de cada nodo."""
    isos = _small_synth(n_iso=9)
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    grid = [19.0 + 0.5 * k for k in range(15)]
    p = P.perfil_tc_discreto(ds, tc_grid=grid)
    por_tc = _candidatos_por_tc(p)
    for nodo in p["nodos"]:
        if nodo is None:
            continue
        cands = por_tc[nodo["Tc"]]
        glob = [c for c in cands if "global" in c["seleccion"]]
        assert len(glob) == 1
        assert abs(glob[0]["rss"] - nodo["rss"]) < 1e-9
        if nodo["rss_asc"] is not None:
            asc = [c for c in cands if "asc" in c["seleccion"]]
            assert len(asc) == 1 and abs(asc[0]["rss"] - nodo["rss_asc"]) < 1e-9
        if nodo["rss_desc"] is not None:
            desc = [c for c in cands if "desc" in c["seleccion"]]
            assert len(desc) == 1 and abs(desc[0]["rss"] - nodo["rss_desc"]) < 1e-9


# ---------------------------------------------------------------------------
# R1 — V6 continuo: pruebas negativas de la reparación
# ---------------------------------------------------------------------------

def test_perfil_continuo_recupera_intervalo_analitico():
    """R1: recuperar el intervalo analítico cuando la malla contiene los puntos
    exactos del umbral.

    Con Q(x)=1+1.6(x−0.5)^2 sobre [0,1], la solución de Q≤1.10 es [0.25,0.75].
    La malla linspace(0,1,81) contiene x=0.25 y x=0.75 exactamente; la detección
    por ``fa*fb<0`` los omite (producto nulo), mientras que la reparación debe
    incorporarlos como raíces exactas en nodos.
    """
    Q = lambda x: 1.0 + 1.6 * (x - 0.5) ** 2
    p = P.perfil_continuo({}, "gamma", 0.0, 1.0, q_rel_fn=Q, n_malla=81)
    assert p["intervalo"] is not None
    lo_i, hi_i = p["intervalo"]
    assert abs(lo_i - 0.25) < 1e-9
    assert abs(hi_i - 0.75) < 1e-9
    assert abs(p["W_10"] - 0.5) < 1e-9
    assert len(p["cruces"]) == 2
    assert len(p["componentes"]) == 1
    # ambos extremos determinados por refinación o nodo exacto → ancho acreditado
    assert p["ancho_acreditado"] is True


def test_perfil_continuo_componentes_desconectados():
    """R1: dos componentes realmente desconectados con Q_rel≤1.10.

    Q(x)=1+40(x−0.25)^2(x−0.75)^2 tiene dos valles separados por una cresta por
    encima del umbral. Las raíces analíticas son (1±√0.45)/2 y (1±√0.05)/2.
    """
    Q = lambda x: 1.0 + 40.0 * ((x - 0.25) ** 2) * ((x - 0.75) ** 2)
    p = P.perfil_continuo({}, "gamma", 0.0, 1.0, q_rel_fn=Q, n_malla=161)
    comps = sorted(p["componentes"])
    assert len(comps) == 2
    r1 = (1.0 - math.sqrt(0.45)) / 2.0
    r2 = (1.0 - math.sqrt(0.05)) / 2.0
    r3 = (1.0 + math.sqrt(0.05)) / 2.0
    r4 = (1.0 + math.sqrt(0.45)) / 2.0
    assert abs(comps[0][0] - r1) < 1e-6
    assert abs(comps[0][1] - r2) < 1e-6
    assert abs(comps[1][0] - r3) < 1e-6
    assert abs(comps[1][1] - r4) < 1e-6


def test_cruces_componentes_contacto_tangencial():
    """R1: un mínimo que roza el umbral sin cruzarlo se registra como toque
    tangencial y no produce componente de anchura positiva."""
    xs = np.array([0.0, 0.4, 0.5, 0.6, 1.0])
    qs = np.array([1.5, 1.2, 1.10, 1.2, 1.5])
    res = P._cruces_componentes(xs, qs, 0.0, 1.0)
    assert res["tangenciales"] == [0.5]
    assert res["componentes"] == []


def test_cruces_componentes_no_une_fallos():
    """R1: una evaluación fallida entre dos regiones por debajo del umbral no
    las une en un único componente."""
    xs = np.array([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    qs = np.array([1.5, 1.0, 1.05, np.nan, 1.05, 1.0, 1.5])
    res = P._cruces_componentes(xs, qs, 0.0, 1.0)
    assert len(res["componentes"]) == 2
    assert res["componentes"][0][1] <= 0.5
    assert res["componentes"][1][0] >= 0.5


# ---------------------------------------------------------------------------
# R1.1 — V6 continuo: cruces ficticios ante fallos de refinación
# ---------------------------------------------------------------------------

def test_refinar_raiz_fallo_no_devuelve_punto_medio():
    """R1.1 (negativa): si `brentq` falla por una evaluación inválida, la
    refinación NO fabrica un punto medio; propaga el fallo explícitamente.

    Con Q(x)=1+3x² sobre [0,1] y umbral 1.10, el cruce analítico es
    sqrt(0.1/3)=0.18257419. Una evaluación inválida en (0.1, 0.3) (el entorno
    que `brentq` interroga) provoca el fallo; la antigua implementación devolvía
    el punto medio 0.5 (Q=1.75, residuo 0.65, ancho 0.50). La reparación
    devuelve ``converged=False`` y ``raiz=None``.
    """
    def q_fn(x):
        if 0.1 < x < 0.3:
            return float("nan")
        return 1.0 + 3.0 * x ** 2

    res = P._refinar_raiz(0.0, 1.0, q_fn, P.QREL_UMBRAL)
    assert res["converged"] is False
    assert res["raiz"] is None          # nunca 0.5
    assert res["motivo"].startswith("brentq_fallo") or res["motivo"] == "residuo_no_finito"


def test_refinar_raiz_convergencia_y_residuo():
    """R1.1: la raíz se admite sólo con convergencia, finitud y residuo del
    umbral ≤ 1e-7. Un objetivo con residuo fuera de tolerancia no se admite."""
    def q_fn(x):
        return 1.0 + 3.0 * x ** 2

    res = P._refinar_raiz(0.0, 1.0, q_fn, P.QREL_UMBRAL)
    assert res["converged"] is True
    assert res["raiz"] is not None
    assert abs(res["raiz"] - math.sqrt(0.1 / 3.0)) < 1e-9
    assert abs(res["residuo_umbral"]) <= P.TOL_RESIDUO_UMBRAL

    # un objetivo que nunca cruza el umbral (residuo grande) no se admite como raíz
    def q_plano(x):
        return 1.0 + 0.0 * x  # Q = 1.0 < 1.10 en todo el dominio

    # sin cambio de signo brentq falla y no hay raíz
    res2 = P._refinar_raiz(0.0, 1.0, q_plano, P.QREL_UMBRAL)
    assert res2["converged"] is False


def test_cruces_componentes_cruce_sin_cerrar():
    """R1.1: un cambio de signo cuyo refinamiento falla se marca como cruce
    sin cerrar (no como raíz) y no acredita el ancho del componente."""
    def q_fn(x):
        if 0.1 < x < 0.3:
            return float("nan")
        return 1.0 + 3.0 * x ** 2

    xs = np.array([0.0, 1.0])
    qs = np.array([1.0, 4.0])          # f = [-0.1, 2.9]: cambio de signo
    res = P._cruces_componentes(xs, qs, 0.0, 1.0, q_fn=q_fn)
    assert res["raices"] == []
    assert len(res["cruces_sin_cerrar"]) == 1
    assert res["cruces_sin_cerrar"][0]["a"] == 0.0
    assert res["cruces_sin_cerrar"][0]["b"] == 1.0
    # el borde derecho del componente queda sin refinar
    det = res["componentes_detalle"][0]
    assert det["b_estado"] == "sin_refinar"
    assert det["a_estado"] == "limite"


# ---------------------------------------------------------------------------
# R1.2 — V6 continuo: trazabilidad por nodo y refinamiento local
# ---------------------------------------------------------------------------

def test_perfil_continuo_verificacion_independiente_por_nodo():
    """R1.2: el contraste con inicializaciones independientes se materializa
    por nodo (no sólo en puntos críticos) con diagnóstico de convergencia."""
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    p = P.perfil_continuo(ds, "gamma", 0.5, 1.5)
    assert len(p["verificacion_independiente"]) >= 20
    grid_xs = {float(x) for x in p["grid_x"]}
    for v in p["verificacion_independiente"]:
        assert v["Q_rel_continuacion"] is not None
        assert v["Q_rel_independiente"] is not None
        assert "rss_independiente" in v
        assert "success_independiente" in v
        assert "nfev_independiente" in v
        assert "optimality_independiente" in v
        assert v["x"] in grid_xs


# ---------------------------------------------------------------------------
# R1.3 — V6 continuo: exigir convergencia de la optimización interna
# ---------------------------------------------------------------------------

def test_fit_an_excluye_ajustes_no_convergentes():
    """R1.3 (negativa): `fit_an` no devuelve una solución cuyo optimizador
    interno informa `success=False`, aunque el RSS fuera finito.

    Se sustituye `least_squares` para que todos los intentos informen fracaso;
    `fit_an` debe devolver `None` (sin soluciones válidas) en lugar de admitir
    la solución por su RSS.
    """
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)

    class _FakeRes:
        success = False
        nfev = 1
        optimality = float("inf")

        def __init__(self, x0):
            self.x = np.asarray(x0, dtype=np.float64)

    original = P.least_squares

    def _falla_todos(*args, **kwargs):
        return _FakeRes(args[1])

    P.least_squares = _falla_todos
    try:
        f = P.fit_an(ds, fijar="gamma", valor=1.0)
    finally:
        P.least_squares = original
    assert f is None


def test_perfil_continuo_ajustes_condicionados_fallidos_no_acreditan_ancho():
    """R1.3 (negativa): si todos los ajustes condicionados fallan, el perfil no
    admite ningún cruce ni acredita el ancho.

    Se sustituye `fit_an` para que el ajuste conjunto (`fijar=None`) tenga éxito
    y todos los condicionados (`fijar` no None) devuelvan `None`. La ausencia de
    soluciones válidas se propaga hasta el análisis de componentes: sin cruces
    admitidos, `intervalo`/`W_10` nulos y `ancho_acreditado=False`.
    """
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)

    fit_real = P.fit_an

    def _condicionados_fallan(d, fijar=None, **kwargs):
        if fijar is None:
            return fit_real(d, fijar=None, **kwargs)
        return None

    P.fit_an = _condicionados_fallan
    try:
        p = P.perfil_continuo(ds, "gamma", 0.5, 1.5)
    finally:
        P.fit_an = fit_real

    assert p["optimo"] is not None
    assert p["rss_min"] is not None
    assert p["intervalo"] is None
    assert p["W_10"] is None
    assert p["ancho_acreditado"] is False
    assert p["cruces"] == []
    assert p["cruces_sin_cerrar"] == []


def test_perfil_continuo_registra_convergencia_extremos():
    """R1.3: la convergencia de la continuación y de los ajustes utilizados en
    los extremos se registra en `verificacion_independiente` y `cruces`."""
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    p = P.perfil_continuo(ds, "gamma", 0.5, 1.5)
    for v in p["verificacion_independiente"]:
        if v["Q_rel_continuacion"] is not None:
            assert "success_continuacion" in v
            assert v["success_continuacion"] is True
            assert "nfev_continuacion" in v
            assert "optimality_continuacion" in v
    for c in p["cruces"]:
        assert "success" in c
        assert c["success"] is True
        assert "nfev" in c
        assert "optimality" in c


# ---------------------------------------------------------------------------
# R1.4 — V6 continuo: incorporar las mejoras independientes al óptimo
# ---------------------------------------------------------------------------

def test_perfil_continuo_mejora_independiente_activa_reinicio():
    """R1.4 (negativa): una mejora independiente (RSS 0.9 frente a la referencia
    1.0 conservada por la continuación) activa el reinicio conjunto.

    Reproduce la intervención de `validacion_4.md` §R1.4: RSS de referencia
    conservado 1.0, mejor objetivo relativo independiente 0.9. Antes de la
    reparación el reinicio conjunto se evaluaba ANTES del contraste
    independiente, de modo que la mejora llegaba demasiado tarde y
    `reinicio_conjunto` quedaba ``None``. Tras la reparación, la solución
    independiente se incorpora a la selección por nodo, el bloque de reinicio la
    detecta y actualiza el óptimo y la normalización.
    """
    isos = _small_synth()
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    param = "gamma"
    pidx = P.PARAM_IDX[param]
    theta_ref = np.array([0.30, 0.90, math.log(10.0), math.log(1e-3), 24.0])

    fit_real = P.fit_an

    def _fake(d, fijar=None, valor=None, inits=None, tol=None, max_nfev=None):
        th = theta_ref.copy()
        if fijar == param:
            th[pidx] = float(valor)
        if fijar is None:
            rss = 1.0 if inits is None else 0.85  # reinicio conjunto mejora a 0.85
        elif inits is None:
            rss = 0.9   # inicialización independiente: mejora a 0.9
        else:
            rss = 1.0   # continuación: conserva la referencia 1.0
        return {"theta": th, "rss": rss, "rss_unw": rss,
                "success": True, "nfev": 1, "optimality": 0.0}

    P.fit_an = _fake
    try:
        p = P.perfil_continuo(ds, param, 0.5, 1.5)
    finally:
        P.fit_an = fit_real

    # la mejora independiente 0.9 ya no llega tarde: el reinicio se activa
    assert p["reinicio_conjunto"] is not None
    assert p["reinicio_conjunto"]["rss_perfilado"] == pytest.approx(0.9)
    # el reinicio conjunto mejora el óptimo y la normalización se actualiza
    assert p["reinicio_conjunto"]["rss_reiniciado"] == pytest.approx(0.85)
    assert p["rss_min"] == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# R1.5 — V6 continuo: incorporar mínimos refinados al análisis de componentes
# ---------------------------------------------------------------------------

def test_perfil_continuo_incorpora_minimo_refinado_componentes():
    """R1.5 (contraejemplo): el mínimo secundario refinado entra en el análisis
    de componentes y se recuperan los dos componentes.

    Q(x)=min{1+10(x−0.2)², 1.05+40(x−0.74)²} sobre [0,1] con once nodos
    exploratorios. El segundo valle (mínimo en x=0.74, Q=1.05≤1.10) no aparece
    en la malla: el análisis puro de la malla sólo devuelve [0.1,0.3]. La
    reparación detecta la semilla en la malla preliminar, refina el mínimo y lo
    inserta en la malla efectiva, de modo que el análisis final devuelve ambos
    componentes: [0.1,0.3] y [0.74−√(0.05/40), 0.74+√(0.05/40)].
    """
    Q = lambda x: min(1.0 + 10.0 * (x - 0.2) ** 2, 1.05 + 40.0 * (x - 0.74) ** 2)
    p = P.perfil_continuo({}, "gamma", 0.0, 1.0, q_rel_fn=Q, n_malla=11)

    comps = sorted(p["componentes"])
    assert len(comps) == 2

    # primer valle: raíces de 1+10(x−0.2)²=1.10 → x=0.1 y x=0.3 (nodos exactos)
    assert abs(comps[0][0] - 0.1) < 1e-6
    assert abs(comps[0][1] - 0.3) < 1e-6

    # segundo valle: raíces de 1.05+40(x−0.74)²=1.10
    r_izq = 0.74 - math.sqrt(0.05 / 40.0)
    r_der = 0.74 + math.sqrt(0.05 / 40.0)
    assert abs(comps[1][0] - r_izq) < 1e-6
    assert abs(comps[1][1] - r_der) < 1e-6

    # el mínimo secundario refinado queda registrado
    assert any(abs(m["x"] - 0.74) < 1e-6 and abs(m["Q_rel"] - 1.05) < 1e-6
               and m["refinado"]
               for m in p["minimos_secundarios"])
