# -*- coding: utf-8 -*-
"""Pruebas sensibles a errores de los bloques deterministas v0.15.

Cubre la comparación global con T_c fija/libre (§3.1), las escalas físicas y los
14 R² (§2/§5), y la sensibilidad geométrica a T y las vías de δ (§6.1/§6.2).
Toda cifra se recomputa; no se reutiliza la salida del generador.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from reproduccion import _comparacion_tc as CTC
from reproduccion import _documental as DOC
from reproduccion import _fisica as FIS
from reproduccion import _isotermas as IV
from reproduccion import _perfiles as P
from reproduccion import _campana as CA
from reproduccion import _influencia as INF
from reproduccion._comun import INPUTS_DIR


@pytest.fixture(scope="module")
def isos_hc():
    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


@pytest.fixture(scope="module")
def rho_m():
    rho_j = json.loads((INPUTS_DIR / "rho_euin2p2.json").read_text(encoding="utf-8"))
    return float(rho_j["density"]["rho_m_g_cm3"])


# ---------------------------------------------------------------------------
# §3.1 — dataset con identidad y comparación global
# ---------------------------------------------------------------------------

def test_dataset_identidad_puntos(isos_hc, rho_m):
    """Los 4 datasets reproducen los recuentos del dominio físico (§2)."""
    esperado = {
        (0.0, "20-40"): 3425, (0.0, "30-40"): 1703,
        (1.0 / 3.0, "20-40"): 3456, (1.0 / 3.0, "30-40"): 1717,
    }
    for (N, wname), n_pts_ref in esperado.items():
        hmin = 20000.0 if wname == "20-40" else 30000.0
        rho_use = rho_m if N > 0 else None
        ds = CTC._dataset_con_identidad(isos_hc, N, rho_use, 10.0, 38.0, hmin)
        assert ds["n_pts"] == n_pts_ref, f"{N}/{wname}: {ds['n_pts']} != {n_pts_ref}"
        assert ds["n_iso"] == 14
        assert len(ds["identidad"]) == 14


def test_hash_arrays_determinista():
    T = np.array([1.0, 2.0, 3.0])
    H = np.array([20000.0, 30000.0, 40000.0])
    M = np.array([40.0, 50.0, 60.0])
    w = np.ones(3)
    h1 = CTC._hash_arrays(T, H, M, w)
    h2 = CTC._hash_arrays(T.copy(), H.copy(), M.copy(), w.copy())
    assert h1 == h2
    assert len(h1) == 64
    # una diferencia en M cambia el hash
    M2 = M.copy()
    M2[0] += 1e-12
    assert CTC._hash_arrays(T, H, M, w) != CTC._hash_arrays(T, H, M2, w)


def test_derivados_formulas():
    """D, E y cambio de signo se computan con la definición (§3.1)."""
    f20 = {"beta": 0.30, "gamma": 0.80, "Tc": 24.0, "rss": 1.0}
    f30 = {"beta": 0.29, "gamma": 0.84, "Tc": 24.0, "rss": 1.0}
    l20 = {"beta": 0.28, "gamma": 0.90, "Tc": 23.0, "rss": 0.9}
    l30 = {"beta": 0.26, "gamma": 0.40, "Tc": 28.0, "rss": 0.9}
    res = {"por_combinacion": {"N=0.000000": {
        "20-40": {"fijo": f20, "libre": l20},
        "30-40": {"fijo": f30, "libre": l30},
    }}}
    d = CTC._derivados(res)["N=0.000000"]
    assert d["D_gamma_fija"] == pytest.approx(0.04, abs=1e-12)
    assert d["D_gamma_libre"] == pytest.approx(-0.50, abs=1e-12)
    assert d["E_gamma"] == pytest.approx(-0.54, abs=1e-12)
    assert d["D_T"] == pytest.approx(5.0, abs=1e-12)
    assert d["cambio_signo_gamma"] == "si"
    assert d["cambio_signo_beta"] == "no"


def test_verificar_jacobiano_sintetico():
    """El jacobiano analítico coincide con diferencias finitas en una solución interior."""
    Hs = np.linspace(20000.0, 40000.0, 40)
    isos = [{"T_K": 20.0, "H_Oe": Hs.copy(), "M": None},
            {"T_K": 24.0, "H_Oe": Hs.copy(), "M": None},
            {"T_K": 30.0, "H_Oe": Hs.copy(), "M": None}]
    # genera M_AN con parámetros conocidos
    a, b = P.an_calibration(0.30, 0.90, 40000.0, 60.0)
    for iso in isos:
        T = np.full(len(Hs), iso["T_K"])
        iso["M"] = P.solve_an_vec(T, iso["H_Oe"], 24.0, 0.30, 0.90, a, b)
    ds = P.build_dataset(isos, 0.0, None, 10.0, 38.0, 20000.0)
    f = P.fit_an(ds, fijar=None)
    assert f is not None
    j = CTC.verificar_jacobiano(ds, f["theta"])
    assert j["ok"], f"jacobiano no verificado: {j}"


def test_comparacion_global_estructura_reducida(isos_hc, rho_m):
    """La comparación global corre end-to-end sobre un subconjunto y cumple los
    criterios de validación (RSS libre ≤ fijo, jacobiano verificado).

    Usa el contraste REDUCIDO de seis nodos (distinguible de la malla focal
    completa 19–31 K), reservado para pruebas parciales.
    """
    isos_sub = sorted(isos_hc, key=lambda d: d["T_K"])[::3]  # ~7 isotermas
    r = CTC.comparacion_global(isos_sub, rho_m, n_vals=[0.0], h_windows=[("20-40", 20000.0)],
                               tc_grid_contraste=CTC.TC_GRID_CONTRASTE_REDUCIDO)
    assert r["n_intentos"] == 22  # 3 fijos + 19 libres
    assert len(r["filas"]) == 2
    assert len(r["anidamiento"]) == 1
    assert r["anidamiento"][0]["libre_no_peor"] is True
    assert all(j["ok"] for j in r["jacobianos"])
    d = r["derivados"]["N=0.000000"]
    assert set(d) >= {"D_gamma_fija", "D_gamma_libre", "D_beta_fija", "D_beta_libre",
                      "D_T", "E_gamma", "E_beta", "cambio_signo_gamma", "cambio_signo_beta"}


def test_mallas_contraste_distinguibles():
    """La malla focal completa (49 nodos 19–31 K) y el contraste reducido (6
    nodos) son distintos y están rotulados de forma distinguible."""
    assert len(CTC.TC_GRID_FOCAL_COMPLETO) == 49
    assert CTC.TC_GRID_FOCAL_COMPLETO[0] == 19.0
    assert CTC.TC_GRID_FOCAL_COMPLETO[-1] == 31.0
    assert len(CTC.TC_GRID_CONTRASTE_REDUCIDO) == 6
    assert CTC.TC_GRID_CONTRASTE_REDUCIDO != CTC.TC_GRID_FOCAL_COMPLETO
    assert CTC.TC_GRID_CONTRASTE == CTC.TC_GRID_CONTRASTE_REDUCIDO


# ---------------------------------------------------------------------------
# §6.1 / §6.2 — documental
# ---------------------------------------------------------------------------

def test_intervalo_t_exacto():
    it = DOC.intervalo_t()
    assert it["v1"]["valor_exacto"] == "2601/2500"
    assert it["v2"]["valor_exacto"] == "68121/2500"
    assert it["v1"]["coincide_esperado"] and it["v2"]["coincide_esperado"]
    assert it["interseccion"]["inferior"] == "624477159390681/156250000000000"
    assert it["interseccion"]["superior"] == "68121/2500"
    assert it["T_en_lectura1"] and it["T_en_lectura2"] and it["T_en_interseccion"]
    # extremos abiertos/cerrados
    assert it["conteos_extremos"]["en_v1_lectura1"] == 11
    assert it["conteos_extremos"]["en_v2_lectura1"] == 10
    assert it["conteos_extremos"]["bajo_v1"] == 12
    # segunda lectura (corrección racional): distancias escaladas por f²
    assert it["conteos_extremos"]["en_v1_f2_lectura2"] == 11
    assert it["conteos_extremos"]["en_v2_f2_lectura2"] == 10
    assert it["conteos_extremos"]["bajo_v1_f2_lectura2"] == 12
    assert it["conteos_extremos"]["sobre_v2_f2_lectura2"] == 10


def test_vias_delta():
    vd = DOC.vias_delta()
    assert vd["n_rutas"] == 25
    assert vd["conteo"] == {"independiente": 0, "widom": 24, "conjunta_mec": 1, "insuficiente": 0}


def test_poblaciones():
    pob = DOC.poblaciones()
    assert pob["resolucion_nominal_filas"] == 12
    assert pob["escala_estadistica_registros"] == 13
    assert pob["widom_unidades"] == 12
    assert pob["widom_rutas"] == 25
    assert pob["compatibilidad_simultanea_celdas"] == 12
    # auditoría de clases C/R/X y claves de inclusión
    assert pob["widom_unidades_por_clase"] == {"C": 7, "R": 1, "X": 4}
    assert pob["widom_rutas_por_clase"] == {"C": 17, "R": 2, "X": 6}
    assert pob["compatibilidad_simultanea_celdas_por_clase"]["C"] == 3
    assert pob["compatibilidad_simultanea_celdas_por_clase"]["R"] == 4
    assert pob["compatibilidad_simultanea_celdas_por_clase"]["X"] == 5
    assert set(pob["claves_inclusion"]) == {
        "resolucion_nominal_filas", "escala_estadistica_registros",
        "widom_unidades", "widom_rutas", "compatibilidad_simultanea_celdas"}


# ---------------------------------------------------------------------------
# §2 / §5 — física
# ---------------------------------------------------------------------------

def test_masa_molar_y_momento_ideal():
    assert FIS.masa_molar() == pytest.approx(443.547523996, abs=1e-9)
    mi = FIS.momento_ideal()
    assert mi["momento_ideal_emu_g"] == pytest.approx(88.14066972012706, abs=1e-9)


def test_maximo_global():
    mx = FIS.maximo_global()
    assert mx["linea"] == 5
    assert mx["orientacion"] == "H||c"
    assert mx["M"] == pytest.approx(83.0086, abs=1e-6)
    assert mx["T_K"] == pytest.approx(2.00637, abs=1e-5)
    assert mx["H_T"] == pytest.approx(4.99606, abs=1e-5)


def test_r2_14_isotermas(isos_hc, rho_m):
    r = FIS.fisica_completa(isos_hc, rho_m)
    for wn in ("20-40", "30-40"):
        assert r["extremos_ventana"][wn]["n_isotermas"] == 14
    assert r["extremos_ventana"]["20-40"]["n_r2_bajo_0995"] == 6
    assert r["extremos_ventana"]["30-40"]["n_r2_bajo_0995"] == 2
    # el máximo global está por debajo del momento ideal (7 μ_B por fórmula)
    assert r["maximo_global_frac"] < 1.0


def test_escalas_zeeman_234T():
    """Escala Zeeman 7 μ_B B / k_B para B ∈ {2, 3, 4} T, con conversión explícita."""
    z = FIS.escalas_zeeman()
    assert z["siete_muB_kB_K_por_T"] == pytest.approx(7.0 * FIS.MU_B_K_T, rel=0.0, abs=0.0)
    for b in (2.0, 3.0, 4.0):
        clave = f"{b:.0f}T"
        assert z["por_B_T"][clave]["escala_K"] == pytest.approx(b * 7.0 * FIS.MU_B_K_T, rel=0.0, abs=0.0)
    # la escala de 2 T queda por debajo de la de 4 T (monotonía en B)
    assert z["por_B_T"]["2T"]["escala_K"] < z["por_B_T"]["4T"]["escala_K"]
    # conversión de unidades y fuentes declaradas
    assert "mu_B_kB_K_T" in z["fuentes"]
    assert z["fuentes"]["campo_aplicado_como_aproximacion"] is True


def test_kappa_ambos_signos(isos_hc):
    """Control puntual de κ=±0.02 a 24 K sobre V-A sin ruido (validacion_1.md §4).

    κ=-0.02 conserva las dos ramas completas; κ=+0.02 deja tres miembros
    superiores y el MAP natural no converge, con identificadores preservados.
    """
    k = CA.control_kappa(isos_hc)
    assert k["lower_bloques"] and k["upper_bloques"]
    neg = k["por_signo"]["kappa_-0.02"]
    pos = k["por_signo"]["kappa_0.02"]
    for wn in ("20-40", "30-40"):
        c = neg["ventanas"][wn]["congelado"]
        assert (c["n_below"], c["n_above"]) == (7, 6), wn
        assert c["soporte_exacto"] is True, wn
        assert c["bloques_below"] == k["lower_bloques"], wn
        assert c["bloques_above"] == k["upper_bloques"], wn
    for wn in ("20-40", "30-40"):
        c = pos["ventanas"][wn]["congelado"]
        assert c["n_below"] == 7, wn
        assert c["n_above"] == 3, wn
        assert c["soporte_exacto"] is False, wn
        assert pos["ventanas"][wn]["natural"]["converged"] is False, wn
