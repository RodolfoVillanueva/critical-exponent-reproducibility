# -*- coding: utf-8 -*-
"""Pruebas de la geometría de la resolución nominal v0.13 (dirección §8).

Verifican la derivación estricta del máximo por parejas, la disyunción por
pareja, la conjunción entre parejas, la región de fallo y la frontera real
(dos semirrectas y su vértice), la dominancia del par limitante y los casos
calculados de §8.3.

Ejecución (desde la raíz del repositorio):

    python -m pytest manuscript/candidate_en_v0.21/tests/test_v013_geometria.py -p no:cacheprovider
"""
from __future__ import annotations

from fractions import Fraction

from reproduccion import _geometria as G
from reproduccion import _widom as W


def test_par_limitante_xy_heisenberg():
    a, b, db, dg = G.par_limitante()
    assert (a, b) == ("XY_3D", "Heisenberg_3D")
    assert db == Fraction(51, 2500)     # 0.0204
    assert dg == Fraction(783, 10000)   # 0.0783


def test_umbrales_coinciden_direccion():
    b_beta, b_gamma = G.umbrales_geometricos()
    assert abs(float(b_beta) - 0.0204 / 5.991 ** 0.5) < 1e-15
    assert abs(float(b_gamma) - 0.0783 / 5.991 ** 0.5) < 1e-15


def test_resolucion_11_de_12():
    r = G.resolucion_nominal_geometria()
    assert r["n_filas"] == 12
    assert r["n_resuelve_ambas"] == 11


def test_dominancia_universal_del_par_limitante():
    r = G.resolucion_nominal_geometria()
    assert r["dominancia_universal"]


def test_disjuncion_equivale_a_k_min():
    """La disyunción estricta equivale al criterio explícito min_ab K_ab > 1."""
    r = G.resolucion_nominal_geometria()
    assert r["concordancia_universal"]
    assert all(f["resuelve_l1_disjuncion"] == f["resuelve_l1_explicito"] for f in r["filas"])


def test_casos_geometria_todos_cumplidos():
    casos = G.casos_geometria()
    assert all(c["esperado_cumplido"] for c in casos)
    assert all(c["concuerda_l1"] for c in casos)


def test_casos_disjuncion_estricta():
    casos = {c["caso"]: c for c in G.casos_geometria()}
    # ambas coordenadas bajo umbral -> resuelve
    assert casos["ambas_bajo_umbral"]["resuelve_l1_disjuncion"]
    # sólo β bajo -> resuelve (disyunción)
    assert casos["solo_beta_bajo"]["resuelve_l1_disjuncion"]
    # sólo γ bajo -> resuelve (disyunción)
    assert casos["solo_gamma_bajo"]["resuelve_l1_disjuncion"]
    # ambas sobre -> falla (conjunción de la región de fallo)
    assert not casos["ambas_sobre_umbral"]["resuelve_l1_disjuncion"]


def test_vertices_y_lecturas():
    casos = {c["caso"]: c for c in G.casos_geometria()}
    # vértice de igualdad: ninguna estricta -> fallo en lectura 1, resuelve en 2
    assert not casos["vertice_igualdad"]["resuelve_l1_disjuncion"]
    assert casos["vertice_igualdad"]["resuelve_l2"]
    # fallo en primera y resolución en segunda
    assert not casos["fallo_l1_resuelve_l2"]["resuelve_l1_disjuncion"]
    assert casos["fallo_l1_resuelve_l2"]["resuelve_l2"]
    # fallo en ambas lecturas
    assert not casos["fallo_ambas_lecturas"]["resuelve_l1_disjuncion"]
    assert not casos["fallo_ambas_lecturas"]["resuelve_l2"]


def test_lectura2_anidada():
    """Resolver en la primera implica resolver en la segunda (anidamiento)."""
    b_beta, b_gamma = G.umbrales_geometricos()
    # un punto que resuelve en lectura 1 resuelve en lectura 2
    sb, sg = b_beta / 2, b_gamma / 2
    assert G.resolver(sb, sg, 1) and G.resolver(sb, sg, 2)


def test_lectura2_anidada_implicacion_universal():
    """Para todo punto, resolver en lectura 1 implica resolver en lectura 2."""
    b_beta, b_gamma = G.umbrales_geometricos()
    for fb in (0.25, 0.5, 0.9, 1.0, 1.5, 2.0, 4.0):
        for fg in (0.25, 0.5, 0.9, 1.0, 1.5, 2.0, 4.0):
            sb = Fraction(float(b_beta) * fb)
            sg = Fraction(float(b_gamma) * fg)
            if G.resolver(sb, sg, 1):
                assert G.resolver(sb, sg, 2), (fb, fg)


def test_lectura2_frontera_propia():
    """La segunda lectura tiene su propia frontera (validación 1 §3)."""
    casos = {c["caso"]: c for c in G.casos_geometria()}
    # vértice de la segunda lectura: ninguna coordenada estricta -> fallo en ambas
    assert not casos["vertice_igualdad_l2"]["resuelve_l2"]
    assert not casos["vertice_igualdad_l2"]["resuelve_l1_disjuncion"]
    # igualdad en una coordenada de la lectura 2 con la otra entre umbrales:
    # falla en lectura 1 y resuelve en lectura 2
    assert not casos["igualdad_beta_l2"]["resuelve_l1_disjuncion"]
    assert casos["igualdad_beta_l2"]["resuelve_l2"]


def test_umbrales_exactos_racionales():
    """Los umbrales al cuadrado son racionales exactos (sin √T en flotante)."""
    b2_b, b2_g = G._umbral_sq(1)
    assert isinstance(b2_b, Fraction) and isinstance(b2_g, Fraction)
    assert b2_b == (Fraction(51, 2500) ** 2) / Fraction(5991, 1000)
    assert b2_g == (Fraction(783, 10000) ** 2) / Fraction(5991, 1000)
    reg = G.region_de_fallo()
    assert Fraction(reg["b_beta_sq_exacto"]) == b2_b
    assert Fraction(reg["b_gamma_sq_exacto"]) == b2_g


def test_region_de_fallo_fronteras():
    reg = G.region_de_fallo()
    assert "b_beta" in reg and "b_gamma" in reg
    # la región de fallo es la conjunción; el vértice está en (b_beta, b_gamma)
    assert reg["vertice"] == "(b_beta, b_gamma)"
