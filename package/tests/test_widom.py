# -*- coding: utf-8 -*-
"""Pruebas V1 y V2 — Widom exacto (aritmética racional, sin tolerancia)."""
from fractions import Fraction

import pytest

from reproduccion import _widom as W


# ---------------------------------------------------------------------------
# Utilidades exactas
# ---------------------------------------------------------------------------

def test_frac_decimal_y_fraccion():
    assert W.frac("0.30") == Fraction(3, 10)
    assert W.frac("368/83") == Fraction(368, 83)
    assert W.decimals_of("0.30") == 2
    assert W.decimals_of("0.3") == 1
    assert W.decimals_of("1.000") == 3
    assert W.decimals_of("1.0") == 1


def test_half_step_frac():
    assert W.half_step_frac(2) == Fraction(1, 200)
    assert W.half_step_frac(1) == Fraction(1, 20)
    assert W.half_step_frac(3) == Fraction(1, 2000)


# ---------------------------------------------------------------------------
# V1 — conteos de referencia (procedencia × convención)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("procedencia,convencion,c,r,x", [
    ("historica", "principal", 17, 4, 4),
    ("historica", "independiente", 17, 3, 5),
    ("primaria", "principal", 17, 2, 6),
    ("primaria", "independiente", 17, 2, 6),
])
def test_v1_conteos_rutas(procedencia, convencion, c, r, x):
    res = W.v1_clasificar(procedencia, convencion)
    assert res["n_rutas"] == {"C": c, "R": r, "X": x, "total": 25}


def test_v1_consolidacion_historica():
    res = W.v1_clasificar("historica", "principal")
    assert res["n_unidades"] == {"C": 7, "R": 2, "X": 3}


def test_v1_consolidacion_primaria():
    res = W.v1_clasificar("primaria", "principal")
    assert res["n_unidades"] == {"C": 7, "R": 1, "X": 4}


def test_v1_unidades_X_primaria():
    res = W.v1_clasificar("primaria", "principal")
    xs = {u["unidad"] for u in res["unidades"] if u["clase"] == "X"}
    assert xs == {"A001", "A006", "A018", "A019"}


def test_v1_unidades_R_primaria():
    res = W.v1_clasificar("primaria", "principal")
    rs = {u["unidad"] for u in res["unidades"] if u["clase"] == "R"}
    assert rs == {"A012-013"}


# ---------------------------------------------------------------------------
# V1 — exclusión monótona A019 MEC
# ---------------------------------------------------------------------------

def test_a019_mec_excluida():
    a = W.a019_mec_exclusion()
    assert a["excluida"] is True
    assert a["min_abs_AB"] > a["max_barra_admisible"]
    # f(0.295) = 0.01781... > 0.015 (cota monótona)
    assert a["f_0_295"] > a["max_barra_admisible"]


def test_a019_mec_monotonia():
    a = W.a019_mec_exclusion()
    assert a["creciente_en_intervalo"] is True


# ---------------------------------------------------------------------------
# V1 — resolución nominal y escala estadística
# ---------------------------------------------------------------------------

def test_resolucion_nominal():
    rn = W.resolucion_nominal()
    assert rn["n_filas"] == 12
    assert rn["n_resolucion_suficiente"] == 11


def test_resolucion_nominal_M010_por_debajo():
    rn = W.resolucion_nominal()
    m010 = next(f for f in rn["filas"] if f["row"] == "M010")
    assert m010["resuelve_ambas"] is False


def test_escala_estadistica():
    ee = W.escala_estadistica()
    assert ee["n_universo"] == 13
    assert ee["n_documentadas"] == 0


# ---------------------------------------------------------------------------
# V2 — simultáneo y certificados
# ---------------------------------------------------------------------------

def test_v2_conteo():
    sim = W.v2_simultaneo()
    assert sim["conteo"] == {"C": 3, "R": 4, "X": 5, "No_resuelto": 0}


def test_v2_siete_certificados_exactos():
    certs = W.verificar_certificados()
    assert len(certs) == 7
    for c in certs:
        assert c["dW_ok"] and c["sW_ok"] and c["rho_admisible"]
        assert c["ok"]


def test_v2_siete_certificados_seis_bandas():
    """Los 7 certificados verifican las 6 bandas corregidas (b, g, u, v, d, s)."""
    certs = W.verificar_certificados()
    assert len(certs) == 7
    for c in certs:
        assert c["en_banda_b"] and c["en_banda_g"]
        assert c["en_banda_u"] and c["en_banda_v"]
        assert c["en_banda_d"] and c["en_banda_s"]


def test_v2_cinco_exclusiones():
    excl = W.verificar_exclusiones()
    assert len(excl) == 5
    for e in excl:
        assert e["excluida"] is True
        assert e["min_AB"] > e["max_admisible"]
        # la cota exterior rectangular coincide con la referencia §5.3
        assert e["cota_rectangular_coincide"] is True


def test_v2_centro_As2_ab_loglog_fuera():
    sim = W.v2_simultaneo()
    celda = next(c for c in sim["celdas"] if c["celda"] == "As2_ab_loglog")
    assert celda["centro_ok"] is False  # 1 + 0.900/0.246 = 4.6585 fuera de [4.645, 4.655]
    assert celda["clase"] == "R"


# ---------------------------------------------------------------------------
# Pruebas negativas
# ---------------------------------------------------------------------------

def test_negativo_widom_testigo_solo_barra():
    """Un testigo que reproduce sólo la barra (pero no el centro) debe fallar la
    simultaneidad. As2_ab_loglog: las entradas centrales reproducen la barra
    pero no el centro (4.6585 > 4.655). Por tanto la celda no es C; su clase R
    exige un testigo que restaura además el centro."""
    sim = W.v2_simultaneo()
    celda = next(c for c in sim["celdas"] if c["celda"] == "As2_ab_loglog")
    # barra central compatible, centro central fuera de banda
    assert celda["barra_ok"] is True
    assert celda["centro_ok"] is False
    assert celda["clase"] == "R"  # no C: la barra sola no da simultaneidad
    # testigo b=0.24645 restaura el centro dentro de [4.645, 4.655]
    dW = 1 + W.frac("0.900") / W.frac("0.24645")
    assert W.frac("4.645") <= dW <= W.frac("4.655")
    assert celda["testigo_verificado"] is True


def test_negativo_clasificacion_derivada_de_cotas():
    """X deriva de la cota exacta (barra o centro infactible); R deriva del
    testigo verificado. Ninguna clase se asigna por pertenencia a lista de
    nombres."""
    sim = W.v2_simultaneo()
    for r in sim["celdas"]:
        if r["clase"] == "X":
            assert r["barra_infactible"] or r["centro_infactible"]
        elif r["clase"] == "R":
            assert r["testigo_verificado"] is True
            assert not r["barra_infactible"] and not r["centro_infactible"]
        elif r["clase"] == "C":
            assert r["centro_ok"] and r["barra_ok"]


def test_negativo_no_duplicar_unidades():
    """Las variantes documentales no duplican unidades: el total consolidado es 12."""
    res = W.v1_clasificar("primaria", "principal")
    assert len(res["unidades"]) == 12


def test_negativo_precision_distinta():
    """0.30, 0.300 y 0.3 conservan precisiones distintas (decimals)."""
    assert W.decimals_of("0.3") == 1
    assert W.decimals_of("0.30") == 2
    assert W.decimals_of("0.300") == 3
    assert W.decimals_of("0.3") != W.decimals_of("0.30")


def test_negativo_banda_barra_nula():
    """La banda de una barra impresa 0.00 conserva [0, 0.005] (truncada en cero)."""
    lo, hi = W.banda_impresa("0.00", W.half_step_frac(2))
    assert lo == Fraction(0)
    assert hi == Fraction(1, 200)


# ---------------------------------------------------------------------------
# Notación parentética, correcciones primarias y testigos (nuevas pruebas)
# ---------------------------------------------------------------------------

def test_parentetica_una_y_varias_cifras():
    """Reconstrucción de notación parentética a(b) de una y varias cifras."""
    c1, s1 = W.parse_parentetica("4.36(1)")
    assert c1 == Fraction(109, 25) and s1 == Fraction(1, 100)
    c2, s2 = W.parse_parentetica("0.376(19)")
    assert c2 == Fraction(47, 125) and s2 == Fraction(19, 1000)
    c3, s3 = W.parse_parentetica("1.17(43)")
    assert c3 == Fraction(117, 100) and s3 == Fraction(43, 100)
    # sin paréntesis: barra None
    c4, s4 = W.parse_parentetica("0.30")
    assert c4 == Fraction(3, 10) and s4 is None
    assert W.mantisa_parentetica("4.24(2)") == ("4.24", 2)


def test_v2_correcciones_precision():
    """5.80(2) y 0.900(1) restituidos en V2 (precisión, no valor)."""
    celdas = {W._nombre_celda(c.extra["compuesto"], c.extra["orientacion"], c.metodo): c
              for c in W.cargar_celdas_v2()}
    assert celdas["P2_ab_KF"].delta == "5.80"
    assert celdas["As2_ab_loglog"].gamma == "0.900"
    assert W.frac("5.80") == W.frac("5.8")  # mismo valor racional
    assert W.decimals_of("5.80") == 2 and W.decimals_of("5.8") == 1
    assert W.decimals_of("0.900") == 3 and W.decimals_of("0.9") == 1


def test_v1_correccion_A018_ruta_real():
    """A018 usa la ruta «reported-final (=MAP)»: la corrección debe aplicarse."""
    res = W.v1_clasificar("primaria", "principal")
    a018 = next(f for f in res["rutas"] if f["unidad"] == "A018")
    assert a018["beta"] == "0.170"


def test_v1_variantes_documentales():
    """Las variantes documentales (Mondal) se materializan aparte, sin duplicar
    unidades."""
    variantes = W.cargar_variantes_v1()
    assert len(variantes) == 2
    assert {v.metodo for v in variantes} == {"MAP-c (γ Tabla I)", "KF-c (γ texto)"}
    # la variante MAP-c imprime gamma=1.17 barra 0.43; KF-c gamma=1.20 barra 0.12
    por_metodo = {v.metodo: v for v in variantes}
    assert por_metodo["MAP-c (γ Tabla I)"].sgamma == "0.43"
    assert por_metodo["KF-c (γ texto)"].sgamma == "0.12"


def test_v1_testigos_racionales():
    """Los dos testigos racionales de V1 verifican contra sus bandas."""
    t = W.verificar_testigos_v1()
    assert len(t) == 2
    assert {x["ruta"] for x in t} == {"iMAP", "KF-c"}
    for x in t:
        assert x["en_banda_b"] and x["en_banda_g"]
        assert x["en_banda_u"] and x["en_banda_v"]
        assert x["barra_ok"] and x["rho_admisible"]


# ---------------------------------------------------------------------------
# A010 (CrI₃ en láminas) y la invariancia racional de las restituciones
# ---------------------------------------------------------------------------

def test_A010_correccion_gamma_delta_desde_primaria():
    """CrI₃ en láminas, MAP: la precisión primaria restituye γ = 0.90 y δ = 3.00
    (Liu et al., Sci. Rep. 9, 13599 (2019), p. 6, Tabla 1), sin desplazar γ a β
    ni δ a γ (validacion_3.md §3.1). β conserva 0.45."""
    res = W.v1_clasificar("primaria", "principal")
    a010 = next(f for f in res["rutas"] if f["unidad"] == "A010" and f["ruta"] == "MAP")
    assert a010["beta"] == "0.45"
    assert a010["gamma"] == "0.90"
    assert a010["delta"] == "3.00"
    # la clase se mantiene (C): la corrección no altera los conteos consolidados
    assert a010["clase"] == "C"


def test_A010_KF_no_alterado():
    """La ruta KF de A010 (β=0.41, γ=0.87, δ=3.12) no lleva corrección."""
    res = W.v1_clasificar("primaria", "principal")
    a010k = next(f for f in res["rutas"] if f["unidad"] == "A010" and f["ruta"] == "KF")
    assert a010k["beta"] == "0.41"
    assert a010k["gamma"] == "0.87"
    assert a010k["delta"] == "3.12"


def test_invariancia_racional_correcciones_primarias():
    """Cada restitución de precisión primaria conserva el valor racional y sólo
    añade ceros finales (nunca desplaza un campo a otro). Detecta la clase de
    transposición que padecía A010."""
    filas = W.invariancia_racional_correcciones()
    assert len(filas) == 10
    for f in filas:
        assert f["valor_racional_igual"], (f["unidad"], f["ruta"], f["campo"],
                                            f["historico"], "->", f["primario"])
        assert f["decimales_no_disminuyen"], (f["unidad"], f["ruta"], f["campo"])
    # A010 MAP debe restituir gamma y delta (no beta)
    campos_a010 = {(f["campo"], f["historico"], f["primario"])
                   for f in filas if f["unidad"] == "A010" and f["ruta"] == "MAP"}
    assert ("gamma", "0.9", "0.90") in campos_a010
    assert ("delta", "3.0", "3.00") in campos_a010
