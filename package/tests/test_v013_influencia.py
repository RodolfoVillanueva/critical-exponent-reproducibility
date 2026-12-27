# -*- coding: utf-8 -*-
"""Pruebas de regresión de los cálculos nuevos v0.13 — análisis de influencia.

Cubren los controles de dirección (§4–§6 de ``ejecucion_v013/direccion.md``):

- Pendientes Δβ y Δγ de los cocientes térmicos (ambas ramas), con la amplitud
  distinguida de la pendiente.
- Omisión condicionada con la fórmula de eliminación como control independiente,
  y concordancia numérica con la vía directa.
- Reestimación completa con soporte congelado: identidad exacta de miembros y
  soportes esperados (ninguna 7/6, inferior 6/6, superior 7/5).
- Conservación de fallos (continuidad) y cambio de soporte en la modalidad
  adaptativa.

Ejecución (desde la raíz del repositorio):

    python -m pytest manuscript/candidate_en_v0.21/tests/test_v013_influencia.py -p no:cacheprovider
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from reproduccion import _isotermas as IV
from reproduccion import _influencia as I

from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"

# Valores de control de dirección §5 (pendientes y cambios por omisión).
DELTA_BETA_REF = 0.0029095599
DELTA_GAMMA_REF = 0.0886278700

# pendiente reducida (Δβ o Δγ al omitir) según la tabla §5, rama inferior
REDUCIDA_BETA_REF = {
    10.001: -0.000609, 12.002: 0.002313, 14.000: 0.003803,
    16.001: 0.003272, 18.001: 0.002600, 20.002: 0.003144, 22.001: 0.008535,
}
REDUCIDA_GAMMA_REF = {
    26.001: 0.061692, 28.000: 0.091966, 30.000: 0.088612,
    32.000: 0.087317, 34.000: 0.090341, 36.000: 0.096776,
}


def _isos():
    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    return isos


# ---------------------------------------------------------------------------
# Cocientes térmicos
# ---------------------------------------------------------------------------

def test_pendiente_delta_beta():
    c = I.cocientes_termicos(_isos())
    assert abs(c["delta_beta"] - DELTA_BETA_REF) < 1e-8


def test_pendiente_delta_gamma():
    c = I.cocientes_termicos(_isos())
    assert abs(c["delta_gamma"] - DELTA_GAMMA_REF) < 1e-8


def test_cocientes_ambas_ramas():
    c = I.cocientes_termicos(_isos())
    ramas = {f["rama"] for f in c["filas"]}
    assert ramas == {"inferior", "superior"}
    assert c["resumen"]["inferior"]["n"] == 7
    assert c["resumen"]["superior"]["n"] == 6


def test_amplitud_distinta_de_pendiente():
    """La amplitud (cociente multiplicativo medio) no se confunde con Δp."""
    c = I.cocientes_termicos(_isos())
    # la amplitud de la rama inferior es > 1 (Ms30 > Ms20) pero Δβ ~ 0.003
    assert c["resumen"]["inferior"]["amplitud"] > 1.0
    assert c["resumen"]["superior"]["amplitud"] < 1.0
    # un cambio de amplitud no es la pendiente
    assert abs(c["delta_beta"]) < 0.01
    assert abs(c["resumen"]["inferior"]["amplitud"] - 1.0) > 0.03


def test_focal_soporte_7_6():
    c = I.cocientes_termicos(_isos())
    assert c["focal"]["20-40"]["n_below"] == 7
    assert c["focal"]["20-40"]["n_above"] == 6
    assert c["focal"]["30-40"]["n_below"] == 7
    assert c["focal"]["30-40"]["n_above"] == 6


# ---------------------------------------------------------------------------
# Omisión condicionada
# ---------------------------------------------------------------------------

def test_omision_formula_concuerda():
    o = I.omision_condicionada(_isos())
    assert len(o["filas"]) == 13
    assert all(f["concuerda"] for f in o["filas"])


def test_omision_reducida_beta_contra_referencia():
    o = I.omision_condicionada(_isos())
    inferiores = [f for f in o["filas"] if f["rama"] == "inferior"]
    for f in inferiores:
        ref = REDUCIDA_BETA_REF[round(float(f["omitido_T_K"]), 3)]
        assert abs(float(f["pendiente_reducida"]) - ref) < 1e-6, f["omitido_T_K"]


def test_omision_reducida_gamma_contra_referencia():
    o = I.omision_condicionada(_isos())
    superiores = [f for f in o["filas"] if f["rama"] == "superior"]
    for f in superiores:
        ref = REDUCIDA_GAMMA_REF[round(float(f["omitido_T_K"]), 3)]
        assert abs(float(f["pendiente_reducida"]) - ref) < 1e-6, f["omitido_T_K"]


def test_omision_palanca_vertice_mayor():
    """La isoterma superior más próxima a Tc tiene la mayor palanca."""
    o = I.omision_condicionada(_isos())
    sup = [f for f in o["filas"] if f["rama"] == "superior"]
    max_p = max(sup, key=lambda f: float(f["palanca"]))
    assert abs(float(max_p["omitido_T_K"]) - 26.000815) < 1e-3


# ---------------------------------------------------------------------------
# Reestimación completa con soporte congelado
# ---------------------------------------------------------------------------

def _congelada_rows():
    with (DATOS / "influencia" / "reestimacion_congelada.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def test_congelada_nominal_soporte_exacto_todos():
    rows = _congelada_rows()
    nominales = [r for r in rows if r["inicio"] == "nominal"]
    assert len(nominales) == 28  # 14 casos (ninguna + 13) × 2 ventanas
    assert all(r["soporte_exacto"] == "True" for r in nominales)
    assert all(r["converged"] == "True" for r in nominales)
    assert all(r["admisible"] == "True" for r in nominales)


def test_congelada_soportes_esperados():
    rows = _congelada_rows()
    nominales = [r for r in rows if r["inicio"] == "nominal"]
    for r in nominales:
        tipo = r["tipo_omision"]
        n_b = int(r["n_below"])
        n_a = int(r["n_above"])
        if tipo == "ninguna":
            assert (n_b, n_a) == (7, 6)
        elif tipo == "inferior":
            assert (n_b, n_a) == (6, 6)
        elif tipo == "superior":
            assert (n_b, n_a) == (7, 5)
        else:
            raise AssertionError(f"tipo inesperado {tipo}")


def test_congelada_ninguna_reproduce_focal():
    rows = _congelada_rows()
    ning = [r for r in rows if r["tipo_omision"] == "ninguna" and r["inicio"] == "nominal"]
    g20 = next(float(r["gamma"]) for r in ning if r["ventana"] == "20-40")
    g30 = next(float(r["gamma"]) for r in ning if r["ventana"] == "30-40")
    assert abs(g20 - 0.8644442) < 1e-5
    assert abs(g30 - 0.9530721) < 1e-5


def test_congelada_continuidad_34K_recupera():
    """La omisión de 34 K (superior, 30-40) desde continuidad recupera la solución
    nominal con el procedimiento auxiliar prescrito (P0 validación 1 §2.1)."""
    rows = _congelada_rows()
    caso = next(r for r in rows if r["tipo_omision"] == "superior"
                and abs(float(r["omision_T_K"]) - 34.00022) < 1e-3
                and r["ventana"] == "30-40" and r["inicio"] == "continuidad")
    assert caso["converged"] == "True"
    assert caso["soporte_exacto"] == "True"
    assert caso["admisible"] == "True"
    assert abs(float(caso["beta"]) - 0.29423520) < 1e-6
    assert abs(float(caso["gamma"]) - 0.95680775) < 1e-6
    assert caso["metodo"].startswith("hybr_inicio")


def test_congelada_continuidad_raiz_distinta_registrada():
    """Los fallos de continuidad (12/14/16/18 K inferior, 30-40) se conservan."""
    rows = _congelada_rows()
    fallos = [r for r in rows if r["inicio"] == "continuidad"
              and r["converged"] == "False" and r["tipo_omision"] == "inferior"
              and r["ventana"] == "30-40"]
    omisiones = {round(float(r["omision_T_K"]), 5) for r in fallos}
    assert omisiones == {12.00216, 14.00023, 16.00052, 18.0008}


def test_congelada_identidad_vinculante():
    """P0 §2.3: la admisibilidad de una solución congelada exige soporte exacto."""
    rows = _congelada_rows()
    for r in rows:
        if r["soporte_exacto"] == "False":
            assert r["admisible"] == "False", r


# ---------------------------------------------------------------------------
# Comparación pareada y agrupación de semillas (oleada 2)
# ---------------------------------------------------------------------------

def _pareada_rows():
    with (DATOS / "influencia" / "comparacion_pareada.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def _grupos_rows():
    with (DATOS / "influencia" / "multiplicidad_grupos.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def test_pareada_adaptativa_11_de_13():
    """La modalidad adaptativa proporciona 11 de 13 parejas focales admisibles."""
    pare = _pareada_rows()
    adapt = [r for r in pare if r["modalidad"] == "adaptativa"
             and r["tipo_omision"] in ("inferior", "superior")]
    assert len(adapt) == 13
    assert sum(1 for r in adapt if r["comparable"] == "True") == 11
    no_comp = [r for r in adapt if r["comparable"] == "False"]
    omisiones = {round(float(r["omision_T_K"]), 3) for r in no_comp}
    assert omisiones == {20.002, 22.001}


def test_pareada_congelada_nominal_13_comparables():
    """La congelada nominal conserva las 13 omisiones focales comparables."""
    pare = _pareada_rows()
    cong = [r for r in pare if r["modalidad"] == "congelada"
            and r["inicio"] == "nominal" and r["tipo_omision"] in ("inferior", "superior")]
    assert len(cong) == 13
    assert all(r["comparable"] == "True" for r in cong)
    assert all(r["soporte_exacto_20"] == "True" and r["soporte_exacto_30"] == "True" for r in cong)


def test_pareada_delta_gamma_signo():
    """Δγ conserva el signo positivo en las parejas congeladas nominales comparables."""
    pare = _pareada_rows()
    cong = [r for r in pare if r["modalidad"] == "congelada" and r["inicio"] == "nominal"
            and r["tipo_omision"] in ("inferior", "superior")]
    for r in cong:
        assert float(r["delta_gamma"]) > 0.0, r["omision_T_K"]


def test_multiplicidad_grupos_27_de_28():
    """Agrupación real de semillas: 27/28 combos omisión×ventana con grupo admisible."""
    grupos = _grupos_rows()
    assert len(grupos) == 27
    combos_con_grupo = set((r["omision_T_K"], r["ventana"])
                           for r in grupos if r["omision_T_K"] != "")
    # el combo sin grupo admisible corresponde a la omisión de 22 K en 20-40
    assert not any(abs(float(ok) - 22.00107) < 1e-3 and wn == "20-40" for ok, wn in combos_con_grupo)
    # la ventana 30-40 de esa misma omisión sí conserva un grupo
    assert any(abs(float(ok) - 22.00107) < 1e-3 and wn == "30-40" for ok, wn in combos_con_grupo)


# ---------------------------------------------------------------------------
# Reestimación adaptativa
# ---------------------------------------------------------------------------

def _adapt_rows():
    with (DATOS / "influencia" / "reestimacion_adaptativa.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def test_adaptativa_control_24K_presente():
    rows = _adapt_rows()
    controles = [r for r in rows if r["tipo_omision"] == "control_24K"]
    assert len(controles) == 2  # una por ventana


def test_adaptativa_cambio_soporte_inferior():
    """Omitir una isoterma inferior cambia el soporte en la ventana 20-40."""
    rows = _adapt_rows()
    sust = [r for r in rows if r["sustituido"] == "True"]
    assert len(sust) == 2
    for r in sust:
        assert r["tipo_omision"] == "inferior"
        assert r["ventana"] == "20-40"


# ---------------------------------------------------------------------------
# Trazabilidad de bloque e intentos auxiliares (oleada 6, validación 2)
# ---------------------------------------------------------------------------

def test_cargador_bloques_unicos():
    """Cada isoterma porta un bloque primario único (1-indexado) y una línea inicial."""
    isos, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    bloques = [iso["bloque"] for iso in isos]
    assert bloques == list(range(1, len(isos) + 1))
    assert all(iso["linea_inicial"] > 0 for iso in isos)
    assert len(set(iso["linea_inicial"] for iso in isos)) == len(isos)


def test_focal_members_bloques_corresponden():
    """Los bloques focales corresponden 1:1 con las temperaturas focales."""
    isos = _isos()
    lower, upper, _ = I.focal_members(isos)
    lower_b, upper_b, _ = I.focal_members_bloques(isos)
    por_tk, por_bloque = I.bloque_por_mediana(isos)
    assert [por_tk[t] for t in lower] == lower_b
    assert [por_tk[t] for t in upper] == upper_b
    assert all(por_bloque[b] == t for b, t in zip(lower_b, lower))
    assert all(por_bloque[b] == t for b, t in zip(upper_b, upper))


def test_congelada_exporta_bloques_primarios():
    """Las columnas de bloque primario están presentes y coinciden en el caso focal."""
    rows = _congelada_rows()
    cab = rows[0]
    for col in ("esperado_bloques_below", "esperado_bloques_above",
                "obtenido_bloques_below", "obtenido_bloques_above",
                "intentos_fallidos", "n_intentos_fallidos"):
        assert col in cab, col
    ning = [r for r in rows if r["tipo_omision"] == "ninguna"
            and r["inicio"] == "nominal" and r["ventana"] == "20-40"][0]
    assert json.loads(ning["obtenido_bloques_below"]) == json.loads(ning["esperado_bloques_below"])
    assert json.loads(ning["obtenido_bloques_above"]) == json.loads(ning["esperado_bloques_above"])
    assert len(json.loads(ning["esperado_bloques_below"])) == 7
    assert len(json.loads(ning["esperado_bloques_above"])) == 6


def test_bloque_sustituido_rechazado():
    """Negativo: sustituir un bloque focal por uno inexistente invalida el soporte.

    La comprobación por identificador primario de bloque (no por temperatura)
    detecta la sustitución aunque la cardinalidad siga siendo 7 esperados.
    """
    isos = _isos()
    lower_b, upper_b, _ = I.focal_members_bloques(isos)
    lower_tampered = [999999 if b == lower_b[0] else b for b in lower_b]
    res = I.fit_map_frozen_exact(isos, lower_tampered, upper_b, tc=24.0,
                                 H_min=20000.0, beta0=I.BETA0, gamma0=I.GAMMA0)
    assert res["soporte_exacto"] is False
    assert sorted(res["bloques_below_members"]) != sorted(lower_tampered)


def test_omitir_isoterma_bloque_elimina_el_bloque():
    """La omisión por bloque retira todas las filas de la isoterma indicada."""
    isos = _isos()
    lower_b, _, _ = I.focal_members_bloques(isos)
    red = I.omitir_isoterma_bloque(isos, lower_b[0])
    assert len(red) == len(isos) - 1
    assert all(iso["bloque"] != lower_b[0] for iso in red)


def _intentos_auxiliares_rows():
    with (DATOS / "influencia" / "intentos_auxiliares.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def test_intentos_auxiliares_persistidos():
    """Positivo: los intentos auxiliares se materializan en un CSV dedicado."""
    aux = _intentos_auxiliares_rows()
    assert len(aux) > 0
    assert {"inicializacion_libre", "hybr", "iteracion_directa"} <= set(
        r["tipo"] for r in aux)
    for r in aux:
        assert r["convergio"] in ("True", "False")
        if r["convergio"] == "False":
            assert r["motivo"] != ""


def test_intentos_fallidos_persistidos_casos_fallidos():
    """Negativo/persistencia: los controles de continuidad fallidos conservan su
    intento fallido con el residuo reconstruido (no se descarta el fallo)."""
    rows = _congelada_rows()
    fallos = [r for r in rows if r["converged"] == "False"]
    assert len(fallos) == 4
    for r in fallos:
        assert r["inicio"] == "continuidad"
        assert r["tipo_omision"] == "inferior"
        assert r["ventana"] == "30-40"
        assert int(r["n_intentos_fallidos"]) >= 1
        ints = json.loads(r["intentos_fallidos"])
        assert any(a["motivo"].startswith("residuo_") for a in ints)
