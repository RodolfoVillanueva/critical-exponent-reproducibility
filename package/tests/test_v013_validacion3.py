# -*- coding: utf-8 -*-
"""Data-cross-check tests for validation-3 corrections, adapted for candidate_en_v0.21."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"

MANUSCRIPT_MD = (CAND / "MANUSCRIPT.md").read_text(encoding="utf-8") if (CAND / "MANUSCRIPT.md").is_file() else None
SUPPLEMENT_MD = (CAND / "SUPPLEMENT.md").read_text(encoding="utf-8") if (CAND / "SUPPLEMENT.md").is_file() else None


def _csv(rel):
    return list(csv.DictReader((DATOS / rel).open(encoding="utf-8", newline="")))


def _json(rel):
    return json.loads((DATOS / rel).read_text(encoding="utf-8"))


def test_s15_media_logaritmica_inferior():
    filas = _csv("influencia/cocientes_termicos.csv")
    d = [float(r["d_ln"]) for r in filas if r["rama"] == "inferior"]
    media = sum(d) / len(d)
    assert len(d) == 7
    assert abs(media - 0.0464145) < 1e-6
    assert abs(math.exp(media) - 1.0475) < 1e-4


def test_s15_media_logaritmica_superior():
    filas = _csv("influencia/cocientes_termicos.csv")
    d = [float(r["d_ln"]) for r in filas if r["rama"] == "superior"]
    media = sum(d) / len(d)
    assert len(d) == 6
    assert abs(media - (-0.0328769)) < 1e-6
    assert abs(math.exp(media) - 0.9677) < 1e-4


def test_s15_intercepto_sin_centrar_distinto_de_media():
    res = _json("influencia/resumen_pendientes.json")["resumen"]
    inf = res["inferior"]
    sup = res["superior"]
    assert abs(inf["intercepto"] - 0.0408549) < 1e-6
    assert abs(sup["intercepto"] - (-0.1915019)) < 1e-6
    assert abs(inf["d_media_amplitud_ln"] - 0.0464145) < 1e-6
    assert abs(sup["d_media_amplitud_ln"] - (-0.0328769)) < 1e-6
    assert abs(inf["intercepto"] - inf["d_media_amplitud_ln"]) > 1e-3
    assert abs(sup["intercepto"] - sup["d_media_amplitud_ln"]) > 1e-3


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_s15_texto_no_presenta_intercepto_como_media():
    assert "Log mean d̄" in SUPPLEMENT_MD
    assert "logarithmic mean $\\bar d$ is the mean of $d = \\ln(\\text{ratio})$" in SUPPLEMENT_MD
    assert "must not be confused with the intercept of the uncentered regression" in SUPPLEMENT_MD


def test_cri3_k_lectura1_y_lectura2():
    filas = _csv("v1/resolucion_nominal.csv")
    m010 = next(r for r in filas if r["row"] == "M010")
    assert round(float(m010["K_lectura1"]), 3) == 0.417
    assert round(float(m010["K_lectura2"]), 3) == 0.817
    assert float(m010["K_lectura1"]) < 1.0
    assert float(m010["K_lectura2"]) < 1.0


@pytest.mark.skipif(MANUSCRIPT_MD is None or SUPPLEMENT_MD is None, reason="Editorial docs not distributed")
def test_cri3_texto_dos_lecturas():
    parrafo = next(
        p for p in MANUSCRIPT_MD.split("\n\n")
        if "The single exception is" in p and "[21]" in p
    )
    assert "few-layer" not in parrafo.lower()
    assert "few-layer" not in MANUSCRIPT_MD.lower()
    assert "S2" in parrafo
    assert r"2\,\mu\text{m}" in parrafo
    assert "MAP" in parrafo
    assert "$(0.02, 0.08)$" in parrafo
    assert "$K = 0.417$" in parrafo
    assert "$K = 0.817$" in parrafo
    assert "below $K = 1$" in parrafo
    assert "CrI₃ S2 (~2 μm, MAP) [21]" in SUPPLEMENT_MD
    assert "$K = 0.417$ under the first reading and $K = 0.817$ under the second" in SUPPLEMENT_MD


def test_secantes_adyacentes_cuatro_cotas():
    sec = _json("monotonia/secante_extendida.json")
    ady = sec["adyacentes"]
    assert len(ady) == 4
    cotas = [round(float(a["N_c"]), 4) for a in ady]
    assert cotas == [0.5806, 0.9200, 0.9248, 0.6031]
    for a in ady:
        assert float(a["DeltaH_apl_Oe"]) < 0.0
        assert float(a["DeltaM_emu_g"]) < 0.0


def test_secante_minimo_corresponde_tramo_seleccionado():
    sec = _json("monotonia/secante_extendida.json")
    minimo = min(sec["adyacentes"], key=lambda a: float(a["N_c"]))
    assert minimo["linea_i"] == 4161 and minimo["linea_j"] == 4162
    assert round(float(sec["min_adyacente_Nc"]), 4) == 0.5806
    assert round(float(sec["secante_completa_Nc"]), 4) == 0.7916


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_secante_texto_cuatro_adyacentes():
    assert "Adjacent 4161–4162" in SUPPLEMENT_MD
    assert "Adjacent 4162–4163" in SUPPLEMENT_MD
    assert "Adjacent 4163–4164" in SUPPLEMENT_MD
    assert "Adjacent 4164–4165" in SUPPLEMENT_MD
    assert "corresponds to the selected segment 4161–4162" in SUPPLEMENT_MD


def test_desmagnetizacion_soporte_por_ventana_termica():
    filas = _csv("map/desmagnetizacion.csv")
    for r in filas:
        if r["orientacion"] != "H||c":
            continue
        if r["ventana_T"] == "15.5-32.5":
            assert (r["n_below"], r["n_above"]) == ("4", "4"), r
        elif r["ventana_T"] == "10-38":
            assert (r["n_below"], r["n_above"]) == ("7", "6"), r


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_desmagnetizacion_texto_soporte():
    assert "uses 7/6 support" in SUPPLEMENT_MD
    assert "uses 4/4 support" in SUPPLEMENT_MD


def test_perfiles_gamma_disjunto_beta_solapado():
    beta = _csv("v6/perfil_beta.csv")
    gamma = _csv("v6/perfil_gamma.csv")

    def iv(rows):
        return {r["ventana"]: (float(r["inferior"]), float(r["superior"]))
                for r in rows if r["datos"] == "experimento"}

    g = iv(gamma)
    assert g["30-40"][1] < g["20-40"][0]

    b = iv(beta)
    solapan = not (b["30-40"][1] < b["20-40"][0] or b["20-40"][1] < b["30-40"][0])
    assert solapan


@pytest.mark.skipif(MANUSCRIPT_MD is None or SUPPLEMENT_MD is None, reason="Editorial docs not distributed")
def test_perfiles_texto_solapamiento_beta():
    parrafo = next(
        p for p in MANUSCRIPT_MD.split("\n\n")
        if "Continuous exponent profiles test whether" in p
    )
    assert "$N = 1/3$" in parrafo
    assert "$[0.845, 1.169]$ and $[0.549, 0.710]$" in parrafo
    assert "Those for $\\beta$, $[0.343, 0.368]$ and $[0.330, 0.350]$, overlap." in parrafo
    assert "only the $\\gamma$ regions are disjoint across windows." in parrafo
    assert "disjointness across windows is a property of $\\gamma$ and not of $\\beta$" in SUPPLEMENT_MD


def test_perfil_tc_hab_minimo_interior_305():
    filas = _csv("v6/perfil_tc_discreto.csv")
    objetivo = next(r for r in filas if r["config"] == "Hab/15.5-32.5/N=0.000000/20-40")
    assert float(objetivo["Tc_hat"]) == 30.5
    assert objetivo["minimo_en_borde"] == "False"


@pytest.mark.skipif(MANUSCRIPT_MD is None or SUPPLEMENT_MD is None, reason="Editorial docs not distributed")
def test_perfil_tc_texto_minimo_interior():
    parrafo = next(
        p for p in MANUSCRIPT_MD.split("\n\n")
        if "Field orientation limits the reach of this diagnostic." in p
    )
    assert "upper boundary of $31\\text{ K}$" in parrafo
    assert "interior minimum at $30.5\\text{ K}$" in parrafo
    assert "whose minimum is interior at $30.5\\text{ K}$" in SUPPLEMENT_MD


def test_control_24K_deja_solucion_inalterada():
    filas = _csv("influencia/reestimacion_adaptativa.csv")
    c = [r for r in filas if r["tipo_omision"] == "control_24K"]
    assert len(c) == 2
    for r in c:
        assert r["sustituido"] == "False"
        assert r["admisible"] == "True"
        assert (r["n_below"], r["n_above"]) == ("7", "6")
    por_ventana = {r["ventana"]: r for r in c}
    assert abs(float(por_ventana["20-40"]["gamma"]) - 0.864444) < 1e-5
    assert abs(float(por_ventana["30-40"]["gamma"]) - 0.953072) < 1e-5


@pytest.mark.skipif(MANUSCRIPT_MD is None, reason="MANUSCRIPT.md is private editorial")
def test_control_24K_texto_explicito():
    assert "24.00072" in MANUSCRIPT_MD


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_de_morgan_texto_union_no_interseccion():
    assert "the failure region of the triad is the union of the failure regions" in SUPPLEMENT_MD
    assert "the failure region of the triad is the intersection" not in SUPPLEMENT_MD


def test_s0_cotas_redondeo_hacia_arriba():
    import os
    import sys
    from reproduccion import tabla_s15 as T

    filas = _csv("v5/prediccion_bidireccional.csv")
    eq = os.environ.get("CEI_EQUIVALENCE", "strict" if sys.platform == "win32" else "numeric")
    estricto = (eq == "strict")
    mx, ms, mc = T.verificar_cotas_s0(filas, estricto=estricto)
    assert mx < 1.0e-13
    assert ms < 1.0e-13
    assert mc < 1.0e-22
    if estricto:
        assert mx <= 2.2e-14
        assert ms <= 1.6e-14
        assert mc <= 4.2e-24


def test_s0_cotas_negativa_inyecta_exceso():
    import copy
    import pytest
    from reproduccion import tabla_s15 as T

    filas = _csv("v5/prediccion_bidireccional.csv")
    s0_idx = next(i for i, r in enumerate(filas) if r["datos"] == "S0")

    for col, bad_vals in (
        ("RMSE", ("1e-13", "1.0000001e-13")),
        ("sesgo", ("1e-13", "-1.0000001e-13")),
        ("chi2_red_pred", ("1e-22", "1.0000001e-22")),
    ):
        for bad in bad_vals:
            copia = copy.deepcopy(filas)
            copia[s0_idx][col] = bad
            with pytest.raises(AssertionError):
                T.verificar_cotas_s0(copia, estricto=False)


@pytest.mark.skipif(SUPPLEMENT_MD is None, reason="SUPPLEMENT.md is private editorial")
def test_s0_texto_cotas_ceil():
    assert (
        r"$\mathrm{RMSE} < 10^{-13}\text{ emu/g}$, $|\mathrm{bias}| < 10^{-13}\text{ emu/g}$, "
        r"and $\chi^2_{\mathrm{red,pred}} < 10^{-22}$ (reference environment: "
        r"$\leq 2.2\times 10^{-14}\text{ emu/g}$, $\leq 1.6\times 10^{-14}\text{ emu/g}$, "
        r"and $\leq 4.2\times 10^{-24}$, respectively)"
    ) in SUPPLEMENT_MD
