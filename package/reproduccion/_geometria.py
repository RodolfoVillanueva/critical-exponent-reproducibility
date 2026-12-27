# -*- coding: utf-8 -*-
"""Geometría correcta de la resolución nominal (dirección §8).

Deriva la regla estricta del máximo por parejas, la disyunción por pareja, la
conjunción entre parejas, la región de fallo y la frontera real (dos semirrectas
y su vértice) para la tríada 3D. Comprueba la dominancia del par limitante
(XY–Heisenberg) frente al cálculo explícito sobre las tres parejas, y construye
los casos calculados exigidos en §8.3.

Aritmética racional exacta (``fractions.Fraction``), sin tolerancia flotante.
"""
from __future__ import annotations

import csv
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ._comun import INPUTS_DIR
from ._widom import TRIADA, UMBRAL, frac

# Segunda lectura: las barras se dividen por 1.959964 (dirección §8.2).
FACTOR_LECTURA2 = Fraction(1959964, 1000000)  # 1.959964


def triada_pares() -> List[Tuple[str, str, Fraction, Fraction]]:
    """Las tres parejas de la tríada con sus diferencias |Δβ|, |Δγ| exactas."""
    pares: List[Tuple[str, str, Fraction, Fraction]] = []
    for i in range(len(TRIADA)):
        for j in range(i + 1, len(TRIADA)):
            db = abs(TRIADA[i][1] - TRIADA[j][1])
            dg = abs(TRIADA[i][2] - TRIADA[j][2])
            pares.append((TRIADA[i][0], TRIADA[j][0], db, dg))
    return pares


def par_limitante() -> Tuple[str, str, Fraction, Fraction]:
    """La pareja que domina el mínimo de K: la de menores |Δβ| y |Δγ| (XY–Heisenberg)."""
    pares = triada_pares()
    # el mínimo de K para todo (σβ, σγ)>0 lo fija la pareja con el par
    # (|Δβ|, |Δγ|) coordenada a coordenada menor: XY–Heisenberg (0.0204, 0.0783).
    limitante = min(pares, key=lambda p: (p[2], p[3]))
    return limitante


def umbrales_geometricos() -> Tuple[Fraction, Fraction]:
    """Umbrales de la disyunción: b_β = |Δβ|/√T y b_γ = |Δγ|/√T del par limitante.

    Valor numérico (flotante) para presentar. La decisión de resolución NO usa
    estos flotantes: se compara con cuadrados racionales exactos (``_umbral_sq``).
    """
    _, _, db, dg = par_limitante()
    raiz = math.sqrt(float(UMBRAL))
    return float(db) / raiz, float(dg) / raiz


def _umbral_sq(lectura: int = 1) -> Tuple[Fraction, Fraction]:
    """(b_β², b_γ²) racionales exactos para la lectura dada.

    b_β = f·|Δβ|/√T con f = 1 (lectura 1) o 1.959964 (lectura 2). Elevando al
    cuadrado, b_β² = f²·Δβ²/T es un racional exacto: la comparación σ² < b² se
    sostiene sin pasar por √T en flotante (validación 1 §3, geometría).
    """
    _, _, db, dg = par_limitante()
    factor = FACTOR_LECTURA2 if lectura == 2 else Fraction(1)
    return (factor * db) ** 2 / UMBRAL, (factor * dg) ** 2 / UMBRAL


def _k_num_sq(db: Fraction, dg: Fraction, sb_sq: Fraction, sg_sq: Fraction) -> Fraction:
    """Numerador de K_ab²: max(db²/σβ², dg²/σγ²), racional exacto.

    ``sb_sq``/``sg_sq`` son los cuadrados σβ²/σγ². K_ab > 1 ⟺ K_ab² > 1 ⟺
    ``_k_num_sq > UMBRAL``.
    """
    return max((db * db) / sb_sq, (dg * dg) / sg_sq)


def _resolver_sq(sb_sq: Fraction, sg_sq: Fraction, lectura: int = 1) -> bool:
    """Disyunción estricta por cuadrados: σβ² < b_β² o σγ² < b_γ² (exacto)."""
    b2_beta, b2_gamma = _umbral_sq(lectura)
    return bool(sb_sq < b2_beta or sg_sq < b2_gamma)


def _resolver_explicito_sq(sb_sq: Fraction, sg_sq: Fraction, lectura: int = 1) -> bool:
    """Criterio explícito min_ab K_ab > 1 por cuadrados exactos."""
    factor = FACTOR_LECTURA2 if lectura == 2 else Fraction(1)
    sb_eff = sb_sq / (factor * factor)
    sg_eff = sg_sq / (factor * factor)
    for _, _, db, dg in triada_pares():
        if _k_num_sq(db, dg, sb_eff, sg_eff) <= UMBRAL:
            return False
    return True


def resolver(sigma_beta: Fraction, sigma_gamma: Fraction, lectura: int = 1) -> bool:
    """Resolución (disyunción estricta por pareja del par limitante).

    ``lectura`` 1: barra como error estándar. ``lectura`` 2: barra dividida por
    1.959964. La lectura 2 es MENOS restrictiva que la 1 y está anidada en ella
    (resolver en la 1 implica resolver en la 2); el requisito conjunto equivale a
    exigir la lectura más restrictiva (la 1). La resolución exige desigualdad
    ESTRICTA en al menos una coordenada, comparando cuadrados racionales exactos.
    """
    return _resolver_sq(sigma_beta ** 2, sigma_gamma ** 2, lectura)


def k_por_pareja(sigma_beta: Fraction, sigma_gamma: Fraction, lectura: int = 1) -> List[float]:
    """K_ab = (1/√T) max(|Δβ|/σβ, |Δγ|/σγ) para cada pareja (flotante, presentación).

    El valor se deriva de cuadrados racionales exactos; sólo la raíz final es
    flotante y se usa únicamente para presentar, no para decidir.
    """
    sb = sigma_beta
    sg = sigma_gamma
    if lectura == 2:
        sb = sb / FACTOR_LECTURA2
        sg = sg / FACTOR_LECTURA2
    sb_sq = sb * sb
    sg_sq = sg * sg
    ks = []
    for _, _, db, dg in triada_pares():
        ks.append(math.sqrt(float(_k_num_sq(db, dg, sb_sq, sg_sq) / UMBRAL)))
    return ks


def resolver_explicito(sigma_beta: Fraction, sigma_gamma: Fraction, lectura: int = 1) -> bool:
    """Resolución por el criterio explícito min_ab K_ab > 1 (todas las parejas)."""
    return _resolver_explicito_sq(sigma_beta ** 2, sigma_gamma ** 2, lectura)


def casos_geometria() -> List[Dict[str, Any]]:
    """Los casos calculados obligatorios de §8.3, con su estado esperado.

    Cada caso se define por sus cuadrados (σβ², σγ²) racionales exactos, de modo
    que la igualdad con el umbral (σ² = b²) se evalúa sin flotante. Incluye
    además la frontera propia de la segunda lectura (validación 1 §3).
    """
    b2_b1, b2_g1 = _umbral_sq(1)
    b2_b2, b2_g2 = _umbral_sq(2)
    medio_b = b2_b1 / 4
    medio_g = b2_g1 / 4
    doble_b = b2_b1 * 4
    doble_g = b2_g1 * 4
    casos: List[Dict[str, Any]] = []

    def _add(nombre, sb_sq, sg_sq, exp_l1, exp_l2):
        l1 = _resolver_sq(sb_sq, sg_sq, 1)
        l2 = _resolver_sq(sb_sq, sg_sq, 2)
        l1_expl = _resolver_explicito_sq(sb_sq, sg_sq, 1)
        casos.append({
            "caso": nombre,
            "sigma_beta_sq": str(sb_sq), "sigma_gamma_sq": str(sg_sq),
            "sigma_beta": str(math.sqrt(float(sb_sq))), "sigma_gamma": str(math.sqrt(float(sg_sq))),
            "resuelve_l1_disjuncion": l1,
            "resuelve_l1_explicito": l1_expl,
            "resuelve_l2": l2,
            "esperado_l1": exp_l1, "esperado_l2": exp_l2,
            "concuerda_l1": bool(l1 == l1_expl),
            "esperado_cumplido": bool(l1 == exp_l1 and l2 == exp_l2),
        })

    _add("ambas_bajo_umbral", medio_b, medio_g, True, True)
    _add("solo_beta_bajo", medio_b, doble_g, True, True)
    _add("solo_gamma_bajo", doble_b, medio_g, True, True)
    _add("ambas_sobre_umbral", doble_b, doble_g, False, False)
    # igualdad en una coordenada, la otra a ambos lados (lectura 1)
    _add("igualdad_beta_gamma_bajo", b2_b1, medio_g, True, True)
    _add("igualdad_beta_gamma_alto", b2_b1, doble_g, False, True)
    _add("igualdad_gamma_beta_bajo", medio_b, b2_g1, True, True)
    _add("igualdad_gamma_beta_alto", doble_b, b2_g1, False, True)
    # vértice de igualdad (lectura 1): ninguna coordenada estricta -> fallo en 1
    _add("vertice_igualdad", b2_b1, b2_g1, False, True)
    # fallo en primera lectura y resolución en segunda: barra intermedia
    intermedia_b = (b2_b1 + b2_b2) / 2
    intermedia_g = (b2_g1 + b2_g2) / 2
    _add("fallo_l1_resuelve_l2", intermedia_b, intermedia_g, False, True)
    # fallo en ambas lecturas (muy por encima del umbral)
    _add("fallo_ambas_lecturas", b2_b1 * 25, b2_g1 * 25, False, False)
    # frontera propia de la segunda lectura: igualdad en una coordenada (β) con
    # la otra entre los umbrales de lectura 1 y 2 -> falla en 1, resuelve en 2
    _add("igualdad_beta_l2", b2_b2, (b2_g1 + b2_g2) / 2, False, True)
    # vértice de la segunda lectura: ninguna coordenada estricta -> fallo en ambas
    _add("vertice_igualdad_l2", b2_b2, b2_g2, False, False)
    return casos


def region_de_fallo() -> Dict[str, Any]:
    """Región de fallo σβ ≥ b_β Y σγ ≥ b_γ; frontera: dos semirrectas y vértice."""
    b_beta, b_gamma = umbrales_geometricos()
    b2_beta, b2_gamma = _umbral_sq(1)
    return {
        "b_beta": str(b_beta), "b_gamma": str(b_gamma),
        "b_beta_sq_exacto": str(b2_beta), "b_gamma_sq_exacto": str(b2_gamma),
        "region_de_fallo": "sigma_beta >= b_beta Y sigma_gamma >= b_gamma",
        "frontera_semirrecta_beta": "sigma_beta == b_beta, sigma_gamma >= b_gamma",
        "frontera_semirrecta_gamma": "sigma_gamma == b_gamma, sigma_beta >= b_beta",
        "vertice": "(b_beta, b_gamma)",
        "coordenada_igual_puede_resolver": True,
    }


def resolucion_nominal_geometria() -> Dict[str, Any]:
    """Estado de resolución de las 12 filas por disyunción y por K_min explícito.

    Verifica además la dominancia del par limitante: para cada fila, el mínimo
    de K sobre las tres parejas coincide con el K del par XY–Heisenberg.
    """
    recount = INPUTS_DIR / "c2_primary_audit_recount_v0.2.csv"
    filas: List[Dict[str, Any]] = []
    # par limitante (XY–Heisenberg)
    _, _, db_lim, dg_lim = par_limitante()
    with recount.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sb = frac(row["sigma_beta"])
            sg = frac(row["sigma_gamma"])
            sb_sq = sb * sb
            sg_sq = sg * sg
            nums_sq = [_k_num_sq(db, dg, sb_sq, sg_sq) for _, _, db, dg in triada_pares()]
            num_lim = _k_num_sq(db_lim, dg_lim, sb_sq, sg_sq)
            filas.append({
                "row": row["row"], "route_censal": row["route_censal"],
                "sigma_beta": row["sigma_beta"], "sigma_gamma": row["sigma_gamma"],
                "K_min": str(math.sqrt(float(min(nums_sq) / UMBRAL))),
                "resuelve_l1_disjuncion": resolver(sb, sg, 1),
                "resuelve_l1_explicito": resolver_explicito(sb, sg, 1),
                "resuelve_l2": resolver(sb, sg, 2),
                "par_limitante_domina": bool(min(nums_sq) == num_lim),
                "concuerda_disjuncion_explicito": resolver(sb, sg, 1) == resolver_explicito(sb, sg, 1),
            })
    n = len(filas)
    return {
        "filas": filas,
        "n_filas": n,
        "n_resuelve_ambas": sum(1 for f in filas if f["resuelve_l1_disjuncion"] and f["resuelve_l2"]),
        "dominancia_universal": all(f["par_limitante_domina"] for f in filas),
        "concordancia_universal": all(f["concuerda_disjuncion_explicito"] for f in filas),
    }
