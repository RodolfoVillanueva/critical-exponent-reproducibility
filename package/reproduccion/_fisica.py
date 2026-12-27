# -*- coding: utf-8 -*-
"""v0.20 — Física: escalas magnéticas, fracciones observadas, extremos y 14 R².

Bloque determinista (§2 y §5 de la dirección). Materializa, desde fuentes
verificadas por coordinación (CODATA 2022, CIAAW) y desde ``isotermas_fig1.csv``:

- Masa molar de EuIn₂P₂ y momento ideal por fórmula (7 μ_B por Eu²⁺).
- Escala Zeeman 7 μ_B B / k_B.
- Fracciones observadas M/M_ideal por isoterma y ventana, con extremos.
- Máximo global y sus coordenadas primarias.
- Los 14 R² por isoterma en ambas ventanas (rectas del operador MAP focal N=0),
  con el recuento bajo el corte R² < 0.995.

Ninguna cifra se escribe a mano: todo procede de una operación aritmética real.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from . import _isotermas as IV
from . import _bloques as B
from ._comun import REPO_ROOT
from ._map import fit_map_iterativo

# Constantes CODATA 2022 (fuentes.md, tabla NIST ascii).
N_A = 6.02214076e23          # mol⁻¹
MU_B_J_T = 9.2740100657e-24  # J/T
K_B = 1.380649e-23           # J/K
MU_B_K_T = 0.67171381472     # K/T (Bohr magneton in K/T)

# Pesos atómicos CIAAW (fuentes.md).
A_EU = 151.964
A_IN = 114.818
A_P = 30.973761998

# Conversión: 1 J/T = 1e3 erg/G = 1e3 emu (1 emu = 1 erg/G).
EMU_PER_J_T = 1.0e3


def masa_molar() -> float:
    """M_mol = A_Eu + 2·A_In + 2·A_P (g/mol)."""
    return A_EU + 2.0 * A_IN + 2.0 * A_P


def momento_ideal() -> Dict[str, float]:
    """M_ideal = 7·N_A·μ_B / M_mol, con conversión explícita a emu/g."""
    m_mol = masa_molar()
    mu_b_emu = MU_B_J_T * EMU_PER_J_T
    ideal_emu_g = 7.0 * N_A * mu_b_emu / m_mol
    return {
        "masa_molar_g_mol": m_mol,
        "mu_B_emu": mu_b_emu,
        "N_A_mu_B_emu_mol": N_A * mu_b_emu,
        "momento_ideal_emu_g": ideal_emu_g,
    }


def escala_zeeman(b_tesla: float) -> Dict[str, float]:
    """E_Zeeman/k_B = 7 μ_B B / k_B en kelvin, para B en tesla."""
    return {
        "B_T": b_tesla,
        "siete_muB_kB_K_por_T": 7.0 * MU_B_K_T,
        "escala_K": 7.0 * MU_B_K_T * b_tesla,
    }


def escalas_zeeman() -> Dict[str, Any]:
    """Escala Zeeman 7 μ_B B / k_B para B ∈ {2, 3, 4} T (dirección §5).

    Conversión de unidades explícita:
        E/k_B [K] = 7 · (μ_B/k_B) · B [T],
        con μ_B/k_B = 0.67171381472 K/T (CODATA 2022, «Bohr magneton in K/T»).
    La constante ``siete_muB_kB_K_por_T`` = 4.7019967... K/T es 7 veces ese
    valor. B representa el campo aplicado como aproximación (dirección §5):
    no se interpreta como determinación del campo de saturación.
    """
    por_t: Dict[str, Any] = {}
    for b in (2.0, 3.0, 4.0):
        por_t[f"{b:.0f}T"] = escala_zeeman(b)
    return {
        "siete_muB_kB_K_por_T": 7.0 * MU_B_K_T,
        "fuentes": {
            "mu_B_kB_K_T": "CODATA 2022, tabla NIST ascii: Bohr magneton in K/T = 0.67171381472",
            "k_B_J_K": "CODATA 2022, Boltzmann constant = 1.380649e-23 J/K",
            "supuesto": "espín libre Eu²⁺, g≈2, J=7/2 (7 μ_B por fórmula)",
            "campo_aplicado_como_aproximacion": True,
        },
        "conversion_unidades": (
            "E/k_B [K] = 7 * (mu_B/k_B) [K/T] * B [T]; "
            "1 T = 1e4 Oe (CGS); B = campo aplicado (no H_int)"),
        "por_B_T": por_t,
    }


def maximo_global() -> Dict[str, Any]:
    """Máximo global de M entre las dos orientaciones, con coordenadas primarias."""
    mejor: Dict[str, Any] = {"M": -math.inf}
    with IV.ISO_CSV.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.reader(f), start=1):
            if len(r) <= 2 or not r[0].strip():
                continue
            try:
                t_c = float(r[0])
                h_c = float(r[1])
                m_c = float(r[2])
            except (ValueError, IndexError):
                continue
            if m_c > mejor["M"]:
                mejor = {"linea": idx, "orientacion": "H||c", "T_K": t_c,
                         "H_T": h_c, "M": m_c}
            if len(r) >= 7:
                try:
                    t_ab = float(r[4])
                    h_ab = float(r[5])
                    m_ab = float(r[6])
                except (ValueError, IndexError):
                    continue
                if m_ab > mejor["M"]:
                    mejor = {"linea": idx, "orientacion": "H||ab", "T_K": t_ab,
                             "H_T": h_ab, "M": m_ab}
    mejor["H_Oe"] = mejor["H_T"] * 10000.0
    return mejor


def r2_por_isoterma(isos_hc, tc: float, hmin: float,
                    beta: float, gamma: float) -> List[Dict[str, Any]]:
    """R² por isoterma del operador MAP en una ventana, con rama y fracciones.

    Reutiliza ``B.map_isotherm_detail`` para las rectas y añade las fracciones
    M/M_ideal y los extremos por isoterma dentro de la ventana.
    """
    m_ideal = momento_ideal()["momento_ideal_emu_g"]
    det = B.map_isotherm_detail(isos_hc, tc, hmin, beta, gamma)
    filas: List[Dict[str, Any]] = []
    for r in det["rows"]:
        filas.append({
            "T_K": r["T_K"], "r2": r["r2"], "n": r["n"],
            "rama": r["rama"], "a": r["a"], "b": r["b"],
        })
    # extremos de M/M_ideal por isoterma dentro de la ventana (campo interno N=0)
    from ._comun import canonicalize_isotherms, compute_internal_field_cgs
    canon = canonicalize_isotherms(isos_hc)
    for f in filas:
        for iso in canon:
            if abs(iso["T_K"] - f["T_K"]) < 1e-9:
                hi = compute_internal_field_cgs(iso["H_Oe"], iso["M"], 0.0, None)
                mask = (hi >= hmin - 1e-9) & (hi <= 40000.0 + 1e-9) & (hi > 0.0) & (iso["M"] > 0.0)
                Mw = iso["M"][mask]
                f["M_min_frac"] = float(np.min(Mw)) / m_ideal
                f["M_max_frac"] = float(np.max(Mw)) / m_ideal
                f["bloque"] = iso.get("bloque")
                f["linea_inicial"] = iso.get("linea_inicial")
                break
    return filas


def fisica_completa(isos_hc, rho: float) -> Dict[str, Any]:
    """Ejecuta el bloque de física completo y devuelve todo materializado."""
    mi = momento_ideal()
    m_ideal = mi["momento_ideal_emu_g"]
    maxi = maximo_global()
    zeeman = escala_zeeman(maxi["H_T"])
    zeeman_234 = escalas_zeeman()

    # focal MAP N=0, Tc=24 (referencia focal §2)
    focal: Dict[str, Dict[str, Any]] = {}
    for wname, hmin in B.WINDOWS:
        res = fit_map_iterativo(isos_hc, T_min=B.T_MIN, T_max=B.T_MAX,
                                H_min_Oe=hmin, H_max_Oe=B.H_MAX,
                                tc_mode="fijo_impreso", tc_fixed=24.0)
        focal[wname] = {"beta": float(res["beta"]), "gamma": float(res["gamma"])}

    # 14 R² y extremos por ventana
    r2: Dict[str, List[Dict[str, Any]]] = {}
    extremos_ventana: Dict[str, Dict[str, Any]] = {}
    for wname, hmin in B.WINDOWS:
        filas = r2_por_isoterma(isos_hc, 24.0, hmin,
                                focal[wname]["beta"], focal[wname]["gamma"])
        r2[wname] = filas
        extremos_ventana[wname] = {
            "n_isotermas": len(filas),
            "n_r2_bajo_0995": sum(1 for f in filas if f["r2"] < 0.995),
            "M_frac_min": float(min(f["M_min_frac"] for f in filas)) if filas else None,
            "M_frac_max": float(max(f["M_max_frac"] for f in filas)) if filas else None,
            "r2_min": float(min(f["r2"] for f in filas)) if filas else None,
            "r2_max": float(max(f["r2"] for f in filas)) if filas else None,
            "r2_mediana": float(np.median([f["r2"] for f in filas])) if filas else None,
        }

    return {
        "constantes": {
            "N_A": N_A, "mu_B_J_T": MU_B_J_T, "k_B_J_K": K_B,
            "mu_B_K_T": MU_B_K_T,
            "A_Eu": A_EU, "A_In": A_IN, "A_P": A_P,
        },
        "masa_molar_g_mol": mi["masa_molar_g_mol"],
        "momento_ideal_emu_g": mi["momento_ideal_emu_g"],
        "N_A_mu_B_emu_mol": mi["N_A_mu_B_emu_mol"],
        "maximo_global": maxi,
        "maximo_global_frac": maxi["M"] / m_ideal,
        "escala_zeeman": zeeman,
        "escalas_zeeman_2_3_4T": zeeman_234,
        "r2_por_ventana": r2,
        "extremos_ventana": extremos_ventana,
        "focal_map": focal,
    }
