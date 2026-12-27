# -*- coding: utf-8 -*-
"""Cálculos nuevos de v0.13 — campo interno, secantes, linealidad y comparación.

Dirección §9–§10:

- §9.2: secantes a 10 K con diferencias con signo, susceptibilidad externa y
  cota ``N < ΔH_apl/(4π ρ_m ΔM)`` por par adyacente.
- §9.3: monotonicidad del campo interno ANTES de ordenar (orden de adquisición),
  separando inversiones, empates y campos no positivos, por isoterma, escenario,
  región de campo y dominio térmico.
- §10: linealidad de las isotermas (mediana del criterio MAP frente al mínimo
  individual) y comparación con la Tabla 1 de Ul Ain et al. (2025).

Ninguna cifra se escribe a mano salvo las cifras documentales publicadas, que se
rotulan como ``procedencia_documental`` y se citan con su fuente primaria.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._comun import INPUTS_DIR, compute_internal_field_cgs
from ._isotermas import ISO_CSV, load_isotherms, load_isotherms_with_linea, secante_demag
from ._bloques import map_isotherm_detail
from ._map import fit_map_iterativo
from ._influencia import TC_FOCAL, T_MIN, T_MAX, H_MAX, WINDOWS, focal_members

RHO_JSON = INPUTS_DIR / "rho_euin2p2.json"

# ---------------------------------------------------------------------------
# §9.2 — secantes a 10 K con diferencias con signo
# ---------------------------------------------------------------------------

def secante_extendida(rho: float) -> Dict[str, Any]:
    """Secante completa y cuatro adyacentes a 10 K (L4161–4165), con signos.

    Devuelve, para cada par (extremos de la secante completa y los cuatro
    adyacentes), las diferencias con signo ΔH_apl y ΔM, la susceptibilidad
    externa χ_ext = ρ_m·ΔM/ΔH_apl y la cota N_c = ΔH_apl/(4π ρ_m ΔM).
    """
    lineas: List[Tuple[int, float, float]] = []
    with ISO_CSV.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.reader(f), start=1):
            if 4161 <= idx <= 4165:
                try:
                    h_t = float(r[1])
                    m = float(r[2])
                except (ValueError, IndexError):
                    continue
                lineas.append((idx, h_t, m))
    # orden de adquisición conservado (las filas son descendentes en H aplicado)
    hs = [h_t for _, h_t, _ in lineas]  # Tesla
    ms = [m for _, _, m in lineas]      # emu/g
    Hs = np.array(hs, dtype=np.float64) * 10000.0  # Oe
    Ms = np.array(ms, dtype=np.float64)

    def _par(i, j):
        dh = float(Hs[j] - Hs[i])
        dm = float(Ms[j] - Ms[i])
        # susceptibilidad MÁSICA χ_m = ΔM/ΔH_apl (emu/g/Oe ≡ cm³/g) y VOLUMÉTRICA
        # χ_v = ρ_m·χ_m (adimensional, CGS); la cota usa la volumétrica:
        # N_c = ΔH_apl/(4π ρ_m ΔM) = 1/(4π χ_v). La desigualdad es ESTRICTA: N < N_c
        # (la igualdad corresponde a incremento nulo de campo interno, excluido).
        chi_m = dm / dh if dh != 0.0 else float("nan")
        chi_v = rho * chi_m
        nc = 1.0 / (4.0 * math.pi * chi_v) if chi_v != 0.0 else float("nan")
        return {"i": i + 1, "j": j + 1,
                "linea_i": lineas[i][0], "linea_j": lineas[j][0],
                "H_apl_i_Oe": float(Hs[i]), "H_apl_j_Oe": float(Hs[j]),
                "M_i": float(Ms[i]), "M_j": float(Ms[j]),
                "DeltaH_apl_Oe": dh, "DeltaM_emu_g": dm,
                "chi_m_ext_emu_g_Oe": chi_m, "chi_v_ext": chi_v, "N_c": nc}

    n = len(lineas)
    adyacentes = [_par(i, i + 1) for i in range(n - 1)]
    completa = _par(0, n - 1)
    return {
        "filas_primarias_1_indexadas": [l[0] for l in lineas],
        "puntos_usados": [{"linea": l[0], "H_T": l[1], "M_emu_g": l[2]} for l in lineas],
        "secante_completa": completa,
        "adyacentes": adyacentes,
        "secante_completa_Nc": completa["N_c"],
        "min_adyacente_Nc": min(a["N_c"] for a in adyacentes),
        "max_adyacente_Nc": max(a["N_c"] for a in adyacentes),
        "desigualdad_estricta": "N < N_c (igualdad excluida)",
        "estres_N07_viola_min_adyacente": bool(0.7 > min(a["N_c"] for a in adyacentes)),
        "rho_m_g_cm3": rho,
    }


# ---------------------------------------------------------------------------
# §9.3 — monotonicidad del campo interno antes de ordenar
# ---------------------------------------------------------------------------

def monotonia_campo_interno(isos_hc: Sequence[Dict[str, Any]], rho: float,
                            escenarios=(0.0, 1.0 / 3.0, 0.7)) -> Dict[str, Any]:
    """Monotonicidad del campo interno por isoterma y escenario de N.

    Usa las isotermas RECIBIDAS con su orden de adquisición y el identificador
    primario ``linea`` de cada observación (no reordena ni recarga el argumento).
    No aplica ``apply_demag`` (que reordena por campo interno). Distingue:

    - selección por campo aplicado y por campo interno (ambas ventanas de alto
      campo 20–40 y 30–40 kOe, además del campo bajo [0, 20) kOe);
    - dominios térmicos (todo el archivo frente al filtro nominal 10–38 K);
    - los tres escenarios N = 0, 1/3 y 0.7 (éste último como prueba de estrés).
    """
    filas: List[Dict[str, Any]] = []
    for N in escenarios:
        Nv = float(N)
        for iso in isos_hc:
            T = float(iso["T_K"])
            H_apl = np.asarray(iso["H_Oe"], dtype=np.float64)
            M = np.asarray(iso["M"], dtype=np.float64)
            linea = np.asarray(iso["linea"], dtype=np.int64)
            h_int = compute_internal_field_cgs(H_apl, M, Nv, rho if Nv > 0.0 else None)
            n = int(len(H_apl))
            dH_int = np.diff(h_int)
            positivos = np.where(dH_int > 0.0)[0]
            empates = np.where(dH_int == 0.0)[0]
            no_positivos = np.where(h_int <= 0.0)[0]
            inversiones = [{
                "par": int(idx), "linea_i": int(linea[idx]), "linea_j": int(linea[idx + 1]),
                "H_int_i": float(h_int[idx]), "H_int_j": float(h_int[idx + 1]),
                "DeltaH_int": float(dH_int[idx]),
                "M_i": float(M[idx]), "M_j": float(M[idx + 1]),
            } for idx in positivos]
            max_inv = max(inversiones, key=lambda x: x["DeltaH_int"]) if inversiones else None

            def _pares_en(H_sel: np.ndarray, lo: float, hi: float):
                pc = inv = emp = 0
                for i in range(n - 1):
                    if lo - 1e-9 <= H_sel[i] < hi and lo - 1e-9 <= H_sel[i + 1] < hi:
                        pc += 1
                        if dH_int[i] > 0.0:
                            inv += 1
                        elif dH_int[i] == 0.0:
                            emp += 1
                return pc, inv, emp

            apl_bajo = _pares_en(H_apl, 0.0, 20000.0)
            apl_20_40 = _pares_en(H_apl, 20000.0, 40000.0)
            apl_30_40 = _pares_en(H_apl, 30000.0, 40000.0)
            int_bajo = _pares_en(h_int, 0.0, 20000.0)
            int_20_40 = _pares_en(h_int, 20000.0, 40000.0)
            int_30_40 = _pares_en(h_int, 30000.0, 40000.0)

            filas.append({
                "N": Nv, "T_K": T,
                "en_dominio_10_38": bool(10.0 - 1e-9 <= T <= 38.0 + 1e-9),
                "n_filas": n, "n_pares": int(n - 1),
                "min_H_int_Oe": float(np.min(h_int)),
                "campos_no_positivos": int(len(no_positivos)),
                "pares_invertidos": int(len(positivos)),
                "empates": int(len(empates)),
                "lineas_no_positivas": [int(linea[i]) for i in no_positivos],
                "max_inversion_DeltaH_int": (max_inv["DeltaH_int"] if max_inv else None),
                "max_inversion_lineas": ([max_inv["linea_i"], max_inv["linea_j"]]
                                         if max_inv else None),
                "apl_bajo_pares": apl_bajo[0], "apl_bajo_invertidos": apl_bajo[1],
                "apl_20_40_pares": apl_20_40[0], "apl_20_40_invertidos": apl_20_40[1],
                "apl_30_40_pares": apl_30_40[0], "apl_30_40_invertidos": apl_30_40[1],
                "int_bajo_pares": int_bajo[0], "int_bajo_invertidos": int_bajo[1],
                "int_20_40_pares": int_20_40[0], "int_20_40_invertidos": int_20_40[1],
                "int_30_40_pares": int_30_40[0], "int_30_40_invertidos": int_30_40[1],
            })

    resumen: Dict[str, Any] = {}
    for N in escenarios:
        Nv = float(N)
        sub = [f for f in filas if abs(f["N"] - Nv) < 1e-12]
        sub_dom = [f for f in sub if f["en_dominio_10_38"]]
        inv_tot = sum(int(f["pares_invertidos"]) for f in sub)
        inv_dom = sum(int(f["pares_invertidos"]) for f in sub_dom)
        no_pos = sum(int(f["campos_no_positivos"]) for f in sub)
        inv_alto_apl = sum(int(f["apl_20_40_invertidos"]) + int(f["apl_30_40_invertidos"]) for f in sub)
        inv_alto_int = sum(int(f["int_20_40_invertidos"]) + int(f["int_30_40_invertidos"]) for f in sub)
        lineas_no_pos = sorted(ln for f in sub for ln in f["lineas_no_positivas"])
        resumen[f"{Nv:.6g}"] = {
            "inversiones_totales": int(inv_tot),
            "inversiones_10_38": int(inv_dom),
            "campos_no_positivos": int(no_pos),
            "inversiones_alto_campo_apl": int(inv_alto_apl),
            "inversiones_alto_campo_int": int(inv_alto_int),
            "lineas_no_positivas": lineas_no_pos,
        }
    return {"filas": filas, "resumen": resumen}


# ---------------------------------------------------------------------------
# §10 — linealidad de las isotermas (mediana vs mínimo)
# ---------------------------------------------------------------------------

def linealidad_isotermas(isos_hc: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                         ) -> Dict[str, Any]:
    """Mediana (criterio MAP) y mínimo individual de R² por isoterma y ventana."""
    lower, upper, _ = focal_members(isos_hc, tc)
    filas: List[Dict[str, Any]] = []
    resumen: Dict[str, Any] = {}
    for wname, hmin in WINDOWS:
        res = fit_map_iterativo(isos_hc, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin,
                                H_max_Oe=H_MAX, tc_mode="fijo_impreso", tc_fixed=tc)
        det = map_isotherm_detail(isos_hc, tc, hmin, float(res["beta"]), float(res["gamma"]))
        r2s = [float(r["r2"]) for r in det["rows"]]
        for r in det["rows"]:
            filas.append({"ventana_H": wname, "T_K": float(r["T_K"]),
                          "rama": r["rama"], "r2": float(r["r2"]),
                          "es_focal": bool(float(r["T_K"]) in lower + upper)})
        resumen[wname] = {
            "mediana_MAP_materializada": float(res["r2_map_mediana"]),
            "mediana_recalculada": float(np.median(r2s)) if r2s else None,
            "minimo_individual": float(min(r2s)) if r2s else None,
            "maximo_individual": float(max(r2s)) if r2s else None,
            "n_isotermas": int(len(r2s)),
        }
    return {"filas": filas, "resumen": resumen}


# ---------------------------------------------------------------------------
# §10 — comparación con la Tabla 1 de Ul Ain et al. (2025)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# §9.1 — procedencia de la densidad cristalográfica
# ---------------------------------------------------------------------------

def procedencia_densidad() -> Dict[str, Any]:
    """Procedencia documental y cálculo reproducible de la densidad cristalográfica.

    Fuente primaria: Toliński et al. (PRB 110, 174425 (2024); arXiv:2410.05825v1).
    Conserva la cita, DOI, arXiv, localizadores de página y parámetros de celda
    de ``rho_euin2p2.json``, y recalcula la densidad hexagonal P6_3/mmc a partir
    de ``a``, ``c``, ``Z``, la constante de Avogadro (SI 2019 / CODATA 2022) y
    los pesos atómicos estándar registrados (IUPAC 2021, idénticos numéricamente
    a los usados en ``_fisica.py``), verificándola contra 5.77862 g/cm^3 dentro
    de la tolerancia de medio paso de la última cifra impresa (5e-6 g/cm^3).
    """
    rho_j = json.loads(RHO_JSON.read_text(encoding="utf-8"))
    prim = rho_j["primary_source"]
    cp = rho_j["crystallographic_parameters"]
    cw = rho_j["constants_and_atomic_weights"]
    aw = cw["atomic_weights_g_mol"]

    a_ang = float(cp["a_angstrom"])
    c_ang = float(cp["c_angstrom"])
    z_val = int(cp["Z"])
    n_a = float(cw["avogadro_constant_mol_inv"])
    a_eu = float(aw["Eu"]["value"])
    a_in = float(aw["In"]["value"])
    a_p = float(aw["P"]["value"])

    v_celda_ang3 = (math.sqrt(3.0) / 2.0) * (a_ang ** 2) * c_ang
    m_mol = a_eu + 2.0 * a_in + 2.0 * a_p
    rho_calc = (z_val * m_mol) / (n_a * v_celda_ang3 * 1.0e-24)
    rho_reg = float(rho_j["density"]["rho_m_g_cm3"])
    diff_abs = abs(rho_calc - rho_reg)
    tol_rho = 5.0e-6  # half-step of 5-decimal recorded value 5.77862 g/cm^3
    coincide = bool(diff_abs <= tol_rho)
    if not coincide:
        raise ValueError(
            f"Densidad recalculada ({rho_calc:.8f} g/cm^3) difiere de "
            f"la registrada ({rho_reg:.5f} g/cm^3) en {diff_abs:.3e} > {tol_rho:.1e}"
        )

    return {
        "fuente_primaria": prim["citation"],
        "doi": prim["doi"],
        "arxiv": prim["arxiv_id"],
        "localizaciones": prim["locations"],
        "parametros": {
            "a_angstrom": cp["a_angstrom"],
            "sigma_a_angstrom": cp["sigma_a_angstrom"],
            "c_angstrom": cp["c_angstrom"],
            "sigma_c_angstrom": cp["sigma_c_angstrom"],
            "Z": cp["Z"],
            "medicion": cp["measurement_temperature"],
        },
        "densidad_estequiometrica_g_cm3": rho_j["density"]["rho_m_g_cm3"],
        "calculo_densidad": {
            "formula_volumen": "V = (sqrt(3)/2) * a^2 * c",
            "formula_densidad": "rho = (Z * M_mol) / (N_A * V * 1e-24)",
            "volumen_celda_angstrom3": v_celda_ang3,
            "masa_molar_g_mol": m_mol,
            "avogadro_mol_inv": n_a,
            "fuente_avogadro": cw["avogadro_reference"],
            "fuente_pesos_atomicos": cw["atomic_weights_reference"],
            "pesos_atomicos_g_mol": {
                "Eu": a_eu,
                "In": a_in,
                "P": a_p,
            },
            "densidad_calculada_g_cm3": rho_calc,
            "densidad_registrada_g_cm3": rho_reg,
            "diferencia_abs_g_cm3": diff_abs,
            "tolerancia_g_cm3": tol_rho,
            "justificacion_tolerancia": "half-step of 5-decimal recorded value 5.77862 g/cm^3 (0.5e-5)",
            "coincide_con_registrada": coincide,
        },
    }


def comparacion_ul_ain(isos_hc: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                       ) -> Dict[str, Any]:
    """Materializa la Tabla 1 publicada (procedencia documental) y el contraste
    con el reanálisis focal (MAP, N=0, Tc=24 K)."""
    # Cifras publicadas (Ul Ain et al., Sci Rep 15, 41292 (2025), Tabla 1, p. 7,
    # EuIn2P2 H||c). Procedencia documental, no cálculo propio.
    tabla_1_publicada = [
        {"metodo": "MAP", "beta": "0.257", "beta_barra": None,
         "gamma": "0.86", "gamma_barra": None, "Tc_publicada": "24"},
        {"metodo": "Curvas Ms(T)/chi0^-1(T)", "beta": "0.255", "beta_barra": "0.004",
         "gamma": "0.856", "gamma_barra": "0.001",
         "Tc_publicada": "24.6(1) inferior / 24.1(1) superior"},
        {"metodo": "Kouvel-Fisher", "beta": "0.257", "beta_barra": "0.005",
         "gamma": "0.864", "gamma_barra": "0.001",
         "Tc_publicada": "24.5(2) inferior / 24.0(1) superior"},
        {"metodo": "Ajuste logaritmico", "beta": "0.249", "beta_barra": "0.002",
         "gamma": "0.855", "gamma_barra": "0.003", "Tc_publicada": "24"},
    ]
    foc = {}
    for wname, hmin in WINDOWS:
        res = fit_map_iterativo(isos_hc, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin,
                                H_max_Oe=H_MAX, tc_mode="fijo_impreso", tc_fixed=tc)
        foc[wname] = {"beta": float(res["beta"]), "gamma": float(res["gamma"])}
    return {
        "fuente": "Ul Ain et al., Scientific Reports 15, 41292 (2025), Tabla 1 p. 7",
        "doi": "10.1038/s41598-025-25086-1",
        "pmc": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12638982/",
        "tabla_1_publicada": tabla_1_publicada,
        "reanalisis_focal": foc,
        "gamma_amplia_vs_KF_proximidad": float(foc["20-40"]["gamma"]),
        "nota": ("La proximidad entre el gamma focal de la ventana amplia y el "
                 "gamma de Kouvel-Fisher publicado no establece reproduccion del "
                 "mismo procedimiento."),
    }
