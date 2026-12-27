# -*- coding: utf-8 -*-
"""V0.19 — Oleada 2B: campaña completa de controles emparejados (P0, P0b, P1, E1, E2).

Materializa la campaña de `direccion.md` §3.2–§3.5:

- **Exactos** P0 (verdad V-A) y P0b (verdad V-B) sin ruido, con verificación de
  recuperación dentro de la tolerancia histórica 5e-4 y del residuo del punto
  fijo, más el global restringido a los 13 bloques térmicos (§3.2).
- **P1**: 128 réplicas de AN V-A más ruido independiente de escala empírica.
- **E1/E2**: 256 pares emparejados sobre la magnetización observada, con
  innovaciones normales compartidas; E1 independiente y E2 AR(1) con ρ=0.5.

En cada réplica y ventana se comparan el MAP con soporte congelado exacto y el
ajuste global AN (Tc=24, ponderación por punto) sobre **exactamente las mismas
observaciones** (identidad verificada por igualdad exacta de T, H_int, M, w).

El soporte exacto y la admisibilidad histórica (D-v2.7) se **recalculan**
explícitamente desde el resultado del MAP de cada réplica, sin confiar en
banderas prealmacenadas (§3.5).

Se conserva la trazabilidad de intentos (MAP auxiliares y globales por inicio),
las causas de fallo, los denominadores válidos conjuntos, los descriptivos
(media, desviación, mediana, cuantiles 0.05/0.95), los errores Monte Carlo
(s/√n para medias; √(p(1−p)/n) para frecuencias) y los extremos de frecuencia
contando los fallos como eventos y como no-eventos. No se sustituyen réplicas
fallidas por semillas nuevas. No se vuelcan arrays ni variables de tiempo.

Ninguna cifra se escribe a mano: todo procede de las funciones deterministas de
`_pareados`, `_perfiles`, `_influencia`, `_map` y `_comparacion_tc`.
"""
from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy

from . import _isotermas as IV
from . import _pareados as PA
from . import _perfiles as P
from . import _comparacion_tc as CTC
from . import _bloques as B
from ._comun import OUTPUT_DIR, sha256
from ._map import BETA_RANGE, GAMMA_RANGE, evaluate_admissibility, fit_map_iterativo
from ._influencia import (
    TC_FOCAL,
    T_MIN,
    T_MAX,
    H_MAX,
    WINDOWS,
    focal_members_bloques,
    fit_map_frozen_exact,
)

CAND = OUTPUT_DIR
DATOS_PAREADOS = CAND / "datos" / "pareados"
DATOS_PAREADOS_ACOTADO = CAND / "datos" / "pareados_acotado"

# ---------------------------------------------------------------------------
# Configuración prescrita (§3.2–§3.4)
# ---------------------------------------------------------------------------

TOL_RECUPERACION = PA.TOL_RECUPERACION  # 5e-4 (criterio histórico de recuperación)
TOL_FP = 1e-4                            # residuo del punto fijo (MAP)
TOL_SIGNO = 1e-12                        # umbral de "cero" para el signo
TOL_AMBIGUO = 1e-3                       # separación material entre mínimos

GENERADOR_DESC = PA.GENERADOR_DESC


# ---------------------------------------------------------------------------
# Utilidades de trazabilidad (§3.4)
# ---------------------------------------------------------------------------

def _hash_innovaciones_p1(isos_hc: Sequence[Dict[str, Any]], r: int) -> str:
    """SHA-256 de las innovaciones normales de P1 (réplica ``r``).

    Replica exactamente la secuencia de extracciones de
    `_pareados._an_sobre_grilla`: el generador PCG64 con clave
    ``[20261214, 14, 1, r]`` extrae, por isoterma en orden de ``bloque``
    ascendente, un vector normal de tamaño ``len(H_Oe)``. El hash se calcula
    sobre esos vectores en el mismo orden.
    """
    rng = PA.generador_pcg64(PA.CLAVE_P1 + [int(r)])
    zs: List[np.ndarray] = []
    for iso in sorted(isos_hc, key=lambda d: d.get("bloque", 0)):
        zs.append(rng.normal(0.0, 1.0, size=len(iso["H_Oe"])))
    return PA._hash_innovaciones(zs)


def _dif(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """``b − a`` si ambos son finitos; ``None`` en caso contrario."""
    if a is None or b is None:
        return None
    return float(b - a)


def _disc(x: Optional[float], y: Optional[float]) -> Optional[float]:
    """Indicador de discrepancia de signo entre dos valores (1.0/0.0/None)."""
    if x is None or y is None:
        return None
    if abs(x) < TOL_SIGNO or abs(y) < TOL_SIGNO:
        return 0.0
    return 1.0 if (x > 0.0) != (y > 0.0) else 0.0


# ---------------------------------------------------------------------------
# Clasificación del MAP: soporte exacto y admisibilidad recalculados (§3.5)
# ---------------------------------------------------------------------------

def _clasificar_map(mapa: Dict[str, Any], lower_b: Sequence[Any],
                    upper_b: Sequence[Any]) -> Dict[str, Any]:
    """Reclasifica un resultado de `fit_map_frozen_exact`.

    Se **recalculan** aquí, explícitamente y sin reutilizar banderas previas:

    - convergencia matemática (``converged`` + β, γ finitos);
    - soporte exacto, comparando los bloques obtenidos con los esperados;
    - admisibilidad histórica D-v2.7 (`evaluate_admissibility`), con el motivo
      adicional ``soporte_no_exacto`` cuando la identidad congelada se incumple.

    Además se clasifican las causas de fallo de §3.5 a partir del resultado.
    """
    beta = mapa.get("beta")
    gamma = mapa.get("gamma")
    beta_f = float(beta) if isinstance(beta, (int, float)) and math.isfinite(float(beta)) else None
    gamma_f = float(gamma) if isinstance(gamma, (int, float)) and math.isfinite(float(gamma)) else None
    converged = bool(mapa.get("converged", False)) and beta_f is not None and gamma_f is not None

    obtenido_b = sorted(mapa.get("bloques_below_members", []))
    obtenido_a = sorted(mapa.get("bloques_above_members", []))
    esperado_b = sorted(lower_b)
    esperado_a = sorted(upper_b)
    soporte_exacto = bool(obtenido_b == esperado_b and obtenido_a == esperado_a)

    # Admisibilidad histórica D-v2.7 SEPARADA del soporte exacto (validacion_2.md
    # §1): el criterio histórico se reaplica solo (121/128 admisibles en ambas
    # ventanas para P1); su intersección con el soporte exacto produce la
    # admisibilidad combinada (84/128). Ambos indicadores se conservan.
    adm_hist, motivos_hist = evaluate_admissibility(mapa)
    admisible_historica = bool(adm_hist)
    if not soporte_exacto:
        adm = False
        motivos = list(motivos_hist) + ["soporte_no_exacto"]
    else:
        adm = bool(adm_hist)
        motivos = list(motivos_hist)

    residual_fp = mapa.get("residual_fp")
    n_below = int(mapa.get("n_below", 0))
    n_above = int(mapa.get("n_above", 0))

    motivos_ext: List[str] = []
    if not converged:
        motivos_ext.append("no_convergencia")
    motivos_ext.extend(motivos)
    if residual_fp is not None and math.isfinite(float(residual_fp)) and float(residual_fp) > TOL_FP:
        motivos_ext.append("residuo_punto_fijo_excesivo")
    if n_below < 3 or n_above < 3:
        if "rama_insuficiente" not in motivos_ext:
            motivos_ext.append("rama_insuficiente")
    limite = False
    if beta_f is not None:
        if abs(beta_f - BETA_RANGE[0]) <= 1e-9 * max(1.0, abs(BETA_RANGE[0])) \
                or abs(beta_f - BETA_RANGE[1]) <= 1e-9 * max(1.0, abs(BETA_RANGE[1])):
            limite = True
    if gamma_f is not None:
        if abs(gamma_f - GAMMA_RANGE[0]) <= 1e-9 * max(1.0, abs(GAMMA_RANGE[0])) \
                or abs(gamma_f - GAMMA_RANGE[1]) <= 1e-9 * max(1.0, abs(GAMMA_RANGE[1])):
            limite = True
    if limite:
        motivos_ext.append("limite_activo")

    r2_map = mapa.get("r2_map_mediana")
    r2_ms = mapa.get("r2_ms")
    r2_chi = mapa.get("r2_chi")
    # Un resultado no convergente no es una estimación válida: β/γ se reportan
    # como None; el último valor iterado se conserva en ``beta_crudo``/``gamma_crudo``
    # únicamente como trazabilidad del intento fallido (no participa en contrastes).
    beta_out = beta_f if converged else None
    gamma_out = gamma_f if converged else None
    beta_crudo = beta_f if not converged else None
    gamma_crudo = gamma_f if not converged else None
    return {
        "beta": beta_out,
        "gamma": gamma_out,
        "beta_crudo": beta_crudo,
        "gamma_crudo": gamma_crudo,
        "converged": converged,
        "soporte_exacto": soporte_exacto,
        "admisible": bool(adm),
        "admisible_historica": admisible_historica,
        "motivos": motivos_ext,
        "residual_fp": (float(residual_fp)
                        if residual_fp is not None and math.isfinite(float(residual_fp)) else None),
        "n_below": n_below,
        "n_above": n_above,
        "bloques_obtenidos_below": sorted(obtenido_b),
        "bloques_obtenidos_above": sorted(obtenido_a),
        "bloques_faltantes_below": [b for b in esperado_b if b not in obtenido_b],
        "bloques_faltantes_above": [b for b in esperado_a if b not in obtenido_a],
        "r2_map_mediana": (float(r2_map) if isinstance(r2_map, (int, float)) and math.isfinite(float(r2_map)) else None),
        "r2_ms": (float(r2_ms) if isinstance(r2_ms, (int, float)) and math.isfinite(float(r2_ms)) else None),
        "r2_chi": (float(r2_chi) if isinstance(r2_chi, (int, float)) and math.isfinite(float(r2_chi)) else None),
        "metodo": mapa.get("metodo"),
        "n_intentos_auxiliares": int(mapa.get("n_intentos_auxiliares", 0)),
        "n_intentos_fallidos": int(mapa.get("n_intentos_fallidos", 0)),
        "intentos_auxiliares": list(mapa.get("intentos_auxiliares", [])),
        "intentos_fallidos": list(mapa.get("intentos_fallidos", [])),
    }


# ---------------------------------------------------------------------------
# Ajuste global con registro íntegro de intentos (reusa _comparacion_tc)
# ---------------------------------------------------------------------------

def _resumen_global(best: Optional[Dict[str, Any]], atts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Resumen del global AN a partir de `_comparacion_tc._ajuste_con_registro`."""
    if best is None:
        return {
            "beta": None, "gamma": None, "a": None, "b": None, "rss": None,
            "converged": False, "nfev": None, "optimality": None,
            "limites_activos": [], "n_intentos": len(atts),
            "n_fallos_intento": len(atts), "minimo_ambiguo": False,
            "excepcion_alguna": any(a.get("excepcion") for a in atts),
        }
    sel = None
    for a in atts:
        if a.get("converged") and a.get("rss") == best["rss"]:
            sel = a
            break
    convs = [a for a in atts if a.get("converged")]
    ambiguo = False
    if len(convs) >= 2:
        bs = [float(a["beta"]) for a in convs]
        gs = [float(a["gamma"]) for a in convs]
        if max(bs) - min(bs) > TOL_AMBIGUO or max(gs) - min(gs) > TOL_AMBIGUO:
            ambiguo = True
    return {
        "beta": float(best["beta"]), "gamma": float(best["gamma"]),
        "a": float(best["a"]), "b": float(best["b"]),
        "rss": float(best["rss"]), "converged": True,
        "nfev": int(sel["nfev"]) if sel is not None else None,
        "optimality": float(sel["optimality"]) if sel is not None else None,
        "limites_activos": list(sel["limites_activos"]) if sel is not None else [],
        "n_intentos": len(atts),
        "n_fallos_intento": sum(1 for a in atts if not a.get("converged")),
        "minimo_ambiguo": ambiguo,
        "excepcion_alguna": any(a.get("excepcion") for a in atts),
    }


def _aplicar(isos: Sequence[Dict[str, Any]], lower_b: Sequence[Any],
             upper_b: Sequence[Any], hmin: float) -> Dict[str, Any]:
    """Aplica MAP congelado exacto y global AN (Tc=24) a una ventana.

    Devuelve la estructura compartida de observaciones (con hash de
    identificadores y comprobación T/H/M/w), la clasificación del MAP, el
    resumen del global y el registro de intentos del global.
    """
    obs = PA.observaciones_compartidas(isos, hmin)
    mapa = fit_map_frozen_exact(obs["isos"], lower_b, upper_b, tc=TC_FOCAL,
                                T_min=T_MIN, T_max=T_MAX, H_min=hmin, H_max=H_MAX)
    clasif = _clasificar_map(mapa, lower_b, upper_b)
    inits = CTC._inits_fijos(obs["ds"])
    best, atts = CTC._ajuste_con_registro(obs["ds"], "Tc", TC_FOCAL, inits,
                                          tol=P.TOL_HISTORICO)
    g = _resumen_global(best, atts)
    return {"obs": obs, "map": clasif, "global": g, "global_atts": atts}


def _errores(d: Dict[str, Any], bt: float, gt: float) -> None:
    """Añade error firmado, absoluto y cuadrático respecto de la verdad (P1)."""
    b = d.get("beta")
    g = d.get("gamma")
    d["err_beta"] = (b - bt) if b is not None else None
    d["err_gamma"] = (g - gt) if g is not None else None
    d["err_beta_abs"] = abs(b - bt) if b is not None else None
    d["err_gamma_abs"] = abs(g - gt) if g is not None else None
    d["err_beta_cuad"] = (b - bt) ** 2 if b is not None else None
    d["err_gamma_cuad"] = (g - gt) ** 2 if g is not None else None


# ---------------------------------------------------------------------------
# Controles exactos P0/P0b (§3.2)
# ---------------------------------------------------------------------------

def _fila_exacto(control: str, metodo: str, ventana: str, beta: Optional[float],
                 gamma: Optional[float], bt: float, gt: float,
                 residual_fp: Optional[float], soporte_exacto: Optional[bool],
                 admisible: Optional[bool], motivos: Sequence[str],
                 n_below: Optional[int], n_above: Optional[int],
                 r2_map: Optional[float], r2_ms: Optional[float],
                 r2_chi: Optional[float], rss: Optional[float]) -> Dict[str, Any]:
    err_b = (beta - bt) if beta is not None else None
    err_g = (gamma - gt) if gamma is not None else None
    cumple = bool(err_b is not None and err_g is not None
                  and abs(err_b) <= TOL_RECUPERACION and abs(err_g) <= TOL_RECUPERACION)
    return {"control": control, "metodo": metodo, "ventana": ventana,
            "beta": beta, "gamma": gamma, "err_beta": err_b, "err_gamma": err_g,
            "cumple": cumple, "residual_fp": residual_fp,
            "soporte_exacto": soporte_exacto, "admisible": admisible,
            "motivos": list(motivos), "n_below": n_below, "n_above": n_above,
            "r2_map_mediana": r2_map, "r2_ms": r2_ms, "r2_chi": r2_chi, "rss": rss}


def _exacto(isos_hc: Sequence[Dict[str, Any]], lower_b: Sequence[Any],
            upper_b: Sequence[Any], verdad: str, control: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Ejecuta un control exacto y devuelve sus filas y si cumple globalmente."""
    meta = PA.realizar_exacta(isos_hc, verdad)
    bt, gt = float(meta["beta_true"]), float(meta["gamma_true"])
    rows: List[Dict[str, Any]] = []
    for wname, hmin in WINDOWS:
        ap = _aplicar(meta["isos"], lower_b, upper_b, hmin)
        g13 = PA._global_13_bloques(meta["isos"], lower_b, upper_b, hmin)
        c = ap["map"]
        rows.append(_fila_exacto(control, "map", wname, c["beta"], c["gamma"], bt, gt,
                                 c["residual_fp"], c["soporte_exacto"], c["admisible"],
                                 c["motivos"], c["n_below"], c["n_above"],
                                 c["r2_map_mediana"], c["r2_ms"], c["r2_chi"], None))
        g = ap["global"]
        rows.append(_fila_exacto(control, "global", wname, g["beta"], g["gamma"], bt, gt,
                                 None, None, None, [], None, None, None, None, None, g["rss"]))
        if g13 is not None:
            rows.append(_fila_exacto(
                control, "global_13", wname,
                float(g13["theta"][P.IDX_BETA]), float(g13["theta"][P.IDX_GAMMA]),
                bt, gt, None, None, None, [], None, None, None, None, None, g13["rss"]))
        else:
            rows.append(_fila_exacto(control, "global_13", wname, None, None, bt, gt,
                                     None, None, None, ["no_convergio_13"], None, None,
                                     None, None, None, None))
    cumple_global = bool(all(r["cumple"] for r in rows))
    return rows, cumple_global


# ---------------------------------------------------------------------------
# Registro por réplica y acumulación de intentos
# ---------------------------------------------------------------------------

def _acumular_intentos(acum_map: List[Dict[str, Any]], acum_global: List[Dict[str, Any]],
                       escenario: str, r: int, aplic: Dict[str, Any]) -> None:
    """Aplana los intentos (MAP auxiliares y globales por inicio) de una réplica."""
    for wn, _ in WINDOWS:
        for a in aplic[wn]["map"]["intentos_auxiliares"]:
            acum_map.append({"escenario": escenario, "r": r, "ventana": wn,
                             "tipo": a.get("tipo"),
                             "inicio_punto": a.get("inicio_punto"),
                             "convergio": a.get("convergio"),
                             "motivo": a.get("motivo")})
        for a in aplic[wn]["global_atts"]:
            acum_global.append({"escenario": escenario, "r": r, "ventana": wn,
                                "indice": a.get("indice"), "beta0": a.get("beta0"),
                                "gamma0": a.get("gamma0"), "a0": a.get("a0"),
                                "b0": a.get("b0"), "Tc0": a.get("Tc0"),
                                "success_opt": a.get("success_opt"),
                                "nfev": a.get("nfev"), "optimality": a.get("optimality"),
                                "finito": a.get("finito"),
                                "limites_activos": a.get("limites_activos"),
                                "excepcion": a.get("excepcion"),
                                "converged": a.get("converged"), "rss": a.get("rss")})


# ---------------------------------------------------------------------------
# Descriptivos y errores Monte Carlo (§3.5)
# ---------------------------------------------------------------------------

def _desc(vals: Sequence[Optional[float]], n_intento: int) -> Dict[str, Any]:
    """Descriptivos (media, desv., mediana, q05/q95, min/max) y error MC s/√n."""
    xs = np.array([float(v) for v in vals if v is not None and math.isfinite(float(v))],
                  dtype=np.float64)
    n_valido = int(xs.size)
    r: Dict[str, Any] = {"n_intento": int(n_intento), "n_valido": n_valido,
                         "n_fallos": int(n_intento) - n_valido}
    if n_valido == 0:
        r.update({"media": None, "desv": None, "mediana": None, "q05": None,
                  "q95": None, "min": None, "max": None, "error_mc": None})
        return r
    desv = float(np.std(xs, ddof=1)) if n_valido > 1 else 0.0
    r.update({
        "media": float(np.mean(xs)),
        "desv": desv,
        "mediana": float(np.median(xs)),
        "q05": float(np.quantile(xs, 0.05)),
        "q95": float(np.quantile(xs, 0.95)),
        "min": float(np.min(xs)),
        "max": float(np.max(xs)),
        "error_mc": float(desv / math.sqrt(n_valido)) if n_valido > 1 else None,
    })
    return r


def _freq_pos(vals: Sequence[Optional[float]], n_intento: int) -> Dict[str, Any]:
    """Frecuencia de valores positivos (con extremos contando fallos).

    ``freq_pos`` es la frecuencia entre válidos; ``freq_pos_min``/``freq_pos_max``
    son los extremos sobre el total contando los fallos como no-eventos y como
    eventos, respectivamente (dirección §3.5).
    """
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n_valido = len(xs)
    n_total = int(n_intento)
    n_fallos = n_total - n_valido
    n_pos = sum(1 for v in xs if v > TOL_SIGNO)
    n_neg = sum(1 for v in xs if v < -TOL_SIGNO)
    n_zero = n_valido - n_pos - n_neg
    p = (n_pos / n_valido) if n_valido else None
    return {
        "n_valido": n_valido, "n_total": n_total, "n_fallos": n_fallos,
        "n_pos": n_pos, "n_neg": n_neg, "n_zero": n_zero,
        "freq_pos": p,
        "freq_pos_min": (n_pos / n_total) if n_total else None,
        "freq_pos_max": ((n_pos + n_fallos) / n_total) if n_total else None,
        "error_mc_binomial": (math.sqrt(p * (1.0 - p) / n_valido)
                              if p is not None and n_valido else None),
    }


def _fallos_map(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Conteo de fallos del MAP por causa (§3.5), sobre celdas réplica×ventana."""
    n_celdas = 0
    n_no_convergentes = 0
    n_no_admisibles = 0
    n_no_soporte_exacto = 0
    motivos: Dict[str, int] = {}
    for rec in recs:
        for wn in ("20-40", "30-40"):
            c = rec["map"][wn]
            n_celdas += 1
            if not c["converged"]:
                n_no_convergentes += 1
            if not c["admisible"]:
                n_no_admisibles += 1
            if not c["soporte_exacto"]:
                n_no_soporte_exacto += 1
            for m in c["motivos"]:
                motivos[m] = motivos.get(m, 0) + 1
    return {"n_celdas": n_celdas, "n_no_convergentes": n_no_convergentes,
            "n_no_admisibles": n_no_admisibles,
            "n_no_soporte_exacto": n_no_soporte_exacto,
            "motivos": dict(sorted(motivos.items()))}


def _fallos_global(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Conteo de fallos del global por causa (§3.5)."""
    n_celdas = 0
    n_no_convergentes = 0
    n_ambiguos = 0
    n_limite = 0
    n_excepcion = 0
    for rec in recs:
        for wn in ("20-40", "30-40"):
            g = rec["global"][wn]
            n_celdas += 1
            if not g["converged"]:
                n_no_convergentes += 1
            if g["minimo_ambiguo"]:
                n_ambiguos += 1
            if g["limites_activos"]:
                n_limite += 1
            if g["excepcion_alguna"]:
                n_excepcion += 1
    return {"n_celdas": n_celdas, "n_no_convergentes": n_no_convergentes,
            "n_minimos_ambiguos": n_ambiguos, "n_limite_activo": n_limite,
            "n_excepcion": n_excepcion}


def _resumir_escenario(name: str, recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Resumen §3.5 de un escenario a partir de los registros por réplica."""
    n = len(recs)
    out: Dict[str, Any] = {"escenario": name, "n_replicas": n}
    for met in ("map", "global"):
        for wn in ("20-40", "30-40"):
            key = f"{met}_{wn}"
            out[f"{key}_beta"] = _desc([rec[met][wn]["beta"] for rec in recs], n)
            out[f"{key}_gamma"] = _desc([rec[met][wn]["gamma"] for rec in recs], n)
            out[f"{key}_n_convergentes"] = sum(1 for rec in recs if rec[met][wn]["converged"])
            if met == "map":
                out[f"{key}_n_admisibles"] = sum(1 for rec in recs if rec[met][wn]["admisible"])
                out[f"{key}_n_admisibles_historica"] = sum(
                    1 for rec in recs if rec[met][wn]["admisible_historica"])
                out[f"{key}_n_soporte_exacto"] = sum(1 for rec in recs if rec[met][wn]["soporte_exacto"])
    for met in ("map", "global"):
        out[f"D_beta_{met}"] = _desc([rec[f"D_beta_{met}"] for rec in recs], n)
        out[f"D_gamma_{met}"] = _desc([rec[f"D_gamma_{met}"] for rec in recs], n)
    out["contraste_D_beta"] = _desc([rec["contraste_D_beta"] for rec in recs], n)
    out["contraste_D_gamma"] = _desc([rec["contraste_D_gamma"] for rec in recs], n)
    for k in ("D_beta_map", "D_gamma_map", "D_beta_global", "D_gamma_global",
              "contraste_D_beta", "contraste_D_gamma",
              "disc_signo_beta", "disc_signo_gamma"):
        out[f"freq_{k}"] = _freq_pos([rec[k] for rec in recs], n)
    out["n_contrastes_disponibles"] = sum(1 for rec in recs if rec["disponible"])
    out["n_principal"] = sum(1 for rec in recs if rec["disponible"])
    out["n_convergentes"] = sum(1 for rec in recs if rec["convergente"])
    out["n_soporte_exacto_ambos"] = sum(1 for rec in recs if rec["soporte_exacto_ambos"])
    out["n_admisibles"] = sum(1 for rec in recs if rec["disponible_admisible"])
    out["n_admisibles_historica"] = sum(1 for rec in recs if rec["disponible_admisible_historica"])
    out["n_perdida_soporte"] = sum(1 for rec in recs if rec["perdida_soporte"])
    out["poblaciones"] = _resumir_poblaciones(recs)
    out["fallos_map"] = _fallos_map(recs)
    out["fallos_global"] = _fallos_global(recs)
    if name == "P1":
        # Errores marginales por método y ventana (trazabilidad), más los errores
        # y RMSE sobre los índices COMUNES (réplicas ``disponible``), que es la
        # métrica comparativa correcta (validacion_2.md §1).
        errores: Dict[str, Any] = {}
        for met in ("map", "global"):
            for wn in ("20-40", "30-40"):
                for campo in ("err_beta", "err_gamma", "err_beta_abs", "err_gamma_abs",
                              "err_beta_cuad", "err_gamma_cuad"):
                    errores[f"{met}_{wn}_{campo}"] = _desc([rec[met][wn][campo] for rec in recs], n)
        for met in ("map", "global"):
            for wn in ("20-40", "30-40"):
                for p in ("beta", "gamma"):
                    d = errores[f"{met}_{wn}_err_{p}_cuad"]
                    errores[f"{met}_{wn}_rmse_{p}"] = (math.sqrt(d["media"])
                                                       if d["media"] is not None else None)
        out["errores"] = errores
        out["errores_comunes"] = _errores_comunes(recs, n)
    return out


def _errores_comunes(recs: Sequence[Dict[str, Any]], n_intento: int) -> Dict[str, Any]:
    """Errores (firmado/abs/cuad) y RMSE sobre los índices COMUNES de P1.

    Los índices comunes son las réplicas ``disponible`` (convergencia + soporte
    exacto, 86/128 en P1): para ellas ambos métodos tienen β/γ válidos en ambas
    ventanas. El RMSE se calcula sobre esos índices compartidos, no sobre las
    poblaciones marginales por ventana (que mezclan réplicas con y sin soporte
    exacto y dan un RMSE materialmente distinto; validacion_2.md §1).
    """
    comunes = [r for r in recs if r["disponible"]]
    out: Dict[str, Any] = {"n_comunes": int(len(comunes)),
                           "poblacion": "principal_soporte_exacto",
                           "n_intento": int(n_intento)}
    for met in ("map", "global"):
        for wn in ("20-40", "30-40"):
            for campo in ("err_beta", "err_gamma", "err_beta_abs", "err_gamma_abs",
                          "err_beta_cuad", "err_gamma_cuad"):
                out[f"{met}_{wn}_{campo}"] = _desc(
                    [rec[met][wn][campo] for rec in comunes], n_intento)
    for met in ("map", "global"):
        for wn in ("20-40", "30-40"):
            for p in ("beta", "gamma"):
                d = out[f"{met}_{wn}_err_{p}_cuad"]
                out[f"{met}_{wn}_rmse_{p}"] = (math.sqrt(d["media"])
                                               if d["media"] is not None else None)
    return out


# ---------------------------------------------------------------------------
# Reconstrucción de P1 desde los CSV individuales de ambos métodos
# (validacion_2.md §1): independiente de contrastes.csv y de resumen.json.
# ---------------------------------------------------------------------------

def _parse_f(s: Any) -> Optional[float]:
    """Convierte un valor de CSV a float finito; ``None`` si vacío/inválido."""
    if s in (None, ""):
        return None
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _parse_b(s: Any) -> bool:
    return s in ("True", "true", "1", 1, True)


def _media_err_mc(vals: Sequence[float]) -> Dict[str, Any]:
    """Media y error Monte Carlo s/√n sobre una secuencia de valores finitos."""
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n = len(xs)
    if n == 0:
        return {"n": 0, "media": None, "error_mc": None}
    media = float(np.mean(xs))
    if n > 1:
        desv = float(np.std(xs, ddof=1))
        err_mc = float(desv / math.sqrt(n))
    else:
        err_mc = None
    return {"n": n, "media": media, "error_mc": err_mc}


def reconstruir_p1_desde_filas(map_rows: Sequence[Dict[str, Any]],
                               global_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Reconstruye contrastes y métricas de P1 desde los CSV individuales.

    ``map_rows`` y ``global_rows`` son listas de dicts leídas de
    `p1_replicas_map.csv` y `p1_replicas_global.csv` (campos de ``CAMPO_MAP`` y
    ``CAMPO_GLOBAL``). La reconstrucción es **independiente** de `contrastes.csv`
    y de `resumen.json` (validacion_2.md §1): recompone, por réplica, las
    diferencias D = β/γ(30-40) − β/γ(20-40) de cada método, el contraste
    D_global − D_map, las poblaciones (convergencia, soporte exacto,
    admisibilidad histórica D-v2.7) y las métricas (media, error MC s/√n, RMSE
    sobre índices comunes).

    Comprueba además **claves únicas** ``(r, ventana)`` en cada CSV y
    **correspondencia de semillas** (``hash_innovaciones`` idéntico entre el
    MAP y el global de cada celda réplica×ventana). Cualquier mutación de un CSV
    individual (un β/γ, una bandera, un hash o un error cuadrático) altera la
    reconstrucción y debe ser detectada por la verificación.

    Devuelve:
        ``claves_unicas`` (bool), ``semillas_corresponden`` (bool),
        ``n_replicas``, ``n_convergentes``, ``n_admisible_historica``,
        ``n_principal``, ``n_admisible_soporte``, ``n_perdida_soporte``,
        ``medias`` (dict población -> {contraste_D_gamma, contraste_D_beta}),
        ``rmse_comunes`` (dict método -> ventana -> {beta, gamma}).
    """
    def _idx(rows: Sequence[Dict[str, Any]]) -> Tuple[bool, Dict[Tuple[str, str], Dict[str, Any]]]:
        idx: Dict[Tuple[str, str], Dict[str, Any]] = {}
        unicas = True
        for row in rows:
            key = (str(row.get("r", "")), str(row.get("ventana", "")))
            if key in idx:
                unicas = False
            idx[key] = row
        return unicas, idx

    unicas_m, idx_m = _idx(map_rows)
    unicas_g, idx_g = _idx(global_rows)
    claves_unicas = bool(unicas_m and unicas_g and set(idx_m) == set(idx_g))

    rs = sorted({str(row.get("r", "")) for row in map_rows}, key=lambda s: int(s) if s.isdigit() else s)
    semillas_corresponden = True
    for r in rs:
        for wn in ("20-40", "30-40"):
            m = idx_m.get((r, wn))
            g = idx_g.get((r, wn))
            if m is None or g is None:
                semillas_corresponden = False
                continue
            if m.get("hash_innovaciones") != g.get("hash_innovaciones"):
                semillas_corresponden = False

    n_convergentes = 0
    n_adm_hist = 0
    n_principal = 0
    n_adm_soporte = 0
    n_perdida = 0
    por_pob: Dict[str, List[Dict[str, Optional[float]]]] = {
        "convergentes": [], "admisible_historica": [],
        "principal_soporte_exacto": [], "admisible_historica_soporte_exacto": [],
        "perdida_soporte": [],
    }
    comunes: List[str] = []

    for r in rs:
        m20 = idx_m.get((r, "20-40"))
        m30 = idx_m.get((r, "30-40"))
        g20 = idx_g.get((r, "20-40"))
        g30 = idx_g.get((r, "30-40"))
        if m20 is None or m30 is None or g20 is None or g30 is None:
            continue

        dg_map = _dif(_parse_f(m20.get("gamma")), _parse_f(m30.get("gamma")))
        db_map = _dif(_parse_f(m20.get("beta")), _parse_f(m30.get("beta")))
        dg_glob = _dif(_parse_f(g20.get("gamma")), _parse_f(g30.get("gamma")))
        db_glob = _dif(_parse_f(g20.get("beta")), _parse_f(g30.get("beta")))
        cg = _dif(dg_glob, dg_map)
        cb = _dif(db_glob, db_map)

        convergente = bool(_parse_b(m20.get("converged")) and _parse_b(m30.get("converged"))
                           and _parse_b(g20.get("converged")) and _parse_b(g30.get("converged")))
        sop_exacto = bool(_parse_b(m20.get("soporte_exacto")) and _parse_b(m30.get("soporte_exacto")))
        adm_hist = bool(_parse_b(m20.get("admisible_historica")) and _parse_b(m30.get("admisible_historica")))
        admisible = bool(_parse_b(m20.get("admisible")) and _parse_b(m30.get("admisible")))
        disponible = convergente and sop_exacto
        disponible_adm = convergente and admisible
        disponible_adm_hist = convergente and adm_hist
        perdida = convergente and not sop_exacto

        if convergente:
            n_convergentes += 1
            por_pob["convergentes"].append({"contraste_D_gamma": cg, "contraste_D_beta": cb})
        if disponible_adm_hist:
            n_adm_hist += 1
            por_pob["admisible_historica"].append({"contraste_D_gamma": cg, "contraste_D_beta": cb})
        if disponible:
            n_principal += 1
            comunes.append(r)
            por_pob["principal_soporte_exacto"].append({"contraste_D_gamma": cg, "contraste_D_beta": cb})
        if disponible_adm:
            n_adm_soporte += 1
            por_pob["admisible_historica_soporte_exacto"].append({"contraste_D_gamma": cg, "contraste_D_beta": cb})
        if perdida:
            n_perdida += 1
            por_pob["perdida_soporte"].append({"contraste_D_gamma": cg, "contraste_D_beta": cb})

    medias: Dict[str, Any] = {}
    for nombre, lst in por_pob.items():
        medias[nombre] = {
            "contraste_D_gamma": _media_err_mc([d["contraste_D_gamma"] for d in lst]),
            "contraste_D_beta": _media_err_mc([d["contraste_D_beta"] for d in lst]),
        }

    rmse_comunes: Dict[str, Any] = {}
    for met, idx in (("map", idx_m), ("global", idx_g)):
        rmse_comunes[met] = {}
        for wn in ("20-40", "30-40"):
            cuad_g = []
            cuad_b = []
            for r in comunes:
                row = idx.get((r, wn))
                if row is None:
                    continue
                eg = _parse_f(row.get("err_gamma_cuad"))
                eb = _parse_f(row.get("err_beta_cuad"))
                if eg is not None:
                    cuad_g.append(eg)
                if eb is not None:
                    cuad_b.append(eb)
            rmse_comunes[met][wn] = {
                "beta": float(math.sqrt(np.mean(cuad_b))) if cuad_b else None,
                "gamma": float(math.sqrt(np.mean(cuad_g))) if cuad_g else None,
            }

    return {
        "claves_unicas": claves_unicas,
        "semillas_corresponden": semillas_corresponden,
        "n_replicas": len(rs),
        "n_convergentes": n_convergentes,
        "n_admisible_historica": n_adm_hist,
        "n_principal": n_principal,
        "n_admisible_soporte": n_adm_soporte,
        "n_perdida_soporte": n_perdida,
        "medias": medias,
        "rmse_comunes": rmse_comunes,
    }


def _resumir_poblaciones(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Descriptivos y frecuencias de las poblaciones separadas (validacion_1.md §1
    y validacion_2.md §1).

    Sobre denominador conjunto ``n_total`` distingue:

    - ``convergentes``: convergencia en ambos métodos y ventanas (127/128 en P1);
    - ``admisible_historica``: admisibilidad histórica D-v2.7 sola, en ambas
      ventanas, sin exigir soporte exacto (121/128 en P1);
    - ``principal_soporte_exacto``: convergencia + soporte exacto (86/128);
    - ``admisible_historica_soporte_exacto``: intersección de admisibilidad
      histórica y soporte exacto (84/128);
    - ``perdida_soporte``: convergente con pérdida de soporte (41/128).

    Los descriptivos (media, desviación, mediana, cuantiles, error MC) y las
    frecuencias (con extremos contando fallos como eventos/no-eventos) se
    recalculan sobre los **mismos índices comunes** de cada subpoblación.
    """
    n_total = len(recs)
    campos = ("D_beta_map", "D_gamma_map", "D_beta_global", "D_gamma_global",
              "contraste_D_beta", "contraste_D_gamma")
    pred = {
        "convergentes": lambda r: bool(r["convergente"]),
        "admisible_historica": lambda r: bool(r["disponible_admisible_historica"]),
        "principal_soporte_exacto": lambda r: bool(r["disponible"]),
        "admisible_historica_soporte_exacto": lambda r: bool(r["disponible_admisible"]),
        "perdida_soporte": lambda r: bool(r["perdida_soporte"]),
    }
    out: Dict[str, Any] = {}
    for nombre, p in pred.items():
        sub = [r for r in recs if p(r)]
        bloque: Dict[str, Any] = {"n": int(len(sub)), "denominador": int(n_total)}
        for c in campos:
            bloque[c] = _desc([r[c] for r in sub], n_total)
        for c in ("contraste_D_beta", "contraste_D_gamma",
                  "D_beta_map", "D_gamma_map"):
            bloque[f"freq_{c}"] = _freq_pos([r[c] for r in sub], n_total)
        out[nombre] = bloque
    return out


# ---------------------------------------------------------------------------
# Materialización determinista (CSV + JSON + resumen legible)
# ---------------------------------------------------------------------------

def _celda(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float) and not math.isfinite(v):
        return ""
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, ensure_ascii=False)
    return v


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _celda(r.get(k)) for k in fieldnames})


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, bool):
            return bool(o)
        if isinstance(o, (float, np.floating)):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, (int, np.integer)):
            return int(o)
        if isinstance(o, str):
            return o
        return str(o)

    with path.open("w", encoding="utf-8") as f:
        json.dump(clean(obj), f, ensure_ascii=False, indent=2)


CAMPO_MAP = ["escenario", "r", "ventana", "beta", "gamma", "beta_crudo",
             "gamma_crudo", "converged",
             "soporte_exacto", "admisible", "admisible_historica", "motivos",
             "residual_fp",
             "n_below", "n_above", "r2_map_mediana", "r2_ms", "r2_chi", "metodo",
             "n_intentos_auxiliares", "n_intentos_fallidos",
             "bloques_obtenidos_below", "bloques_obtenidos_above",
             "bloques_faltantes_below", "bloques_faltantes_above",
             "err_beta", "err_gamma", "err_beta_abs", "err_beta_cuad",
             "err_gamma_abs", "err_gamma_cuad", "hash_innovaciones"]

CAMPO_GLOBAL = ["escenario", "r", "ventana", "beta", "gamma", "a", "b", "rss",
                "converged", "nfev", "optimality", "limites_activos",
                "minimo_ambiguo", "excepcion_alguna", "n_intentos",
                "n_fallos_intento", "err_beta", "err_gamma", "err_beta_abs",
                "err_beta_cuad", "err_gamma_abs", "err_gamma_cuad",
                "hash_innovaciones"]

CAMPO_CONTRASTE = ["escenario", "r", "D_beta_map", "D_gamma_map",
                   "D_beta_global", "D_gamma_global", "contraste_D_beta",
                   "contraste_D_gamma", "convergente", "soporte_exacto_ambos",
                   "admisible_historica_ambos", "admisible_ambos",
                   "disponible", "disponible_diagnostico",
                   "disponible_admisible", "disponible_admisible_historica",
                   "perdida_soporte",
                   "motivo_no_disponible",
                   "disc_signo_beta", "disc_signo_gamma", "hash_innovaciones"]

CAMPO_EXACTO = ["control", "metodo", "ventana", "beta", "gamma", "err_beta",
                "err_gamma", "cumple", "residual_fp", "soporte_exacto",
                "admisible", "motivos", "n_below", "n_above",
                "r2_map_mediana", "r2_ms", "r2_chi", "rss"]


def _flatten_map(recs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rec in recs:
        for wn in ("20-40", "30-40"):
            c = rec["map"][wn]
            rows.append({"escenario": rec["escenario"], "r": rec["r"], "ventana": wn,
                         "beta": c["beta"], "gamma": c["gamma"],
                         "beta_crudo": c.get("beta_crudo"), "gamma_crudo": c.get("gamma_crudo"),
                         "converged": c["converged"], "soporte_exacto": c["soporte_exacto"],
                         "admisible": c["admisible"],
                         "admisible_historica": c.get("admisible_historica"),
                         "motivos": c["motivos"],
                         "residual_fp": c["residual_fp"], "n_below": c["n_below"],
                         "n_above": c["n_above"], "r2_map_mediana": c["r2_map_mediana"],
                         "r2_ms": c["r2_ms"], "r2_chi": c["r2_chi"], "metodo": c["metodo"],
                         "n_intentos_auxiliares": c["n_intentos_auxiliares"],
                         "n_intentos_fallidos": c["n_intentos_fallidos"],
                         "bloques_obtenidos_below": c.get("bloques_obtenidos_below", []),
                         "bloques_obtenidos_above": c.get("bloques_obtenidos_above", []),
                         "bloques_faltantes_below": c.get("bloques_faltantes_below", []),
                         "bloques_faltantes_above": c.get("bloques_faltantes_above", []),
                         "err_beta": c.get("err_beta"), "err_gamma": c.get("err_gamma"),
                         "err_beta_abs": c.get("err_beta_abs"), "err_beta_cuad": c.get("err_beta_cuad"),
                         "err_gamma_abs": c.get("err_gamma_abs"), "err_gamma_cuad": c.get("err_gamma_cuad"),
                         "hash_innovaciones": rec["hash_innovaciones"]})
    return rows


def _flatten_global(recs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rec in recs:
        for wn in ("20-40", "30-40"):
            g = rec["global"][wn]
            rows.append({"escenario": rec["escenario"], "r": rec["r"], "ventana": wn,
                         "beta": g["beta"], "gamma": g["gamma"], "a": g["a"], "b": g["b"],
                         "rss": g["rss"], "converged": g["converged"], "nfev": g["nfev"],
                         "optimality": g["optimality"], "limites_activos": g["limites_activos"],
                         "minimo_ambiguo": g["minimo_ambiguo"],
                         "excepcion_alguna": g["excepcion_alguna"],
                         "n_intentos": g["n_intentos"], "n_fallos_intento": g["n_fallos_intento"],
                         "err_beta": g.get("err_beta"), "err_gamma": g.get("err_gamma"),
                         "err_beta_abs": g.get("err_beta_abs"), "err_beta_cuad": g.get("err_beta_cuad"),
                         "err_gamma_abs": g.get("err_gamma_abs"), "err_gamma_cuad": g.get("err_gamma_cuad"),
                         "hash_innovaciones": rec["hash_innovaciones"]})
    return rows


def _flatten_contrastes(recs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{k: rec.get(k) for k in CAMPO_CONTRASTE} for rec in recs]


# ---------------------------------------------------------------------------
# Resumen legible (markdown)
# ---------------------------------------------------------------------------

def _fmt(v: Optional[float], nd: int = 6) -> str:
    return "None" if v is None else f"{float(v):.{nd}g}"


def _linea_desc(clave: str, d: Dict[str, Any]) -> str:
    return (f"{clave:28s} media={_fmt(d['media'])} desv={_fmt(d['desv'])} "
            f"mediana={_fmt(d['mediana'])} q05={_fmt(d['q05'])} q95={_fmt(d['q95'])} "
            f"errMC={_fmt(d['error_mc'])} n={d['n_valido']}/{d['n_intento']}")


def _linea_freq(clave: str, f: Dict[str, Any]) -> str:
    return (f"{clave:28s} freq_pos={_fmt(f['freq_pos'], 4)} "
            f"[{_fmt(f['freq_pos_min'], 4)},{_fmt(f['freq_pos_max'], 4)}] "
            f"errMC_bin={_fmt(f['error_mc_binomial'], 4)} n={f['n_valido']}/{f['n_total']}")


def _resumen_md(config: Dict[str, Any], identidad: Dict[str, Any],
                exactos: List[Dict[str, Any]], cumple_exactos: Dict[str, bool],
                resumenes: Dict[str, Dict[str, Any]],
                escala_ruido: Optional[List[Dict[str, Any]]] = None) -> str:
    lineas: List[str] = []
    lineas.append("# Campaña de controles emparejados (oleada 2B) — v0.20")
    lineas.append("")
    lineas.append("## Configuración")
    lineas.append(f"- numpy={config['numpy']}  scipy={config['scipy']}")
    lineas.append(f"- sha256 isotermas_fig1.csv = {config['sha_csv']}")
    lineas.append(f"- Tc focal = {config['tc_focal']} K")
    lineas.append(f"- bloques inferiores = {config['lower_bloques']}")
    lineas.append(f"- bloques superiores = {config['upper_bloques']}")
    lineas.append(f"- generador = {config['generador']}")
    lineas.append(f"- ρ(E2) = {config['rho_e2']}  tol_recuperación={config['tol_recuperacion']}")
    lineas.append("")
    for wn, _ in WINDOWS:
        idn = identidad[wn]
        chk = idn["checks"]
        lineas.append(f"- identidad {wn}: n_iso={idn['n_iso']} n_pts={idn['n_pts']} "
                      f"hash_ids={idn['hash_ids'][:16]} "
                      f"T/H/M/w_exacto={chk['T_exacto']}/{chk['H_exacto']}/"
                      f"{chk['M_exacto']}/{chk['w_exacto']}")
    lineas.append("")
    lineas.append("## Controles exactos")
    for c in ("P0", "P0b"):
        lineas.append(f"- {c}: recuperación global = {cumple_exactos[c]}")
    lineas.append("")
    if escala_ruido:
        lineas.append("## Escala empírica por isoterma (antes de recortar ventanas)")
        for f in escala_ruido:
            lineas.append(f"- bloque={f['bloque']} T_K={f['T_K']:.6g} sigma={_fmt(f['sigma'])} "
                          f"respaldo={f['respaldo']} n_tripletas={f['n_tripletas']}")
        lineas.append("")
    for esc, res in resumenes.items():
        lineas.append(f"## {esc} (n={res['n_replicas']})")
        for k in ("D_beta_map", "D_gamma_map", "D_beta_global", "D_gamma_global",
                  "contraste_D_beta", "contraste_D_gamma"):
            lineas.append("  " + _linea_desc(k, res[k]))
        for k in ("D_beta_map", "D_gamma_map", "D_beta_global", "D_gamma_global",
                  "contraste_D_beta", "contraste_D_gamma",
                  "disc_signo_beta", "disc_signo_gamma"):
            lineas.append("  " + _linea_freq("freq_" + k, res["freq_" + k]))
        lineas.append(f"  contrastes disponibles: {res['n_contrastes_disponibles']}/{res['n_replicas']}")
        lineas.append(f"  poblaciones (denominador común): convergentes={res['n_convergentes']} "
                      f"admisible_historica={res['n_admisibles_historica']} "
                      f"principal_soporte_exacto={res['n_principal']} "
                      f"admisibles(historica∩soporte)={res['n_admisibles']} "
                      f"perdida_soporte={res['n_perdida_soporte']}")
        for pob in ("convergentes", "admisible_historica",
                    "principal_soporte_exacto",
                    "admisible_historica_soporte_exacto", "perdida_soporte"):
            b = res["poblaciones"][pob]
            cdg = b["contraste_D_gamma"]
            cdb = b["contraste_D_beta"]
            lineas.append(f"    [{pob} n={b['n']}/{b['denominador']}] "
                          f"contraste_D_gamma media={_fmt(cdg['media'])} errMC={_fmt(cdg['error_mc'])} | "
                          f"contraste_D_beta media={_fmt(cdb['media'])} errMC={_fmt(cdb['error_mc'])}")
        fm = res["fallos_map"]
        fg = res["fallos_global"]
        lineas.append(f"  fallos MAP: no_convergentes={fm['n_no_convergentes']}/{fm['n_celdas']} "
                      f"no_admisibles={fm['n_no_admisibles']} "
                      f"no_soporte_exacto={fm['n_no_soporte_exacto']}")
        lineas.append(f"  fallos MAP (motivos): {fm['motivos']}")
        lineas.append(f"  fallos global: no_convergentes={fg['n_no_convergentes']}/{fg['n_celdas']} "
                      f"ambiguos={fg['n_minimos_ambiguos']} limite={fg['n_limite_activo']}")
        if esc == "P1":
            er = res["errores"]
            lineas.append("  errores P1 marginales (media firmada / RMSE):")
            for met in ("map", "global"):
                for wn in ("20-40", "30-40"):
                    lineas.append(f"    {met} {wn}: err_beta_media={_fmt(er[f'{met}_{wn}_err_beta']['media'])} "
                                  f"rmse_beta={_fmt(er[f'{met}_{wn}_rmse_beta'])} "
                                  f"err_gamma_media={_fmt(er[f'{met}_{wn}_err_gamma']['media'])} "
                                  f"rmse_gamma={_fmt(er[f'{met}_{wn}_rmse_gamma'])}")
            ec = res["errores_comunes"]
            lineas.append(f"  errores P1 sobre índices COMUNES (n={ec['n_comunes']}/"
                          f"{ec['n_intento']}, {ec['poblacion']}):")
            for met in ("map", "global"):
                for wn in ("20-40", "30-40"):
                    lineas.append(f"    {met} {wn}: rmse_beta={_fmt(ec[f'{met}_{wn}_rmse_beta'])} "
                                  f"rmse_gamma={_fmt(ec[f'{met}_{wn}_rmse_gamma'])}")
        lineas.append("")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Función importable principal
# ---------------------------------------------------------------------------

def campana(isos_hc: Optional[Sequence[Dict[str, Any]]] = None,
            r_p1_max: Optional[int] = None, r_e_max: Optional[int] = None,
            out_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Ejecuta la campaña (§3.2–§3.5) y materializa los artefactos CSV/JSON.

    Por defecto ejecuta la campaña **completa** (``R_P1_MAX`` réplicas P1 y
    ``R_E_MAX`` pares E1/E2) en `datos/pareados/`. Los parámetros opcionales
    permiten una campaña **acotada** (menos réplicas y/o otro directorio de
    salida) sin cambiar la definición de los contrastes ni los descriptivos;
    con ``r_p1_max=0``/``r_e_max=0`` se conserva la trazabilidad (CSV con
    cabecera y ``resumen.json`` con denominadores nulos) para partir en limpio.

    Devuelve el resultado estructurado (config, identidad, exactos, resúmenes y
    contadores), además de escribir los CSV/JSON/resumen legible.
    """
    datos = DATOS_PAREADOS if out_dir is None else Path(out_dir)
    r_p1 = int(PA.R_P1_MAX) if r_p1_max is None else int(r_p1_max)
    r_e = int(PA.R_E_MAX) if r_e_max is None else int(r_e_max)
    if r_p1 < 0 or r_e < 0:
        raise ValueError("r_p1_max y r_e_max deben ser >= 0")

    if isos_hc is None:
        if sha256(IV.ISO_CSV) != IV.ISO_SHA:
            raise SystemExit("SHA-256 no coincide para isotermas_fig1.csv")
        isos_hc, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))

    lower_b, upper_b, _ = focal_members_bloques(isos_hc, tc=TC_FOCAL)

    identidad: Dict[str, Any] = {}
    for wn, hmin in WINDOWS:
        obs0 = PA.observaciones_compartidas(isos_hc, hmin)
        identidad[wn] = {"hash_ids": obs0["hash_ids"], "n_iso": obs0["n_iso"],
                         "n_pts": obs0["n_pts"], "checks": obs0["checks"]}

    config: Dict[str, Any] = {
        "numpy": np.__version__, "scipy": scipy.__version__,
        "sha_csv": sha256(IV.ISO_CSV),
        "tc_focal": float(TC_FOCAL),
        "lower_bloques": sorted(int(b) for b in lower_b),
        "upper_bloques": sorted(int(b) for b in upper_b),
        "generador": GENERADOR_DESC,
        "rho_e2": float(PA.RHO_E2),
        "tol_recuperacion": TOL_RECUPERACION,
        "tol_fp": TOL_FP,
        "tol_signo": TOL_SIGNO,
        "tol_ambiguo": TOL_AMBIGUO,
        "clave_p1": list(PA.CLAVE_P1),
        "clave_e": list(PA.CLAVE_E),
        "n_p1": int(r_p1),
        "n_e": int(r_e),
    }

    # --- exactos P0/P0b ---
    exactos_rows: List[Dict[str, Any]] = []
    cumple_exactos: Dict[str, bool] = {}
    for verdad, control in (("V-A", "P0"), ("V-B", "P0b")):
        rows, cumple = _exacto(isos_hc, lower_b, upper_b, verdad, control)
        exactos_rows.extend(rows)
        cumple_exactos[control] = cumple

    _write_csv(datos / "exactos.csv", exactos_rows, CAMPO_EXACTO)
    if not all(cumple_exactos.values()):
        raise SystemExit(
            "Recuperación exacta incumplida en P0/P0b; diagnosticar el algoritmo "
            "antes de interpretar P1 (dirección §3.2). Ver datos/pareados/exactos.csv")

    # --- escala empírica por isoterma (validacion_1.md §2) ---
    escala_ruido = PA.escala_ruido_por_isoterma(isos_hc)
    _write_csv(datos / "escala_ruido.csv", escala_ruido,
               ["T_K", "bloque", "sigma", "respaldo", "n_tripletas"])

    # --- campaña estocástica ---
    acum_map: List[Dict[str, Any]] = []
    acum_global: List[Dict[str, Any]] = []
    recs: Dict[str, List[Dict[str, Any]]] = {"P1": [], "E1": [], "E2": []}

    for r in range(r_p1):
        meta = PA.realizar_an_ruidosa(isos_hc, r, verdad="V-A")
        hz = _hash_innovaciones_p1(isos_hc, r)
        aplic = {wn: _aplicar(meta["isos"], lower_b, upper_b, hmin) for wn, hmin in WINDOWS}
        rec = _record_desde_aplic("P1", r, hz, aplic, meta)
        recs["P1"].append(rec)
        _acumular_intentos(acum_map, acum_global, "P1", r, aplic)

    for r in range(r_e):
        emp = PA.realizar_observadas_emparejadas(isos_hc, r)
        hz = emp["hash_innovaciones"]
        for control in ("E1", "E2"):
            isos = emp[control]["isos"]
            aplic = {wn: _aplicar(isos, lower_b, upper_b, hmin) for wn, hmin in WINDOWS}
            rec = _record_desde_aplic(control, r, hz, aplic, None)
            recs[control].append(rec)
            _acumular_intentos(acum_map, acum_global, control, r, aplic)

    _write_csv(datos / "intentos_map.csv", acum_map,
               ["escenario", "r", "ventana", "tipo", "inicio_punto", "convergio", "motivo"])
    _write_csv(datos / "intentos_global.csv", acum_global,
               ["escenario", "r", "ventana", "indice", "beta0", "gamma0", "a0", "b0", "Tc0",
                "success_opt", "nfev", "optimality", "finito", "limites_activos",
                "excepcion", "converged", "rss"])

    _write_csv(datos / "p1_replicas_map.csv", _flatten_map(recs["P1"]), CAMPO_MAP)
    _write_csv(datos / "p1_replicas_global.csv", _flatten_global(recs["P1"]), CAMPO_GLOBAL)
    _write_csv(datos / "e1_replicas_map.csv", _flatten_map(recs["E1"]), CAMPO_MAP)
    _write_csv(datos / "e1_replicas_global.csv", _flatten_global(recs["E1"]), CAMPO_GLOBAL)
    _write_csv(datos / "e2_replicas_map.csv", _flatten_map(recs["E2"]), CAMPO_MAP)
    _write_csv(datos / "e2_replicas_global.csv", _flatten_global(recs["E2"]), CAMPO_GLOBAL)

    contrastes = (_flatten_contrastes(recs["P1"]) + _flatten_contrastes(recs["E1"])
                  + _flatten_contrastes(recs["E2"]))
    _write_csv(datos / "contrastes.csv", contrastes, CAMPO_CONTRASTE)

    resumenes = {esc: _resumir_escenario(esc, recs[esc]) for esc in ("P1", "E1", "E2")}
    identidad_ok = _verificar_identidad(recs, identidad)

    resumen = {"config": config, "identidad": identidad,
               "identidad_verificada": identidad_ok,
               "exactos": exactos_rows,
               "exactos_cumple_global": cumple_exactos,
               "escala_ruido": escala_ruido,
               "resumenes": resumenes}
    _write_json(datos / "resumen.json", resumen)
    _write_md(datos / "resumen.md",
              _resumen_md(config, identidad, exactos_rows, cumple_exactos,
                          resumenes, escala_ruido))

    return resumen


def campana_acotada(isos_hc: Optional[Sequence[Dict[str, Any]]] = None,
                    n_p1: int = 3, n_e: int = 3,
                    out_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Campaña **acotada** (pocas réplicas) para verificación focal (§3.2–§3.5).

    Ejecuta la misma maquinaria que :func:`campana` (exactos P0/P0b, escala por
    isoterma, contrastes emparejados y descriptivos) con ``n_p1`` réplicas P1 y
    ``n_e`` pares E1/E2, materializando los artefactos en
    `datos/pareados_acotado/` (u ``out_dir``). No ejecuta la campaña completa:
    es la vía de pruebas focales y de validación independiente sin el coste de
    128 + 2×256 réplicas. Con ``n_p1=n_e=0`` conserva la trazabilidad (CSV con
    cabecera y ``resumen.json`` con denominadores nulos).
    """
    datos = DATOS_PAREADOS_ACOTADO if out_dir is None else Path(out_dir)
    return campana(isos_hc, r_p1_max=n_p1, r_e_max=n_e, out_dir=datos)


# ---------------------------------------------------------------------------
# Control puntual del signo de κ sobre V-A sin ruido (validacion_1.md §4)
# ---------------------------------------------------------------------------

def control_kappa(isos_hc: Sequence[Dict[str, Any]],
                  kappas: Sequence[float] = (0.02, -0.02),
                  H0: float = 15000.0) -> Dict[str, Any]:
    """Control puntual de ambos signos de κ a 24 K sobre V-A sin ruido.

    Genera V-A exacta (β=0.257, γ=0.864, Tc=24) sobre la grilla experimental
    (N=0, campos comunes, identificadores de fila y bloque conservados vía
    `_pareados.realizar_exacta`), aplica la perturbación ``M → M(1 − κ e^{−H/H0})``
    con ``_bloques.apply_lowfield_dev`` (que ahora preserva ``bloque`` y
    ``linea``) y registra, por signo y ventana, el soporte y el estado real:

    - MAP con soporte congelado exacto (`fit_map_frozen_exact`);
    - MAP natural (`fit_map_iterativo`, soporte adaptativo) como referencia.

    No modifica la serie histórica S2a (κ=0.02/0.05 del barrido V3): ése es un
    control aparte del presente control puntual separado.
    """
    meta = PA.realizar_exacta(isos_hc, "V-A")
    lower_b, upper_b, _ = focal_members_bloques(isos_hc, tc=TC_FOCAL)
    por_signo: Dict[str, Any] = {}
    for kappa in kappas:
        isos_k = B.apply_lowfield_dev(meta["isos"], kappa, H0=H0)
        ventanas: Dict[str, Any] = {}
        for wname, hmin in WINDOWS:
            congelado = fit_map_frozen_exact(
                isos_k, lower_b, upper_b, tc=TC_FOCAL,
                T_min=T_MIN, T_max=T_MAX, H_min=hmin, H_max=H_MAX)
            natural = fit_map_iterativo(
                isos_k, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin,
                H_max_Oe=H_MAX, tc_mode="fijo_impreso", tc_fixed=TC_FOCAL)
            ventanas[wname] = {
                "congelado": {
                    "converged": bool(congelado.get("converged", False)),
                    "n_below": int(congelado.get("n_below", 0)),
                    "n_above": int(congelado.get("n_above", 0)),
                    "bloques_below": sorted(congelado.get("bloques_below_members", [])),
                    "bloques_above": sorted(congelado.get("bloques_above_members", [])),
                    "T_below": list(congelado.get("T_below_members", [])),
                    "T_above": list(congelado.get("T_above_members", [])),
                    "soporte_exacto": bool(congelado.get("soporte_exacto", False)),
                    "residual_fp": congelado.get("residual_fp"),
                    "metodo": congelado.get("metodo"),
                },
                "natural": {
                    "converged": bool(natural.get("converged", False)),
                    "n_below": int(natural.get("n_below", 0)),
                    "n_above": int(natural.get("n_above", 0)),
                    "beta": (float(natural["beta"])
                             if isinstance(natural.get("beta"), (int, float))
                             and math.isfinite(float(natural["beta"])) else None),
                    "gamma": (float(natural["gamma"])
                              if isinstance(natural.get("gamma"), (int, float))
                              and math.isfinite(float(natural["gamma"])) else None),
                    "residual_fp": natural.get("residual_fp"),
                },
            }
        por_signo[f"kappa_{kappa}"] = {
            "kappa": float(kappa), "H0_Oe": float(H0), "ventanas": ventanas,
        }
    return {
        "control": "kappa_puntual_VA_sin_ruido",
        "tc_focal": float(TC_FOCAL),
        "verdad": "V-A",
        "sin_ruido": True,
        "N_demag": 0.0,
        "lower_bloques": sorted(int(b) for b in lower_b),
        "upper_bloques": sorted(int(b) for b in upper_b),
        "esperado_congelado_ramas": {
            "lower_n": int(len(lower_b)), "upper_n": int(len(upper_b)),
        },
        "por_signo": por_signo,
    }


def _record_desde_aplic(escenario: str, r: int, hz: str, aplic: Dict[str, Any],
                        verdad: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Construye el registro a partir de una aplicación ya ejecutada.

    Copia los diccionarios del MAP y del global antes de enriquecerlos (con
    ``_errores``) para no mutar los objetos compartidos de ``aplic``
    (validacion_2.md §1): ``rec`` es independiente de ``aplic``.
    """
    m20 = copy.deepcopy(aplic["20-40"]["map"])
    m30 = copy.deepcopy(aplic["30-40"]["map"])
    g20 = copy.deepcopy(aplic["20-40"]["global"])
    g30 = copy.deepcopy(aplic["30-40"]["global"])
    rec: Dict[str, Any] = {
        "escenario": escenario, "r": r, "hash_innovaciones": hz,
        "map": {"20-40": m20, "30-40": m30},
        "global": {"20-40": g20, "30-40": g30},
        "hash_ids": {wn: aplic[wn]["obs"]["hash_ids"] for wn, _ in WINDOWS},
        "checks": {wn: aplic[wn]["obs"]["checks"] for wn, _ in WINDOWS},
        "D_beta_map": _dif(m20["beta"], m30["beta"]),
        "D_gamma_map": _dif(m20["gamma"], m30["gamma"]),
        "D_beta_global": _dif(g20["beta"], g30["beta"]),
        "D_gamma_global": _dif(g20["gamma"], g30["gamma"]),
    }
    rec["contraste_D_beta"] = _dif(rec["D_beta_global"], rec["D_beta_map"])
    rec["contraste_D_gamma"] = _dif(rec["D_gamma_global"], rec["D_gamma_map"])
    # Clasificación del contraste por poblaciones (validacion_1.md §1):
    # - ``convergente``: ambos métodos convergen en ambas ventanas (diagnóstico
    #   del algoritmo con soporte variable).
    # - ``soporte_exacto_ambos``: el MAP conserva la identidad congelada en ambas
    #   ventanas.
    # - ``admisible_historica_ambos``: admisibilidad histórica D-v2.7 sola, sin
    #   exigir soporte exacto (121/128 en P1, validacion_2.md §1).
    # - ``disponible`` (principal): convergencia + soporte exacto (86/128 en P1).
    # - ``disponible_admisible``: principal + admisibilidad histórica (84/128):
    #   intersección de admisibilidad histórica y soporte exacto.
    # - ``perdida_soporte``: convergente pero con pérdida de soporte en alguna
    #   ventana (41/128 en P1). El fallo se conserva sin rescate.
    rec["convergente"] = bool(m20["converged"] and m30["converged"]
                              and g20["converged"] and g30["converged"])
    rec["soporte_exacto_ambos"] = bool(m20["soporte_exacto"] and m30["soporte_exacto"])
    rec["admisible_historica_ambos"] = bool(m20["admisible_historica"]
                                            and m30["admisible_historica"])
    rec["admisible_ambos"] = bool(m20["admisible"] and m30["admisible"])
    rec["disponible"] = bool(rec["convergente"] and rec["soporte_exacto_ambos"])
    rec["disponible_diagnostico"] = bool(rec["convergente"])
    rec["disponible_admisible"] = bool(rec["convergente"] and rec["admisible_ambos"])
    rec["disponible_admisible_historica"] = bool(rec["convergente"]
                                                 and rec["admisible_historica_ambos"])
    rec["perdida_soporte"] = bool(rec["convergente"] and not rec["soporte_exacto_ambos"])
    faltan = [wn for wn in ("20-40", "30-40") if not aplic[wn]["map"]["converged"]]
    faltan += [wn for wn in ("20-40", "30-40") if not aplic[wn]["global"]["converged"]]
    faltan += [wn for wn in ("20-40", "30-40") if not aplic[wn]["map"]["soporte_exacto"]]
    rec["motivo_no_disponible"] = ";".join(dict.fromkeys(faltan)) if faltan else ""
    rec["disc_signo_beta"] = _disc(rec["D_beta_map"], rec["D_beta_global"])
    rec["disc_signo_gamma"] = _disc(rec["D_gamma_map"], rec["D_gamma_global"])
    if verdad is not None:
        bt, gt = float(verdad["beta_true"]), float(verdad["gamma_true"])
        for wn in ("20-40", "30-40"):
            _errores(rec["map"][wn], bt, gt)
            _errores(rec["global"][wn], bt, gt)
    return rec


def _verificar_identidad(recs: Dict[str, List[Dict[str, Any]]],
                         identidad: Dict[str, Any]) -> Dict[str, Any]:
    """Comprueba que el hash de identificadores y la igualdad T/H/M/w son
    invariantes en todas las réplicas de cada escenario."""
    out: Dict[str, Any] = {}
    for esc, lst in recs.items():
        for wn, _ in WINDOWS:
            ref = identidad[wn]["hash_ids"]
            ok_ids = all(rec["hash_ids"][wn] == ref for rec in lst)
            ok_chk = all(rec["checks"][wn]["T_exacto"] and rec["checks"][wn]["H_exacto"]
                         and rec["checks"][wn]["M_exacto"] and rec["checks"][wn]["w_exacto"]
                         for rec in lst)
            out[f"{esc}_{wn}"] = {"hash_ids_estable": ok_ids, "checks_exactos": ok_chk}
    return out


def _write_md(path: Path, texto: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(texto, encoding="utf-8")


def main() -> None:
    """Punto de entrada canónico (desde la raíz del paquete):

        python -B -c "from reproduccion import _campana; _campana.main()"

    Equivalente a ejecutar `campana()` y materializar `datos/pareados/`.
    """
    res = campana()
    print("numpy=" + res["config"]["numpy"], "scipy=" + res["config"]["scipy"])
    print("tc_focal=" + str(res["config"]["tc_focal"]))
    print("exactos_cumple_global=" + str(res["exactos_cumple_global"]))
    for esc, r in res["resumenes"].items():
        print(f"[{esc}] n={r['n_replicas']} "
              f"convergentes={r['n_convergentes']} "
              f"admisible_historica={r['n_admisibles_historica']} "
              f"principal_soporte_exacto={r['n_principal']} "
              f"admisibles={r['n_admisibles']} "
              f"perdida_soporte={r['n_perdida_soporte']} "
              f"D_gamma_map_media={_fmt(r['D_gamma_map']['media'])} "
              f"contraste_D_gamma_media={_fmt(r['contraste_D_gamma']['media'])}")
        pob = r["poblaciones"]["principal_soporte_exacto"]
        print(f"  principal contraste_D_gamma_media={_fmt(pob['contraste_D_gamma']['media'])} "
              f"errMC={_fmt(pob['contraste_D_gamma']['error_mc'])}")
    print("identidad_verificada=" + str(res["identidad_verificada"]))


if __name__ == "__main__":
    main()
