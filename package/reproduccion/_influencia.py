# -*- coding: utf-8 -*-
"""Núcleo nuevo de v0.13 — análisis de influencia y cocientes térmicos.

Implementa los cálculos nuevos descritos en
the frozen project specification (private, not distributed) §4–§6:

- Cocientes térmicos de las extrapolaciones entre ventanas sobre soporte
  compartido y Tc fija, para AMBAS ramas (β inferior, γ superior), con la
  pendiente Δp y la amplitud (cambio multiplicativo medio) distinguidas.
- Omisión condicionada (retirar una isoterma de la regresión final d vs z),
  con la fórmula de eliminación exacta como control independiente.
- Reestimación completa con soporte congelado (miembros exactos exigidos) y
  reestimación adaptativa, conservando fallos, cambios de soporte y
  multiplicidad (inicio nominal y control de continuidad).

Ninguna cifra se escribe a mano: todo procede de los insumos primarios
(`isotermas_fig1.csv`) y de las funciones deterministas de `_map.py`/`_comun.py`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import root

from ._comun import _ols, canonicalize_isotherms
from ._map import (
    fit_map_iterativo,
    evaluate_admissibility,
    _fit_power_laws_fixed_tc,
    BETA0,
    GAMMA0,
    BETA_RANGE,
    GAMMA_RANGE,
    MAX_ITER,
    TOL_FP,
    TOL_HYBR,
    DB_MAX,
    DG_MAX,
)
from ._bloques import map_isotherm_detail

# ---------------------------------------------------------------------------
# Configuración focal (dirección §4.1)
# ---------------------------------------------------------------------------

TC_FOCAL = 24.0
T_MIN, T_MAX, H_MAX = 10.0, 38.0, 40000.0
WINDOWS = [("20-40", 20000.0), ("30-40", 30000.0)]
ABS_T_MIN_RAMA = 0.0830  # ramas 7/6 (dominio_termico de v0.12)


def focal_members(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                  ) -> Tuple[List[float], List[float], List[float]]:
    """Medianas (exactas) de las ramas focal compartida y el bloque próximo a Tc.

    Devuelve ``(inferior, superior, proximo_tc)``: las isotermas del filtro
    nominal 10–38 K con |t| ≥ 0.083 separadas por rama, y el bloque con
    |t| < 0.083 (que participa en las rectas de Arrott pero carece de asignación
    térmica en el caso focal).
    """
    medianas = sorted(float(iso["T_K"]) for iso in isos)
    filtro = [t for t in medianas if T_MIN - 1e-9 <= t <= T_MAX + 1e-9]
    inferiores = sorted(t for t in filtro if t < tc and abs((t - tc) / tc) >= ABS_T_MIN_RAMA)
    superiores = sorted(t for t in filtro if t > tc and abs((t - tc) / tc) >= ABS_T_MIN_RAMA)
    proximo = sorted(t for t in filtro if abs((t - tc) / tc) < ABS_T_MIN_RAMA)
    return inferiores, superiores, proximo


def omitir_isoterma(isos: Sequence[Dict[str, Any]], t_omit: float,
                    tol: float = 1e-6) -> List[Dict[str, Any]]:
    """Devuelve las isotermas sin la de mediana ``t_omit`` (unidad de omisión)."""
    return [iso for iso in isos if abs(float(iso["T_K"]) - float(t_omit)) > tol]


def bloque_por_mediana(isos: Sequence[Dict[str, Any]]) -> Tuple[Dict[float, Any], Dict[Any, float]]:
    """Mapas ``{T_K: bloque}`` y ``{bloque: T_K}`` para la identificación primaria.

    El identificador primario de una isoterma es su ``bloque`` (índice 1-indexado
    en orden de adquisición); la temperatura mediana ``T_K`` es la etiqueta
    editorial asociada. Un ``bloque`` ausente (datos sintéticos sin identificador)
    queda excluido de ambos mapas.
    """
    por_tk: Dict[float, Any] = {}
    por_bloque: Dict[Any, float] = {}
    for iso in isos:
        tk = float(iso["T_K"])
        bl = iso.get("bloque")
        if bl is None:
            continue
        por_tk[tk] = bl
        por_bloque[bl] = tk
    return por_tk, por_bloque


def focal_members_bloques(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                          ) -> Tuple[List[Any], List[Any], List[Any]]:
    """Identificadores primarios de bloque de las ramas focal compartida.

    Igual que :func:`focal_members` pero en términos del ``bloque`` primario, de
    modo que la identidad de los miembros no dependa del redondeo de la
    temperatura mediana (dirección §6.3).
    """
    inferiores, superiores, proximo = focal_members(isos, tc)
    por_tk, _ = bloque_por_mediana(isos)
    return ([por_tk[t] for t in inferiores],
            [por_tk[t] for t in superiores],
            [por_tk[t] for t in proximo])


def omitir_isoterma_bloque(isos: Sequence[Dict[str, Any]], bloque: Any
                           ) -> List[Dict[str, Any]]:
    """Devuelve las isotermas sin la del identificador primario ``bloque``."""
    return [iso for iso in isos if iso.get("bloque") != bloque]


# ---------------------------------------------------------------------------
# Extrapolaciones focales por ventana (a, b, Ms, chi0_inv por isoterma)
# ---------------------------------------------------------------------------

def extrapolaciones_focales(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                            ) -> Dict[str, Any]:
    """Solución MAP focal y detalle por isoterma de cada ventana."""
    out: Dict[str, Any] = {}
    for wname, hmin in WINDOWS:
        res = fit_map_iterativo(isos, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin,
                                H_max_Oe=H_MAX, tc_mode="fijo_impreso", tc_fixed=tc)
        det = map_isotherm_detail(isos, tc, hmin, float(res["beta"]), float(res["gamma"]))
        out[wname] = {
            "beta": float(res["beta"]), "gamma": float(res["gamma"]),
            "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
            "converged": bool(res["converged"]),
            "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
            "rows": det["rows"],
        }
    return out


# ---------------------------------------------------------------------------
# Cocientes térmicos y pendiente Δp (dirección §4.2, §4.3)
# ---------------------------------------------------------------------------

def cocientes_termicos(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                       ) -> Dict[str, Any]:
    """Cocientes de extrapolaciones entre ventanas, pendiente y amplitud.

    Rama inferior: ``Ms_{w,j}`` (magnetización espontánea), ``z = ln(Tc - T)``.
    Rama superior: ``X_{w,j} = chi0^{-1}_{w,j}``, ``z = ln(T - Tc)``.
    ``d = ln(extrapolacion_30 / extrapolacion_20)``; la pendiente OLS de ``d``
    frente a ``z`` es Δp; ``exp(mean(d))`` es la amplitud.
    """
    lower, upper, _ = focal_members(isos, tc)
    foc = extrapolaciones_focales(isos, tc)
    filas: List[Dict[str, Any]] = []

    def _by_tk(rows: List[Dict[str, Any]]) -> Dict[float, Dict[str, Any]]:
        return {float(r["T_K"]): r for r in rows}

    r20 = _by_tk(foc["20-40"]["rows"])
    r30 = _by_tk(foc["30-40"]["rows"])

    # --- rama inferior (β) ---
    for t_j in lower:
        e20, e30 = r20[t_j], r30[t_j]
        ms20 = float(e20["Ms"])
        ms30 = float(e30["Ms"])
        d = math.log(ms30 / ms20)
        z = math.log((tc - t_j) / 1.0)
        filas.append({
            "rama": "inferior", "T_K": t_j,
            "extrap_20": ms20, "extrap_30": ms30,
            "cociente_30_20": float(ms30 / ms20),
            "d_ln": d, "z_ln": z,
        })

    # --- rama superior (γ) ---
    for t_j in upper:
        e20, e30 = r20[t_j], r30[t_j]
        x20 = float(e20["chi0_inv"])
        x30 = float(e30["chi0_inv"])
        d = math.log(x30 / x20)
        z = math.log((t_j - tc) / 1.0)
        filas.append({
            "rama": "superior", "T_K": t_j,
            "extrap_20": x20, "extrap_30": x30,
            "cociente_30_20": float(x30 / x20),
            "d_ln": d, "z_ln": z,
        })

    resumen: Dict[str, Any] = {}
    for rama in ("inferior", "superior"):
        sub = [f for f in filas if f["rama"] == rama]
        z = np.array([f["z_ln"] for f in sub], dtype=np.float64)
        d = np.array([f["d_ln"] for f in sub], dtype=np.float64)
        fit = _ols(z, d)
        resumen[rama] = {
            "n": int(len(sub)),
            "pendiente_delta_p": float(fit["slope"]),
            "intercepto": float(fit["intercept"]),
            "d_media_amplitud_ln": float(np.mean(d)),
            "amplitud": float(math.exp(float(np.mean(d)))),
            "r2": float(fit["r2"]),
        }
    return {"filas": filas, "resumen": resumen,
            "delta_beta": resumen["inferior"]["pendiente_delta_p"],
            "delta_gamma": resumen["superior"]["pendiente_delta_p"],
            "focal": {"20-40": {"beta": foc["20-40"]["beta"], "gamma": foc["20-40"]["gamma"],
                                 "n_below": foc["20-40"]["n_below"], "n_above": foc["20-40"]["n_above"]},
                      "30-40": {"beta": foc["30-40"]["beta"], "gamma": foc["30-40"]["gamma"],
                                 "n_below": foc["30-40"]["n_below"], "n_above": foc["30-40"]["n_above"]}}}


# ---------------------------------------------------------------------------
# Omisión condicionada (dirección §6.2)
# ---------------------------------------------------------------------------

def omision_condicionada(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL,
                         tol_concordancia: float = 1e-9) -> Dict[str, Any]:
    """Retira una isoterma compartida de ambas ventanas y reajusta la regresión
    final ``d`` frente a ``z``; contraste con la fórmula de eliminación.

    La fórmula (dirección §6.2):
        Δp_(-i) - Δp = -(z_i - z̄) e_i / (S_zz (1 - h_i))
    con ``h_i = 1/n + (z_i - z̄)^2/S_zz`` y ``e_i`` el residuo de la regresión
    completa. Se exige concordancia numérica entre la vía directa y la fórmula.
    """
    coc = cocientes_termicos(isos, tc)
    filas: List[Dict[str, Any]] = []
    resumen: Dict[str, Any] = {}
    for rama in ("inferior", "superior"):
        sub = [f for f in coc["filas"] if f["rama"] == rama]
        z = np.array([f["z_ln"] for f in sub], dtype=np.float64)
        d = np.array([f["d_ln"] for f in sub], dtype=np.float64)
        n = int(len(z))
        full = _ols(z, d)
        zbar = float(np.mean(z))
        s_zz = float(np.dot(z - zbar, z - zbar))
        slope_full = float(full["slope"])
        intercept_full = float(full["intercept"])
        residuos = d - (intercept_full + slope_full * z)
        for i in range(n):
            z_i, d_i, e_i = float(z[i]), float(d[i]), float(residuos[i])
            h_i = 1.0 / n + (z_i - zbar) ** 2 / s_zz
            z_red = np.delete(z, i)
            d_red = np.delete(d, i)
            red = _ols(z_red, d_red)
            slope_red = float(red["slope"])
            cambio_directo = slope_red - slope_full
            cambio_formula = -(z_i - zbar) * e_i / (s_zz * (1.0 - h_i))
            filas.append({
                "rama": rama, "omitido_T_K": float(sub[i]["T_K"]),
                "z": z_i, "d": d_i, "palanca": h_i, "residuo": e_i,
                "pendiente_completa": slope_full,
                "pendiente_reducida": slope_red,
                "cambio_directo": cambio_directo,
                "cambio_formula": cambio_formula,
                "concuerda": bool(abs(cambio_directo - cambio_formula) <= tol_concordancia),
            })
        resumen[rama] = {"n": n, "pendiente_completa": slope_full,
                         "intercepto_completo": intercept_full,
                         "r2": float(full["r2"])}
    return {"filas": filas, "resumen": resumen}


# ---------------------------------------------------------------------------
# Solucionador MAP congelado con miembros exactos (dirección §6.3, §6.5)
# ---------------------------------------------------------------------------

def _arrott_step_exact(filtered, b_curr, g_curr, tc, lower_members, upper_members):
    """Un paso del operador MAP restringido a miembros exactos (por bloque).

    ``filtered`` es una secuencia de tuplas ``(T_K, bloque, H_int, M)``; la
    pertenencia a cada rama se decide por el identificador primario ``bloque``
    (no por la temperatura mediana redondeada). ``T_K`` se conserva únicamente
    como etiqueta editorial en ``T_below_members``/``T_above_members``.
    """
    if not (BETA_RANGE[0] < b_curr < BETA_RANGE[1] and GAMMA_RANGE[0] < g_curr < GAMMA_RANGE[1]):
        return None
    lower_s = set(lower_members)
    upper_s = set(upper_members)
    iso_fits: List[Tuple[Any, float, float, float, float]] = []
    for t_k, bloque, h_int, m_ok in filtered:
        ratio = h_int / m_ok
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x = np.power(ratio, 1.0 / g_curr)
            y = np.power(m_ok, 1.0 / b_curr)
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            continue
        fit = _ols(x, y)
        if math.isfinite(fit["slope"]) and math.isfinite(fit["intercept"]):
            iso_fits.append((bloque, float(t_k), float(fit["intercept"]),
                             float(fit["slope"]), float(fit["r2"])))
    if len(iso_fits) < 6:
        return None
    r2_med = float(np.median([r[4] for r in iso_fits]))
    T_b, Ms, T_a, chi = [], [], [], []
    bloques_b, bloques_a = [], []
    for bloque, t_k, a_int, b_slope, _ in iso_fits:
        if bloque in lower_s and a_int > 0.0:
            bloques_b.append(bloque)
            T_b.append(t_k)
            Ms.append(a_int ** b_curr)
        elif bloque in upper_s and a_int < 0.0 and b_slope > 0.0:
            bloques_a.append(bloque)
            T_a.append(t_k)
            chi.append((-a_int / b_slope) ** g_curr)
    if len(T_b) < 3 or len(T_a) < 3:
        return None
    T_b = np.array(T_b, dtype=np.float64)
    Ms = np.array(Ms, dtype=np.float64)
    T_a = np.array(T_a, dtype=np.float64)
    chi = np.array(chi, dtype=np.float64)
    pl = _fit_power_laws_fixed_tc(T_b, Ms, T_a, chi, tc, tc)
    if pl is None:
        return None
    b_new, g_new = pl["beta"], pl["gamma"]
    if not (math.isfinite(b_new) and math.isfinite(g_new) and b_new > 0.0 and g_new > 0.0):
        return None
    return {
        "beta": float(b_new), "gamma": float(g_new), "Tc": float(tc),
        "Tc_ms": float(tc), "Tc_chi": float(tc),
        "n_below": int(len(T_b)), "n_above": int(len(T_a)),
        "r2_map_mediana": r2_med, "r2_ms": float(pl["r2_ms"]),
        "r2_chi": float(pl["r2_chi"]),
        "_ms_series": (T_b, Ms), "_chi_series": (T_a, chi),
        "T_below_members": [float(t) for t in sorted(T_b)],
        "T_above_members": [float(t) for t in sorted(T_a)],
        "bloques_below_members": sorted(bloques_b),
        "bloques_above_members": sorted(bloques_a),
    }


def fit_map_frozen_exact(isos, lower_members, upper_members, tc=TC_FOCAL,
                         T_min=T_MIN, T_max=T_MAX, H_min=20000.0, H_max=H_MAX,
                         beta0=BETA0, gamma0=GAMMA0, max_iter=MAX_ITER, tol=TOL_FP,
                         ) -> Dict[str, Any]:
    """MAP con soporte estrictamente congelado y verificación de identidad exacta.

    ``lower_members``/``upper_members`` son los **identificadores primarios de
    bloque** (índices 1-indexados de ``_isotermas.load_isotherms``), no las
    temperaturas medianas. El soporte obtenido se compara (por bloque, sin
    redondeo de temperatura) con el esperado, con independencia de la
    convergencia declarada. La temperatura mediana se conserva como etiqueta
    editorial en ``T_below_members``/``T_above_members``.

    Persiste además ``intentos_auxiliares`` (todos los intentos del procedimiento
    auxiliar: inicialización libre de soporte y arranques ``hybr``) e
    ``intentos_fallidos`` (sólo los fallidos), incluidos los que ocurren al
    buscar el soporte libre o al arrancar desde la solución de continuidad.
    """
    canon = canonicalize_isotherms(isos)
    sub = [iso for iso in canon if T_min - 1e-9 <= iso["T_K"] <= T_max + 1e-9]
    filtered = []
    for iso in sub:
        H = iso["H_Oe"]
        M = iso["M"]
        bloque = iso.get("bloque")
        mask = (H >= H_min - 1e-9) & (H <= H_max + 1e-9) & (M > 0.0)
        if int(np.sum(mask)) < 3:
            continue
        filtered.append((float(iso["T_K"]), bloque, H[mask], M[mask]))
    esperado_below = sorted(lower_members)
    esperado_above = sorted(upper_members)
    base = {
        "estimador": "MAP_congelado_exacto", "T_min": float(T_min), "T_max": float(T_max),
        "H_min_Oe": float(H_min), "H_max_Oe": float(H_max), "tc_mode": "fijo_impreso",
        "N_demag": 0.0, "converged": False, "residual_fp": None, "n_iter": 0,
        "beta": float("nan"), "gamma": float("nan"), "Tc": float(tc),
        "n_below": 0, "n_above": 0,
        "r2_map_mediana": float("nan"), "r2_ms": float("nan"), "r2_chi": float("nan"),
        "T_below_members": [], "T_above_members": [],
        "bloques_below_members": [], "bloques_above_members": [],
        "esperado_bloques_below": esperado_below,
        "esperado_bloques_above": esperado_above,
        "metodo": "ninguno", "intentos_auxiliares": [], "intentos_fallidos": [],
    }
    if len(filtered) < 6:
        base["soporte_exacto"] = False
        return base

    def step(b, g):
        return _arrott_step_exact(filtered, b, g, tc, lower_members, upper_members)

    def fp_resid(beta, gamma):
        s = step(float(beta), float(gamma))
        if s is None:
            return None
        return float(max(abs(s["beta"] - beta), abs(s["gamma"] - gamma)))

    b_curr, g_curr = float(beta0), float(gamma0)
    converged = False
    last_state = None
    metodo = "ninguno"
    intentos_auxiliares: List[Dict[str, Any]] = []
    for it in range(1, max_iter + 1):
        s = step(b_curr, g_curr)
        if s is None:
            break
        s["n_iter"] = it
        last_state = s
        b_new, g_new = s["beta"], s["gamma"]
        if max(abs(b_new - b_curr), abs(g_new - g_curr)) < tol:
            converged = True
            metodo = "iteracion_directa"
            break
        db = max(-DB_MAX, min(DB_MAX, b_new - b_curr))
        dg = max(-DG_MAX, min(DG_MAX, g_new - g_curr))
        b_curr = b_curr + db
        g_curr = g_curr + dg

    if not converged:
        # P0 (validación 1, §2.1): restituir el procedimiento auxiliar prescrito
        # de `_map.py:458-480` — inicialización libre (Tc libre) sobre los datos
        # REDUCIDOS, luego la nominal, iterando las conjeturas en orden. No se
        # arranca hybr desde el último iterado, y ninguna etapa recupera la
        # isoterma omitida. Cada intento (libre y hybr) se persiste con su
        # desenlace para la trazabilidad de fallos (dirección §6.5).
        def residual(vec):
            s = step(float(vec[0]), float(vec[1]))
            if s is None:
                return np.array([10.0, 10.0], dtype=np.float64)
            return np.array([s["beta"] - vec[0], s["gamma"] - vec[1]], dtype=np.float64)
        libre_init = fit_map_iterativo(
            canon, T_min=T_min, T_max=T_max, H_min_Oe=H_min, H_max_Oe=H_max,
            tc_mode="libre", tc_fixed=None, beta_0=beta0, gamma_0=gamma0,
            max_iter=max_iter, tol_conv=tol, N_demag=0.0)
        libre_ok = bool(libre_init.get("converged"))
        intentos_auxiliares.append({"tipo": "inicializacion_libre",
                                    "inicio_punto": None, "convergio": libre_ok,
                                    "motivo": ("" if libre_ok else "no_convergio_libre")})
        guesses = [(float(beta0), float(gamma0))]
        if libre_ok:
            guesses.insert(0, (float(libre_init["beta"]), float(libre_init["gamma"])))
        for k, (b0, g0) in enumerate(guesses):
            try:
                sol = root(residual, np.array([b0, g0], dtype=np.float64),
                           method="hybr", tol=TOL_HYBR)
            except Exception:
                intentos_auxiliares.append({"tipo": "hybr", "inicio_punto": [b0, g0],
                                            "convergio": False, "motivo": "excepcion_root"})
                continue
            b_sol, g_sol = float(sol.x[0]), float(sol.x[1])
            check = step(b_sol, g_sol)
            if check is None:
                intentos_auxiliares.append({"tipo": "hybr", "inicio_punto": [b0, g0],
                                            "convergio": False, "motivo": "paso_no_evaluable"})
                continue
            resid = fp_resid(check["beta"], check["gamma"])
            if resid is not None and resid <= tol:
                check["n_iter"] = int(getattr(sol, "nfev", 1))
                check["residual_fp"] = float(resid)
                last_state = check
                converged = True
                metodo = "hybr_inicio_libre" if (k == 0 and libre_ok) else "hybr_inicio_nominal"
                intentos_auxiliares.append({"tipo": "hybr", "inicio_punto": [b0, g0],
                                            "convergio": True, "motivo": ""})
                break
            intentos_auxiliares.append({"tipo": "hybr", "inicio_punto": [b0, g0],
                                        "convergio": False, "motivo": f"residuo_{resid}"})

    if last_state is not None:
        # θ̂ = (β, γ) convergidos; reconstruir extrapolaciones y miembros en θ̂
        # (P0: no usar los de un paso consecutivo) y comprobar r_FP = ||F(θ̂)-θ̂||∞.
        b_f = float(last_state["beta"])
        g_f = float(last_state["gamma"])
        final_step = step(b_f, g_f)
        resid = fp_resid(b_f, g_f)
        base["residual_fp"] = float(resid) if resid is not None else None
        base["converged"] = bool(converged and resid is not None and resid <= tol)
        # Persistir el fallo de residuo del punto fijo (dirección §6.5): si el
        # bucle declaró convergencia por paso pero el residuo reconstruido supera
        # la tolerancia, se registra como intento fallido (p. ej. los controles de
        # continuidad 12/14/16/18 K inferiores en 30-40 kOe).
        if converged and not base["converged"] and resid is not None:
            intentos_auxiliares.append({
                "tipo": "iteracion_directa", "inicio_punto": [float(beta0), float(gamma0)],
                "convergio": False, "motivo": f"residuo_{resid:.3e}"})
        base["beta"] = b_f
        base["gamma"] = g_f
        base["Tc"] = float(tc)
        base["Tc_ms"] = float(tc)
        base["Tc_chi"] = float(tc)
        if final_step is not None:
            base["n_below"] = int(final_step["n_below"])
            base["n_above"] = int(final_step["n_above"])
            base["r2_map_mediana"] = final_step["r2_map_mediana"]
            base["r2_ms"] = final_step["r2_ms"]
            base["r2_chi"] = final_step["r2_chi"]
            base["T_below_members"] = final_step["T_below_members"]
            base["T_above_members"] = final_step["T_above_members"]
            base["bloques_below_members"] = final_step["bloques_below_members"]
            base["bloques_above_members"] = final_step["bloques_above_members"]
            base["_ms_series"] = final_step["_ms_series"]
            base["_chi_series"] = final_step["_chi_series"]

    base["soporte_exacto"] = bool(
        sorted(base["bloques_below_members"]) == esperado_below
        and sorted(base["bloques_above_members"]) == esperado_above
    )
    base["metodo"] = metodo
    base["intentos_auxiliares"] = intentos_auxiliares
    base["intentos_fallidos"] = [a for a in intentos_auxiliares if not a["convergio"]]
    base["n_intentos_auxiliares"] = int(len(intentos_auxiliares))
    base["n_intentos_fallidos"] = int(sum(1 for a in intentos_auxiliares if not a["convergio"]))
    return base


# ---------------------------------------------------------------------------
# Reestimación completa (dirección §6.3–§6.6)
# ---------------------------------------------------------------------------

def _tipo_omision(omit: Optional[float], lower: List[float], upper: List[float]) -> str:
    if omit is None:
        return "ninguna"
    if any(abs(float(t) - float(omit)) < 1e-6 for t in lower):
        return "inferior"
    if any(abs(float(t) - float(omit)) < 1e-6 for t in upper):
        return "superior"
    return "control_24K"


def reestimacion_congelada(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                           ) -> Dict[str, Any]:
    """Reestimación completa de cada omisión focal con soporte congelado exacto.

    Para cada una de las 13 isotermas focales (y el caso «ninguna»), se retiran
    todas sus filas por su **identificador primario de bloque**, se conserva
    Tc=24.00 K y se resuelve de nuevo el punto fijo completo en cada ventana. Se
    registra la identidad exacta del soporte obtenido frente al esperado (por
    bloque y por temperatura mediana), la admisibilidad, los motivos, el método
    y los intentos auxiliares (incluidos los fallidos al buscar soporte libre o
    al arrancar desde la solución de continuidad). Se ejecuta el inicio nominal
    (receta estándar) y el control de continuidad (inicio desde la solución
    completa) por separado.
    """
    lower, upper, _ = focal_members(isos, tc)
    lower_b, upper_b, _ = focal_members_bloques(isos, tc)
    _, por_bloque = bloque_por_mediana(isos)
    foc = extrapolaciones_focales(isos, tc)
    inicios = {
        "nominal": {"20-40": (BETA0, GAMMA0), "30-40": (BETA0, GAMMA0)},
        "continuidad": {"20-40": (foc["20-40"]["beta"], foc["20-40"]["gamma"]),
                        "30-40": (foc["30-40"]["beta"], foc["30-40"]["gamma"])},
    }
    filas: List[Dict[str, Any]] = []
    intentos_auxiliares: List[Dict[str, Any]] = []
    casos: List[Tuple[Optional[Any], str]] = ([(None, "ninguna")] +
        [(b, "inferior") for b in lower_b] +
        [(b, "superior") for b in upper_b])
    for omit_bloque, tipo in casos:
        omit_tk = None if omit_bloque is None else float(por_bloque[omit_bloque])
        isos_red = isos if omit_bloque is None else omitir_isoterma_bloque(isos, omit_bloque)
        lower_exp_b = [b for b in lower_b if b != omit_bloque]
        upper_exp_b = [b for b in upper_b if b != omit_bloque]
        lower_exp_t = [por_bloque[b] for b in lower_exp_b]
        upper_exp_t = [por_bloque[b] for b in upper_exp_b]
        for wname, hmin in WINDOWS:
            for init_name, inicios_ventana in inicios.items():
                b0, g0 = inicios_ventana[wname]
                res = fit_map_frozen_exact(isos_red, lower_exp_b, upper_exp_b, tc=tc,
                                           H_min=hmin, beta0=b0, gamma0=g0)
                adm, motivos = evaluate_admissibility(res)
                # P0 (validación 1, §2.3): la identidad congelada es vinculante.
                # Un soporte con un miembro exigido ausente no puede ser admisible
                # aunque los demás criterios numéricos pasen.
                soporte_exacto = bool(res["soporte_exacto"])
                if not soporte_exacto:
                    adm = False
                    motivos = list(motivos) + ["soporte_no_exacto"]
                filas.append({
                    "omision_T_K": omit_tk,
                    "omision_bloque": omit_bloque,
                    "tipo_omision": tipo,
                    "ventana": wname, "inicio": init_name,
                    "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                    "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                    "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
                    "converged": bool(res["converged"]), "admisible": bool(adm),
                    "motivos": motivos,
                    "soporte_exacto": soporte_exacto,
                    "metodo": res.get("metodo"),
                    "esperado_below": [round(float(t), 9) for t in lower_exp_t],
                    "esperado_above": [round(float(t), 9) for t in upper_exp_t],
                    "obtenido_below": [round(float(t), 9) for t in res["T_below_members"]],
                    "obtenido_above": [round(float(t), 9) for t in res["T_above_members"]],
                    "esperado_bloques_below": sorted(lower_exp_b),
                    "esperado_bloques_above": sorted(upper_exp_b),
                    "obtenido_bloques_below": sorted(res["bloques_below_members"]),
                    "obtenido_bloques_above": sorted(res["bloques_above_members"]),
                    "intentos_fallidos": res["intentos_fallidos"],
                    "n_intentos_fallidos": int(res["n_intentos_fallidos"]),
                    "n_intentos_auxiliares": int(res["n_intentos_auxiliares"]),
                    "r2_map_mediana": float(res["r2_map_mediana"]),
                    "r2_ms": float(res["r2_ms"]), "r2_chi": float(res["r2_chi"]),
                })
                for a in res["intentos_auxiliares"]:
                    intentos_auxiliares.append({
                        "omision_T_K": omit_tk,
                        "omision_bloque": omit_bloque,
                        "tipo_omision": tipo,
                        "ventana": wname, "inicio": init_name,
                        **a,
                    })
    return {"filas": filas,
            "lower_members": [round(float(t), 9) for t in lower],
            "upper_members": [round(float(t), 9) for t in upper],
            "lower_bloques": lower_b,
            "upper_bloques": upper_b,
            "intentos_auxiliares": intentos_auxiliares}


def reestimacion_adaptativa(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                            ) -> Dict[str, Any]:
    """Reestimación con la selección térmica adaptativa original (§6.4).

    Registra entrada, salida y eventual sustitución de miembros. Se añade como
    control la omisión del bloque próximo a 24 K que figura en las rectas de
    Arrott y carece de asignación térmica en el caso focal.
    """
    lower, upper, proximo = focal_members(isos, tc)
    filas: List[Dict[str, Any]] = []
    casos: List[Tuple[Optional[float], str]] = ([(None, "ninguna")] +
        [(float(t), "inferior") for t in lower] +
        [(float(t), "superior") for t in upper] +
        [(float(t), "control_24K") for t in proximo])
    for omit, tipo in casos:
        isos_red = isos if omit is None else omitir_isoterma(isos, omit)
        for wname, hmin in WINDOWS:
            res = fit_map_iterativo(isos_red, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin,
                                    H_max_Oe=H_MAX, tc_mode="fijo_impreso", tc_fixed=tc)
            adm, motivos = evaluate_admissibility(res)
            below_out = [round(float(t), 9) for t in res.get("T_below_members", [])]
            above_out = [round(float(t), 9) for t in res.get("T_above_members", [])]
            # soporte de entrada (antes de reestimar) para esta omisión
            if omit is None:
                below_in = [round(float(t), 9) for t in lower]
                above_in = [round(float(t), 9) for t in upper]
            elif tipo == "inferior":
                below_in = [round(float(t), 9) for t in lower if abs(float(t) - float(omit)) > 1e-6]
                above_in = [round(float(t), 9) for t in upper]
            elif tipo == "superior":
                below_in = [round(float(t), 9) for t in lower]
                above_in = [round(float(t), 9) for t in upper if abs(float(t) - float(omit)) > 1e-6]
            else:  # control_24K
                below_in = [round(float(t), 9) for t in lower]
                above_in = [round(float(t), 9) for t in upper]
            sustituido = bool(sorted(below_in) != sorted(below_out) or sorted(above_in) != sorted(above_out))
            filas.append({
                "omision_T_K": (None if omit is None else float(omit)),
                "tipo_omision": tipo,
                "ventana": wname,
                "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                "residual_fp": float(res["residual_fp"]) if res.get("residual_fp") is not None else None,
                "converged": bool(res["converged"]), "admisible": bool(adm),
                "motivos": motivos,
                "soporte_entrada_below": below_in,
                "soporte_entrada_above": above_in,
                "soporte_salida_below": below_out,
                "soporte_salida_above": above_out,
                "sustituido": bool(sustituido),
                "r2_map_mediana": float(res["r2_map_mediana"]),
                "r2_ms": float(res["r2_ms"]), "r2_chi": float(res["r2_chi"]),
            })
    return {"filas": filas,
            "lower_members": [round(float(t), 9) for t in lower],
            "upper_members": [round(float(t), 9) for t in upper],
            "control_24K_members": [round(float(t), 9) for t in proximo]}


# ---------------------------------------------------------------------------
# Multiplicidad focal y de las omisiones (dirección §6.6)
# ---------------------------------------------------------------------------

def multiplicidad_omitida(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                          ) -> Dict[str, Any]:
    """Raíces admisibles por ventana (9 semillas) para el caso focal y cada omisión.

    Conserva el orden de semillas establecido en v0.12 y agrupa por identidad de
    soporte y proximidad de exponentes (≤ 1e-3), devolviendo el primer
    representante admisible de cada grupo.
    """
    from ._bloques import SEMILLAS_HYBR, _build_filtered, agrupar_raices_por_soporte
    from ._map import _solve_map_fixed_point_root, soporte_members

    lower, upper, _ = focal_members(isos, tc)
    filas: List[Dict[str, Any]] = []
    casos = [(None, "ninguna")] + [(float(t), _tipo_omision(float(t), lower, upper)) for t in lower + upper]
    for omit, tipo in casos:
        isos_red = isos if omit is None else omitir_isoterma(isos, omit)
        for wname, hmin in WINDOWS:
            filtered = _build_filtered(isos_red, hmin, H_MAX)
            for sid, b0, g0 in SEMILLAS_HYBR:
                res = _solve_map_fixed_point_root(filtered, [(float(b0), float(g0))],
                                                  "fijo_impreso", tc, tc, 1e-4)
                if res is None:
                    filas.append({"omision_T_K": (None if omit is None else float(omit)),
                                  "tipo_omision": tipo, "ventana": wname, "semilla": sid,
                                  "converged": False, "beta": None, "gamma": None,
                                  "n_below": None, "n_above": None, "residual_fp": None,
                                  "soporte": None, "admisible": False, "motivos": [],
                                  "T_below_members": [], "T_above_members": []})
                    continue
                spec = dict(res)
                spec["estimador"] = "MAP_iterativo"
                spec["T_min"] = float(T_MIN)
                spec["T_max"] = float(T_MAX)
                resid = res.get("residual_fp")
                spec["residual_fp"] = float(resid) if resid is not None else None
                spec["converged"] = bool(resid is not None and resid <= 1e-4)
                adm, motivos = evaluate_admissibility(spec)
                mem = soporte_members(res)
                filas.append({"omision_T_K": (None if omit is None else float(omit)),
                              "tipo_omision": tipo, "ventana": wname, "semilla": sid,
                              "converged": bool(spec["converged"]),
                              "beta": float(res["beta"]), "gamma": float(res["gamma"]),
                              "n_below": int(res.get("n_below", 0)),
                              "n_above": int(res.get("n_above", 0)),
                              "residual_fp": spec["residual_fp"],
                              "soporte": f"{int(res['n_below'])}/{int(res['n_above'])}",
                              "admisible": bool(adm), "motivos": motivos,
                              "T_below_members": mem["T_below_members"],
                              "T_above_members": mem["T_above_members"]})

    # P0 (validación 1, §2.5): ejecutar realmente la agrupación de semillas por
    # (omisión, ventana) — identidad de miembros + distancia ‖(Δβ, Δγ)‖∞ ≤ 1e-3 —
    # y conservar representantes, pertenencia, fallos y motivos.
    grupos: List[Dict[str, Any]] = []
    combos_sin_grupo: List[Dict[str, Any]] = []
    por_combo: Dict[Any, List[Dict[str, Any]]] = {}
    for f in filas:
        por_combo.setdefault((f["omision_T_K"], f["tipo_omision"], f["ventana"]), []).append(f)
    for (omit, tipo, wname), rows in sorted(por_combo.items(),
                                            key=lambda kv: (kv[0][0] is None, kv[0][0] or 0.0, kv[0][2])):
        gs = agrupar_raices_por_soporte(rows)
        if not gs:
            combos_sin_grupo.append({"omision_T_K": omit, "tipo_omision": tipo, "ventana": wname})
        for g in gs:
            grupos.append({"omision_T_K": omit, "tipo_omision": tipo, "ventana": wname, **g})

    n_intentos = len(filas)
    n_admisibles = sum(1 for f in filas if f["admisible"])
    n_combos = len(por_combo)
    n_combos_con_grupo = n_combos - len(combos_sin_grupo)
    return {"filas": filas, "grupos": grupos, "combos_sin_grupo": combos_sin_grupo,
            "n_intentos": n_intentos, "n_admisibles": n_admisibles,
            "n_combos": n_combos, "n_combos_con_grupo": n_combos_con_grupo}


# ---------------------------------------------------------------------------
# Comparación pareada por omisión, modalidad e inicialización (dirección §6.3–§6.6)
# ---------------------------------------------------------------------------

def comparacion_pareada(isos: Sequence[Dict[str, Any]], tc: float = TC_FOCAL
                        ) -> Dict[str, Any]:
    """Tabla pareada Δβ, Δγ por omisión, modalidad e inicialización.

    Para cada omisión (y modalidad congelada/adaptativa e inicialización) calcula
    Δβ = β₃₀ − β₂₀ y Δγ = γ₃₀ − γ₂₀, el cambio respecto del caso completo de la
    misma modalidad/inicialización, la identidad de soporte, la comparabilidad
    (ambas ventanas admisibles y, en la congelada, con soporte exacto) y el
    motivo de exclusión cuando no es comparable.
    """
    cong = reestimacion_congelada(isos, tc)
    adap = reestimacion_adaptativa(isos, tc)

    def _baseline(filas: List[Dict[str, Any]], inicio: Optional[str]) -> Dict[str, Optional[float]]:
        base = {}
        for f in filas:
            if f["tipo_omision"] != "ninguna":
                continue
            if inicio is not None and f.get("inicio") != inicio:
                continue
            base[f["ventana"]] = f
        if "20-40" not in base or "30-40" not in base:
            return {"db": None, "dg": None}
        return {
            "db": float(base["30-40"]["beta"]) - float(base["20-40"]["beta"]),
            "dg": float(base["30-40"]["gamma"]) - float(base["20-40"]["gamma"]),
        }

    baselines = {
        ("congelada", "nominal"): _baseline(cong["filas"], "nominal"),
        ("congelada", "continuidad"): _baseline(cong["filas"], "continuidad"),
        ("adaptativa", None): _baseline(adap["filas"], None),
    }

    def _parear(filas: List[Dict[str, Any]], modalidad: str, inicio: Optional[str]) -> List[Dict[str, Any]]:
        por: Dict[Any, Dict[str, Any]] = {}
        for f in filas:
            if inicio is not None and f.get("inicio") != inicio:
                continue
            key = (f["omision_T_K"], f["tipo_omision"])
            por.setdefault(key, {})[f["ventana"]] = f
        base = baselines[(modalidad, inicio)]
        out: List[Dict[str, Any]] = []
        for key in sorted(por.keys(), key=lambda k: (k[0] is None, k[0] or 0.0)):
            w = por[key]
            r20 = w.get("20-40")
            r30 = w.get("30-40")
            if r20 is None or r30 is None:
                continue
            comparable = bool(r20["admisible"] and r30["admisible"])
            if modalidad == "congelada":
                comparable = comparable and bool(r20["soporte_exacto"]) and bool(r30["soporte_exacto"])
            db = (float(r30["beta"]) - float(r20["beta"])
                  if r20["beta"] is not None and r30["beta"] is not None else None)
            dg = (float(r30["gamma"]) - float(r20["gamma"])
                  if r20["gamma"] is not None and r30["gamma"] is not None else None)
            cambio_db = (db - base["db"]) if (db is not None and base["db"] is not None) else None
            cambio_dg = (dg - base["dg"]) if (dg is not None and base["dg"] is not None) else None
            motivo = None
            if not comparable:
                m20 = r20.get("motivos") or []
                m30 = r30.get("motivos") or []
                if modalidad == "congelada" and not (r20.get("soporte_exacto") and r30.get("soporte_exacto")):
                    m20 = list(m20) + ["soporte_no_exacto"]
                    m30 = list(m30) + ["soporte_no_exacto"]
                motivo = "; ".join(sorted(set(map(str, list(m20) + list(m30)))))
            out.append({
                "modalidad": modalidad, "inicio": (inicio or ""),
                "omision_T_K": key[0], "tipo_omision": key[1],
                "beta_20": r20["beta"], "beta_30": r30["beta"],
                "gamma_20": r20["gamma"], "gamma_30": r30["gamma"],
                "delta_beta": db, "delta_gamma": dg,
                "cambio_delta_beta": cambio_db, "cambio_delta_gamma": cambio_dg,
                "n_below_20": r20["n_below"], "n_above_20": r20["n_above"],
                "n_below_30": r30["n_below"], "n_above_30": r30["n_above"],
                "soporte_exacto_20": r20.get("soporte_exacto"),
                "soporte_exacto_30": r30.get("soporte_exacto"),
                "comparable": comparable, "motivo_exclusion": motivo,
            })
        return out

    filas_pareadas = (_parear(cong["filas"], "congelada", "nominal")
                      + _parear(cong["filas"], "congelada", "continuidad")
                      + _parear(adap["filas"], "adaptativa", None))

    def _focal_comparables(modalidad, inicio):
        return sum(1 for f in filas_pareadas
                   if f["modalidad"] == modalidad and f["inicio"] == (inicio or "")
                   and f["tipo_omision"] in ("inferior", "superior") and f["comparable"])

    return {
        "filas": filas_pareadas,
        "n_congelada_nominal_comparables": _focal_comparables("congelada", "nominal"),
        "n_congelada_continuidad_comparables": _focal_comparables("congelada", "continuidad"),
        "n_adaptativa_comparables": _focal_comparables("adaptativa", None),
        "adaptativa_no_comparables": [f for f in filas_pareadas
                                       if f["modalidad"] == "adaptativa"
                                       and f["tipo_omision"] in ("inferior", "superior")
                                       and not f["comparable"]],
    }
