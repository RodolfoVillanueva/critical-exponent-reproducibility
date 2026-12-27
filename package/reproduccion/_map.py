# -*- coding: utf-8 -*-
"""Operador MAP (Modified Arrott Plot iterativo) reimplementado de manera
autónoma y determinista a partir de `motor/motor_ksys.py` (congelado).

Incluye: ajuste iterativo, soporte congelado (F1), sensibilidad a semillas,
admisibilidad D-v2.7, corrección desmagnetizante CGS y barrido de Tc.
Ninguna cifra se escribe a mano.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar, root

from ._comun import _ols, canonicalize_isotherms, compute_internal_field_cgs, _validate_demag_cgs

# Parámetros efectivos D6 / D-v2.7 (prereg_ksys_v2.json + especificación §7.3)
BETA0, GAMMA0 = 0.365, 1.386
MAX_ITER = 100
TOL_FP = 1e-4
TOL_HYBR = 1e-5
DB_MAX, DG_MAX = 0.20, 0.40
R2_MAP_MIN = 0.995
R2_MS_MIN = 0.99
R2_CHI_MIN = 0.99
MIN_BRANCH = 3
BETA_RANGE = (0.02, 5.0)
GAMMA_RANGE = (0.05, 10.0)


# ---------------------------------------------------------------------------
# D-v2.7 admisibilidad
# ---------------------------------------------------------------------------

def evaluate_admissibility(spec: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Criterios D-v2.7 (idénticos a D5) para MAP."""
    reasons: List[str] = []
    if not spec.get("converged", False):
        reasons.append("no_convergio")
    beta = spec.get("beta", float("nan"))
    gamma = spec.get("gamma", float("nan"))
    tc = spec.get("Tc", float("nan"))
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (beta, gamma, tc)):
        reasons.append("parametros_no_finitos")
    if not (isinstance(beta, (int, float)) and math.isfinite(beta) and beta > 0.0):
        reasons.append("beta_no_positivo")
    if not (isinstance(gamma, (int, float)) and math.isfinite(gamma) and gamma > 0.0):
        reasons.append("gamma_no_positivo")
    t_min = float(spec["T_min"])
    t_max = float(spec["T_max"])
    if not (isinstance(tc, (int, float)) and math.isfinite(tc) and t_min < tc < t_max):
        reasons.append("Tc_fuera_de_ventana")
    if int(spec.get("n_below", 0)) < MIN_BRANCH:
        reasons.append("n_below_menor_3")
    if int(spec.get("n_above", 0)) < MIN_BRANCH:
        reasons.append("n_above_menor_3")
    r2_map = spec.get("r2_map_mediana", float("nan"))
    r2_ms = spec.get("r2_ms", float("nan"))
    r2_chi = spec.get("r2_chi", float("nan"))
    if not (isinstance(r2_map, (int, float)) and math.isfinite(r2_map) and r2_map >= R2_MAP_MIN):
        reasons.append("r2_map_mediana_bajo")
    if not (isinstance(r2_ms, (int, float)) and math.isfinite(r2_ms) and r2_ms >= R2_MS_MIN):
        reasons.append("r2_ms_bajo")
    if not (isinstance(r2_chi, (int, float)) and math.isfinite(r2_chi) and r2_chi >= R2_CHI_MIN):
        reasons.append("r2_chi_bajo")
    return len(reasons) == 0, reasons


def apply_demag(
    isotherms: Sequence[Dict[str, Any]],
    N_demag: float,
    rho_g_cm3: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """H_int = H_a - 4*pi*rho*N*M; reordena por campo interno."""
    _validate_demag_cgs(N_demag, rho_g_cm3)
    n_val = float(N_demag)
    canon = canonicalize_isotherms(isotherms)
    if n_val == 0.0:
        return [{"T_K": float(iso["T_K"]), "H_Oe": iso["H_Oe"].copy(), "M": iso["M"].copy()}
                for iso in canon]
    out: List[Dict[str, Any]] = []
    for iso in canon:
        h_int = compute_internal_field_cgs(iso["H_Oe"], iso["M"], n_val, rho_g_cm3)
        m_arr = iso["M"].copy()
        order = np.lexsort((m_arr, h_int))
        out.append({"T_K": float(iso["T_K"]), "H_Oe": h_int[order], "M": m_arr[order]})
    out.sort(key=lambda d: d["T_K"])
    return out


# ---------------------------------------------------------------------------
# Paso único del operador MAP
# ---------------------------------------------------------------------------

def _find_zero_crossing_tc(iso_fits, tc_hint):
    crossings: List[float] = []
    for i in range(len(iso_fits) - 1):
        t1, a1 = iso_fits[i][0], iso_fits[i][1]
        t2, a2 = iso_fits[i + 1][0], iso_fits[i + 1][1]
        if a1 > 0.0 and a2 <= 0.0 and (a2 - a1) != 0.0:
            crossings.append(float(t1 + (0.0 - a1) * (t2 - t1) / (a2 - a1)))
    if not crossings:
        return None
    return min(crossings, key=lambda c: abs(c - tc_hint))


def _fit_power_laws_fixed_tc(T_b, Ms, T_a, chi, tc_ms, tc_chi):
    dt_b = tc_ms - T_b
    dt_a = T_a - tc_chi
    if np.any(dt_b <= 0.0) or np.any(dt_a <= 0.0) or np.any(Ms <= 0.0) or np.any(chi <= 0.0):
        return None
    fb = _ols(np.log(dt_b), np.log(Ms))
    fg = _ols(np.log(dt_a), np.log(chi))
    if not (math.isfinite(fb["slope"]) and math.isfinite(fg["slope"])):
        return None
    return {
        "beta": float(fb["slope"]),
        "gamma": float(fg["slope"]),
        "r2_ms": float(fb["r2"]),
        "r2_chi": float(fg["r2"]),
        "rss_norm": 0.5 * (fb["rss"] / max(fb["n"], 1) + fg["rss"] / max(fg["n"], 1)),
    }


def _map_single_step(filtered_isos, b_curr, g_curr, tc_mode, tc_fixed, tc_hint):
    if not (BETA_RANGE[0] < b_curr < BETA_RANGE[1] and GAMMA_RANGE[0] < g_curr < GAMMA_RANGE[1]):
        return None
    iso_fits: List[Tuple[float, float, float, float]] = []
    for t_k, h_int, m_ok in filtered_isos:
        ratio = h_int / m_ok
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x = np.power(ratio, 1.0 / g_curr)
            y = np.power(m_ok, 1.0 / b_curr)
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            continue
        fit = _ols(x, y)
        if math.isfinite(fit["slope"]) and math.isfinite(fit["intercept"]):
            iso_fits.append((t_k, fit["intercept"], fit["slope"], fit["r2"]))
    if len(iso_fits) < 6:
        return None
    r2_med = float(np.median([r[3] for r in iso_fits]))

    if tc_mode == "fijo_impreso":
        tc_split = float(tc_fixed)
    elif tc_mode == "intercepto_KF" and isinstance(tc_fixed, tuple):
        tc_split = 0.5 * (float(tc_fixed[0]) + float(tc_fixed[1]))
    else:
        tc_zero = _find_zero_crossing_tc(iso_fits, tc_hint)
        if tc_zero is None:
            return None
        tc_split = tc_zero

    T_b_list, Ms_list, T_a_list, chi_list = [], [], [], []
    for t_k, a_int, b_slope, _ in iso_fits:
        if t_k < tc_split - 1e-9 and a_int > 0.0:
            T_b_list.append(t_k)
            Ms_list.append(a_int ** b_curr)
        elif t_k > tc_split + 1e-9 and a_int < 0.0 and b_slope > 0.0:
            T_a_list.append(t_k)
            chi_list.append((-a_int / b_slope) ** g_curr)
    if len(T_b_list) < 3 or len(T_a_list) < 3:
        return None
    T_b = np.array(T_b_list, dtype=np.float64)
    Ms = np.array(Ms_list, dtype=np.float64)
    T_a = np.array(T_a_list, dtype=np.float64)
    chi = np.array(chi_list, dtype=np.float64)

    if tc_mode == "fijo_impreso":
        tc_ms = tc_chi = tc_new = float(tc_fixed)
        pl = _fit_power_laws_fixed_tc(T_b, Ms, T_a, chi, tc_ms, tc_chi)
    elif tc_mode == "libre":
        lo_bound = float(np.max(T_b)) + 1e-6
        hi_bound = float(np.min(T_a)) - 1e-6
        if hi_bound <= lo_bound:
            return None

        def _obj(tc_cand):
            res = _fit_power_laws_fixed_tc(T_b, Ms, T_a, chi, tc_cand, tc_cand)
            return res["rss_norm"] if res is not None else 1e30

        opt = minimize_scalar(_obj, bounds=(lo_bound, hi_bound), method="bounded")
        tc_new = float(opt.x)
        tc_ms = tc_chi = tc_new
        pl = _fit_power_laws_fixed_tc(T_b, Ms, T_a, chi, tc_ms, tc_chi)
    else:
        raise ValueError(tc_mode)

    if pl is None:
        return None
    b_new, g_new = pl["beta"], pl["gamma"]
    if not (math.isfinite(b_new) and math.isfinite(g_new) and b_new > 0.0 and g_new > 0.0):
        return None
    return {
        "beta": float(b_new), "gamma": float(g_new), "Tc": float(tc_new),
        "Tc_ms": float(tc_ms), "Tc_chi": float(tc_chi),
        "n_below": int(len(T_b)), "n_above": int(len(T_a)),
        "r2_map_mediana": r2_med, "r2_ms": float(pl["r2_ms"]),
        "r2_chi": float(pl["r2_chi"]),
        "_ms_series": (T_b, Ms), "_chi_series": (T_a, chi),
        "T_below_members": [float(t) for t in T_b],
        "T_above_members": [float(t) for t in T_a],
    }


def _map_fixed_point_residual(filtered_isos, beta, gamma, tc_mode, tc_fixed, tc_hint):
    step = _map_single_step(filtered_isos, beta, gamma, tc_mode, tc_fixed, tc_hint)
    if step is None:
        return None
    return float(max(abs(step["beta"] - beta), abs(step["gamma"] - gamma)))


def _solve_map_fixed_point_root(filtered_isos, init_guesses, tc_mode, tc_fixed, tc_hint, tol_conv):
    def _residual(vec):
        step = _map_single_step(filtered_isos, float(vec[0]), float(vec[1]), tc_mode, tc_fixed, tc_hint)
        if step is None:
            return np.array([10.0, 10.0], dtype=np.float64)
        return np.array([step["beta"] - vec[0], step["gamma"] - vec[1]], dtype=np.float64)

    for b0, g0 in init_guesses:
        try:
            sol = root(_residual, np.array([b0, g0], dtype=np.float64), method="hybr", tol=TOL_HYBR)
        except Exception:
            continue
        b_sol, g_sol = float(sol.x[0]), float(sol.x[1])
        check = _map_single_step(filtered_isos, b_sol, g_sol, tc_mode, tc_fixed, tc_hint)
        if check is None:
            continue
        resid = _map_fixed_point_residual(filtered_isos, check["beta"], check["gamma"], tc_mode, tc_fixed, tc_hint)
        if resid is not None and resid <= tol_conv:
            check["n_iter"] = int(getattr(sol, "nfev", 1))
            check["residual_fp"] = float(resid)
            return check
    return None


def fit_map_iterativo(
    isotherms, T_min, T_max, H_min_Oe, H_max_Oe,
    tc_mode="libre", tc_fixed=None, beta_0=BETA0, gamma_0=GAMMA0,
    max_iter=MAX_ITER, tol_conv=TOL_FP, N_demag=0.0, rho_g_cm3=None,
    filter_on_internal_field=True,
) -> Dict[str, Any]:
    """Modified Arrott Plot iterativo (Pramanik-Banerjee)."""
    _validate_demag_cgs(N_demag, rho_g_cm3)
    canon = canonicalize_isotherms(isotherms)
    sub = [iso for iso in canon if T_min - 1e-9 <= iso["T_K"] <= T_max + 1e-9]
    tc_hint = float(tc_fixed) if tc_fixed is not None else 0.5 * (T_min + T_max)

    out: Dict[str, Any] = {
        "estimador": "MAP_iterativo", "T_min": float(T_min), "T_max": float(T_max),
        "H_min_Oe": float(H_min_Oe), "H_max_Oe": float(H_max_Oe),
        "tc_mode": tc_mode, "N_demag": float(N_demag),
        "rho_g_cm3": float(rho_g_cm3) if rho_g_cm3 is not None else None,
        "converged": False, "residual_fp": None, "n_iter": 0,
        "beta": float("nan"), "gamma": float("nan"), "Tc": float("nan"),
        "Tc_ms": float("nan"), "Tc_chi": float("nan"), "n_below": 0, "n_above": 0,
        "r2_map_mediana": float("nan"), "r2_ms": float("nan"), "r2_chi": float("nan"),
        "_ms_series": None, "_chi_series": None,
    }
    if tc_mode == "fijo_impreso" and tc_fixed is None:
        return out
    if len(sub) < 6:
        return out

    filtered_isos: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for iso in sub:
        H = iso["H_Oe"]
        M = iso["M"]
        if filter_on_internal_field:
            h_int_full = compute_internal_field_cgs(H, M, N_demag, rho_g_cm3)
            mask = ((h_int_full >= H_min_Oe - 1e-9) & (h_int_full <= H_max_Oe + 1e-9)
                    & (h_int_full > 0.0) & (M > 0.0))
            if int(np.sum(mask)) < 3:
                continue
            filtered_isos.append((iso["T_K"], h_int_full[mask], M[mask]))
        else:
            mask = (H >= H_min_Oe - 1e-9) & (H <= H_max_Oe + 1e-9) & (M > 0.0)
            if int(np.sum(mask)) < 3:
                continue
            h_ok, m_ok = H[mask], M[mask]
            h_int = compute_internal_field_cgs(h_ok, m_ok, N_demag, rho_g_cm3)
            pos = h_int > 0.0
            if int(np.sum(pos)) < 3:
                continue
            filtered_isos.append((iso["T_K"], h_int[pos], m_ok[pos]))
    if len(filtered_isos) < 6:
        return out

    if tc_mode == "intercepto_KF":
        libre_pre = fit_map_iterativo(
            canon, T_min=T_min, T_max=T_max, H_min_Oe=H_min_Oe, H_max_Oe=H_max_Oe,
            tc_mode="libre", tc_fixed=tc_fixed, beta_0=beta_0, gamma_0=gamma_0,
            max_iter=max_iter, tol_conv=tol_conv, N_demag=N_demag, rho_g_cm3=rho_g_cm3,
            filter_on_internal_field=filter_on_internal_field)
        if not libre_pre.get("converged"):
            return out
        from ._comun import _ols as _o  # noqa: F401 (no usado; KF requiere Ms/chi)
        return out  # intercepto_KF no es necesario para los bloques focales v0.12

    b_curr, g_curr = float(beta_0), float(gamma_0)
    converged = False
    last_state: Optional[Dict[str, Any]] = None
    for it in range(1, max_iter + 1):
        step = _map_single_step(filtered_isos, b_curr, g_curr, tc_mode, tc_fixed, tc_hint)
        if step is None:
            break
        step["n_iter"] = it
        last_state = step
        b_new, g_new = step["beta"], step["gamma"]
        if max(abs(b_new - b_curr), abs(g_new - g_curr)) < tol_conv:
            converged = True
            break
        db = max(-DB_MAX, min(DB_MAX, b_new - b_curr))
        dg = max(-DG_MAX, min(DG_MAX, g_new - g_curr))
        b_curr = b_curr + db
        g_curr = g_curr + dg

    if not converged:
        guesses = [(float(beta_0), float(gamma_0))]
        if tc_mode == "fijo_impreso":
            libre_init = fit_map_iterativo(
                canon, T_min=T_min, T_max=T_max, H_min_Oe=H_min_Oe, H_max_Oe=H_max_Oe,
                tc_mode="libre", tc_fixed=tc_fixed, beta_0=beta_0, gamma_0=gamma_0,
                max_iter=max_iter, tol_conv=tol_conv, N_demag=N_demag, rho_g_cm3=rho_g_cm3,
                filter_on_internal_field=filter_on_internal_field)
            if libre_init.get("converged"):
                guesses.insert(0, (float(libre_init["beta"]), float(libre_init["gamma"])))
        fp = _solve_map_fixed_point_root(filtered_isos, guesses, tc_mode, tc_fixed, tc_hint, tol_conv)
        if fp is not None:
            last_state = fp
            converged = True

    if last_state is not None:
        beta_f, gamma_f = float(last_state["beta"]), float(last_state["gamma"])
        if tc_mode == "fijo_impreso":
            # P0 (validación 1, §2.2): reconstruir miembros, extrapolaciones y R² en
            # los parámetros finales (β_f, γ_f). `last_state` puede corresponder al
            # paso previo del operador (miembros evaluados en β_curr, γ_curr, una
            # iteración por detrás de la solución devuelta). El residuo se comprueba
            # sobre el paso reconstruido, no sobre un paso consecutivo.
            final_step = _map_single_step(filtered_isos, beta_f, gamma_f, tc_mode, tc_fixed, tc_hint)
            if final_step is not None:
                resid = float(max(abs(final_step["beta"] - beta_f), abs(final_step["gamma"] - gamma_f)))
                out["beta"] = beta_f
                out["gamma"] = gamma_f
                out["Tc"] = float(final_step["Tc"])
                out["Tc_ms"] = float(final_step["Tc_ms"])
                out["Tc_chi"] = float(final_step["Tc_chi"])
                out["n_below"] = int(final_step["n_below"])
                out["n_above"] = int(final_step["n_above"])
                out["r2_map_mediana"] = float(final_step["r2_map_mediana"])
                out["r2_ms"] = float(final_step["r2_ms"])
                out["r2_chi"] = float(final_step["r2_chi"])
                out["_ms_series"] = final_step["_ms_series"]
                out["_chi_series"] = final_step["_chi_series"]
                out["T_below_members"] = final_step["T_below_members"]
                out["T_above_members"] = final_step["T_above_members"]
                out["residual_fp"] = resid
                out["n_iter"] = int(last_state.get("n_iter", 0))
                out["converged"] = bool(converged and resid <= tol_conv)
            else:
                out["residual_fp"] = None
                out["converged"] = False
        else:
            # modo libre/KF: conservar el comportamiento de v0.12 (sin reoptimizar
            # la temperatura crítica de la solución devuelta).
            resid = _map_fixed_point_residual(filtered_isos, beta_f, gamma_f, tc_mode, tc_fixed, tc_hint)
            last_state["residual_fp"] = float(resid) if resid is not None else None
            final_converged = bool(converged and resid is not None and resid <= tol_conv)
            out.update(last_state)
            out["converged"] = bool(final_converged)
    return out


# ---------------------------------------------------------------------------
# Soporte congelado (F1)
# ---------------------------------------------------------------------------

def _map_single_step_frozen(filtered_isos, b_curr, g_curr, tc_fixed, lower_nominals, upper_nominals):
    if not (BETA_RANGE[0] < b_curr < BETA_RANGE[1] and GAMMA_RANGE[0] < g_curr < GAMMA_RANGE[1]):
        return None
    lower = set(lower_nominals)
    upper = set(upper_nominals)
    iso_fits = []
    for t_k, h_int, m_ok in filtered_isos:
        ratio = h_int / m_ok
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x = np.power(ratio, 1.0 / g_curr)
            y = np.power(m_ok, 1.0 / b_curr)
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
            continue
        fit = _ols(x, y)
        if math.isfinite(fit["slope"]) and math.isfinite(fit["intercept"]):
            iso_fits.append((t_k, fit["intercept"], fit["slope"], fit["r2"]))
    if len(iso_fits) < 6:
        return None
    r2_med = float(np.median([r[3] for r in iso_fits]))
    tc_split = float(tc_fixed)
    T_b_list, Ms_list, T_a_list, chi_list = [], [], [], []
    for t_k, a_int, b_slope, _ in iso_fits:
        nom = int(round(t_k))
        if nom in lower and a_int > 0.0:
            T_b_list.append(t_k)
            Ms_list.append(a_int ** b_curr)
        elif nom in upper and a_int < 0.0 and b_slope > 0.0:
            T_a_list.append(t_k)
            chi_list.append((-a_int / b_slope) ** g_curr)
    if len(T_b_list) < 3 or len(T_a_list) < 3:
        return None
    T_b = np.array(T_b_list, dtype=np.float64)
    Ms = np.array(Ms_list, dtype=np.float64)
    T_a = np.array(T_a_list, dtype=np.float64)
    chi = np.array(chi_list, dtype=np.float64)
    pl = _fit_power_laws_fixed_tc(T_b, Ms, T_a, chi, tc_split, tc_split)
    if pl is None:
        return None
    b_new, g_new = pl["beta"], pl["gamma"]
    if not (math.isfinite(b_new) and math.isfinite(g_new) and b_new > 0.0 and g_new > 0.0):
        return None
    return {
        "beta": float(b_new), "gamma": float(g_new), "Tc": float(tc_split),
        "Tc_ms": float(tc_split), "Tc_chi": float(tc_split),
        "n_below": int(len(T_b)), "n_above": int(len(T_a)),
        "r2_map_mediana": r2_med, "r2_ms": float(pl["r2_ms"]),
        "r2_chi": float(pl["r2_chi"]),
        "_ms_series": (T_b, Ms), "_chi_series": (T_a, chi),
        "T_below_members": [float(t) for t in T_b],
        "T_above_members": [float(t) for t in T_a],
    }


def fit_map_frozen(isos, lower_nominals, upper_nominals, T_min, T_max, H_min, H_max,
                   tc, beta0, gamma0, max_iter, tol):
    """MAP con soporte estrictamente congelado por bloque nominal."""
    canon = canonicalize_isotherms(isos)
    sub = [iso for iso in canon if T_min - 1e-9 <= iso["T_K"] <= T_max + 1e-9]
    filtered = []
    for iso in sub:
        H = iso["H_Oe"]
        M = iso["M"]
        mask = (H >= H_min - 1e-9) & (H <= H_max + 1e-9) & (M > 0.0)
        if int(np.sum(mask)) < 3:
            continue
        filtered.append((iso["T_K"], H[mask], M[mask]))
    base = {
        "estimador": "MAP_iterativo", "T_min": float(T_min), "T_max": float(T_max),
        "H_min_Oe": float(H_min), "H_max_Oe": float(H_max), "tc_mode": "fijo_impreso",
        "N_demag": 0.0, "converged": False, "residual_fp": None, "n_iter": 0,
        "beta": float("nan"), "gamma": float("nan"), "Tc": float(tc),
        "Tc_ms": float("nan"), "Tc_chi": float("nan"), "n_below": 0, "n_above": 0,
        "r2_map_mediana": float("nan"), "r2_ms": float("nan"), "r2_chi": float("nan"),
    }
    if len(filtered) < 6:
        return base

    def step(b, g):
        return _map_single_step_frozen(filtered, b, g, tc, lower_nominals, upper_nominals)

    def residual(vec):
        s = step(float(vec[0]), float(vec[1]))
        if s is None:
            return np.array([10.0, 10.0], dtype=np.float64)
        return np.array([s["beta"] - vec[0], s["gamma"] - vec[1]], dtype=np.float64)

    def fp_resid(beta, gamma):
        s = step(float(beta), float(gamma))
        if s is None:
            return None
        return float(max(abs(s["beta"] - beta), abs(s["gamma"] - gamma)))

    b_curr, g_curr = float(beta0), float(gamma0)
    converged = False
    last_state = None
    for it in range(1, max_iter + 1):
        s = step(b_curr, g_curr)
        if s is None:
            break
        s["n_iter"] = it
        last_state = s
        b_new, g_new = s["beta"], s["gamma"]
        if max(abs(b_new - b_curr), abs(g_new - g_curr)) < tol:
            converged = True
            break
        db = max(-DB_MAX, min(DB_MAX, b_new - b_curr))
        dg = max(-DG_MAX, min(DG_MAX, g_new - g_curr))
        b_curr = b_curr + db
        g_curr = g_curr + dg

    if not converged:
        libre_init = fit_map_iterativo(
            canon, T_min=T_min, T_max=T_max, H_min_Oe=H_min, H_max_Oe=H_max,
            tc_mode="libre", tc_fixed=None, beta_0=beta0, gamma_0=gamma0,
            max_iter=max_iter, tol_conv=tol, N_demag=0.0)
        guesses = [(float(beta0), float(gamma0))]
        if libre_init.get("converged"):
            guesses.insert(0, (float(libre_init["beta"]), float(libre_init["gamma"])))
        for b0, g0 in guesses:
            try:
                sol = root(residual, np.array([b0, g0], dtype=np.float64), method="hybr", tol=tol * 0.1)
            except Exception:
                continue
            b_sol, g_sol = float(sol.x[0]), float(sol.x[1])
            check = step(b_sol, g_sol)
            if check is None:
                continue
            resid = fp_resid(check["beta"], check["gamma"])
            if resid is not None and resid <= tol:
                check["n_iter"] = int(getattr(sol, "nfev", 1))
                check["residual_fp"] = float(resid)
                last_state = check
                converged = True
                break

    if last_state is not None:
        beta_f, gamma_f = float(last_state["beta"]), float(last_state["gamma"])
        # P0 (validación 1, §2.2): reconstruir el estado completo en (β_f, γ_f).
        final_step = step(beta_f, gamma_f)
        if final_step is not None:
            resid = float(max(abs(final_step["beta"] - beta_f), abs(final_step["gamma"] - gamma_f)))
            base["beta"] = beta_f
            base["gamma"] = gamma_f
            base["Tc"] = float(final_step["Tc"])
            base["Tc_ms"] = float(final_step["Tc_ms"])
            base["Tc_chi"] = float(final_step["Tc_chi"])
            base["n_below"] = int(final_step["n_below"])
            base["n_above"] = int(final_step["n_above"])
            base["r2_map_mediana"] = float(final_step["r2_map_mediana"])
            base["r2_ms"] = float(final_step["r2_ms"])
            base["r2_chi"] = float(final_step["r2_chi"])
            base["_ms_series"] = final_step["_ms_series"]
            base["_chi_series"] = final_step["_chi_series"]
            base["T_below_members"] = final_step["T_below_members"]
            base["T_above_members"] = final_step["T_above_members"]
            base["residual_fp"] = resid
            base["n_iter"] = int(last_state.get("n_iter", 0))
            base["converged"] = bool(converged and resid <= tol)
        else:
            base["residual_fp"] = None
            base["converged"] = False
    return base


# ---------------------------------------------------------------------------
# Kouvel–Fisher derivado de un MAP convergido
# ---------------------------------------------------------------------------

def _kf_branch_fit(T: np.ndarray, V: np.ndarray) -> Dict[str, float]:
    """Rama Kouvel–Fisher: Y = V / (dV/dT) = (T - Tc) / exp → slope = 1/exp.

    Reproduce `motor_ksys._kf_branch_fit`: ordena por T, dV/dT por
    ``np.gradient`` con ``edge_order=2``, y ajusta Y vs T por OLS.
    """
    nan = float("nan")
    T = np.asarray(T, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if len(T) < 3 or np.any(~np.isfinite(T)) or np.any(~np.isfinite(V)):
        return {"exp": nan, "Tc": nan, "r2": nan, "n": int(len(T))}
    order = np.argsort(T)
    T = T[order]
    V = V[order]
    if np.any(np.diff(T) <= 0.0):
        return {"exp": nan, "Tc": nan, "r2": nan, "n": int(len(T))}
    edge_order = 2 if len(T) >= 3 else 1
    dV = np.gradient(V, T, edge_order=edge_order)
    if np.any(~np.isfinite(dV)) or np.any(np.abs(dV) <= 1e-30):
        return {"exp": nan, "Tc": nan, "r2": nan, "n": int(len(T))}
    Y = V / dV
    fit = _ols(T, Y)
    slope = fit["slope"]
    intercept = fit["intercept"]
    if not (math.isfinite(slope) and abs(slope) > 1e-30):
        return {"exp": nan, "Tc": nan, "r2": nan, "n": int(len(T))}
    exp_val = 1.0 / slope
    tc_val = -intercept / slope
    return {"exp": float(exp_val), "Tc": float(tc_val), "r2": float(fit["r2"]), "n": int(len(T))}


def fit_kf_from_map(map_res: Dict[str, Any]) -> Dict[str, Any]:
    """Kouvel–Fisher sobre Ms(T) y chi0⁻¹(T) de un MAP convergido.

    Reproduce `motor_ksys.fit_kf_from_map`. Devuelve un dict con el mismo
    vocabulario que un resultado MAP (para poder aplicar ``evaluate_admissibility``).
    """
    base: Dict[str, Any] = {
        "estimador": "KF",
        "T_min": float(map_res.get("T_min", float("nan"))),
        "T_max": float(map_res.get("T_max", float("nan"))),
        "H_min_Oe": map_res.get("H_min_Oe"),
        "H_max_Oe": map_res.get("H_max_Oe"),
        "tc_mode": map_res.get("tc_mode"),
        "N_demag": map_res.get("N_demag", 0.0),
        "converged": False,
        "beta": float("nan"), "gamma": float("nan"), "Tc": float("nan"),
        "Tc_ms": float("nan"), "Tc_chi": float("nan"),
        "n_below": int(map_res.get("n_below", 0)), "n_above": int(map_res.get("n_above", 0)),
        "r2_map_mediana": float(map_res.get("r2_map_mediana", float("nan"))),
        "r2_ms": float("nan"), "r2_chi": float("nan"),
        "map_converged": bool(map_res.get("converged", False)),
    }
    if not map_res.get("converged"):
        return base
    ms_series = map_res.get("_ms_series")
    chi_series = map_res.get("_chi_series")
    if not ms_series or not chi_series:
        return base
    T_b, Ms = ms_series
    T_a, chi = chi_series
    res_m = _kf_branch_fit(np.asarray(T_b, float), np.asarray(Ms, float))
    res_c = _kf_branch_fit(np.asarray(T_a, float), np.asarray(chi, float))
    beta_kf = res_m["exp"]
    gamma_kf = res_c["exp"]
    tc_m = res_m["Tc"]
    tc_c = res_c["Tc"]
    tc_kf = 0.5 * (tc_m + tc_c) if (math.isfinite(tc_m) and math.isfinite(tc_c)) else float("nan")
    ok = all(math.isfinite(v) for v in (beta_kf, gamma_kf, tc_kf)) and beta_kf > 0.0 and gamma_kf > 0.0
    base.update({
        "converged": bool(ok),
        "beta": float(beta_kf), "gamma": float(gamma_kf), "Tc": float(tc_kf),
        "Tc_ms": float(tc_m), "Tc_chi": float(tc_c),
        "n_below": int(len(T_b)), "n_above": int(len(T_a)),
        "r2_ms": float(res_m["r2"]), "r2_chi": float(res_c["r2"]),
        "T_below_members": [float(t) for t in T_b],
        "T_above_members": [float(t) for t in T_a],
    })
    return base


# ---------------------------------------------------------------------------
# Membresía efectiva de soporte (identificadores primarios de isoterma)
# ---------------------------------------------------------------------------

def soporte_members(res: Dict[str, Any]) -> Dict[str, Any]:
    """Identificadores primarios (temperatura mediana) de ambas ramas de un ajuste.

    ``T_below_members`` y ``T_above_members`` son las temperaturas medianas reales
    de las isotermas retenidas en cada rama (inferior/superior). Cuando el dict no
    los porta (p. ej. un ajuste no convergido), se devuelven listas vacías.
    """
    return {
        "T_below_members": sorted(float(t) for t in res.get("T_below_members", [])),
        "T_above_members": sorted(float(t) for t in res.get("T_above_members", [])),
    }


def member_signature(res: Dict[str, Any]) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Clave hashable de la identidad exacta de miembros de ambas ramas.

    Redondea cada mediana a 9 decimales para absorber únicamente el ruido de
    representación float64 (no una tolerancia física): dos soportes con miembros
    idénticos producen la misma firma.
    """
    m = soporte_members(res)
    return (
        tuple(round(float(t), 9) for t in m["T_below_members"]),
        tuple(round(float(t), 9) for t in m["T_above_members"]),
    )
