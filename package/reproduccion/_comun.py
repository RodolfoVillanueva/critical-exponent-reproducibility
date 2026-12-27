# -*- coding: utf-8 -*-
"""Núcleo numérico compartido de la reproducción v0.13.

Funciones puras reimplementadas de manera determinista a partir de los motores
congelados del proyecto (`motor/motor_ksys.py`, `motor/loaders.py`,
`diagnostico_grilla_semillas.py`). Ninguna función de este módulo escribe en
disco ni depende del orden del sistema de archivos. Toda cifra sale de una
operación aritmética real sobre los datos de entrada.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
INPUTS_DIR = Path(os.environ.get("CEI_INPUTS_DIR", str(PACKAGE_ROOT / "inputs"))).resolve()
OUTPUT_DIR = Path(os.environ.get("CEI_OUTPUT_DIR", str(PACKAGE_ROOT))).resolve()
REPO_ROOT = PACKAGE_ROOT


# ---------------------------------------------------------------------------
# Utilidades de archivo y precisión
# ---------------------------------------------------------------------------

def sha256(path: Path) -> str:
    """SHA-256 hexadecimal de un archivo."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def half_step(decimals: Optional[int]) -> Optional[float]:
    """Mitad de la última cifra decimal: 0.5 * 10**(-decimals)."""
    if decimals is None:
        return None
    return 0.5 * 10.0 ** (-decimals)


# ---------------------------------------------------------------------------
# Regresión lineal ordinaria
# ---------------------------------------------------------------------------

def _ols(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Regresión lineal ordinaria y = intercept + slope * x."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    n = int(len(x_arr))
    nan = float("nan")
    if n < 2:
        return {"slope": nan, "intercept": nan, "r2": nan, "rss": nan, "n": n}
    xm = float(np.mean(x_arr))
    ym = float(np.mean(y_arr))
    dx = x_arr - xm
    dy = y_arr - ym
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-30:
        return {"slope": nan, "intercept": nan, "r2": nan, "rss": nan, "n": n}
    slope = float(np.dot(dx, dy) / sxx)
    intercept = float(ym - slope * xm)
    res = y_arr - (intercept + slope * x_arr)
    ss_res = float(np.dot(res, res))
    ss_tot = float(np.dot(dy, dy))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 1.0
    return {"slope": slope, "intercept": intercept, "r2": float(r2), "rss": ss_res, "n": n}


def canonicalize_isotherms(isotherms: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ordena isotermas por T_K y puntos por H_Oe (invariancia al orden de entrada).

    Conserva, cuando están presentes, los identificadores primarios de bloque
    ``bloque`` y ``linea_inicial`` (añadidos por ``_isotermas.load_isotherms``),
    para que la trazabilidad de la identidad de isoterma sobreviva a la
    canonicalización y al filtrado posterior.
    """
    out: List[Dict[str, Any]] = []
    for iso in isotherms:
        H = np.asarray(iso["H_Oe"], dtype=np.float64)
        M = np.asarray(iso["M"], dtype=np.float64)
        mask = np.isfinite(H) & np.isfinite(M)
        H, M = H[mask], M[mask]
        if len(H) == 0:
            continue
        order = np.lexsort((M, H))
        d: Dict[str, Any] = {"T_K": float(iso["T_K"]), "H_Oe": H[order], "M": M[order]}
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        if "linea_inicial" in iso:
            d["linea_inicial"] = iso["linea_inicial"]
        out.append(d)
    out.sort(key=lambda d: d["T_K"])
    return out


# ---------------------------------------------------------------------------
# Desmagnetización CGS
# ---------------------------------------------------------------------------

def _validate_demag_cgs(N_demag: float, rho_g_cm3: Optional[float]) -> None:
    N = float(N_demag)
    if N == 0.0:
        return
    if (not math.isfinite(N)) or (N < 0.0) or (N > 1.0):
        raise ValueError(f"N_demag debe estar en [0,1] (recibido {N!r})")
    if rho_g_cm3 is None:
        raise ValueError("N_demag > 0 exige rho_g_cm3 > 0 finito")
    rho = float(rho_g_cm3)
    if (not math.isfinite(rho)) or (rho <= 0.0):
        raise ValueError(f"rho_g_cm3 debe ser finito y > 0 (recibido {rho!r})")


def compute_internal_field_cgs(
    H_oe: np.ndarray,
    M_emu_g: np.ndarray,
    N_demag: float,
    rho_g_cm3: Optional[float] = None,
) -> np.ndarray:
    """H_int = H_a - 4*pi*rho_m*N*M (CGS). Para N=0 devuelve copia de H."""
    H = np.asarray(H_oe, dtype=np.float64)
    M = np.asarray(M_emu_g, dtype=np.float64)
    N = float(N_demag)
    if N == 0.0:
        return H.copy()
    _validate_demag_cgs(N, rho_g_cm3)
    rho = float(rho_g_cm3)
    return H - (4.0 * math.pi * rho * N) * M


# ---------------------------------------------------------------------------
# Solucionador escalar Arrott-Noakes
# ---------------------------------------------------------------------------

def solve_arrott_noakes_point(
    H: float, T: float, Tc: float, beta: float, gamma: float, a: float, b: float
) -> float:
    """(H/M)^(1/gamma) = a*(T-Tc)/Tc + b*M^(1/beta) para M > 0 (escalar)."""
    t_red = (T - Tc) / Tc
    at = a * t_red
    if H <= 0.0:
        if at < 0.0:
            return float((-at / b) ** beta)
        return 0.0
    inv_g = 1.0 / gamma
    inv_b = 1.0 / beta

    def f(m: float) -> float:
        return b * (m ** inv_b) + at - ((H / m) ** inv_g)

    if at < 0.0:
        m_spont = (-at / b) ** beta
        lo = m_spont * (1.0 + 1e-12)
        if f(lo) > 0.0:
            lo = m_spont * 0.5
            while f(lo) > 0.0 and lo > 1e-30:
                lo *= 0.1
    else:
        lo = 1e-12
        while f(lo) > 0.0 and lo > 1e-30:
            lo *= 0.01
    hi = max(lo * 2.0, ((H ** inv_g) / b) ** (1.0 / (inv_b + inv_g)) * 2.0)
    while f(hi) < 0.0:
        hi *= 2.0
    return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-12, maxiter=200))


def solve_an_vec(T, H, Tc, beta, gamma, a, b):
    """(H/M)^(1/gamma) = a*(T-Tc)/Tc + b*M^(1/beta) para M>0, vectorizado (Newton)."""
    Tb, Hb = np.broadcast_arrays(np.asarray(T, float), np.asarray(H, float))
    scalar = Tb.ndim == 0
    Tf, Hf = Tb.ravel(), Hb.ravel()
    tc, be, ga, aa, bb = float(Tc), float(beta), float(gamma), float(a), float(b)
    at = aa * (Tf - tc) / tc
    p, q = 1.0 / be, 1.0 / ga
    out = np.empty_like(Hf)
    with np.errstate(invalid="ignore", over="ignore"):
        npos = Hf <= 0.0
        if np.any(npos):
            out[npos] = np.where(at[npos] < 0.0, ((-at[npos]) / bb) ** be, 0.0)
        pos = ~npos
        if np.any(pos):
            Hp, atp = Hf[pos], at[pos]
            lo = np.where(atp < 0.0, ((-atp) / bb) ** be * (1.0 + 1e-12), 1e-12)
            f_lo = bb * (lo ** p) + atp - ((Hp / lo) ** q)
            for _ in range(60):
                bad = f_lo > 0.0
                if not np.any(bad):
                    break
                lo[bad] *= 0.01
                f_lo = bb * (lo ** p) + atp - ((Hp / lo) ** q)
            hi = np.maximum(lo * 2.0, ((Hp ** q) / bb) ** (1.0 / (p + q)) * 2.0)
            for _ in range(60):
                f_hi = bb * (hi ** p) + atp - ((Hp / hi) ** q)
                need = f_hi < 0.0
                if not np.any(need):
                    break
                hi[need] *= 2.0
            m = hi.copy()
            for _ in range(80):
                fm = bb * (m ** p) + atp - ((Hp / m) ** q)
                fpm = bb * p * (m ** (p - 1.0)) + q * (Hp ** q) * (m ** (-q - 1.0))
                m_new = m - fm / fpm
                m_new = np.where(m_new < lo, 0.5 * (m + lo), m_new)
                m_new = np.minimum(m_new, hi)
                done = np.abs(m_new - m) <= 1e-14 * np.maximum(1.0, np.abs(m))
                m = m_new
                if np.all(done):
                    break
            out[pos] = m
    return float(out[0]) if scalar else out.reshape(Tb.shape)


def an_calibration(beta: float, gamma: float, h_max_oe: float, m_max: float) -> Tuple[float, float]:
    """Calibración de escala (a, b) de Arrott-Noakes."""
    b = ((h_max_oe / m_max) ** (1.0 / gamma)) / (m_max ** (1.0 / beta))
    a = 10.0 * b * (m_max ** (1.0 / beta))
    return a, b


# ---------------------------------------------------------------------------
# Ruido empírico por diferencias de segundo orden
# ---------------------------------------------------------------------------

def _empirical_second_diff_noise_detailed(H: np.ndarray, M: np.ndarray, h_min_oe: float = 10000.0):
    """Estimador robusto de ruido con trazabilidad del respaldo utilizado.

    Devuelve ``(sigma, respaldo)``. ``respaldo`` documenta cuál de los mecanismos
    de §9.4 se aplicó efectivamente:

    - ``campos_ge_10000``: preferencia por campos ≥ 10000 Oe (≥ 5 puntos).
    - ``serie_completa``: alternativa sobre la serie completa.
    - ``sin_datos``: serie insuficiente (< 3 puntos o sin valores finitos).
    - sufijo ``_rms``: la mediana dio ≤ 0 y se usó el respaldo RMS (rms/√6).
    """
    if len(M) < 3:
        return 0.0, "sin_datos"

    def _calc(h_arr: np.ndarray, m_arr: np.ndarray):
        if len(m_arr) < 3:
            return None
        dh = np.diff(h_arr)
        dh1 = dh[:-1]
        dh2 = dh[1:]
        mx = np.maximum(np.abs(dh1), np.abs(dh2))
        uniform = (mx > 0) & (np.abs(dh2 - dh1) <= 0.25 * mx)
        d2 = m_arr[2:] - 2.0 * m_arr[1:-1] + m_arr[:-2]
        vals = np.abs(d2[uniform]) if np.any(uniform) else np.abs(d2)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return None
        mad = float(np.median(vals))
        sigma = 1.4826 * mad / math.sqrt(6.0)
        rms_used = False
        if sigma <= 0.0:
            rms = float(np.sqrt(np.mean(vals ** 2)))
            sigma = rms / math.sqrt(6.0)
            rms_used = True
        return float(sigma), rms_used

    hi_mask = H >= h_min_oe
    if np.sum(hi_mask) >= 5:
        res = _calc(H[hi_mask], M[hi_mask])
        if res is not None and np.isfinite(res[0]) and res[0] > 0.0:
            return res[0], ("campos_ge_10000_rms" if res[1] else "campos_ge_10000")
    res = _calc(H, M)
    if res is not None and np.isfinite(res[0]) and res[0] > 0.0:
        return res[0], ("serie_completa_rms" if res[1] else "serie_completa")
    return 0.0, "sin_datos"


def _empirical_second_diff_noise(H: np.ndarray, M: np.ndarray, h_min_oe: float = 10000.0) -> float:
    """Estimador robusto de ruido: 1.4826 * median(|d2M|) / sqrt(6).

    Envuelve :func:`_empirical_second_diff_noise_detailed` (mismo valor, sin el
    metadato de respaldo).
    """
    sigma, _ = _empirical_second_diff_noise_detailed(H, M, h_min_oe)
    return float(sigma)
