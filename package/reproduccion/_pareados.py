# -*- coding: utf-8 -*-
"""V0.19 — controles genuinamente emparejados (P0, P0b, P1, E1, E2).

Oleada 2A: generación de los controles emparejados y aplicación a **una**
realización por escenario, conforme a `direccion.md` §3.2–§3.4. Este módulo
**no** ejecuta la campaña completa: el bucle de todas las réplicas, el resumen
estadístico (§3.5) y la materialización de artefactos quedan para otra sesión.

Diseño de los controles (dirección §3.2–§3.3):

| Control | Generación                                        |
|---------|---------------------------------------------------|
| P0      | AN exacta, verdad V-A, grilla experimental, N=0    |
| P0b     | AN exacta, verdad V-B, misma grilla, N=0           |
| P1      | AN V-A más ruido independiente (empírico)          |
| E1      | Magnetización observada más ruido independiente    |
| E2      | Magnetización observada más ruido AR(1), ρ=0.5     |

En cada realización se comparan, sobre **exactamente las mismas observaciones**:

- MAP con soporte focal congelado por identificadores exactos de bloque
  (`_influencia.fit_map_frozen_exact`);
- ajuste global Arrott–Noakes en magnetización física, Tc=24 K, ponderación
  por punto (`_perfiles.fit_an` con `fijar="Tc"`).

La estructura única de observaciones se materializa en
:func:`observaciones_compartidas`, con la secuencia de identificadores de fila
y su hash, y la comprobación de igualdad exacta de `T, H_int, M, w` entre lo
que consume cada estimador.

Semillas (dirección §3.4): `numpy.random.Generator(PCG64(SeedSequence(...)))`
con claves `[20261214, 14, 1, r]` (P1) y `[20261214, 14, 2, r]` (E1/E2
emparejados, compartiendo las innovaciones normales ``z``).

Ninguna cifra se escribe a mano: todo procede de las funciones deterministas
de `_comun`, `_bloques`, `_perfiles` e `_influencia`.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._comun import (
    _empirical_second_diff_noise_detailed,
    an_calibration,
    compute_internal_field_cgs,
    solve_an_vec,
)
from ._bloques import TRUTHS
from ._perfiles import (
    build_dataset,
    fit_an,
    IDX_BETA,
    IDX_GAMMA,
    IDX_LOGA,
    IDX_LOGB,
    IDX_TC,
)
from ._influencia import (
    TC_FOCAL,
    T_MIN,
    T_MAX,
    H_MAX,
    WINDOWS,
    focal_members_bloques,
    fit_map_frozen_exact,
)

# ---------------------------------------------------------------------------
# Constantes de diseño (§3.2–§3.4)
# ---------------------------------------------------------------------------

RHO_E2 = 0.5                      # correlación intrabarrido ilustrativa de E2
TOL_RECUPERACION = 5.0e-4         # tolerancia histórica de recuperación exacta
CLAVE_PILOTO = [20261214, 14, 0, 0]   # piloto ya realizado (no reutilizar en producción)
CLAVE_P1 = [20261214, 14, 1]          # P1: [.., 1, r], r = 0..127
CLAVE_E = [20261214, 14, 2]           # E1/E2 emparejados: [.., 2, r], r = 0..255
R_P1_MAX = 128
R_E_MAX = 256

GENERADOR_DESC = "numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence(clave)))"


# ---------------------------------------------------------------------------
# Utilidades de generación y trazabilidad
# ---------------------------------------------------------------------------

def generador_pcg64(clave: Sequence[int]) -> np.random.Generator:
    """Generador PCG64 con `SeedSequence` de clave entera (dirección §3.4)."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(list(clave))))


def _hash_bytes(fragmentos: Sequence[bytes]) -> str:
    """SHA-256 de una secuencia de fragmentos de bytes (trazabilidad)."""
    h = hashlib.sha256()
    for f in fragmentos:
        h.update(f)
    return h.hexdigest()


def _hash_ids(ids: Sequence[int]) -> str:
    """SHA-256 de la secuencia de identificadores de fila (orden canónico)."""
    return _hash_bytes([np.asarray(list(ids), dtype=np.int64).tobytes()])


def _hash_innovaciones(zs: Sequence[np.ndarray]) -> str:
    """SHA-256 de las innovaciones normales compartidas (por isoterma, en orden)."""
    return _hash_bytes([np.asarray(z, dtype=np.float64).tobytes() for z in zs])


def _ar1(z: np.ndarray, rho: float) -> np.ndarray:
    """AR(1) estacionario con innovaciones ``z`` (dirección §3.3, ec. E2).

    ``u[0] = z[0]`` y ``u[i] = rho*u[i-1] + sqrt(1-rho^2)*z[i]``.
    """
    u = np.empty_like(z, dtype=np.float64)
    u[0] = z[0]
    c = math.sqrt(1.0 - rho * rho)
    for i in range(1, len(z)):
        u[i] = rho * u[i - 1] + c * z[i]
    return u


def _canon_linea(isos: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Canonicaliza conservando ``linea`` y ``bloque`` (orden por T_K y por H).

    Réplica de `canonicalize_isotherms` preservando el identificador primario de
    observación (``linea``) y el de isoterma (``bloque``), para que la
    trazabilidad sobreviva al filtrado por ventana.
    """
    out: List[Dict[str, Any]] = []
    for iso in isos:
        H = np.asarray(iso["H_Oe"], dtype=np.float64)
        M = np.asarray(iso["M"], dtype=np.float64)
        L = np.asarray(iso.get("linea", np.arange(len(H), dtype=np.int64)), dtype=np.int64)
        mask = np.isfinite(H) & np.isfinite(M)
        H, M, L = H[mask], M[mask], L[mask]
        if len(H) == 0:
            continue
        order = np.lexsort((M, H))
        d: Dict[str, Any] = {"T_K": float(iso["T_K"]), "H_Oe": H[order], "M": M[order],
                             "linea": L[order]}
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        if "linea_inicial" in iso:
            d["linea_inicial"] = iso["linea_inicial"]
        out.append(d)
    out.sort(key=lambda d: d["T_K"])
    return out


# ---------------------------------------------------------------------------
# Ruido empírico y calibración histórica
# ---------------------------------------------------------------------------

def sigma_empirica(isos_hc: Sequence[Dict[str, Any]]) -> Dict[float, Tuple[float, str]]:
    """Estimador robusto de ruido por isoterma sobre el archivo completo.

    Usa `_comun._empirical_second_diff_noise_detailed` sobre cada isoterma
    **antes** de recortar ventanas (dirección §3.3), devolviendo
    ``{T_K: (sigma, respaldo)}``.
    """
    return {
        float(iso["T_K"]): _empirical_second_diff_noise_detailed(iso["H_Oe"], iso["M"])
        for iso in isos_hc
    }


def _ruido_detalle(H: np.ndarray, M: np.ndarray, h_min_oe: float = 10000.0
                   ) -> Tuple[float, str, int]:
    """``(sigma, respaldo, n_tripletas)`` replicando el estimador canónico.

    El ``sigma`` y el ``respaldo`` coinciden **exactamente** con
    `_comun._empirical_second_diff_noise_detailed` (misma selección de respaldo,
    misma mediana 1.4826/√6 y mismo fallback RMS). Se añade únicamente el
    número de tripletas utilizables ``n_tripletas`` (longitud de ``|Δ²M|`` tras
    el filtro de espaciamiento y el de finitud), requerido por
    `validacion_1.md` §2 para materializar la trazabilidad por isoterma.
    """
    def _calc(h_arr: np.ndarray, m_arr: np.ndarray) -> Optional[Tuple[float, bool, int]]:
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
        return float(sigma), rms_used, int(len(vals))

    if len(M) < 3:
        return 0.0, "sin_datos", 0
    hi_mask = H >= h_min_oe
    if np.sum(hi_mask) >= 5:
        res = _calc(H[hi_mask], M[hi_mask])
        if res is not None and np.isfinite(res[0]) and res[0] > 0.0:
            return res[0], ("campos_ge_10000_rms" if res[1] else "campos_ge_10000"), res[2]
    res = _calc(H, M)
    if res is not None and np.isfinite(res[0]) and res[0] > 0.0:
        return res[0], ("serie_completa_rms" if res[1] else "serie_completa"), res[2]
    return 0.0, "sin_datos", 0


def escala_ruido_por_isoterma(isos_hc: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tabla determinista por isoterma (antes de recortar ventanas): escala,
    respaldo y número de tripletas utilizables (validacion_1.md §2).

    El orden sigue el identificador primario ``bloque`` ascendente; la fila
    conserva ``T_K``, ``bloque``, ``sigma``, ``respaldo`` y ``n_tripletas``.
    """
    filas: List[Dict[str, Any]] = []
    for iso in sorted(isos_hc, key=lambda d: d.get("bloque", 0)):
        sigma, respaldo, n_trip = _ruido_detalle(
            np.asarray(iso["H_Oe"], dtype=np.float64),
            np.asarray(iso["M"], dtype=np.float64),
        )
        filas.append({"T_K": float(iso["T_K"]), "bloque": iso.get("bloque"),
                      "sigma": sigma, "respaldo": respaldo,
                      "n_tripletas": n_trip})
    return filas


def _cal_maximos(isos_hc: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """Máximos del archivo experimental completo (calibración histórica §3.2)."""
    h_max = max(float(np.max(iso["H_Oe"])) for iso in isos_hc)
    m_max = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    return h_max, m_max


# ---------------------------------------------------------------------------
# Generadores de realizaciones
# ---------------------------------------------------------------------------

def _an_sobre_grilla(isos_hc: Sequence[Dict[str, Any]], beta: float, gamma: float,
                     tc: float, a: float, b: float,
                     rng: Optional[np.random.Generator] = None,
                     sigma_det: Optional[Dict[float, Tuple[float, str]]] = None,
                     ) -> List[Dict[str, Any]]:
    """Realización AN sobre la grilla experimental (N=0), sin/con ruido.

    Sigue la receta de `generar_s0`/`generar_s1` con N=0: calibración histórica
    sobre máximos del archivo completo, ``M_AN`` sobre el campo aplicado, ruido
    (si ``rng``/``sigma_det`` provistos) por isoterma en orden de adquisición y
    reordenamiento final por campo. Conserva ``linea``/``bloque``.
    """
    isos_orden = sorted(isos_hc, key=lambda d: d.get("bloque", 0))
    out: List[Dict[str, Any]] = []
    for iso in isos_orden:
        T = float(iso["T_K"])
        H = np.asarray(iso["H_Oe"], dtype=np.float64)
        M_an = solve_an_vec(np.full(len(H), T), H, tc, beta, gamma, a, b)
        M = M_an.copy()
        if rng is not None:
            sig = float(sigma_det[T][0]) if sigma_det is not None else 0.0
            z = rng.normal(0.0, 1.0, size=len(H))
            M = M + (sig * z if sig > 0.0 else 0.0)
        order = np.lexsort((M, H))
        d: Dict[str, Any] = {"T_K": T, "H_Oe": H[order], "M": M[order]}
        if "linea" in iso:
            d["linea"] = np.asarray(iso["linea"], dtype=np.int64)[order]
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        if "linea_inicial" in iso:
            d["linea_inicial"] = iso["linea_inicial"]
        out.append(d)
    out.sort(key=lambda d: d["T_K"])
    return out


def _perturbar_observada(isos_hc: Sequence[Dict[str, Any]],
                         sigma_det: Dict[float, Tuple[float, str]],
                         zs: Dict[int, np.ndarray],
                         rho: Optional[float],
                         ) -> List[Dict[str, Any]]:
    """Perturba la magnetización observada (E1: independiente; E2: AR(1)).

    Conserva la estructura experimental (orden de adquisición de cada isoterma)
    y aplica ``M* = M + sigma_j * u_j``, con ``u = z`` (ρ=None) o ``u = AR(1, z)``.
    ``zs`` está indexado por ``bloque`` (identificador primario de isoterma).
    """
    out: List[Dict[str, Any]] = []
    for iso in sorted(isos_hc, key=lambda d: d["T_K"]):
        T = float(iso["T_K"])
        H = np.asarray(iso["H_Oe"], dtype=np.float64).copy()
        M = np.asarray(iso["M"], dtype=np.float64).copy()
        z = zs[int(iso["bloque"])]
        sig = float(sigma_det[T][0])
        u = z if rho is None else _ar1(z, rho)
        M_p = M + (sig * u if sig > 0.0 else 0.0)
        d: Dict[str, Any] = {"T_K": T, "H_Oe": H, "M": M_p}
        if "linea" in iso:
            d["linea"] = np.asarray(iso["linea"], dtype=np.int64).copy()
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        if "linea_inicial" in iso:
            d["linea_inicial"] = iso["linea_inicial"]
        out.append(d)
    return out


def realizar_exacta(isos_hc: Sequence[Dict[str, Any]], verdad: str = "V-A",
                    tc: float = TC_FOCAL) -> Dict[str, Any]:
    """P0 (V-A) o P0b (V-B): AN exacta sin ruido sobre la grilla experimental."""
    tv = TRUTHS[verdad]
    h_max, m_max = _cal_maximos(isos_hc)
    a, b = an_calibration(tv["beta"], tv["gamma"], h_max, m_max)
    isos = _an_sobre_grilla(isos_hc, tv["beta"], tv["gamma"], tc, a, b)
    return {
        "control": "P0" if verdad == "V-A" else "P0b",
        "r": None,
        "verdad": verdad,
        "tc": float(tc),
        "beta_true": float(tv["beta"]),
        "gamma_true": float(tv["gamma"]),
        "N_demag": 0.0,
        "h_max_cal": float(h_max),
        "m_max_cal": float(m_max),
        "a_cal": float(a),
        "b_cal": float(b),
        "clave_seed": None,
        "generador": None,
        "numpy": np.__version__,
        "rho_e2": None,
        "hash_innovaciones": None,
        "n_isotermas": int(len(isos)),
        "isos": isos,
    }


def realizar_an_ruidosa(isos_hc: Sequence[Dict[str, Any]], r: int, verdad: str = "V-A",
                        tc: float = TC_FOCAL) -> Dict[str, Any]:
    """P1: AN V-A más ruido independiente de escala empírica, réplica ``r``."""
    tv = TRUTHS[verdad]
    h_max, m_max = _cal_maximos(isos_hc)
    a, b = an_calibration(tv["beta"], tv["gamma"], h_max, m_max)
    clave = CLAVE_P1 + [int(r)]
    rng = generador_pcg64(clave)
    sigma_det = sigma_empirica(isos_hc)
    isos = _an_sobre_grilla(isos_hc, tv["beta"], tv["gamma"], tc, a, b, rng=rng, sigma_det=sigma_det)
    return {
        "control": "P1",
        "r": int(r),
        "verdad": verdad,
        "tc": float(tc),
        "beta_true": float(tv["beta"]),
        "gamma_true": float(tv["gamma"]),
        "N_demag": 0.0,
        "h_max_cal": float(h_max),
        "m_max_cal": float(m_max),
        "a_cal": float(a),
        "b_cal": float(b),
        "clave_seed": list(clave),
        "generador": GENERADOR_DESC,
        "numpy": np.__version__,
        "rho_e2": None,
        "hash_innovaciones": None,
        "n_isotermas": int(len(isos)),
        "sigma_por_T": {float(t): float(s) for t, (s, _) in sigma_det.items()},
        "isos": isos,
    }


def realizar_observadas_emparejadas(isos_hc: Sequence[Dict[str, Any]], r: int,
                                    rho: float = RHO_E2) -> Dict[str, Any]:
    """E1 y E2 emparejados para la réplica ``r`` (innovaciones ``z`` compartidas).

    Genera las innovaciones normales ``z`` una única vez por réplica (clave
    `[20261214, 14, 2, r]`), en orden de adquisición (por bloque), y construye:

    - E1: ``M* = M + sigma_j * z`` (independiente);
    - E2: ``M* = M + sigma_j * u`` con ``u = AR(1, ρ)`` sobre las mismas ``z``.

    El proceso AR(1) se reinicia al cambiar de isoterma (dirección §3.3).
    """
    clave = CLAVE_E + [int(r)]
    rng = generador_pcg64(clave)
    sigma_det = sigma_empirica(isos_hc)
    isos_orden = sorted(isos_hc, key=lambda d: d.get("bloque", 0))
    zs: Dict[int, np.ndarray] = {}
    for iso in isos_orden:
        zs[int(iso["bloque"])] = rng.normal(0.0, 1.0, size=len(iso["M"]))
    hash_z = _hash_innovaciones([zs[int(iso["bloque"])] for iso in isos_orden])

    e1_isos = _perturbar_observada(isos_hc, sigma_det, zs, None)
    e2_isos = _perturbar_observada(isos_hc, sigma_det, zs, rho)

    def _meta(control: str, isos: List[Dict[str, Any]], rho_e2: Optional[float]) -> Dict[str, Any]:
        return {
            "control": control,
            "r": int(r),
            "verdad": None,
            "tc": float(TC_FOCAL),
            "beta_true": None,
            "gamma_true": None,
            "N_demag": 0.0,
            "h_max_cal": None,
            "m_max_cal": None,
            "a_cal": None,
            "b_cal": None,
            "clave_seed": list(clave),
            "generador": GENERADOR_DESC,
            "numpy": np.__version__,
            "rho_e2": rho_e2,
            "hash_innovaciones": hash_z,
            "n_isotermas": int(len(isos)),
            "sigma_por_T": {float(t): float(s) for t, (s, _) in sigma_det.items()},
            "respaldo_por_T": {float(t): str(r_) for t, (_, r_) in sigma_det.items()},
            "isos": isos,
        }

    return {
        "tipo": "emparejadas",
        "r": int(r),
        "rho": float(rho),
        "clave_seed": list(clave),
        "generador": GENERADOR_DESC,
        "numpy": np.__version__,
        "hash_innovaciones": hash_z,
        "sigma_por_T": {float(t): float(s) for t, (s, _) in sigma_det.items()},
        "respaldo_por_T": {float(t): str(r_) for t, (_, r_) in sigma_det.items()},
        "E1": _meta("E1", e1_isos, None),
        "E2": _meta("E2", e2_isos, rho),
    }


# ---------------------------------------------------------------------------
# Estructura única de observaciones (entradas idénticas verificables)
# ---------------------------------------------------------------------------

def observaciones_compartidas(isos: Sequence[Dict[str, Any]], hmin: float,
                              hmax: float = H_MAX, N_demag: float = 0.0,
                              rho: Optional[float] = None,
                              tmin: float = T_MIN, tmax: float = T_MAX,
                              ) -> Dict[str, Any]:
    """Construye la estructura única de observaciones entregada a ambos estimadores.

    Devuelve:

    - ``ds``: dataset plano (``T, H, M, w``) para `fit_an` (global), idéntico al
      que produce `build_dataset` (comprobado por igualdad exacta);
    - ``isos``: lista de isotermas filtradas por ventana (con ``bloque``) para
      `fit_map_frozen_exact` (MAP);
    - ``ids``: secuencia ordenada de identificadores de fila (``linea``);
    - ``hash_ids``: SHA-256 de esa secuencia;
    - ``checks``: igualdad exacta de ``T, H_int, M, w`` entre ambas vías.

    El filtro es el mismo de ambos estimadores: ``T ∈ [tmin,tmax]``,
    ``H_int ∈ [hmin,hmax]``, ``H_int > 0`` y ``M > 0`` (para N=0, H_int = H).
    """
    ds = build_dataset(isos, N_demag, rho, tmin, tmax, hmin, hmax, ponderacion="punto")
    canon = _canon_linea(isos)
    isos_map: List[Dict[str, Any]] = []
    ids: List[int] = []
    for iso in canon:
        if not (tmin - 1e-9 <= iso["T_K"] <= tmax + 1e-9):
            continue
        H = iso["H_Oe"]
        M = iso["M"]
        L = iso["linea"]
        hi = compute_internal_field_cgs(H, M, N_demag, rho) if N_demag != 0.0 else H
        mask = (hi >= hmin - 1e-9) & (hi <= hmax + 1e-9) & (hi > 0.0) & (M > 0.0)
        if int(np.sum(mask)) < 3:
            continue
        d: Dict[str, Any] = {"T_K": float(iso["T_K"]), "H_Oe": hi[mask], "M": M[mask]}
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        isos_map.append(d)
        ids.extend(int(x) for x in L[mask])

    T_map = np.concatenate([np.full(len(i["M"]), i["T_K"]) for i in isos_map]) if isos_map else np.array([])
    H_map = np.concatenate([i["H_Oe"] for i in isos_map]) if isos_map else np.array([])
    M_map = np.concatenate([i["M"] for i in isos_map]) if isos_map else np.array([])
    w_map = np.ones(len(T_map))
    checks = {
        "T_exacto": bool(np.array_equal(T_map, ds["T"])),
        "H_exacto": bool(np.array_equal(H_map, ds["H"])),
        "M_exacto": bool(np.array_equal(M_map, ds["M"])),
        "w_exacto": bool(np.array_equal(w_map, ds["w"])),
    }
    ids_sorted = sorted(ids)
    return {
        "ds": ds,
        "isos": isos_map,
        "ids": ids_sorted,
        "hash_ids": _hash_ids(ids_sorted),
        "n_iso": int(len(isos_map)),
        "n_pts": int(len(T_map)),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Aplicación a una realización (MAP congelado + global AN por ventana)
# ---------------------------------------------------------------------------

def _resumen_map(res: Dict[str, Any]) -> Dict[str, Any]:
    """Campos esenciales de un ajuste MAP congelado exacto para el contraste."""
    return {
        "beta": (float(res["beta"]) if math.isfinite(float(res["beta"])) else None),
        "gamma": (float(res["gamma"]) if math.isfinite(float(res["gamma"])) else None),
        "n_below": int(res.get("n_below", 0)),
        "n_above": int(res.get("n_above", 0)),
        "converged": bool(res.get("converged", False)),
        "residual_fp": (float(res["residual_fp"]) if res.get("residual_fp") is not None else None),
        "soporte_exacto": bool(res.get("soporte_exacto", False)),
        "r2_map_mediana": float(res.get("r2_map_mediana", float("nan"))),
        "r2_ms": float(res.get("r2_ms", float("nan"))),
        "r2_chi": float(res.get("r2_chi", float("nan"))),
    }


def _resumen_global(f: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Campos esenciales de un ajuste global AN (fit_an) para el contraste."""
    if f is None:
        return {"beta": None, "gamma": None, "rss": None, "rss_unw": None,
                "success": False, "nfev": None, "optimality": None}
    return {
        "beta": float(f["theta"][IDX_BETA]),
        "gamma": float(f["theta"][IDX_GAMMA]),
        "a": float(math.exp(f["theta"][IDX_LOGA])),
        "b": float(math.exp(f["theta"][IDX_LOGB])),
        "rss": float(f["rss"]),
        "rss_unw": float(f["rss_unw"]),
        "success": bool(f["success"]),
        "nfev": int(f["nfev"]),
        "optimality": float(f["optimality"]),
    }


def _global_13_bloques(isos: Sequence[Dict[str, Any]], lower_b: Sequence[int],
                       upper_b: Sequence[int], hmin: float) -> Optional[Dict[str, Any]]:
    """Ajuste global restringido a los 13 bloques térmicos (excluye el de 24 K).

    Comprobación adicional de los controles exactos (dirección §3.2): detecta si
    la presencia de la isoterma central explica alguna diferencia.
    """
    bloques_termicos = set(lower_b) | set(upper_b)
    isos_13 = [iso for iso in isos if iso.get("bloque") in bloques_termicos]
    ds = build_dataset(isos_13, 0.0, None, T_MIN, T_MAX, hmin, H_MAX, ponderacion="punto")
    if ds["n_iso"] < 2:
        return None
    return fit_an(ds, fijar="Tc", valor=TC_FOCAL)


def aplicar_realizacion(isos: Sequence[Dict[str, Any]], lower_b: Sequence[int],
                        upper_b: Sequence[int], incluir_13: bool = False,
                        ) -> Dict[str, Any]:
    """Aplica MAP congelado exacto y global AN (Tc=24) a una realización.

    Devuelve, por ventana de campo, la estructura compartida de observaciones,
    el resumen MAP, el resumen global y (si ``incluir_13``) el global restringido
    a los 13 bloques térmicos.
    """
    ventanas: Dict[str, Any] = {}
    for wname, hmin in WINDOWS:
        obs = observaciones_compartidas(isos, hmin)
        # MAP recibe ``obs["isos"]`` y el global ``obs["ds"]``: la estructura
        # compartida ya verificada (T/H/M/w exactos entre ambas vías). La
        # re-canonicalización y re-filtrado internos de fit_map_frozen_exact son
        # idempotentes sobre esta ventana.
        mapa = fit_map_frozen_exact(obs["isos"], lower_b, upper_b, tc=TC_FOCAL,
                                    T_min=T_MIN, T_max=T_MAX, H_min=hmin, H_max=H_MAX)
        glob = fit_an(obs["ds"], fijar="Tc", valor=TC_FOCAL)
        ven: Dict[str, Any] = {
            "obs": obs,
            "map": _resumen_map(mapa),
            "global": _resumen_global(glob),
        }
        if incluir_13:
            g13 = _global_13_bloques(isos, lower_b, upper_b, hmin)
            ven["global_13"] = _resumen_global(g13)
        ventanas[wname] = ven
    return {"ventanas": ventanas}


# ---------------------------------------------------------------------------
# Contrastes emparejados y recuperación exacta
# ---------------------------------------------------------------------------

def contraste_pareado(aplic: Dict[str, Any],
                      verdad: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Contrastes emparejados de una aplicación (D_beta, D_gamma y errores).

    Para cada método (MAP congelado / global AN) calcula ``D = (·)₃₀ − (·)₂₀``
    en β y γ. Si hay verdad (P0/P0b/P1), añade por ventana el error firmado,
    absoluto y cuadrático. Finalmente, los contrastes emparejados
    ``D^MAP − D^global`` (dirección §3.2).
    """
    beta_true = verdad["beta_true"] if verdad else None
    gamma_true = verdad["gamma_true"] if verdad else None
    metodos: Dict[str, Any] = {}
    for metodo in ("map", "global"):
        b20 = aplic["ventanas"]["20-40"][metodo]["beta"]
        b30 = aplic["ventanas"]["30-40"][metodo]["beta"]
        g20 = aplic["ventanas"]["20-40"][metodo]["gamma"]
        g30 = aplic["ventanas"]["30-40"][metodo]["gamma"]
        db = (b30 - b20) if (b20 is not None and b30 is not None) else None
        dg = (g30 - g20) if (g20 is not None and g30 is not None) else None
        m: Dict[str, Any] = {
            "D_beta": db, "D_gamma": dg,
            "beta_20": b20, "beta_30": b30, "gamma_20": g20, "gamma_30": g30,
        }
        if beta_true is not None and b20 is not None and b30 is not None:
            m["err_beta_firmado"] = [b20 - beta_true, b30 - beta_true]
            m["err_beta_abs"] = [abs(b20 - beta_true), abs(b30 - beta_true)]
            m["err_beta_cuad"] = [(b20 - beta_true) ** 2, (b30 - beta_true) ** 2]
        if gamma_true is not None and g20 is not None and g30 is not None:
            m["err_gamma_firmado"] = [g20 - gamma_true, g30 - gamma_true]
            m["err_gamma_abs"] = [abs(g20 - gamma_true), abs(g30 - gamma_true)]
            m["err_gamma_cuad"] = [(g20 - gamma_true) ** 2, (g30 - gamma_true) ** 2]
        metodos[metodo] = m

    dm = metodos["map"]["D_beta"]
    dg_m = metodos["map"]["D_gamma"]
    dgb = metodos["global"]["D_beta"]
    dgg = metodos["global"]["D_gamma"]
    return {
        "metodos": metodos,
        "contraste_D_beta": (dm - dgb) if (dm is not None and dgb is not None) else None,
        "contraste_D_gamma": (dg_m - dgg) if (dg_m is not None and dgg is not None) else None,
    }


def recuperacion_exacta(aplic: Dict[str, Any], verdad: Dict[str, Any],
                        tol: float = TOL_RECUPERACION) -> Dict[str, Any]:
    """Criterio de recuperación exacta de P0/P0b (dirección §3.2).

    Exige ``|β̂ − β_verdad| ≤ tol`` y ``|γ̂ − γ_verdad| ≤ tol`` por método y
    ventana, reportando asimismo el error efectivo y el residuo del punto fijo.
    """
    beta_true = float(verdad["beta_true"])
    gamma_true = float(verdad["gamma_true"])
    celdas: Dict[str, Any] = {}
    for metodo in ("map", "global"):
        for wn in ("20-40", "30-40"):
            b = aplic["ventanas"][wn][metodo]["beta"]
            g = aplic["ventanas"][wn][metodo]["gamma"]
            err_b = (b - beta_true) if b is not None else None
            err_g = (g - gamma_true) if g is not None else None
            celdas[f"{metodo}_{wn}"] = {
                "err_beta": err_b,
                "err_gamma": err_g,
                "cumple": bool(err_b is not None and err_g is not None
                               and abs(err_b) <= tol and abs(err_g) <= tol),
            }
        celdas[f"{metodo}_residual_fp"] = {
            wn: aplic["ventanas"][wn]["map"]["residual_fp"] for wn in ("20-40", "30-40")
        }
    celdas["cumple_global"] = bool(all(celdas[f"{m}_{wn}"]["cumple"]
                                        for m in ("map", "global") for wn in ("20-40", "30-40")))
    return celdas


def _sin_isos(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Metadatos de realización sin los arrays pesados (para el resumen)."""
    return {k: v for k, v in meta.items() if k != "isos"}


# ---------------------------------------------------------------------------
# Oleada 2A: exactos y una réplica por escenario (sin campaña completa)
# ---------------------------------------------------------------------------

def ejecutar_oleada_2a(isos_hc: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Genera y aplica P0, P0b, P1(r=0), E1(r=0), E2(r=0).

    No ejecuta la campaña completa (128 + 256 + 256 réplicas): materializa una
    realización por escenario y devuelve los contrastes, para verificación de
    la maquinaria antes del bucle completo (otra sesión).
    """
    lower_b, upper_b, _ = focal_members_bloques(isos_hc, tc=TC_FOCAL)
    resultado: Dict[str, Any] = {
        "numpy": np.__version__,
        "tc_focal": float(TC_FOCAL),
        "lower_bloques": sorted(int(b) for b in lower_b),
        "upper_bloques": sorted(int(b) for b in upper_b),
    }

    for verdad, clave in (("V-A", "P0"), ("V-B", "P0b")):
        meta = realizar_exacta(isos_hc, verdad)
        aplic = aplicar_realizacion(meta["isos"], lower_b, upper_b, incluir_13=True)
        resultado[clave] = {
            "realizacion": _sin_isos(meta),
            "aplicacion": aplic,
            "recuperacion": recuperacion_exacta(aplic, meta),
        }

    meta_p1 = realizar_an_ruidosa(isos_hc, 0, verdad="V-A")
    aplic_p1 = aplicar_realizacion(meta_p1["isos"], lower_b, upper_b)
    resultado["P1"] = {
        "realizacion": _sin_isos(meta_p1),
        "aplicacion": aplic_p1,
        "contraste": contraste_pareado(aplic_p1, meta_p1),
    }

    emp = realizar_observadas_emparejadas(isos_hc, 0)
    resultado["emparejadas_meta"] = {k: v for k, v in emp.items() if k not in ("E1", "E2")}
    for control in ("E1", "E2"):
        meta = emp[control]
        aplic = aplicar_realizacion(meta["isos"], lower_b, upper_b)
        resultado[control] = {
            "realizacion": _sin_isos(meta),
            "aplicacion": aplic,
            "contraste": contraste_pareado(aplic, None),
        }
    return resultado


# ---------------------------------------------------------------------------
# Resumen compacto (sin campaña completa)
# ---------------------------------------------------------------------------

def _fmt(x: Optional[float], nd: int = 6) -> str:
    return "None" if x is None else f"{float(x):.{nd}f}"


def resumen_impresion(resultado: Dict[str, Any]) -> str:
    """Líneas de texto compactas para inspección (no es un artefacto)."""
    lineas: List[str] = []
    lineas.append(f"numpy={resultado['numpy']}  tc_focal={resultado['tc_focal']}")
    lineas.append(f"lower_bloques={resultado['lower_bloques']}")
    lineas.append(f"upper_bloques={resultado['upper_bloques']}")

    for clave in ("P0", "P0b"):
        r = resultado[clave]
        rec = r["recuperacion"]
        lineas.append(f"[{clave}] cumple_global={rec['cumple_global']}")
        for m in ("map", "global"):
            for wn in ("20-40", "30-40"):
                c = rec[f"{m}_{wn}"]
                lineas.append(f"  {m:6s} {wn}: err_beta={_fmt(c['err_beta'])} "
                              f"err_gamma={_fmt(c['err_gamma'])} cumple={c['cumple']}")
        for wn in ("20-40", "30-40"):
            rp = rec["map_residual_fp"][wn]
            lineas.append(f"  MAP {wn} residual_fp={_fmt(rp)}")
        for wn in ("20-40", "30-40"):
            obs = r["aplicacion"]["ventanas"][wn]["obs"]
            chk = obs["checks"]
            lineas.append(f"  obs {wn}: n_iso={obs['n_iso']} n_pts={obs['n_pts']} "
                          f"T/H/M/w_exacto={chk['T_exacto']}/{chk['H_exacto']}/"
                          f"{chk['M_exacto']}/{chk['w_exacto']} hash={obs['hash_ids'][:12]}")

    for clave in ("P1", "E1", "E2"):
        r = resultado[clave]
        ct = r["contraste"]
        lineas.append(f"[{clave}]")
        for m in ("map", "global"):
            mm = ct["metodos"][m]
            lineas.append(f"  {m:6s}: beta=({_fmt(mm['beta_20'])},{_fmt(mm['beta_30'])}) "
                          f"gamma=({_fmt(mm['gamma_20'])},{_fmt(mm['gamma_30'])}) "
                          f"D_beta={_fmt(mm['D_beta'])} D_gamma={_fmt(mm['D_gamma'])}")
        lineas.append(f"  contraste D_beta={_fmt(ct['contraste_D_beta'])} "
                      f"D_gamma={_fmt(ct['contraste_D_gamma'])}")
        if clave == "P1":
            mm = ct["metodos"]["map"]
            lineas.append(f"  map err_beta_firmado={[ _fmt(x) for x in mm.get('err_beta_firmado', []) ]} "
                          f"err_gamma_firmado={[ _fmt(x) for x in mm.get('err_gamma_firmado', []) ]}")
        if clave in ("E1", "E2"):
            ri = r["realizacion"]
            lineas.append(f"  hash_innovaciones={ri['hash_innovaciones'][:12]} "
                          f"rho_e2={ri['rho_e2']}")
    return "\n".join(lineas)


def main() -> None:
    """Punto de entrada de la oleada 2A (una realización por escenario)."""
    from . import _isotermas as IV

    if IV.sha256(IV.ISO_CSV) != IV.ISO_SHA:
        raise SystemExit("SHA-256 no coincide para isotermas_fig1.csv")
    isos_hc, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    resultado = ejecutar_oleada_2a(isos_hc)
    print(resumen_impresion(resultado))


if __name__ == "__main__":
    main()
