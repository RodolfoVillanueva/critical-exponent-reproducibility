# -*- coding: utf-8 -*-
"""v0.20 — Comparación global con T_c fija (24 K) y libre continua (§3.1).

Bloque determinista principal de la candidata v0.20. Aísla el efecto de liberar
T_c sobre el desplazamiento entre ventanas, usando la ecuación de Arrott–Noakes
y el residuo en magnetización física ya implementados en
``_perfiles.residual_jac_an``, con la misma parametrización (amplitudes en
logaritmo), jacobiano analítico, ``MAX_NFEV`` y tolerancia refinada (1e-12).

Ocho ajustes principales:

    {N=0, 1/3} x {20-40, 30-40 kOe} x {T_c fija=24 K, T_c libre continua}.

Para cada combinación (N, ventana) se construye **una única** estructura de datos
y se entrega a ambos ajustes. Se conserva la secuencia de identificadores de
fila y su hash SHA-256, y se comprueba la igualdad exacta de T, H_int, M, w.

Ninguna cifra se escribe a mano: todo procede de una operación aritmética real.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from . import _perfiles as P
from . import _bloques as B
from ._comun import compute_internal_field_cgs

# ---------------------------------------------------------------------------
# Configuración prescrita (§3.1)
# ---------------------------------------------------------------------------

H_WINDOWS: List[Tuple[str, float]] = [("20-40", 20000.0), ("30-40", 30000.0)]
N_VALS: List[float] = [0.0, 1.0 / 3.0]
T_MIN_10_38, T_MAX_10_38, H_MAX = 10.0, 38.0, 40000.0
TC_FIJO = 24.0

# Cinco inicios térmicos históricos de ``_bloques.TC_GRID_LIBRE`` + 24 K.
TC_INITS_LIBRE: List[float] = [float(t) for t in B.TC_GRID_LIBRE] + [24.0]

# Malla focal completa V6 (perfil térmico discreto histórico): 19–31 K, paso
# 0.25 K. Es la malla que ``_perfiles.perfil_tc_discreto`` usa por defecto y la
# que V6 materializa en el mismo flujo (§3.1, criterio 2).
TC_GRID_FOCAL_COMPLETO: List[float] = [19.0 + 0.25 * k for k in range(49)]

# Contraste REDUCIDO de seis nodos: sólo para pruebas parciales. Debe ser
# distinguible de la malla completa; nunca se usa en la corrida integral.
TC_GRID_CONTRASTE_REDUCIDO: List[float] = [20.0, 22.0, 24.0, 26.0, 28.0, 30.0]

# Alias histórico (compatibilidad con pruebas ya existentes): es el reducido.
TC_GRID_CONTRASTE: List[float] = list(TC_GRID_CONTRASTE_REDUCIDO)

TOL = P.TOL_REFINADO  # 1e-12


# ---------------------------------------------------------------------------
# Dataset con identidad de fila conservada
# ---------------------------------------------------------------------------

def _canon_linea(isos: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Canonicaliza conservando ``linea``/``bloque`` (orden por T_K y por H).

    Réplica de ``canonicalize_isotherms`` preservando el identificador original
    de observación ``linea`` (número de fila 1-indexado en ``isotermas_fig1.csv``)
    y el de isoterma ``bloque``, para que la secuencia explícita de
    identificadores de fila del ajuste global sobreviva al filtrado por ventana.
    Si ``linea`` está ausente (datos sintéticos sin trazabilidad primaria), se
    usa ``linea_inicial + posición`` cuando ``linea_inicial`` existe, o un índice
    por posición como último respaldo.
    """
    out: List[Dict[str, Any]] = []
    for iso in isos:
        H = np.asarray(iso["H_Oe"], dtype=np.float64)
        M = np.asarray(iso["M"], dtype=np.float64)
        if "linea" in iso:
            L = np.asarray(iso["linea"], dtype=np.int64)
        elif "linea_inicial" in iso:
            L = np.asarray(iso["linea_inicial"], dtype=np.int64) + np.arange(len(H), dtype=np.int64)
        else:
            L = np.arange(len(H), dtype=np.int64)
        mask = np.isfinite(H) & np.isfinite(M)
        H, M, L = H[mask], M[mask], L[mask]
        if len(H) == 0:
            continue
        order = np.lexsort((M, H))
        d: Dict[str, Any] = {"T_K": float(iso["T_K"]), "H_Oe": H[order],
                             "M": M[order], "linea": L[order]}
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        if "linea_inicial" in iso:
            d["linea_inicial"] = iso["linea_inicial"]
        out.append(d)
    out.sort(key=lambda d: d["T_K"])
    return out


def _hash_ints(ids: Sequence[int]) -> str:
    """SHA-256 sobre la secuencia de identificadores de fila (orden canónico)."""
    h = hashlib.sha256()
    h.update(np.asarray(list(ids), dtype=np.int64).tobytes())
    return h.hexdigest()


def _dataset_con_identidad(
    isos: Sequence[Dict[str, Any]],
    N_demag: float,
    rho: Optional[float],
    tmin: float,
    tmax: float,
    hmin: float,
    hmax: float = H_MAX,
) -> Dict[str, Any]:
    """Réplica de ``_perfiles.build_dataset`` (ponderación por punto) que además
    conserva los identificadores primarios de bloque/linea de cada isoterma y la
    secuencia explícita de identificadores de fila ``ids`` (por punto, en el
    mismo orden de concatenación de ``T, H_int, M, w``) junto con su hash.

    La máscara es idéntica a la de ``build_dataset``: campo interno en
    [hmin, hmax], H_int > 0 y M > 0, con al menos 3 puntos por isoterma.
    """
    canon = _canon_linea(isos)
    isos_f: List[Dict[str, Any]] = []
    identidad: List[Dict[str, Any]] = []
    ids: List[int] = []
    for iso in canon:
        if not (tmin - 1e-9 <= iso["T_K"] <= tmax + 1e-9):
            continue
        hi = compute_internal_field_cgs(iso["H_Oe"], iso["M"], N_demag, rho)
        mask = ((hi >= hmin - 1e-9) & (hi <= hmax + 1e-9)
                & (hi > 0.0) & (iso["M"] > 0.0))
        if int(np.sum(mask)) < 3:
            continue
        isos_f.append({"T_K": float(iso["T_K"]), "H_Oe": hi[mask], "M": iso["M"][mask]})
        identidad.append({
            "bloque": int(iso.get("bloque", -1)),
            "linea_inicial": int(iso.get("linea_inicial", -1)),
            "T_K": float(iso["T_K"]),
            "n_pts": int(np.sum(mask)),
        })
        ids.extend(int(x) for x in iso["linea"][mask])

    T_list, H_list, M_list, w_list = [], [], [], []
    for iso in isos_f:
        n = int(len(iso["M"]))
        T_list.append(np.full(n, iso["T_K"]))
        H_list.append(iso["H_Oe"])
        M_list.append(iso["M"])
        w_list.append(np.ones(n))

    T = np.concatenate(T_list)
    H = np.concatenate(H_list)
    M = np.concatenate(M_list)
    w = np.concatenate(w_list)
    return {
        "T": T, "H": H, "M": M, "w": w,
        "n_iso": int(len(isos_f)), "n_pts": int(len(T)),
        "isos": isos_f, "identidad": identidad,
        "ids": ids, "hash_ids": _hash_ints(ids) if ids else None,
    }


def _hash_arrays(T: np.ndarray, H: np.ndarray, M: np.ndarray, w: np.ndarray) -> str:
    """SHA-256 sobre la concatenación byte-exacta de (T, H_int, M, w) en float64."""
    h = hashlib.sha256()
    for arr in (T, H, M, w):
        h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Ajuste con registro de CADA intento (incluidos fallos y excepciones)
# ---------------------------------------------------------------------------

def _ajuste_con_registro(
    ds: Dict[str, Any],
    fijar: Optional[str],
    valor: Optional[float],
    inits: Sequence[np.ndarray],
    tol: float = TOL,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Ajusta AN por ``least_squares`` trf y conserva cada intento por separado.

    A diferencia de ``_perfiles.fit_an`` (que descarta intentos fallidos
    internamente), devuelve el registro íntegro: éxito del optimizador,
    finitud, nfev, optimality, límites activos, excepción y RSS final.
    """
    T, H, M = ds["T"], ds["H"], ds["M"]
    w = ds.get("w", np.ones_like(M))
    fun, jac, free_idx, unpack = P._build_rj(T, H, M, w, fijar, valor)
    LB = P.LB_FULL[free_idx]
    UB = P.UB_FULL[free_idx]
    nombres = ["beta", "gamma", "log_a", "log_b", "Tc"]
    nombres_libres = [nombres[i] for i in free_idx]

    best: Optional[Dict[str, Any]] = None
    attempts: List[Dict[str, Any]] = []
    for i, x_full in enumerate(inits):
        x_full = np.asarray(x_full, dtype=np.float64).copy()
        if fijar is not None:
            x_full[P.PARAM_IDX[fijar]] = float(valor)
        x0 = x_full[free_idx]
        rec: Dict[str, Any] = {
            "indice": int(i),
            "beta0": float(x_full[P.IDX_BETA]),
            "gamma0": float(x_full[P.IDX_GAMMA]),
            "a0": float(math.exp(x_full[P.IDX_LOGA])),
            "b0": float(math.exp(x_full[P.IDX_LOGB])),
            "Tc0": float(x_full[P.IDX_TC]),
        }
        try:
            res = least_squares(fun, x0, jac=jac, bounds=(LB, UB), method="trf",
                                ftol=tol, xtol=tol, gtol=tol, max_nfev=P.MAX_NFEV)
            rec["excepcion"] = None
            rec["success_opt"] = bool(res.success)
            rec["nfev"] = int(res.nfev)
            rec["optimality"] = float(res.optimality)
            full = unpack(res.x)
            r = P.residual_jac_an(full, T, H, M)[0]
            finito = bool(np.all(np.isfinite(full)) and np.all(np.isfinite(r)))
            rec["finito"] = finito
            # límites activos (dentro de 1e-9 relativo)
            activos = []
            for k, name in enumerate(nombres_libres):
                lo, up = float(LB[k]), float(UB[k])
                xk = float(res.x[k])
                if abs(xk - lo) <= 1e-9 * max(1.0, abs(lo)) or abs(xk - up) <= 1e-9 * max(1.0, abs(up)):
                    activos.append(name)
            rec["limites_activos"] = activos
            if finito and res.success:
                rss = float(np.sum((w * r) ** 2))
                rec.update({
                    "beta": float(full[P.IDX_BETA]), "gamma": float(full[P.IDX_GAMMA]),
                    "a": float(math.exp(full[P.IDX_LOGA])), "b": float(math.exp(full[P.IDX_LOGB])),
                    "Tc": float(full[P.IDX_TC]), "rss": rss,
                })
                rec["converged"] = True
                if best is None or rss < best["rss"]:
                    best = {"theta": full.copy(), "rss": rss,
                            "beta": float(full[P.IDX_BETA]), "gamma": float(full[P.IDX_GAMMA]),
                            "a": float(math.exp(full[P.IDX_LOGA])), "b": float(math.exp(full[P.IDX_LOGB])),
                            "Tc": float(full[P.IDX_TC])}
            else:
                rec.update({"beta": None, "gamma": None, "a": None, "b": None,
                            "Tc": None, "rss": None})
                rec["converged"] = False
        except Exception as exc:  # noqa: BLE001 — registro íntegro de intentos
            rec["excepcion"] = type(exc).__name__
            rec["success_opt"] = None
            rec["nfev"] = None
            rec["optimality"] = None
            rec["finito"] = None
            rec["limites_activos"] = None
            rec.update({"beta": None, "gamma": None, "a": None, "b": None,
                        "Tc": None, "rss": None})
            rec["converged"] = False
        attempts.append(rec)
    return best, attempts


def _inits_fijos(ds: Dict[str, Any]) -> List[np.ndarray]:
    return P.calibrar_inits(ds, tc_libre=False)


def _inits_libres(ds: Dict[str, Any], theta_fijo: Optional[np.ndarray]) -> List[np.ndarray]:
    Hmax = float(np.max(ds["H"]))
    Mmax = float(np.max(np.abs(ds["M"])))
    out: List[np.ndarray] = []
    for (b0, g0) in P.INITS_EXPONENTES:
        a0, b_0 = P.an_calibration(b0, g0, Hmax, Mmax)
        for tc0 in TC_INITS_LIBRE:
            out.append(np.array([b0, g0, math.log(a0), math.log(b_0), tc0], dtype=np.float64))
    if theta_fijo is not None:
        out.append(np.asarray(theta_fijo, dtype=np.float64).copy())
    return out


def _contraste_discreto(ds: Dict[str, Any], tc_grid: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Perfil discreto completo (malla V6 focal) + reoptimización del mejor nodo.

    Reutiliza ``_perfiles.perfil_tc_discreto`` —el mismo motor que V6: tres
    inicializaciones fijas por nodo y continuación ascendente/descendente, con
    trazabilidad de **todos** los candidatos y fallos— para materializar el
    perfil discreto histórico sobre la malla ``tc_grid``. Selecciona el nodo de
    menor RSS, lo reoptimiza libremente (T_c liberado) a tolerancia refinada
    (1e-12) y devuelve el perfil completo, los candidatos y la reoptimización.

    ``tc_grid`` por defecto es la malla focal completa 19–31 K paso 0.25
    (``TC_GRID_FOCAL_COMPLETO``); el contraste reducido de seis nodos
    (``TC_GRID_CONTRASTE_REDUCIDO``) se reserva para pruebas parciales.
    """
    tc_grid = list(TC_GRID_FOCAL_COMPLETO) if tc_grid is None else [float(t) for t in tc_grid]
    p = P.perfil_tc_discreto(ds, tc_grid=tc_grid)
    nodos = list(p["nodos"])
    reopt = None
    if (p["Tc_hat"] is not None and p["beta_hat"] is not None
            and p["gamma_hat"] is not None and p["a_hat"] is not None
            and p["b_hat"] is not None):
        theta_nodo = np.array([p["beta_hat"], p["gamma_hat"],
                               math.log(p["a_hat"]), math.log(p["b_hat"]),
                               p["Tc_hat"]], dtype=np.float64)
        b_reopt, _ = _ajuste_con_registro(ds, None, None, [theta_nodo], tol=TOL)
        if b_reopt is not None:
            reopt = {"Tc": b_reopt["Tc"], "rss": b_reopt["rss"],
                     "beta": b_reopt["beta"], "gamma": b_reopt["gamma"]}
    return {
        "tc_grid": tc_grid,
        "n_nodos": int(len(tc_grid)),
        "n_convergentes": int(sum(1 for n in nodos if n is not None)),
        "Tc_hat": p["Tc_hat"],
        "rss_min": p["rss_min"],
        "beta_hat": p["beta_hat"], "gamma_hat": p["gamma_hat"],
        "a_hat": p["a_hat"], "b_hat": p["b_hat"],
        "reoptimizacion_mejor_nodo": reopt,
        "nodos": nodos,
        "candidatos": p["candidatos"],
    }


# ---------------------------------------------------------------------------
# Verificación del jacobiano por diferencias finitas en una solución interior
# ---------------------------------------------------------------------------

def verificar_jacobiano(ds: Dict[str, Any], theta: np.ndarray, eps: float = 1e-6) -> Dict[str, Any]:
    """Compara el jacobiano analítico con diferencias finitas centrales en theta."""
    T, H, M = ds["T"], ds["H"], ds["M"]
    w = ds.get("w", np.ones_like(M))
    theta = np.asarray(theta, dtype=np.float64)
    r0, J_ana = P.residual_jac_an(theta, T, H, M)
    n = len(r0)
    J_fd = np.zeros((n, 5), dtype=np.float64)
    for k in range(5):
        step = eps * max(1.0, abs(theta[k]))
        tp = theta.copy()
        tm = theta.copy()
        tp[k] += step
        tm[k] -= step
        rp = P.residual_jac_an(tp, T, H, M)[0]
        rm = P.residual_jac_an(tm, T, H, M)[0]
        J_fd[:, k] = (rp - rm) / (2.0 * step)
    diffs = np.abs(J_ana - J_fd) / np.maximum(1.0, np.abs(J_fd))
    return {
        "max_abs_diff": float(np.max(np.abs(J_ana - J_fd))),
        "max_rel_diff": float(np.max(diffs)),
        "ok": bool(np.max(diffs) < 1e-4),
    }


# ---------------------------------------------------------------------------
# Ejecución de la comparación
# ---------------------------------------------------------------------------

def comparacion_global(
    isos_hc,
    rho: float,
    n_vals: Optional[Sequence[float]] = None,
    h_windows: Optional[Sequence[Tuple[str, float]]] = None,
    tc_grid_contraste: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Ejecuta los ocho ajustes principales y materializa D, E, T y diagnósticos.

    ``n_vals`` y ``h_windows`` admiten subconjuntos (por defecto los ocho
    ajustes); se usan para acelerar las pruebas sin alterar la especificación.
    ``tc_grid_contraste`` es la malla del perfil discreto: por defecto la malla
    focal completa 19–31 K paso 0.25 (corrida integral); para pruebas parciales
    se puede pasar ``TC_GRID_CONTRASTE_REDUCIDO`` (seis nodos, distinguible).
    """
    n_vals = list(N_VALS) if n_vals is None else [float(n) for n in n_vals]
    h_windows = list(H_WINDOWS) if h_windows is None else list(h_windows)
    tc_grid_contraste = (list(TC_GRID_FOCAL_COMPLETO) if tc_grid_contraste is None
                         else [float(t) for t in tc_grid_contraste])
    filas: List[Dict[str, Any]] = []
    intentos: List[Dict[str, Any]] = []
    anidamiento: List[Dict[str, Any]] = []
    jacobianos: List[Dict[str, Any]] = []
    identificadores: List[Dict[str, Any]] = []
    resultados: Dict[str, Any] = {"por_combinacion": {}}

    for N in n_vals:
        rho_use = rho if N > 0.0 else None
        resultados["por_combinacion"][f"N={N:.6f}"] = {}
        for wname, hmin in h_windows:
            ds = _dataset_con_identidad(isos_hc, N, rho_use, T_MIN_10_38, T_MAX_10_38, hmin)
            hash_id = _hash_arrays(ds["T"], ds["H"], ds["M"], ds["w"])

            # secuencia explícita de identificadores de fila (por punto, en el
            # orden de concatenación del ajuste global) para materializar aparte
            # (validacion_2.md §2): bloque + T_K por isoterma, linea por punto.
            pos = 0
            for idn in ds["identidad"]:
                n = int(idn["n_pts"])
                for k in range(n):
                    identificadores.append({
                        "N": N, "ventana": wname,
                        "bloque": idn["bloque"], "T_K": idn["T_K"],
                        "linea": ds["ids"][pos + k],
                    })
                pos += n

            # ajuste fijo (Tc=24)
            inits_fijos = _inits_fijos(ds)
            best_fijo, att_fijo = _ajuste_con_registro(ds, "Tc", TC_FIJO, inits_fijos)

            # ajuste libre: 3 pares x 6 Tc + solución fija como inicio
            theta_fijo = best_fijo["theta"] if best_fijo is not None else None
            inits_libres = _inits_libres(ds, theta_fijo)
            best_libre, att_libre = _ajuste_con_registro(ds, None, None, inits_libres)

            clave = f"N={N:.6f}/{wname}"
            resultados["por_combinacion"][f"N={N:.6f}"][wname] = {
                "n_iso": ds["n_iso"], "n_pts": ds["n_pts"],
                "hash_datos": hash_id,
                "hash_ids": ds["hash_ids"],
                "fijo": _serializar_mejor(best_fijo),
                "libre": _serializar_mejor(best_libre),
            }

            # contraste con el perfil discreto (malla completa en corrida
            # integral) y reoptimización del mejor nodo
            contraste = _contraste_discreto(ds, tc_grid=tc_grid_contraste)
            reopt = contraste.get("reoptimizacion_mejor_nodo")
            resultados["por_combinacion"][f"N={N:.6f}"][wname]["contraste"] = contraste

            # validación 1: RSS libre <= RSS fijo (tolerancia numérica documentada)
            rss_fijo = best_fijo["rss"] if best_fijo else None
            rss_libre = best_libre["rss"] if best_libre else None
            val_anidado = None
            if rss_fijo is not None and rss_libre is not None:
                val_anidado = bool(rss_libre <= rss_fijo + 1e-8 * max(1.0, rss_fijo))
            anidamiento.append({
                "N": N, "ventana": wname,
                "rss_fijo": rss_fijo, "rss_libre": rss_libre,
                "libre_no_peor": val_anidado,
                "Tc_hat_discreto": contraste.get("Tc_hat"),
                "reopt_rss": reopt["rss"] if reopt else None,
                "reopt_Tc": reopt["Tc"] if reopt else None,
                "reopt_vs_libre": _comparar_reopt_libre(reopt, best_libre),
            })

            # validación 3: jacobiano por diferencias finitas en la solución libre
            jac_rec = None
            if best_libre is not None:
                jac_rec = verificar_jacobiano(ds, best_libre["theta"])
                jac_rec.update({"N": N, "ventana": wname})
                jacobianos.append(jac_rec)

            # fila del resultado principal
            def _row(tipo, best):
                if best is None:
                    return {"N": N, "ventana": wname, "tipo": tipo,
                            "beta": None, "gamma": None, "Tc": None, "rss": None,
                            "converged": False}
                return {"N": N, "ventana": wname, "tipo": tipo,
                        "beta": best["beta"], "gamma": best["gamma"],
                        "Tc": best["Tc"], "rss": best["rss"],
                        "converged": True}

            filas.append(_row("fijo", best_fijo))
            filas.append(_row("libre", best_libre))

            for a in att_fijo:
                a = dict(a)
                a.update({"N": N, "ventana": wname, "modelo": "fijo"})
                intentos.append(a)
            for a in att_libre:
                a = dict(a)
                a.update({"N": N, "ventana": wname, "modelo": "libre"})
                intentos.append(a)

    # derivados D, E, T
    derivados = _derivados(resultados)

    return {
        "filas": filas,
        "intentos": intentos,
        "anidamiento": anidamiento,
        "jacobianos": jacobianos,
        "derivados": derivados,
        "por_combinacion": resultados["por_combinacion"],
        "identificadores": identificadores,
        "n_intentos": len(intentos),
    }


def _serializar_mejor(best: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if best is None:
        return None
    return {"beta": best["beta"], "gamma": best["gamma"], "Tc": best["Tc"],
            "rss": best["rss"]}


def _comparar_reopt_libre(reopt: Optional[Dict[str, Any]],
                          libre: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Compara la reoptimización del mejor nodo con la solución libre continua.

    Coincidencia entendida como igualdad dentro de la tolerancia numérica
    documentada (1e-6 en exponentes y Tc; 1e-6 relativo en RSS). Un valor
    ausente se reporta como no coincidente (``None`` → ``False``).
    """
    tol = 1e-6
    out: Dict[str, Any] = {"disponible": bool(reopt is not None and libre is not None)}
    if reopt is None or libre is None:
        for k in ("Tc", "beta", "gamma", "rss"):
            out[f"{k}_coincide"] = False
        return out
    out["Tc_coincide"] = bool(abs(reopt["Tc"] - libre["Tc"]) <= tol)
    out["beta_coincide"] = bool(abs(reopt["beta"] - libre["beta"]) <= tol)
    out["gamma_coincide"] = bool(abs(reopt["gamma"] - libre["gamma"]) <= tol)
    out["rss_coincide"] = bool(abs(reopt["rss"] - libre["rss"]) <= tol * max(1.0, abs(libre["rss"])))
    out["coincide"] = bool(out["Tc_coincide"] and out["beta_coincide"]
                           and out["gamma_coincide"] and out["rss_coincide"])
    out["delta_Tc"] = float(reopt["Tc"] - libre["Tc"])
    out["delta_gamma"] = float(reopt["gamma"] - libre["gamma"])
    out["delta_beta"] = float(reopt["beta"] - libre["beta"])
    return out


def _gamma(best: Optional[Dict[str, Any]]) -> Optional[float]:
    return best["gamma"] if best else None


def _derivados(resultados: Dict[str, Any]) -> Dict[str, Any]:
    """D_gamma, D_beta, E_gamma, E_beta y D_T por N y por modelo (fijo/libre)."""
    comb = resultados["por_combinacion"]
    derivados: Dict[str, Any] = {}
    for N_key, wmap in comb.items():
        w20 = wmap.get("20-40")
        w30 = wmap.get("30-40")
        f20 = w20["fijo"] if w20 else None
        f30 = w30["fijo"] if w30 else None
        l20 = w20["libre"] if w20 else None
        l30 = w30["libre"] if w30 else None

        def _D(a, b, param):
            if a is None or b is None or a[param] is None or b[param] is None:
                return None
            return float(b[param] - a[param])

        dg_fija = _D(f20, f30, "gamma")
        dg_libre = _D(l20, l30, "gamma")
        db_fija = _D(f20, f30, "beta")
        db_libre = _D(l20, l30, "beta")
        dt = _D(l20, l30, "Tc")

        def _E(d_libre, d_fija):
            if d_libre is None or d_fija is None:
                return None
            return float(d_libre - d_fija)

        def _cambio_signo(d_fija, d_libre):
            if d_fija is None or d_libre is None:
                return "indeterminado"
            eps = 1e-9
            if abs(d_fija) < eps or abs(d_libre) < eps:
                return "indeterminado"
            return "si" if d_fija * d_libre < 0.0 else "no"

        derivados[N_key] = {
            "D_gamma_fija": dg_fija, "D_gamma_libre": dg_libre,
            "D_beta_fija": db_fija, "D_beta_libre": db_libre,
            "D_T": dt,
            "E_gamma": _E(dg_libre, dg_fija),
            "E_beta": _E(db_libre, db_fija),
            "cambio_signo_gamma": _cambio_signo(dg_fija, dg_libre),
            "cambio_signo_beta": _cambio_signo(db_fija, db_libre),
        }
    return derivados
