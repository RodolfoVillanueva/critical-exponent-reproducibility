# -*- coding: utf-8 -*-
"""v0.20 — Diagnóstico térmico prioritario (Mejora 10, §10.1–§10.4).

Módulo reproducible que lee los artefactos heredados
``datos/v6/perfil_tc_nodos.csv`` y ``datos/v14_comparacion_tc/ajustes.csv`` y
reconstruye, respetando ``_perfiles.py`` y ``_comparacion_tc.py``, el recorrido
de los óptimos condicionados por ``T_c`` para H∥c, filtro térmico 10–38 K,
``N = 0`` y ``N = 1/3``, ventanas de campo interno 20–40 y 30–40 kOe:

- 49 nodos por combinación (19–31 K, paso 0.25 K), sin duplicados ni ausencias,
  emparejados por ``(N, T_c)``;
- ``D_gamma^{(N)}(t) = γ̂_{30-40}^{(N)}(t) − γ̂_{20-40}^{(N)}(t)`` en la
  selección final y en las continuaciones ascendente y descendente;
- ``R_w(t) = RSS_w(t) / min_u RSS_w(u)`` con el objetivo RSS **físico** de peso
  unitario por observación (columna ``rss``; no se usan las columnas ponderadas
  ``_w`` ni ``chi2``/``chi2_red``);
- verificación de identidad de observaciones/temperaturas/campos/
  magnetizaciones/pesos frente al ajuste v0.14 (``identidad_filas.json``,
  recomputando los hashes con ``_comparacion_tc``), finitud, convergencia,
  concordancia de recorridos, coincidencia a 24 K (γ con tolerancia absoluta
  1e-6), mínimo continuo ≤ mínimo discreto, detección de ceros exactos y de
  todos los cambios de signo entre nodos consecutivos por separado para la
  selección final, la ascendente y la descendente (sin interpolar raíces).

Ninguna cifra se escribe a mano: todo procede de la lectura de los CSVs y de la
recomputación determinista de ``_comparacion_tc``.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._comun import INPUTS_DIR, OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
SALIDA = DATOS / "v15_diagnostico_termico"

N_VALS: List[float] = [0.0, 1.0 / 3.0]
WINDOWS: List[Tuple[str, float]] = [("20-40", 20000.0), ("30-40", 30000.0)]
TC_GRID: List[float] = [19.0 + 0.25 * k for k in range(49)]  # 19.00..31.00
T_MIN_10_38, T_MAX_10_38, H_MAX = 10.0, 38.0, 40000.0

TOL_GAMMA_24K = 1e-6          # tolerancia absoluta documentada para γ a 24 K
TOL_BETA_24K = 1e-6           # tolerancia absoluta para β a 24 K (misma escala)
TOL_RSS_24K_REL = 1e-6        # tolerancia relativa para RSS a 24 K
TOL_CONTINUO_REL = 1e-8       # tolerancia numérica para "continuo ≤ discreto"
TOL_CERO_EXACTO = 0.0         # un valor es "cero exacto" sólo si == 0.0


def _config_key(N: float, wname: str) -> str:
    """Clave de configuración tal como la materializa ``v6_completo``."""
    return f"Hc/10-38/N={N:.6f}/{wname}"


def _leer_nodos() -> Dict[str, Dict[float, Dict[str, str]]]:
    """Lee ``datos/v6/perfil_tc_nodos.csv`` indexado por ``config`` y ``Tc``."""
    out: Dict[str, Dict[float, Dict[str, str]]] = {}
    with (DATOS / "v6/perfil_tc_nodos.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["config"], {})[float(r["Tc"])] = r
    return out


def _leer_ajustes() -> Dict[Tuple[float, str, str], Dict[str, str]]:
    """Lee ``datos/v14_comparacion_tc/ajustes.csv`` indexado por (N, ventana, tipo)."""
    out: Dict[Tuple[float, str, str], Dict[str, str]] = {}
    with (DATOS / "v14_comparacion_tc/ajustes.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[(float(r["N"]), r["ventana"], r["tipo"])] = r
    return out


def _f(x: Optional[str]) -> Optional[float]:
    if x in (None, ""):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _verificar_nodos(nodos: Dict[float, Dict[str, str]], N: float, wname: str
                     ) -> Tuple[List[float], List[Dict[str, Any]], Dict[str, Any]]:
    """Verifica los 49 nodos (sin duplicados ni ausencias), finitud y convergencia.

    Devuelve ``(tcs, filas, diag)`` con los nodos ordenados por ``Tc``, las filas
    planas y un dict de diagnóstico (conteo, finitud, convergencia).
    """
    tcs = sorted(nodos.keys())
    esperados = TC_GRID
    sin_duplicados = len(tcs) == len(set(tcs))
    ausentes = [t for t in esperados if t not in nodos]
    sobrantes = [t for t in tcs if t not in esperados]
    filas: List[Dict[str, Any]] = []
    n_finito = 0
    n_convergentes = 0
    for t in esperados:
        r = nodos.get(t)
        if r is None:
            filas.append({"Tc": t, "presente": False})
            continue
        beta = _f(r["beta"])
        gamma = _f(r["gamma"])
        rss = _f(r["rss"])
        success = r.get("success") in ("True", "true", "1")
        finito = (beta is not None and gamma is not None and rss is not None)
        if finito:
            n_finito += 1
        if success and finito:
            n_convergentes += 1
        filas.append({
            "Tc": t, "presente": True,
            "beta": beta, "gamma": gamma, "rss": rss, "success": success,
            "beta_asc": _f(r["beta_asc"]), "gamma_asc": _f(r["gamma_asc"]),
            "rss_asc": _f(r["rss_asc"]),
            "beta_desc": _f(r["beta_desc"]), "gamma_desc": _f(r["gamma_desc"]),
            "rss_desc": _f(r["rss_desc"]),
        })
    diag = {
        "n_nodos": len(tcs),
        "sin_duplicados": sin_duplicados,
        "sin_ausencias": (len(ausentes) == 0 and len(sobrantes) == 0),
        "ausentes": ausentes,
        "sobrantes": sobrantes,
        "n_finitos": n_finito,
        "n_convergentes": n_convergentes,
        "todos_convergentes": bool(n_convergentes == len(esperados)),
        "todos_finitos": bool(n_finito == len(esperados)),
    }
    return esperados, filas, diag


def _reconstruir_identidad(isos_hc: Sequence[Dict[str, Any]], rho: Optional[float]
                           ) -> List[Dict[str, Any]]:
    """Reconstruye T/H_int/M/w por combinación y contrasta hashes con v0.14.

    Usa ``_comparacion_tc._dataset_con_identidad`` y ``_hash_arrays`` (misma
    maquinaria del ajuste v0.14) para recomputar ``n_iso``, ``n_pts``,
    ``hash_datos`` y ``hash_ids``, y los compara con
    ``datos/v14_comparacion_tc/identidad_filas.json``.
    """
    from . import _comparacion_tc as CTC

    identidad = json.loads((DATOS / "v14_comparacion_tc/identidad_filas.json").read_text(encoding="utf-8"))
    filas: List[Dict[str, Any]] = []
    for N in N_VALS:
        rho_use = rho if N > 0.0 else None
        for wname, hmin in WINDOWS:
            ds = CTC._dataset_con_identidad(isos_hc, N, rho_use,
                                            T_MIN_10_38, T_MAX_10_38, hmin, H_MAX)
            hash_datos = CTC._hash_arrays(ds["T"], ds["H"], ds["M"], ds["w"])
            clave = f"N={N:.6f}/{wname}"
            ref = identidad.get(clave)
            filas.append({
                "N": N, "ventana": wname,
                "n_iso": ds["n_iso"], "n_pts": ds["n_pts"],
                "hash_datos": hash_datos, "hash_ids": ds["hash_ids"],
                "n_iso_ok": (ref is not None and ds["n_iso"] == ref["n_iso"]),
                "n_pts_ok": (ref is not None and ds["n_pts"] == ref["n_pts"]),
                "hash_datos_ok": (ref is not None and hash_datos == ref["hash_datos"]),
                "hash_ids_ok": (ref is not None and ds["hash_ids"] == ref["hash_ids"]),
            })
    return filas


def _cambios_signo(tcs: Sequence[float], valores: Sequence[Optional[float]]
                   ) -> Dict[str, Any]:
    """Ceros exactos y pares consecutivos de signo opuesto (sin interpolar raíces)."""
    ceros: List[float] = []
    cambios: List[Dict[str, Any]] = []
    n = len(tcs)
    for i in range(n):
        v = valores[i]
        if v is not None and v == TOL_CERO_EXACTO:
            ceros.append(float(tcs[i]))
    for i in range(n - 1):
        a, b = valores[i], valores[i + 1]
        if a is None or b is None:
            continue
        if a * b < 0.0:
            cambios.append({
                "Tc_izq": float(tcs[i]), "Tc_der": float(tcs[i + 1]),
                "D_gamma_izq": float(a), "D_gamma_der": float(b),
            })
    return {"ceros_exactos": ceros, "cambios_signo": cambios}


def _desc(valores: Sequence[Optional[float]]) -> Dict[str, Any]:
    xs = np.array([v for v in valores if v is not None], dtype=np.float64)
    if xs.size == 0:
        return {"n": 0, "media": None, "desv": None, "min": None, "max": None}
    desv = float(np.std(xs, ddof=1)) if xs.size > 1 else 0.0
    return {"n": int(xs.size), "media": float(np.mean(xs)),
            "desv": desv, "min": float(np.min(xs)), "max": float(np.max(xs))}


def diagnostico_termico(isos_hc: Optional[Sequence[Dict[str, Any]]] = None,
                        rho: Optional[float] = None) -> Dict[str, Any]:
    """Ejecuta el diagnóstico térmico completo y devuelve el resultado estructurado.

    ``isos_hc``/``rho`` sólo se necesitan para la reconstrucción de identidad
    (``_comparacion_tc``); si son ``None`` esa reconstrucción se omite y las
    filas de identidad quedan ``ausentes``.
    """
    nodos_todo = _leer_nodos()
    ajustes = _leer_ajustes()

    identidad: Optional[List[Dict[str, Any]]] = None
    if isos_hc is not None:
        identidad = _reconstruir_identidad(isos_hc, rho)

    por_ventana: Dict[str, Dict[str, Any]] = {}
    nodos_rows: List[Dict[str, Any]] = []
    recorridos_rows: List[Dict[str, Any]] = []
    coincidencia_rows: List[Dict[str, Any]] = []

    for N in N_VALS:
        for wname, _hmin in WINDOWS:
            clave = _config_key(N, wname)
            sub = nodos_todo.get(clave, {})
            tcs, filas, diag = _verificar_nodos(sub, N, wname)
            rss_vals = [f["rss"] for f in filas if f.get("presente")]
            rss_arr = np.array([v for v in rss_vals if v is not None], dtype=np.float64)
            i_min = int(np.argmin(rss_arr)) if rss_arr.size else -1
            rss_min = float(rss_arr[i_min]) if i_min >= 0 else None
            tc_min = float(tcs[i_min]) if i_min >= 0 else None
            gamma_min = filas[i_min]["gamma"] if i_min >= 0 else None
            beta_min = filas[i_min]["beta"] if i_min >= 0 else None

            # R_w = rss / min(rss)
            for f, t in zip(filas, tcs):
                rss = f.get("rss")
                rw = (rss / rss_min) if (rss is not None and rss_min) else None
                f["R_w"] = rw
                nodos_rows.append({
                    "N": N, "ventana": wname, "Tc": t,
                    "beta": f.get("beta"), "gamma": f.get("gamma"),
                    "rss": f.get("rss"), "R_w": rw,
                    "success": f.get("success"),
                    "beta_asc": f.get("beta_asc"), "gamma_asc": f.get("gamma_asc"),
                    "rss_asc": f.get("rss_asc"),
                    "beta_desc": f.get("beta_desc"), "gamma_desc": f.get("gamma_desc"),
                    "rss_desc": f.get("rss_desc"),
                })
                if (f.get("gamma_asc") is not None and f.get("gamma_desc") is not None
                        and f.get("beta_asc") is not None and f.get("beta_desc") is not None
                        and f.get("rss_asc") is not None and f.get("rss_desc") is not None):
                    recorridos_rows.append({
                        "N": N, "ventana": wname, "Tc": t,
                        "diff_gamma": f["gamma_asc"] - f["gamma_desc"],
                        "diff_beta": f["beta_asc"] - f["beta_desc"],
                        "diff_rss": f["rss_asc"] - f["rss_desc"],
                    })

            # ajustes v0.14: fijo y libre
            fijo = ajustes.get((N, wname, "fijo"))
            libre = ajustes.get((N, wname, "libre"))
            tc_libre = _f(libre["Tc"]) if libre else None
            rss_libre = _f(libre["rss"]) if libre else None
            gamma_libre = _f(libre["gamma"]) if libre else None
            beta_libre = _f(libre["beta"]) if libre else None

            # coincidencia a 24 K contra el ajuste fijo
            nodo24 = next((f for f in filas if abs(f["Tc"] - 24.0) < 1e-12), None)
            coinc: Dict[str, Any] = {"N": N, "ventana": wname}
            if nodo24 is not None and fijo is not None:
                g24 = nodo24["gamma"]; b24 = nodo24["beta"]; r24 = nodo24["rss"]
                gf = _f(fijo["gamma"]); bf = _f(fijo["beta"]); rf = _f(fijo["rss"])
                dg = (g24 - gf) if (g24 is not None and gf is not None) else None
                db = (b24 - bf) if (b24 is not None and bf is not None) else None
                dr = ((r24 - rf) / rf) if (r24 is not None and rf is not None) else None
                coinc.update({
                    "beta_nodo": b24, "gamma_nodo": g24, "rss_nodo": r24,
                    "beta_fijo": bf, "gamma_fijo": gf, "rss_fijo": rf,
                    "delta_gamma": dg, "delta_beta": db, "delta_rss_rel": dr,
                    "gamma_ok": bool(dg is not None and abs(dg) <= TOL_GAMMA_24K),
                    "beta_ok": bool(db is not None and abs(db) <= TOL_BETA_24K),
                    "rss_ok": bool(dr is not None and abs(dr) <= TOL_RSS_24K_REL),
                })
            else:
                coinc.update({"disponible": False})
            coincidencia_rows.append(coinc)

            # mínimo continuo ≤ mínimo discreto
            continuo_no_supera = None
            if rss_libre is not None and rss_min is not None:
                continuo_no_supera = bool(rss_libre <= rss_min * (1.0 + TOL_CONTINUO_REL))

            por_ventana[clave] = {
                "N": N, "ventana": wname,
                "diagnostico_nodos": diag,
                "Tc_min_discreto": tc_min, "rss_min_discreto": rss_min,
                "beta_min_discreto": beta_min, "gamma_min_discreto": gamma_min,
                "Tc_optimo_continuo": tc_libre, "rss_optimo_continuo": rss_libre,
                "beta_optimo_continuo": beta_libre, "gamma_optimo_continuo": gamma_libre,
                "continuo_no_supera_discreto": continuo_no_supera,
                "nodos": filas,
            }

    # --- D_gamma(t) por N, emparejando las dos ventanas por (N, Tc) ---
    diferencias_rows: List[Dict[str, Any]] = []
    resumen_N: Dict[str, Any] = {}
    for N in N_VALS:
        w20 = por_ventana[_config_key(N, "20-40")]
        w30 = por_ventana[_config_key(N, "30-40")]
        m20 = {f["Tc"]: f for f in w20["nodos"] if f.get("presente")}
        m30 = {f["Tc"]: f for f in w30["nodos"] if f.get("presente")}
        # verificación de emparejamiento (mismo conjunto de Tcs)
        mismo_tc = set(m20.keys()) == set(m30.keys()) == set(TC_GRID)
        dg_final: List[Optional[float]] = []
        dg_asc: List[Optional[float]] = []
        dg_desc: List[Optional[float]] = []
        for t in TC_GRID:
            g20 = m20[t]["gamma"] if t in m20 else None
            g30 = m30[t]["gamma"] if t in m30 else None
            ga20 = m20[t]["gamma_asc"] if t in m20 else None
            ga30 = m30[t]["gamma_asc"] if t in m30 else None
            gd20 = m20[t]["gamma_desc"] if t in m20 else None
            gd30 = m30[t]["gamma_desc"] if t in m30 else None
            df = (g30 - g20) if (g30 is not None and g20 is not None) else None
            da = (ga30 - ga20) if (ga30 is not None and ga20 is not None) else None
            dd = (gd30 - gd20) if (gd30 is not None and gd20 is not None) else None
            dg_final.append(df); dg_asc.append(da); dg_desc.append(dd)
            diferencias_rows.append({
                "N": N, "Tc": t,
                "D_gamma": df, "D_gamma_asc": da, "D_gamma_desc": dd,
            })

        # desplazamiento libre D_gamma^libre = γ30(opt30) − γ20(opt20)
        g20_libre = w20["gamma_optimo_continuo"]
        g30_libre = w30["gamma_optimo_continuo"]
        dg_libre = (g30_libre - g20_libre) if (g30_libre is not None and g20_libre is not None) else None

        # D_gamma a 24 K (común a ambos ajustes)
        idx24 = TC_GRID.index(24.0)
        dg_24K = dg_final[idx24]

        resumen_N[f"N={N:.6f}"] = {
            "N": N,
            "emparejamiento_por_Tc": mismo_tc,
            "cambios_final": _cambios_signo(TC_GRID, dg_final),
            "cambios_asc": _cambios_signo(TC_GRID, dg_asc),
            "cambios_desc": _cambios_signo(TC_GRID, dg_desc),
            "D_gamma_24K": dg_24K,
            "D_gamma_libre": dg_libre,
            "gamma_libre_20_40": g20_libre, "gamma_libre_30_40": g30_libre,
            "Tc_libre_20_40": w20["Tc_optimo_continuo"],
            "Tc_libre_30_40": w30["Tc_optimo_continuo"],
        }

    # diferencias ascendente–descendente (máximas, por configuración)
    rec_resumen: Dict[str, Any] = {}
    for N in N_VALS:
        for wname, _hmin in WINDOWS:
            clave = _config_key(N, wname)
            rec = [r for r in recorridos_rows if r["N"] == N and r["ventana"] == wname]
            rec_resumen[clave] = {
                "max_abs_diff_gamma": float(max(abs(r["diff_gamma"]) for r in rec)) if rec else None,
                "max_abs_diff_beta": float(max(abs(r["diff_beta"]) for r in rec)) if rec else None,
                "max_abs_diff_rss": float(max(abs(r["diff_rss"]) for r in rec)) if rec else None,
            }

    return {
        "config": {"N": N_VALS, "ventanas": [w for w, _ in WINDOWS],
                   "grilla_Tc": TC_GRID, "filtro_termico": [T_MIN_10_38, T_MAX_10_38]},
        "identidad": identidad,
        "por_ventana": por_ventana,
        "por_N": resumen_N,
        "recorridos_resumen": rec_resumen,
        "nodos": nodos_rows,
        "diferencias": diferencias_rows,
        "recorridos": recorridos_rows,
        "coincidencia_24K": coincidencia_rows,
    }


def _celda(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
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
        if isinstance(o, (np.floating, float)):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, bool):
            return bool(o)
        return o

    with path.open("w", encoding="utf-8") as f:
        json.dump(clean(obj), f, ensure_ascii=False, indent=2)


# Integración técnica v0.20 (T-20261218-v20p)
def calcular_rw_24k() -> List[Dict[str, Any]]:
    """Calcula el coste descriptivo de imponer 24 K sobre la malla discreta.

    El denominador es el menor RSS físico entre nodos convergentes
    de la misma configuración. El óptimo continuo no interviene.
    """
    import math

    ruta_nodos = DATOS / "v6/perfil_tc_nodos.csv"
    ruta_coincidencia = SALIDA / "coincidencia_24K.csv"
    configuraciones = {
        _config_key(N, ventana): (N, ventana)
        for N in N_VALS
        for ventana, _ in WINDOWS
    }

    def comprobar(condicion, mensaje):
        if not condicion:
            raise ValueError(mensaje)

    def numero(valor, contexto):
        x = float(valor)
        comprobar(math.isfinite(x), f"Valor no finito en {contexto}")
        return x

    def verdadero(valor):
        return str(valor).strip().lower() in {"true", "1"}

    nodos = {clave: {} for clave in configuraciones}
    with ruta_nodos.open(encoding="utf-8", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            clave = fila["config"]
            if clave not in configuraciones:
                continue
            tc = numero(fila["Tc"], clave)
            comprobar(
                tc not in nodos[clave],
                f"Nodo duplicado en {clave}, Tc={tc}",
            )
            nodos[clave][tc] = fila

    coincidencias = {}
    with ruta_coincidencia.open(encoding="utf-8", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            clave = _config_key(numero(fila["N"], "N"), fila["ventana"])
            comprobar(clave in configuraciones, f"Configuración inesperada: {clave}")
            comprobar(clave not in coincidencias, f"Coincidencia duplicada: {clave}")
            coincidencias[clave] = fila

    comprobar(
        set(coincidencias) == set(configuraciones),
        "Cobertura incompleta de coincidencia_24K.csv",
    )

    resultados = []
    for clave, (N, ventana) in configuraciones.items():
        originales = nodos[clave]
        comprobar(
            set(originales) == set(TC_GRID),
            f"Malla térmica incompleta o inesperada en {clave}",
        )
        _, filas, diagnostico = _verificar_nodos(originales, N, ventana)
        comprobar(
            diagnostico["sin_ausencias"] and diagnostico["sin_duplicados"],
            f"Malla térmica inválida en {clave}",
        )

        validos = []
        for fila in filas:
            if not fila["success"]:
                continue
            comprobar(
                all(
                    fila[campo] is not None and math.isfinite(float(fila[campo]))
                    for campo in ("beta", "gamma", "rss")
                ),
                f"Nodo convergente no finito en {clave}, Tc={fila['Tc']}",
            )
            comprobar(
                float(fila["rss"]) > 0.0,
                f"RSS no positivo en {clave}, Tc={fila['Tc']}",
            )
            validos.append(fila)

        comprobar(bool(validos), f"Sin nodos convergentes en {clave}")
        minimo = min(validos, key=lambda f: (float(f["rss"]), float(f["Tc"])))
        a24 = [f for f in validos if float(f["Tc"]) == 24.0]
        comprobar(len(a24) == 1, f"Falta el nodo convergente de 24 K en {clave}")
        nodo = a24[0]
        cruce = coincidencias[clave]

        for campo, tolerancia in (
            ("beta", TOL_BETA_24K),
            ("gamma", TOL_GAMMA_24K),
            ("rss", TOL_RSS_24K_REL),
        ):
            valor = numero(nodo[campo], f"{clave}/{campo}")
            registrado = numero(cruce[f"{campo}_nodo"], f"{clave}/{campo}_nodo")
            fijo = numero(cruce[f"{campo}_fijo"], f"{clave}/{campo}_fijo")
            comprobar(
                math.isclose(valor, registrado, rel_tol=1e-12, abs_tol=1e-14),
                f"El nodo de {campo} no coincide con coincidencia_24K.csv en {clave}",
            )
            if campo == "rss":
                comprobar(fijo > 0.0, f"RSS fijo no positivo en {clave}")
                diferencia = abs(valor - fijo) / abs(fijo)
            else:
                diferencia = abs(valor - fijo)
            comprobar(
                diferencia <= tolerancia and verdadero(cruce[f"{campo}_ok"]),
                f"Falla la coincidencia de {campo} a 24 K en {clave}",
            )

        rss_24 = float(nodo["rss"])
        rss_min = float(minimo["rss"])
        cociente = rss_24 / rss_min
        comprobar(
            math.isfinite(cociente) and cociente >= 1.0,
            f"Cociente R_w inválido en {clave}",
        )
        resultados.append({
            "N": N,
            "ventana": ventana,
            "Tc_min_discreto": float(minimo["Tc"]),
            "rss_min_discreto": rss_min,
            "rss_24K": rss_24,
            "R_w_24K": cociente,
            "n_nodos_convergentes": len(validos),
            "coincidencia_24K": True,
        })

    return resultados


def materializar_rw_24k(res: Dict[str, Any]) -> None:
    """Sincroniza el cociente calculado, su CSV y el resumen térmico."""
    import math

    filas = calcular_rw_24k()
    for fila in filas:
        clave = _config_key(fila["N"], fila["ventana"])
        pv = res["por_ventana"][clave]
        for campo in ("Tc_min_discreto", "rss_min_discreto"):
            if not math.isclose(
                float(pv[campo]), float(fila[campo]),
                rel_tol=1e-12, abs_tol=1e-14,
            ):
                raise ValueError(f"El resumen térmico discrepa en {clave}/{campo}")

        nodos_24 = [
            n for n in res["nodos"]
            if _config_key(float(n["N"]), n["ventana"]) == clave
            and float(n["Tc"]) == 24.0
        ]
        if len(nodos_24) != 1:
            raise ValueError(f"Nodo térmico de 24 K ausente o duplicado en {clave}")
        if not math.isclose(
            float(nodos_24[0]["R_w"]), fila["R_w_24K"],
            rel_tol=1e-12, abs_tol=1e-14,
        ):
            raise ValueError(f"R_w incompatible con el diagnóstico previo en {clave}")

    res["rw_24K"] = filas
    _write_csv(
        SALIDA / "rw_24K.csv",
        filas,
        [
            "N", "ventana", "Tc_min_discreto", "rss_min_discreto",
            "rss_24K", "R_w_24K", "n_nodos_convergentes",
            "coincidencia_24K",
        ],
    )


def actualizar_resumen_termico(res: Dict[str, Any]) -> None:
    """Regenera únicamente el coste a 24 K, el JSON y la tabla legible."""
    materializar_rw_24k(res)
    _write_json(SALIDA / "resumen.json", res)
    _escribir_tabla_termica(res)


def materializar(res: Dict[str, Any]) -> None:
    """Escribe los CSVs y el resumen JSON en ``datos/v15_diagnostico_termico/``."""
    _write_csv(SALIDA / "nodos.csv", res["nodos"],
               ["N", "ventana", "Tc", "beta", "gamma", "rss", "R_w", "success",
                "beta_asc", "gamma_asc", "rss_asc", "beta_desc", "gamma_desc", "rss_desc"])
    _write_csv(SALIDA / "diferencias.csv", res["diferencias"],
               ["N", "Tc", "D_gamma", "D_gamma_asc", "D_gamma_desc"])
    _write_csv(SALIDA / "recorridos.csv", res["recorridos"],
               ["N", "ventana", "Tc", "diff_gamma", "diff_beta", "diff_rss"])
    _write_csv(SALIDA / "coincidencia_24K.csv", res["coincidencia_24K"],
               ["N", "ventana", "beta_nodo", "gamma_nodo", "rss_nodo",
                "beta_fijo", "gamma_fijo", "rss_fijo",
                "delta_gamma", "delta_beta", "delta_rss_rel",
                "gamma_ok", "beta_ok", "rss_ok", "disponible"])
    if res["identidad"] is not None:
        _write_csv(SALIDA / "identidad.csv", res["identidad"],
                   ["N", "ventana", "n_iso", "n_pts", "hash_datos", "hash_ids",
                    "n_iso_ok", "n_pts_ok", "hash_datos_ok", "hash_ids_ok"])

    # tabla de mínimos y cruces (una fila por N y por tipo de recorrido)
    min_cruces: List[Dict[str, Any]] = []
    for N in N_VALS:
        for wname, _hmin in WINDOWS:
            pv = res["por_ventana"][_config_key(N, wname)]
            min_cruces.append({
                "N": N, "ventana": wname, "tipo": "discreto",
                "Tc": pv["Tc_min_discreto"], "rss": pv["rss_min_discreto"],
                "gamma": pv["gamma_min_discreto"], "beta": pv["beta_min_discreto"],
            })
            min_cruces.append({
                "N": N, "ventana": wname, "tipo": "continuo",
                "Tc": pv["Tc_optimo_continuo"], "rss": pv["rss_optimo_continuo"],
                "gamma": pv["gamma_optimo_continuo"], "beta": pv["beta_optimo_continuo"],
            })
    _write_csv(SALIDA / "minimos.csv", min_cruces,
               ["N", "ventana", "tipo", "Tc", "rss", "gamma", "beta"])

    # cruces de signo de D_gamma por N y por recorrido
    cruces_rows: List[Dict[str, Any]] = []
    for nk, d in res["por_N"].items():
        for tipo, campo in (("final", "cambios_final"),
                            ("asc", "cambios_asc"),
                            ("desc", "cambios_desc")):
            for c in d[campo]["cambios_signo"]:
                cruces_rows.append({"N": d["N"], "recorrido": tipo, **c})
            for z in d[campo]["ceros_exactos"]:
                cruces_rows.append({"N": d["N"], "recorrido": tipo,
                                    "Tc_izq": z, "Tc_der": z,
                                    "D_gamma_izq": 0.0, "D_gamma_der": 0.0,
                                    "cero_exacto": True})
    _write_csv(SALIDA / "cruces.csv", cruces_rows,
               ["N", "recorrido", "Tc_izq", "Tc_der",
                "D_gamma_izq", "D_gamma_der", "cero_exacto"])

    actualizar_resumen_termico(res)


def _escribir_tabla_termica(res: Dict[str, Any]) -> None:
    # tabla suplementaria legible: diferencias entre recorridos y diagnósticos
    # numéricos completos (mínimos, óptimos, cruces, coincidencia a 24 K).
    lineas: List[str] = []
    lineas.append("# Diagnóstico térmico (v0.20, Mejora 10) — tabla suplementaria")
    lineas.append("")
    lineas.append("## Diferencias ascendente–descendente (máximas absolutas por configuración)")
    lineas.append("")
    lineas.append("| Configuración | max\\|Δγ\\| | max\\|Δβ\\| | max\\|ΔRSS\\| |")
    lineas.append("|---|---:|---:|---:|")
    for clave, rr in sorted(res["recorridos_resumen"].items()):
        lineas.append(f"| {clave} | {rr['max_abs_diff_gamma']:.3e} | "
                      f"{rr['max_abs_diff_beta']:.3e} | {rr['max_abs_diff_rss']:.3e} |")
    lineas.append("")
    lineas.append("## Mínimos discretos y óptimos continuos")
    lineas.append("")
    lineas.append("| Configuración | T_c discreto (K) | RSS discreto | T_c continuo (K) | RSS continuo | continuo ≤ discreto |")
    lineas.append("|---|---:|---:|---:|---:|---|")
    for N in N_VALS:
        for wname, _hmin in WINDOWS:
            pv = res["por_ventana"][_config_key(N, wname)]
            lineas.append(f"| N={N:.6f}, {wname} | {pv['Tc_min_discreto']} | "
                          f"{pv['rss_min_discreto']:.9f} | {pv['Tc_optimo_continuo']} | "
                          f"{pv['rss_optimo_continuo']:.9f} | {pv['continuo_no_supera_discreto']} |")
    lineas.append("")
    lineas.append("## Cambios de signo de D_gamma (intervalos entre nodos, sin raíz interpolada)")
    lineas.append("")
    lineas.append("| N | intervalo | D_gamma izquierdo | D_gamma derecho |")
    lineas.append("|---|---|---:|---:|")
    for nk, d in res["por_N"].items():
        for c in d["cambios_final"]["cambios_signo"]:
            lineas.append(f"| {d['N']:.6f} | {c['Tc_izq']}–{c['Tc_der']} K | "
                          f"{c['D_gamma_izq']:.6f} | {c['D_gamma_der']:.6f} |")
    lineas.append("")
    lineas.append("## Coincidencia a 24 K frente al ajuste fijo")
    lineas.append("")
    lineas.append("| Configuración | Δγ | Δβ | ΔRSS rel. | γ_ok | β_ok | rss_ok |")
    lineas.append("|---|---:|---:|---:|---|---|---|")
    for c in res["coincidencia_24K"]:
        lineas.append(f"| N={c['N']:.6f}, {c['ventana']} | {c['delta_gamma']:.3e} | "
                      f"{c['delta_beta']:.3e} | {c['delta_rss_rel']:.3e} | "
                      f"{c['gamma_ok']} | {c['beta_ok']} | {c['rss_ok']} |")
    lineas.append("")
    lineas.append("## Coste descriptivo de imponer 24 K")
    lineas.append("")
    lineas.append(
        "R_w(24 K) divide el RSS del nodo de 24 K por el menor RSS "
        "entre los nodos convergentes de la misma configuración. "
        "El mínimo es discreto y se distingue del óptimo continuo."
    )
    lineas.append("")
    lineas.append("| N | Ventana (kOe) | Mínimo discreto (K) | R_w(24 K) |")
    lineas.append("|---:|---|---:|---:|")
    for fila in res["rw_24K"]:
        lineas.append(
            f"| {fila['N']:.6f} | {fila['ventana']} | "
            f"{fila['Tc_min_discreto']:.2f} | {fila['R_w_24K']:.4f} |"
        )
    lineas.append("")
    (SALIDA / "tabla_suplementaria.md").write_text("\n".join(lineas).rstrip("\n") + "\n", encoding="utf-8")


def main() -> int:
    """Punto de entrada: materializa ``datos/v15_diagnostico_termico/``."""
    from . import _isotermas as IV

    if IV.sha256(IV.ISO_CSV) != IV.ISO_SHA:
        raise SystemExit("SHA-256 no coincide para isotermas_fig1.csv")
    isos_hc, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    rho_j = json.loads((INPUTS_DIR / "rho_euin2p2.json").read_text(encoding="utf-8"))
    rho_m = float(rho_j["density"]["rho_m_g_cm3"])
    res = diagnostico_termico(isos_hc=isos_hc, rho=rho_m)
    materializar(res)
    print("DIAGNOSTICO_TERMICO materializado en", SALIDA)
    for nk, d in res["por_N"].items():
        print(f"  {nk}: cambios_final={d['cambios_final']['cambios_signo']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
