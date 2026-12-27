# -*- coding: utf-8 -*-
"""Punto de entrada: ejecuta V1–V6, MAP, los cálculos nuevos v0.13 (influencia,
geometría, campo interno) y los v0.20 (comparación de Tc, física, documental y
campaña emparejada), incluido el bloque APLICADO, y materializa CSVs/JSONs. Por defecto ejecuta TODOS los
bloques, sin resultados previos.

Comando canónico único (desde la raíz del paquete):

    python -B reproduccion/ejecutar.py

Equivale a:

    python -B reproduccion/ejecutar.py --bloques V1,V2,V3,V4,MAP,V5,V6,INFLUENCIA,GEOMETRIA,MONOTONIA,COMPARACION_TC,CAMPANA,FISICA,DOCUMENTAL,DIAGNOSTICO_TERMICO,P1_REAGREGACION,APLICADO

``CAMPANA`` se ejecuta **antes** que ``FISICA``: el diagnóstico de curvatura de
P1 (``FISICA``) lee ``datos/pareados/p1_replicas_map.csv`` materializado por la
campaña, de modo que el flujo integral partiendo de un estado limpio no dependa
de archivos heredados de una ejecución previa.

Todo cálculo se realiza sobre los artefactos versionados de las líneas de
referencia; nada se lee de un worktree de planificación ni de rutas personales.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy

_CAND = Path(__file__).resolve().parents[1]
if str(_CAND) not in sys.path:
    sys.path.insert(0, str(_CAND))

if __name__ == "__main__":
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--inputs-dir", default=None)
    _pre.add_argument("--output-dir", default=None)
    _pre_args, _ = _pre.parse_known_args()
    if _pre_args.inputs_dir:
        os.environ["CEI_INPUTS_DIR"] = str(Path(_pre_args.inputs_dir).resolve())
    if _pre_args.output_dir:
        os.environ["CEI_OUTPUT_DIR"] = str(Path(_pre_args.output_dir).resolve())

from reproduccion._comun import INPUTS_DIR, OUTPUT_DIR, PACKAGE_ROOT, sha256
from reproduccion import _widom as W
from reproduccion import _isotermas as IV
from reproduccion import _bloques as B
from reproduccion import _perfiles as P
from reproduccion import _influencia as I
from reproduccion import _geometria as G
from reproduccion import _monotonia as MT
from reproduccion._map import fit_map_iterativo
from reproduccion.tabla_s15 import escribir_tabla_s15_md
from reproduccion import _comparacion_tc as CTC
from reproduccion import _fisica as FIS
from reproduccion import _documental as DOC
from reproduccion import _campana as CA
from reproduccion import _curvatura as CURV
from reproduccion import _diagnostico_termico as DT
from reproduccion import _p1_reagregacion as P1R

# Directorio de salida configurable (por defecto la raíz del paquete)
N = OUTPUT_DIR
DATOS = N / "datos"
VERIF = N / "verificacion"

# Comando canónico único de reproducción: por defecto se materializan TODOS los
# bloques (V1–V6, MAP y los cálculos nuevos v0.13), sin depender de resultados
# previos. La coordinación ejecuta el flujo completo con este mismo default.
BLOQUES_POR_DEFECTO = "V1,V2,V3,V4,MAP,V5,V6,INFLUENCIA,GEOMETRIA,MONOTONIA,COMPARACION_TC,CAMPANA,FISICA,DOCUMENTAL,DIAGNOSTICO_TERMICO,P1_REAGREGACION,APLICADO"
# ``CAMPANA_ACOTADA`` es un bloque acotado de verificación focal (pocas réplicas),
# seleccionable con ``--bloques`` pero fuera del default integral (que ejecuta la
# campaña completa).
BLOQUES_CONOCIDOS = {b for b in BLOQUES_POR_DEFECTO.split(",") if b} | {"CAMPANA_ACOTADA"}


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, float):
            return o if math.isfinite(o) else None
        if isinstance(o, np.floating):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, (np.integer,)):
            return int(o)
        return o

    with path.open("w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, indent=2, default=str)


def v1() -> Dict[str, Any]:
    """V1 — Widom censal (doble procedencia × doble convención)."""
    res: Dict[str, Any] = {}
    rutas_rows: List[Dict[str, Any]] = []
    unidades_rows: List[Dict[str, Any]] = []
    for procedencia in ("historica", "primaria"):
        for convencion in ("principal", "independiente"):
            r = W.v1_clasificar(procedencia, convencion)
            key = f"{procedencia}_{convencion}"
            res[key] = {"n_rutas": r["n_rutas"], "n_unidades": r["n_unidades"]}
            for f in r["rutas"]:
                f = dict(f)
                f["procedencia"] = procedencia
                f["convencion"] = convencion
                rutas_rows.append(f)
            for u in r["unidades"]:
                unidades_rows.append({
                    "unidad": u["unidad"], "clase": u["clase"],
                    "procedencia": procedencia, "convencion": convencion,
                    "n_rutas": len(u["rutas"]),
                })
    _write_csv(DATOS / "v1/widom_rutas.csv", rutas_rows,
               ["procedencia", "convencion", "unidad", "ruta", "beta", "sigma_beta",
                "gamma", "sigma_gamma", "delta", "sigma_delta", "clase"])
    _write_csv(DATOS / "v1/widom_unidades.csv", unidades_rows,
               ["unidad", "clase", "procedencia", "convencion", "n_rutas"])

    # correcciones de precisión
    correcciones = [{"unidad": k[0], "ruta": k[1], **v} for k, v in W.CORRECCIONES_PRIMARIAS.items()]
    _write_csv(DATOS / "v1/correcciones_precision.csv", correcciones,
               ["unidad", "ruta", "beta", "gamma", "delta"])

    # variantes documentales (Mondal A012-013) — materializadas aparte, no agregadas
    variantes = [{
        "unidad": v.uid, "ruta": v.metodo,
        "beta": v.beta, "sigma_beta": v.sbeta,
        "gamma": v.gamma, "sigma_gamma": v.sgamma,
        "delta": v.delta, "sigma_delta": v.sdelta,
    } for v in W.cargar_variantes_v1()]
    _write_csv(DATOS / "v1/widom_variantes.csv", variantes,
               ["unidad", "ruta", "beta", "sigma_beta", "gamma", "sigma_gamma",
                "delta", "sigma_delta"])

    # testigos racionales de las rutas R bajo precisión primaria (§4.5)
    testigos = W.verificar_testigos_v1()
    _write_csv(DATOS / "v1/testigos_racionales.csv", testigos,
               ["unidad", "ruta", "en_banda_b", "en_banda_g", "en_banda_u",
                "en_banda_v", "A_w", "B_w", "smin", "smax", "s_lo", "s_hi",
                "barra_ok", "rho", "rho_admisible"])

    # invariancia racional de cada restitución de precisión primaria (V1):
    # detecta transposiciones de campo (validacion_3.md §3.1)
    invariancia = W.invariancia_racional_correcciones()
    _write_csv(DATOS / "v1/invariancia_precision.csv", invariancia,
               ["unidad", "ruta", "campo", "historico", "primario",
                "valor_racional_igual", "decimales_no_disminuyen",
                "decimales_historico", "decimales_primario"])

    # A019 MEC exclusión
    a019 = W.a019_mec_exclusion()
    res["a019_mec"] = {k: (str(v) if hasattr(v, "numerator") else v) for k, v in a019.items()}

    # resolución nominal
    rn = W.resolucion_nominal()
    _write_csv(DATOS / "v1/resolucion_nominal.csv", rn["filas"],
               ["row", "route_censal", "sigma_beta", "sigma_gamma",
                "K_lectura1", "K_lectura2", "resuelve_l1", "resuelve_l2", "resuelve_ambas"])
    res["resolucion_nominal"] = {"n_filas": rn["n_filas"],
                                 "n_suficiente": rn["n_resolucion_suficiente"]}

    # escala estadística
    ee = W.escala_estadistica()
    _write_csv(DATOS / "v1/escala_estadistica.csv", ee["universo"],
               ["articulo", "escala_estadistica_documentada"])
    res["escala_estadistica"] = {"n_universo": ee["n_universo"],
                                 "n_documentadas": ee["n_documentadas"]}
    return res


def v2() -> Dict[str, Any]:
    """V2 — Widom simultáneo en EuIn2X2."""
    # correcciones de precisión primaria (§5.1): 5.80(2) y 0.900(1)
    correcciones_v2 = [{
        "compuesto": k[0], "orientacion": k[1], "metodo": k[2], **v,
    } for k, v in W.CORRECCIONES_V2.items()]
    _write_csv(DATOS / "v2/correcciones_precision.csv", correcciones_v2,
               ["compuesto", "orientacion", "metodo", "beta", "sigma_beta",
                "gamma", "sigma_gamma", "delta", "sigma_delta"])

    sim = W.v2_simultaneo()
    _write_csv(DATOS / "v2/compatibilidad_simultanea.csv", sim["celdas"],
               ["celda", "clase", "compuesto", "orientacion", "metodo", "dW",
                "d_lo", "d_hi", "centro_ok", "smin", "smax", "s_lo", "s_hi", "barra_ok",
                "dW_lo_caja", "dW_hi_caja", "centro_infactible", "min_AB", "max_AB",
                "barra_infactible", "testigo_verificado"])
    certs = W.verificar_certificados()
    _write_csv(DATOS / "v2/certificados_racionales.csv", certs,
               ["celda", "b_w", "g_w", "u_w", "v_w", "dW", "sW", "rho",
                "en_banda_b", "en_banda_g", "en_banda_u", "en_banda_v",
                "dW_ok", "en_banda_d", "sW_ok", "en_banda_s", "rho_admisible", "ok"])
    excl = W.verificar_exclusiones()
    _write_csv(DATOS / "v2/exclusiones_racionales.csv", excl,
               ["celda", "min_AB", "cota_rectangular", "cota_referencia",
                "cota_rectangular_coincide", "max_admisible", "s_hi", "excluida"])
    return {"conteo": sim["conteo"],
            "n_certificados_ok": sum(1 for c in certs if c["ok"]),
            "n_exclusiones": sum(1 for e in excl if e["excluida"])}


def v4() -> Dict[str, Any]:
    """V4 — datos experimentales, dominio y desmagnetización."""
    r = IV.ejecutar_v4()
    c = r["orientacion_c"]
    ab = r["orientacion_ab"]
    _write_csv(DATOS / "v4/recorridos.csv",
               [{"orientacion": "c", **c["recorridos"]},
                {"orientacion": "ab", **ab["recorridos"]}],
               ["orientacion", "isotermas", "pasos_total", "pasos_positivos",
                "recorridos_descendentes", "recorridos_con_ascenso"])
    _write_csv(DATOS / "v4/dominio_termico.csv",
               [{"orientacion": "c", **c["dominio_termico"]},
                {"orientacion": "ab", **ab["dominio_termico"]}],
               ["orientacion", "archivo_completo", "filtro_nominal_10_38", "ramas_7_6"])
    _write_csv(DATOS / "v4/secantes_demag.csv",
               [{"metrica": "secante_completa_Nc", "valor": c["secante_demag"]["secante_completa_Nc"]},
                {"metrica": "min_adyacente_Nc", "valor": c["secante_demag"]["min_adyacente_Nc"]},
                {"metrica": "max_adyacente_Nc", "valor": c["secante_demag"]["max_adyacente_Nc"]}],
               ["metrica", "valor"])
    # trazabilidad de la cota secante hasta las filas primarias (L4161-4165)
    sec = c["secante_demag"]
    _write_csv(DATOS / "v4/secantes_demag_trazabilidad.csv", sec["puntos_usados"],
               ["linea", "H_T", "M_emu_g"])
    filas_ady = [{"par": f"{a['i']}-{a['j']}", **{k: v for k, v in a.items() if k not in ('i', 'j')}}
                 for a in sec["sensibilidad_pares_adyacentes"]]
    _write_csv(DATOS / "v4/secantes_demag_adyacentes.csv", filas_ady,
               ["par", "H_T_inicial", "H_T_final", "chi_ext", "N_c"])
    # tabla completa de isotermas (ambas orientaciones)
    filas_iso = IV.tabla_isotermas(r["isotermas_c"], "c") + IV.tabla_isotermas(r["isotermas_ab"], "ab")
    _write_csv(DATOS / "v4/isotermas.csv", filas_iso,
               ["orientacion", "indice", "T_K", "n_puntos", "H_min_Oe", "H_max_Oe",
                "M_min", "M_max", "abs_t"])
    # dominios por ventana/definición (ambas orientaciones)
    filas_dom = IV.dominio_por_ventana(r["isotermas_c"], "c") + IV.dominio_por_ventana(r["isotermas_ab"], "ab")
    _write_csv(DATOS / "v4/dominio_por_ventana.csv", filas_dom,
               ["orientacion", "dominio", "n_isotermas", "min_abs_t"])
    return {"orientacion_c": {"diagnostico": c["diagnostico"], "M_ref": c["M_ref"],
                              "rho_m_g_cm3": r["rho_m_g_cm3"], "rho_EDS_g_cm3": r["rho_EDS_g_cm3"]},
            "orientacion_ab": {"diagnostico": ab["diagnostico"], "M_ref": ab["M_ref"]}}


def map_block(isos_hc) -> Dict[str, Any]:
    """MAP — resultado focal, barrido adaptativo, F1 7/6, semillas, D_exp y pares."""
    focal = {}
    for wname, hmin in B.WINDOWS:
        res = fit_map_iterativo(isos_hc, T_min=B.T_MIN, T_max=B.T_MAX, H_min_Oe=hmin,
                                H_max_Oe=B.H_MAX, tc_mode="fijo_impreso", tc_fixed=24.0)
        focal[wname] = {"beta": float(res["beta"]), "gamma": float(res["gamma"]),
                        "n_below": int(res["n_below"]), "n_above": int(res["n_above"]),
                        "r2_map_mediana": float(res["r2_map_mediana"]),
                        "r2_ms": float(res["r2_ms"]), "r2_chi": float(res["r2_chi"]),
                        "converged": bool(res["converged"])}
    dgamma = focal["30-40"]["gamma"] - focal["20-40"]["gamma"]

    # barrido adaptativo 20-25 K (Serie H)
    perfil = B.perfil_D_exp(isos_hc)
    _write_csv(DATOS / "map/barrido_adaptativo.csv",
               [{"Tc": p["Tc"], "ventana": p["ventana"], "beta": p["beta"], "gamma": p["gamma"],
                 "n_below": p["n_below"], "n_above": p["n_above"],
                 "r2_map_mediana": p["r2_map_mediana"], "converged": p["converged"],
                 "admisible": p["admisible"]} for p in perfil["rows"]],
               ["Tc", "ventana", "beta", "gamma", "n_below", "n_above",
                "r2_map_mediana", "converged", "admisible"])

    # perfil D_exp con componentes y soportes de AMBAS ventanas (nodos admisibles)
    filas_por_tc = {}
    for r in perfil["rows"]:
        filas_por_tc.setdefault(r["Tc"], {})[r["ventana"]] = r
    perfil_d = []
    for p in perfil["pairs"]:
        r20 = filas_por_tc[p["Tc"]]["20-40"]
        r30 = filas_por_tc[p["Tc"]]["30-40"]
        perfil_d.append({"Tc": p["Tc"], "D_exp": p["dg"],
                         "gamma_20": p["gamma_20"], "gamma_30": p["gamma_30"],
                         "n_below_20": r20["n_below"], "n_above_20": r20["n_above"],
                         "n_below_30": r30["n_below"], "n_above_30": r30["n_above"],
                         "T_below_20": r20["T_below_members"], "T_above_20": r20["T_above_members"],
                         "T_below_30": r30["T_below_members"], "T_above_30": r30["T_above_members"]})
    _write_csv(DATOS / "v3/perfil_D_exp.csv", perfil_d,
               ["Tc", "D_exp", "gamma_20", "gamma_30",
                "n_below_20", "n_above_20", "n_below_30", "n_above_30",
                "T_below_20", "T_above_20", "T_below_30", "T_above_30"])

    # Serie F1 — barrido con soporte congelado 7/6 (separado del adaptativo)
    f1 = B.map_soporte_fijo_sweep(isos_hc)
    _write_csv(DATOS / "map/soporte_fijo.csv", f1["rows"],
               ["protocolo", "Tc", "ventana", "beta", "gamma", "n_below", "n_above",
                "residual_fp", "converged", "admisible", "motivos",
                "T_below_members", "T_above_members"])

    # Serie S — raíces hybr de las 9 semillas (D-v2.7 por raíz + membresía)
    sem = B.map_semillas_raices(isos_hc)
    _write_csv(DATOS / "map/semillas_raices.csv", sem["rows"],
               ["Tc", "ventana", "semilla", "converged", "beta", "gamma",
                "n_below", "n_above", "residual_fp", "soporte", "admisible", "motivos",
                "T_below_members", "T_above_members"])

    # Serie F2 — exclusión dinámica por zona muerta (1.0 y 1.5 K)
    f2 = B.map_f2_exclusion(isos_hc)
    _write_csv(DATOS / "map/exclusion_dinamica.csv", f2["filas"],
               ["dt_min", "Tc", "ventana", "beta", "gamma", "n_below", "n_above",
                "converged", "admisible", "motivos",
                "T_below_members", "T_above_members"])

    # agrupación de raíces por identidad de miembros + distancia ≤ 1e-3 (D-v2.7)
    grupos_series = []
    for tc in [20.0 + 0.25 * k for k in range(21)]:
        sem_rows_tc = [r for r in sem["rows"] if abs(r["Tc"] - tc) < 1e-9]
        for wname in ("20-40", "30-40"):
            for g in B.agrupar_raices_por_soporte([r for r in sem_rows_tc if r["ventana"] == wname]):
                grupos_series.append({"Tc": tc, "ventana": wname, **g})
    _write_csv(DATOS / "map/raices_agrupadas.csv", grupos_series,
               ["Tc", "ventana", "grupo_id", "cluster_id", "soporte", "beta", "gamma",
                "primera_semilla", "n_semillas", "semillas", "n_below", "n_above",
                "T_below_members", "T_above_members"])

    # tres comparaciones a 23.75 K y situación de 24.25 K
    comp = B.comparaciones_2375(isos_hc)
    _write_json(DATOS / "map/comparaciones_2375.json", comp)

    # detalle por isoterma (figura 2): pendientes e interceptos y regresiones térmicas
    filas_interceptos = []
    filas_termicas = []
    for wname, hmin in B.WINDOWS:
        b = focal[wname]["beta"]
        g = focal[wname]["gamma"]
        det = B.map_isotherm_detail(isos_hc, 24.0, hmin, b, g)
        for r in det["rows"]:
            filas_interceptos.append({"ventana_H": r["ventana_H"], **r})
        filas_termicas.append({"ventana_H": wname, **det["regresion_termica"]})
    _write_csv(DATOS / "map/interceptos_por_isoterma.csv", filas_interceptos,
               ["ventana_H", "T_K", "a", "b", "r2", "n", "rama", "Ms", "chi0_inv",
                "x_extrapolado"])
    _write_csv(DATOS / "map/regresiones_termicas.csv", filas_termicas,
               ["ventana_H", "beta", "gamma", "r2_ms", "r2_chi", "n_below", "n_above",
                "c_menos", "c_mas"])

    signos = {"positivos": sum(1 for p in perfil["pairs"] if p["dg"] > 0),
              "negativos": sum(1 for p in perfil["pairs"] if p["dg"] < 0)}
    return {"focal_24K": focal, "delta_gamma_24K": float(dgamma),
            "n_pares": len(perfil["pairs"]), "A_pp": perfil["A_pp"],
            "signos": signos,
            "D_exp_K_global": {tc: next(p["dg"] for p in perfil["pairs"] if abs(p["Tc"] - tc) < 1e-9)
                               for tc in (22.5, 22.75, 23.0)},
            "comparaciones_2375": comp}


def map_demag_block(isos_hc, isos_ab, rho, rho_eds) -> Dict[str, Any]:
    """MAP — matriz de desmagnetización §7.6 completa: focal, barrido, libre+KF,
    control térmico 16–32 y chequeos de filtro/densidad EDS."""
    r = B.map_desmagnetizacion(isos_hc, isos_ab, rho)
    _write_csv(DATOS / "map/desmagnetizacion.csv", r["rows"],
               ["orientacion", "ventana_T", "N", "ventana_H", "beta", "gamma", "Tc",
                "n_below", "n_above", "r2_map_mediana", "r2_ms", "r2_chi",
                "residual_fp", "converged", "admisible", "motivos"])

    # barrido de Tc impuesto (20–25 K + extensión 25.25–32 K)
    br = B.map_demag_barrido(isos_hc, isos_ab, rho)
    _write_csv(DATOS / "map/desmagnetizacion_barrido.csv", br["rows"],
               ["orientacion", "ventana_T", "N", "ventana_H", "Tc", "beta", "gamma",
                "n_below", "n_above", "r2_map_mediana", "r2_ms", "r2_chi",
                "residual_fp", "converged", "admisible", "motivos"])

    # ajuste libre + Kouvel–Fisher derivado (32 combinaciones base)
    lk = B.map_libre_kf(isos_hc, isos_ab, rho)
    _write_csv(DATOS / "map/libre_kf.csv", lk["rows"],
               ["orientacion", "ventana_T", "N", "ventana_H",
                "libre_beta", "libre_gamma", "libre_Tc", "libre_converged",
                "libre_residual_fp", "libre_admisible",
                "kf_beta", "kf_gamma", "kf_Tc", "kf_converged", "kf_admisible"])

    # control de transparencia [16, 32] K
    ctrl = B.map_demag_control_16_32(isos_hc, isos_ab, rho)
    _write_csv(DATOS / "map/desmagnetizacion_control_16_32.csv", ctrl["rows"],
               ["orientacion", "ventana_T", "N", "ventana_H", "Tc", "beta", "gamma",
                "n_below", "n_above", "r2_map_mediana", "r2_ms", "r2_chi",
                "residual_fp", "converged", "admisible", "motivos"])

    # chequeos filter_internal=False y densidad EDS
    chk = B.map_demag_checks(isos_hc, rho, rho_eds)
    _write_csv(DATOS / "map/desmagnetizacion_checks.csv", chk["rows"],
               ["tipo", "orientacion", "ventana_T", "N", "ventana_H", "rho",
                "beta", "gamma", "n_below", "n_above", "converged", "admisible", "motivos"])
    return {"desmagnetizacion_n": len(r["rows"]),
            "barrido_n": len(br["rows"]),
            "libre_kf_n": len(lk["rows"]),
            "control_16_32_n": len(ctrl["rows"]),
            "checks_n": len(chk["rows"])}


def v3_block(isos_hc) -> Dict[str, Any]:
    """V3 — 23 controles sintéticos: nodos, generadores, admisibilidad, amplitudes."""
    v3 = B.v3_controles(isos_hc)
    _write_csv(DATOS / "v3/perfiles_controles.csv", v3["perfiles_controles"],
               ["escenario", "verdad", "grilla", "variante", "Tc", "gamma_20", "gamma_30",
                "D_s", "n_below_20", "n_above_20", "n_below_30", "n_above_30",
                "T_below_20", "T_above_20", "T_below_30", "T_above_30"])
    _write_csv(DATOS / "v3/generadores.csv", v3["generadores"],
               ["escenario", "verdad", "grilla", "variante", "beta_true", "gamma_true",
                "Tc_true", "a", "b", "kappa", "eta", "seed"])
    _write_csv(DATOS / "v3/admisibilidad.csv", v3["admisibilidad"],
               ["escenario", "verdad", "grilla", "variante", "Tc", "ventana", "beta",
                "gamma", "n_below", "n_above", "converged", "admisible", "motivos"])
    _write_csv(DATOS / "v3/intersecciones.csv",
               [{"escenario": i["escenario"], "verdad": i["verdad"], "grilla": i["grilla"],
                 "variante": i["variante"], "n_propio": i["n_propio"], "K_s": i["K_s"],
                 "n_pair": i["n_pair"], "K_pair": i["K_pair"],
                 "n_global": i["n_global"], "K_global": i["K_global"]}
                for i in v3["intersecciones"]],
               ["escenario", "verdad", "grilla", "variante", "n_propio", "K_s",
                "n_pair", "K_pair", "n_global", "K_global"])
    _write_csv(DATOS / "v3/amplitudes.csv", v3["amplitudes"],
               ["escenario", "verdad", "grilla", "variante", "A_pp_propio",
                "A_pp_ctrl_pair", "A_pp_exp_pair", "A_pp_ctrl_global", "A_pp_exp_global",
                "n_propio", "n_pair", "n_global"])
    _write_csv(DATOS / "v3/recuperacion_S0.csv", v3["recuperacion_S0"],
               ["verdad", "grilla", "ventana", "dbeta", "dgamma", "converged",
                "beta", "gamma"])
    # contraste con cond03_1_sintetico.csv (referencia histórica)
    _write_csv(DATOS / "v3/escenarios.csv", v3["escenarios"],
               ["escenario", "verdad", "grilla", "variante", "n_pares", "A_pp", "sign_change"])
    # distribución completa de tamaños de soporte (nodos admisibles por escenario)
    filas_dist = []
    for n_pares in sorted(v3["distribucion_tamanos"].keys()):
        for desc in v3["distribucion_tamanos"][n_pares]:
            filas_dist.append({"n_nodos_admisibles": n_pares, "escenario_completo": desc})
    _write_csv(DATOS / "v3/distribucion_tamanos.csv", filas_dist,
               ["n_nodos_admisibles", "escenario_completo"])
    return {"A_pp_experimental_21nodos": v3["A_pp_experimental_21nodos"],
            "K_global": v3["K_global"], "A_pp_global": v3["A_pp_global"],
            "n_escenarios": v3["n_escenarios"], "control_S0": v3["control_S0"],
            "D_exp_K_global": v3["D_exp_K_global"]}


def v5(isos_hc, rho) -> Dict[str, Any]:
    """V5 — prueba predictiva entre ventanas (matriz completa, §9)."""
    r = B.v5_completo(isos_hc, rho)
    _write_csv(DATOS / "v5/prediccion_bidireccional.csv", r["resultados"],
               ["datos", "N", "ventana_T", "direccion", "Tc_fijo", "Tc", "beta",
                "gamma", "a", "b", "RMSE", "RMSE_rel", "sesgo", "chi2_red_pred", "n_train",
                "n_test", "rss", "converged"])
    _write_csv(DATOS / "v5/residuos_predictivos.csv", r["residuos"],
               ["datos", "N", "ventana_T", "direccion", "Tc_fijo", "obs_id", "isoterma_T",
                "H_int_Oe", "M_exp", "M_pred", "residuo", "sigma", "sigma_respaldo"])
    _write_csv(DATOS / "v5/ruido_por_isoterma.csv", r["ruido"],
               ["isoterma_T", "sigma", "respaldo", "n_puntos"])
    _write_csv(DATOS / "v5/ajustes_por_inicio.csv", r["ajustes"],
               ["datos", "N", "ventana_T", "direccion", "Tc_fijo", "beta0", "gamma0",
                "Tc0", "converged", "beta", "gamma", "a", "b", "Tc", "rss", "success",
                "nfev", "optimality"])
    _write_csv(DATOS / "v5/generacion_controles.csv", r["generacion"],
               ["datos", "N", "beta_true", "gamma_true", "Tc_true", "a", "b", "seed",
                "n_isotermas"])
    _write_csv(DATOS / "v5/particiones.csv", r["particiones"],
               ["N", "ventana_T", "particion", "n"])

    def _focal(datos, direccion, tc_fijo):
        pred = [x for x in r["resultados"] if x["datos"] == datos
                and abs(x["N"] - 1.0 / 3.0) < 1e-12 and x["ventana_T"] == "10-38"
                and x["direccion"] == direccion and x["Tc_fijo"] == tc_fijo]
        return pred[0] if pred else None

    return {"n_resultados": len(r["resultados"]),
            "n_residuos": len(r["residuos"]),
            "M_ref": r["M_ref"],
            "focal_A_to_B_fijo": _focal("experimento", "A_to_B", 24.0),
            "focal_A_to_B_libre": _focal("experimento", "A_to_B", None),
            "focal_S1": _focal("S1", "A_to_B", 24.0)}


def v6(isos_hc, rho) -> Dict[str, Any]:
    """V6 — perfiles continuos (exploración completa), ponderación y perfiles térmicos."""
    r = P.v6_completo(isos_hc, rho)

    # perfiles continuos β y γ (experimento + S1)
    filas_beta: List[Dict[str, Any]] = []
    filas_gamma: List[Dict[str, Any]] = []
    filas_cruces: List[Dict[str, Any]] = []
    filas_componentes: List[Dict[str, Any]] = []
    filas_min_sec: List[Dict[str, Any]] = []
    filas_malla: List[Dict[str, Any]] = []
    filas_tangenciales: List[Dict[str, Any]] = []
    filas_verificacion: List[Dict[str, Any]] = []
    filas_cambios_rama: List[Dict[str, Any]] = []
    filas_cruces_sin_cerrar: List[Dict[str, Any]] = []
    filas_reinicios: List[Dict[str, Any]] = []
    for w, d in r["perfiles_continuos"].items():
        for datos in ("experimento", "S1"):
            for param in ("beta", "gamma"):
                p = d[datos][param]
                fila = {"ventana": w, "datos": datos, "parametro": param,
                        "optimo": p["optimo"],
                        "inferior": (p["intervalo"] or [None, None])[0],
                        "superior": (p["intervalo"] or [None, None])[1],
                        "W_10": p["W_10"],
                        "n_componentes": len(p.get("componentes", [])),
                        "contacto_limite": ",".join(p.get("contactos_limite", [])) or None,
                        "ancho_acreditado": p.get("ancho_acreditado")}
                (filas_beta if param == "beta" else filas_gamma).append(fila)
                principal = p["intervalo"]
                for comp in p.get("componentes", []):
                    filas_componentes.append({
                        "ventana": w, "datos": datos, "parametro": param,
                        "inferior": comp[0], "superior": comp[1],
                        "es_principal": principal is not None
                        and abs(comp[0] - principal[0]) < 1e-12
                        and abs(comp[1] - principal[1]) < 1e-12,
                    })
                for ms in p.get("minimos_secundarios", []):
                    filas_min_sec.append({"ventana": w, "datos": datos, "parametro": param, **ms})
                for c in p["cruces"]:
                    filas_cruces.append({"ventana": w, "datos": datos, **c})
                for xv, qv in zip(p.get("grid_x", []), p.get("grid_q", [])):
                    filas_malla.append({
                        "ventana": w, "datos": datos, "parametro": param,
                        "x": xv,
                        "Q_rel": None if (isinstance(qv, float) and math.isnan(qv)) else qv,
                    })
                for t in p.get("tangenciales", []):
                    filas_tangenciales.append({
                        "ventana": w, "datos": datos, "parametro": param, "x": t,
                    })
                for v in p.get("verificacion_independiente", []):
                    filas_verificacion.append({"ventana": w, "datos": datos, "parametro": param, **v})
                for cb in p.get("cambios_rama", []):
                    filas_cambios_rama.append({"ventana": w, "datos": datos, "parametro": param, **cb})
                for nc in p.get("cruces_sin_cerrar", []):
                    filas_cruces_sin_cerrar.append({"ventana": w, "datos": datos, "parametro": param, **nc})
                rc = p.get("reinicio_conjunto")
                if rc is not None:
                    filas_reinicios.append({"ventana": w, "datos": datos, "parametro": param, **rc})
    _write_csv(DATOS / "v6/perfil_beta.csv", filas_beta,
               ["ventana", "datos", "parametro", "optimo", "inferior", "superior", "W_10",
                "n_componentes", "contacto_limite", "ancho_acreditado"])
    _write_csv(DATOS / "v6/perfil_gamma.csv", filas_gamma,
               ["ventana", "datos", "parametro", "optimo", "inferior", "superior", "W_10",
                "n_componentes", "contacto_limite", "ancho_acreditado"])
    _write_csv(DATOS / "v6/cruces.csv", filas_cruces,
               ["ventana", "datos", "parametro", "raiz", "Q_rel", "residuo_umbral",
                "success", "nfev", "optimality"])
    _write_csv(DATOS / "v6/componentes.csv", filas_componentes,
               ["ventana", "datos", "parametro", "inferior", "superior", "es_principal"])
    _write_csv(DATOS / "v6/minimos_secundarios.csv", filas_min_sec,
               ["ventana", "datos", "parametro", "x", "Q_rel", "refinado"])
    _write_csv(DATOS / "v6/malla_perfil.csv", filas_malla,
               ["ventana", "datos", "parametro", "x", "Q_rel"])
    _write_csv(DATOS / "v6/tangenciales.csv", filas_tangenciales,
               ["ventana", "datos", "parametro", "x"])
    _write_csv(DATOS / "v6/diagnosticos_convergencia.csv", filas_verificacion,
               ["ventana", "datos", "parametro", "x", "Q_rel_continuacion",
                "Q_rel_independiente", "discrepancia", "coinciden",
                "success_continuacion", "nfev_continuacion", "optimality_continuacion",
                "rss_independiente", "success_independiente", "nfev_independiente",
                "optimality_independiente"])
    _write_csv(DATOS / "v6/cambios_rama.csv", filas_cambios_rama,
               ["ventana", "datos", "parametro", "x_previo", "x", "salto_rel",
                "tramo_refinado"])
    _write_csv(DATOS / "v6/cruces_sin_cerrar.csv", filas_cruces_sin_cerrar,
               ["ventana", "datos", "parametro", "a", "b", "motivo"])
    _write_csv(DATOS / "v6/reinicios.csv", filas_reinicios,
               ["ventana", "datos", "parametro", "x_perfilado", "rss_perfilado",
                "rss_reiniciado", "x_reiniciado"])

    # óptimos conjuntos por ponderación (punto vs isoterma)
    filas_pond: List[Dict[str, Any]] = []
    for w, d in r["ponderaciones"].items():
        for pond in ("punto", "iso"):
            o = d[pond]
            filas_pond.append({"ventana": w, "ponderacion": pond, **o})
    _write_csv(DATOS / "v6/ponderaciones.csv", filas_pond,
               ["ventana", "ponderacion", "Tc", "beta", "gamma", "a", "b", "rss"])

    # perfiles térmicos discretos (20 configuraciones históricas)
    filas_tc: List[Dict[str, Any]] = []
    filas_nodos: List[Dict[str, Any]] = []
    for config, p in r["perfiles_termicos"].items():
        filas_tc.append({
            "config": config, "n_iso": p.get("n_iso"), "n_pts": p.get("n_pts"),
            "frac_converged": p.get("frac_converged"),
            "Tc_hat": p["Tc_hat"], "minimo_en_borde": p["minimo_en_borde"],
            "rss_min": p["rss_min"], "rmse_min": p.get("rmse_min"),
            "beta_hat": p.get("beta_hat"), "gamma_hat": p.get("gamma_hat"),
            "W_10": p["W_10"],
            "chi2_red_min": p["chi2_red_min"],
            "chi2_red_ponderado_min": p["chi2_red_ponderado_min"],
            "Tc_chi2_red_ponderado_min": p["Tc_chi2_red_ponderado_min"],
        })
        for n in p["nodos"]:
            if n is None:
                continue
            filas_nodos.append({"config": config, **n})
    _write_csv(DATOS / "v6/perfil_tc_discreto.csv", filas_tc,
               ["config", "n_iso", "n_pts", "frac_converged", "Tc_hat", "minimo_en_borde",
                "rss_min", "rmse_min", "beta_hat", "gamma_hat", "W_10",
                "chi2_red_min", "chi2_red_ponderado_min", "Tc_chi2_red_ponderado_min"])
    _write_csv(DATOS / "v6/perfil_tc_nodos.csv", filas_nodos,
               ["config", "Tc", "rss", "beta", "gamma", "a", "b", "success", "chi2", "chi2_red",
                "beta_w", "gamma_w", "a_w", "b_w",
                "rss_asc", "beta_asc", "gamma_asc", "rss_desc", "beta_desc", "gamma_desc"])

    # candidatos individuales por nodo (inicializaciones fijas y continuaciones
    # ascendente/descendente, incluidos fallos, antes de la selección por mínimo)
    filas_candidatos: List[Dict[str, Any]] = []
    for config, p in r["perfiles_termicos"].items():
        for c in p.get("candidatos", []):
            filas_candidatos.append({
                "config": config, "Tc": c["Tc"], "origen": c["origen"],
                "indice_inicio": c["indice_inicio"],
                "beta0": c["beta0"], "gamma0": c["gamma0"], "a0": c["a0"], "b0": c["b0"],
                "Tc0": c["Tc0"],
                "beta": c["beta"], "gamma": c["gamma"], "a": c["a"], "b": c["b"],
                "success": c["success"], "rss": c["rss"], "rss_unw": c["rss_unw"],
                "nfev": c["nfev"], "optimality": c["optimality"], "fallo": c["fallo"],
                "seleccion": ";".join(c["seleccion"]) if c["seleccion"] else None,
            })
    _write_csv(DATOS / "v6/perfil_tc_candidatos.csv", filas_candidatos,
               ["config", "Tc", "origen", "indice_inicio",
                "beta0", "gamma0", "a0", "b0", "Tc0",
                "beta", "gamma", "a", "b", "success", "rss", "rss_unw", "nfev",
                "optimality", "fallo", "seleccion"])

    # residuos firmados en el óptimo y tabla de dominio
    _write_csv(DATOS / "v6/residuos_signed.csv", r["residuos_signed"],
               ["perfil", "Tc_opt", "T_K", "H_Oe", "M_exp", "M_AN", "residuo"])
    _write_csv(DATOS / "v6/tabla_dominio.csv", r["tabla_dominio"],
               ["orientacion", "ventana_T", "N", "ventana_H", "T_K", "t_abs",
                "M_min_emu_g", "M_max_emu_g", "M_min_Msat", "M_max_Msat", "n_pts"])

    # resumen compacto (los detalles completos quedan en los CSVs)
    resumen_perfiles = {}
    for w, d in r["perfiles_continuos"].items():
        resumen_perfiles[w] = {}
        for datos in ("experimento", "S1"):
            resumen_perfiles[w][datos] = {
                param: {"optimo": d[datos][param]["optimo"],
                        "intervalo": d[datos][param]["intervalo"],
                        "W_10": d[datos][param]["W_10"],
                        "n_componentes": len(d[datos][param].get("componentes", []))}
                for param in ("beta", "gamma")
            }
    resumen_termicos = {
        config: {"Tc_hat": p["Tc_hat"], "W_10": p["W_10"], "chi2_red_min": p["chi2_red_min"],
                 "minimo_en_borde": p["minimo_en_borde"]}
        for config, p in r["perfiles_termicos"].items()
    }
    return {
        "perfiles_continuos": resumen_perfiles,
        "ponderaciones": r["ponderaciones"],
        "perfiles_termicos": resumen_termicos,
        "n_iso_exp": r["n_iso_exp"],
        "n_configs_termicas": len(r["perfiles_termicos"]),
        "n_residuos_signed": len(r["residuos_signed"]),
    }


def _rows_json_lists(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Serializa valores de lista/tupla como cadenas JSON para exportar a CSV."""
    out: List[Dict[str, Any]] = []
    for r in rows:
        out.append({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, tuple, dict)) else v)
                    for k, v in r.items()})
    return out


def influencia_block(isos_hc) -> Dict[str, Any]:
    """Análisis de influencia (§4–§6): cocientes, omisión y reestimaciones."""
    coc = I.cocientes_termicos(isos_hc)
    omi = I.omision_condicionada(isos_hc)
    cong = I.reestimacion_congelada(isos_hc)
    adap = I.reestimacion_adaptativa(isos_hc)
    mult = I.multiplicidad_omitida(isos_hc)
    pareada = I.comparacion_pareada(isos_hc)

    _write_csv(DATOS / "influencia/cocientes_termicos.csv", coc["filas"],
               ["rama", "T_K", "extrap_20", "extrap_30", "cociente_30_20", "d_ln", "z_ln"])
    _write_json(DATOS / "influencia/resumen_pendientes.json", {
        "delta_beta": coc["delta_beta"], "delta_gamma": coc["delta_gamma"],
        "resumen": coc["resumen"], "focal": coc["focal"]})

    _write_csv(DATOS / "influencia/omision_condicionada.csv", omi["filas"],
               ["rama", "omitido_T_K", "z", "d", "palanca", "residuo",
                "pendiente_completa", "pendiente_reducida",
                "cambio_directo", "cambio_formula", "concuerda"])
    _write_json(DATOS / "influencia/omision_resumen.json", omi["resumen"])

    _write_csv(DATOS / "influencia/reestimacion_congelada.csv", _rows_json_lists(cong["filas"]),
               ["omision_T_K", "omision_bloque", "tipo_omision", "ventana", "inicio",
                "beta", "gamma",
                "n_below", "n_above", "residual_fp", "converged", "admisible",
                "motivos", "soporte_exacto", "metodo",
                "esperado_below", "esperado_above", "obtenido_below", "obtenido_above",
                "esperado_bloques_below", "esperado_bloques_above",
                "obtenido_bloques_below", "obtenido_bloques_above",
                "intentos_fallidos", "n_intentos_fallidos", "n_intentos_auxiliares",
                "r2_map_mediana", "r2_ms", "r2_chi"])
    _write_csv(DATOS / "influencia/intentos_auxiliares.csv",
               _rows_json_lists(cong["intentos_auxiliares"]),
               ["omision_T_K", "omision_bloque", "tipo_omision", "ventana", "inicio",
                "tipo", "inicio_punto", "convergio", "motivo"])
    _write_csv(DATOS / "influencia/reestimacion_adaptativa.csv", _rows_json_lists(adap["filas"]),
               ["omision_T_K", "tipo_omision", "ventana", "beta", "gamma",
                "n_below", "n_above", "residual_fp", "converged", "admisible",
                "motivos", "soporte_entrada_below", "soporte_entrada_above",
                "soporte_salida_below", "soporte_salida_above", "sustituido",
                "r2_map_mediana", "r2_ms", "r2_chi"])
    _write_csv(DATOS / "influencia/multiplicidad_omitida.csv", _rows_json_lists(mult["filas"]),
               ["omision_T_K", "tipo_omision", "ventana", "semilla", "converged",
                "beta", "gamma", "n_below", "n_above", "residual_fp", "soporte",
                "admisible", "motivos", "T_below_members", "T_above_members"])
    _write_csv(DATOS / "influencia/multiplicidad_grupos.csv", _rows_json_lists(mult["grupos"]),
               ["omision_T_K", "tipo_omision", "ventana", "grupo_id", "cluster_id",
                "soporte", "beta", "gamma", "primera_semilla", "n_semillas",
                "semillas", "n_below", "n_above", "T_below_members", "T_above_members"])
    _write_csv(DATOS / "influencia/comparacion_pareada.csv", _rows_json_lists(pareada["filas"]),
               ["modalidad", "inicio", "omision_T_K", "tipo_omision",
                "beta_20", "beta_30", "gamma_20", "gamma_30",
                "delta_beta", "delta_gamma", "cambio_delta_beta", "cambio_delta_gamma",
                "n_below_20", "n_above_20", "n_below_30", "n_above_30",
                "soporte_exacto_20", "soporte_exacto_30", "comparable", "motivo_exclusion"])
    _write_json(DATOS / "influencia/miembros_focales.json", {
        "lower_members": cong["lower_members"], "upper_members": cong["upper_members"],
        "lower_bloques": cong["lower_bloques"], "upper_bloques": cong["upper_bloques"]})
    _write_json(DATOS / "influencia/comparacion_pareada_resumen.json", {
        "n_congelada_nominal_comparables": pareada["n_congelada_nominal_comparables"],
        "n_congelada_continuidad_comparables": pareada["n_congelada_continuidad_comparables"],
        "n_adaptativa_comparables": pareada["n_adaptativa_comparables"],
        "adaptativa_no_comparables": pareada["adaptativa_no_comparables"],
    })

    n_cong = len(cong["filas"])
    n_adap = len(adap["filas"])
    return {"delta_beta": coc["delta_beta"], "delta_gamma": coc["delta_gamma"],
            "amplitud_beta": coc["resumen"]["inferior"]["amplitud"],
            "amplitud_gamma": coc["resumen"]["superior"]["amplitud"],
            "n_omisiones_condicionadas": len(omi["filas"]),
            "n_reestimacion_congelada": n_cong,
            "n_reestimacion_adaptativa": n_adap,
            "n_multiplicidad": len(mult["filas"]),
            "n_multiplicidad_grupos": len(mult["grupos"]),
            "multiplicidad_n_admisibles": mult["n_admisibles"],
            "multiplicidad_n_combos_con_grupo": mult["n_combos_con_grupo"],
            "n_comparacion_pareada": len(pareada["filas"]),
            "congelada_soporte_exacto_todos": bool(all(r["soporte_exacto"] for r in cong["filas"]))}


def geometria_block() -> Dict[str, Any]:
    """Geometría de la resolución nominal (§8)."""
    casos = G.casos_geometria()
    geo = G.resolucion_nominal_geometria()
    _write_csv(DATOS / "geometria/casos_geometria.csv", casos,
               ["caso", "sigma_beta", "sigma_gamma", "sigma_beta_sq", "sigma_gamma_sq",
                "resuelve_l1_disjuncion", "resuelve_l1_explicito", "resuelve_l2",
                "esperado_l1", "esperado_l2", "concuerda_l1", "esperado_cumplido"])
    _write_csv(DATOS / "geometria/resolucion_nominal_geometria.csv", geo["filas"],
               ["row", "route_censal", "sigma_beta", "sigma_gamma", "K_min",
                "resuelve_l1_disjuncion", "resuelve_l1_explicito", "resuelve_l2",
                "par_limitante_domina", "concuerda_disjuncion_explicito"])
    _write_json(DATOS / "geometria/region_de_fallo.json", G.region_de_fallo())
    return {"n_filas": geo["n_filas"],
            "n_resuelve_ambas": geo["n_resuelve_ambas"],
            "dominancia_universal": geo["dominancia_universal"],
            "concordancia_universal": geo["concordancia_universal"],
            "n_casos": len(casos),
            "casos_esperados_cumplidos": all(c["esperado_cumplido"] for c in casos)}


def monotonia_block(isos_hc, rho_m) -> Dict[str, Any]:
    """Campo interno, secantes, linealidad y comparación Ul Ain (§9–§10)."""
    isos_hc_linea, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    sec = MT.secante_extendida(rho_m)
    mon = MT.monotonia_campo_interno(isos_hc_linea, rho_m)
    lin = MT.linealidad_isotermas(isos_hc)
    cmp_ = MT.comparacion_ul_ain(isos_hc)

    _write_json(DATOS / "monotonia/secante_extendida.json", sec)
    _write_csv(DATOS / "monotonia/monotonia_campo_interno.csv", _rows_json_lists(mon["filas"]),
               ["N", "T_K", "en_dominio_10_38", "n_filas", "n_pares", "min_H_int_Oe",
                "campos_no_positivos", "pares_invertidos", "empates", "lineas_no_positivas",
                "max_inversion_DeltaH_int", "max_inversion_lineas",
                "apl_bajo_pares", "apl_bajo_invertidos",
                "apl_20_40_pares", "apl_20_40_invertidos",
                "apl_30_40_pares", "apl_30_40_invertidos",
                "int_bajo_pares", "int_bajo_invertidos",
                "int_20_40_pares", "int_20_40_invertidos",
                "int_30_40_pares", "int_30_40_invertidos"])
    _write_json(DATOS / "monotonia/monotonia_resumen.json", mon["resumen"])
    _write_csv(DATOS / "monotonia/linealidad_isotermas.csv", lin["filas"],
               ["ventana_H", "T_K", "rama", "r2", "es_focal"])
    _write_json(DATOS / "monotonia/linealidad_resumen.json", lin["resumen"])
    _write_json(DATOS / "monotonia/comparacion_ul_ain.json", cmp_)
    _write_json(DATOS / "monotonia/procedencia_densidad.json", MT.procedencia_densidad())
    return {"secante_completa_Nc": sec["secante_completa_Nc"],
            "min_adyacente_Nc": sec["min_adyacente_Nc"],
            "n_isotermas_monotonia": len(mon["filas"]),
            "monotonia_resumen": mon["resumen"],
            "linealidad": lin["resumen"]}


def comparacion_tc_block(isos_hc, rho) -> Dict[str, Any]:
    """v0.20 — comparación global con T_c fija (24 K) y libre continua (§3.1)."""
    r = CTC.comparacion_global(isos_hc, rho)
    _write_csv(DATOS / "v14_comparacion_tc/ajustes.csv", r["filas"],
               ["N", "ventana", "tipo", "beta", "gamma", "Tc", "rss", "converged"])
    _write_csv(DATOS / "v14_comparacion_tc/intentos.csv",
               _rows_json_lists(r["intentos"]),
               ["N", "ventana", "modelo", "indice", "beta0", "gamma0", "a0", "b0", "Tc0",
                "excepcion", "success_opt", "nfev", "optimality", "finito",
                "limites_activos", "beta", "gamma", "a", "b", "Tc", "rss", "converged"])
    _write_csv(DATOS / "v14_comparacion_tc/anidamiento.csv",
               _rows_json_lists(r["anidamiento"]),
               ["N", "ventana", "rss_fijo", "rss_libre", "libre_no_peor",
                "Tc_hat_discreto", "reopt_rss", "reopt_Tc", "reopt_vs_libre"])
    _write_csv(DATOS / "v14_comparacion_tc/jacobianos.csv", r["jacobianos"],
               ["N", "ventana", "max_abs_diff", "max_rel_diff", "ok"])
    _write_json(DATOS / "v14_comparacion_tc/derivados.json", r["derivados"])
    _write_json(DATOS / "v14_comparacion_tc/por_combinacion.json", r["por_combinacion"])
    # secuencia explícita de identificadores de fila del ajuste global (por punto)
    # y su hash, junto al hash de los vectores numéricos (validacion_2.md §2).
    _write_csv(DATOS / "v14_comparacion_tc/identificadores_filas.csv", r["identificadores"],
               ["N", "ventana", "bloque", "T_K", "linea"])
    identidad_filas: Dict[str, Any] = {}
    for nk, wmap in r["por_combinacion"].items():
        for wn, wd in wmap.items():
            identidad_filas[f"{nk}/{wn}"] = {
                "n_iso": wd["n_iso"], "n_pts": wd["n_pts"],
                "hash_datos": wd["hash_datos"], "hash_ids": wd["hash_ids"],
            }
    _write_json(DATOS / "v14_comparacion_tc/identidad_filas.json", identidad_filas)
    return {"n_intentos": r["n_intentos"], "derivados": r["derivados"],
            "identidad_filas": identidad_filas}


def fisica_block(isos_hc, rho) -> Dict[str, Any]:
    """v0.20 — escalas físicas, extremos y 14 R² por ventana (§2 y §5)."""
    r = FIS.fisica_completa(isos_hc, rho)
    for wn in ("20-40", "30-40"):
        _write_csv(DATOS / f"fisica/r2_por_isoterma_{wn}.csv",
                   r["r2_por_ventana"][wn],
                   ["T_K", "r2", "n", "rama", "a", "b", "M_min_frac", "M_max_frac",
                    "bloque", "linea_inicial"])
    _write_json(DATOS / "fisica/escalas.json", {
        "constantes": r["constantes"],
        "masa_molar_g_mol": r["masa_molar_g_mol"],
        "momento_ideal_emu_g": r["momento_ideal_emu_g"],
        "N_A_mu_B_emu_mol": r["N_A_mu_B_emu_mol"],
        "maximo_global": r["maximo_global"],
        "maximo_global_frac": r["maximo_global_frac"],
        "escala_zeeman": r["escala_zeeman"],
        "escalas_zeeman_2_3_4T": r["escalas_zeeman_2_3_4T"],
        "extremos_ventana": r["extremos_ventana"],
        "focal_map": r["focal_map"],
    })

    # control puntual del signo de κ (validacion_1.md §4): V-A sin ruido, 24 K,
    # campos comunes e identificadores conservados, soporte y estado real.
    isos_linea, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    kappa = CA.control_kappa(isos_linea)
    _write_json(DATOS / "fisica/kappa_control.json", kappa)

    # diagnóstico de curvatura firmada de las rectas MAP (§5): experimento,
    # P0_emparejado (MAP con soporte congelado recuperado), P0_generador
    # (coordenadas generadoras V-A) y P1 sobre las mismas filas (identificadores
    # verificados por hash), con los exponentes MAP de P1 reutilizados del CSV
    # (población principal soporte exacto), sin re-ejecutar la campaña.
    curv = CURV.diagnostico_curvatura(isos_linea)
    _write_json(DATOS / "fisica/curvatura.json", curv)
    filas_curv: List[Dict[str, Any]] = []
    for src in ("experimento", "P0_emparejado", "P0_generador", "P1"):
        for wn in ("20-40", "30-40"):
            for f in curv[src][wn]["filas"]:
                filas_curv.append({"fuente": src, "ventana": wn, **f})
    _write_csv(DATOS / "fisica/curvatura_por_isoterma.csv", filas_curv,
               ["fuente", "ventana", "T_K", "bloque", "n", "a", "b", "r2",
                "sst", "rms_y", "c2", "signo_c2", "linea_exacta", "rss_linea",
                "rss_cuad", "reduccion_rss", "reduccion_rss_rel",
                "rms_residual", "sqrt_rss_line_sst", "magnitud_cuadratica_norm",
                "curvatura_norm"])

    # diagnóstico extendido de curvatura de P1 sobre las 86 réplicas comparables
    # (población principal con soporte exacto): reutiliza los exponentes MAP del
    # CSV de campaña, regenera las innovaciones y verifica su hash, sin re-ejecutar
    # el MAP ni repetir la campaña (validacion_2.md §2). Requiere que CAMPANA se
    # haya ejecutado antes (orden garantizado en ``main``).
    curv_p1 = CURV.curvatura_p1_replicas(isos_linea)
    _write_json(DATOS / "fisica/curvatura_p1_replicas_resumen.json", curv_p1["resumen"])
    _write_csv(DATOS / "fisica/curvatura_p1_replicas.csv", curv_p1["filas"],
               ["r", "ventana", "T_K", "bloque", "n", "signo_c2",
                "reduccion_rss_rel", "linea_exacta", "c2", "rss_linea",
                "reduccion_rss", "sqrt_rss_line_sst", "magnitud_cuadratica_norm"])

    return {"masa_molar_g_mol": r["masa_molar_g_mol"],
            "momento_ideal_emu_g": r["momento_ideal_emu_g"],
            "maximo_global": r["maximo_global"],
            "extremos_ventana": r["extremos_ventana"],
            "kappa_control": kappa,
            "curvatura_resumen": {src: {wn: curv[src][wn]["resumen"]
                                        for wn in ("20-40", "30-40")}
                                  for src in ("experimento", "P0_emparejado",
                                              "P0_generador", "P1")},
            "curvatura_igualdad_filas": curv["igualdad_filas"],
            "curvatura_p1_resumen": curv_p1["resumen"]}


def documental_block() -> Dict[str, Any]:
    """v0.20 — sensibilidad geométrica a T y vías de δ (§6.1 y §6.2)."""
    r = DOC.documental_completa()
    sensibilidad = DOC.sensibilidad_widom()
    _write_csv(DATOS / "documental/sensibilidad_widom.csv", sensibilidad,
               list(sensibilidad[0]))
    _write_json(DATOS / "documental/intervalo_t.json", r["intervalo_t"])
    _write_csv(DATOS / "documental/vias_delta.csv", r["vias_delta"]["rutas"],
               ["unidad", "estudio", "metodo", "origen_estimacion_delta", "categoria", "doi"])
    _write_json(DATOS / "documental/vias_delta_conteo.json", r["vias_delta"]["conteo"])
    _write_json(DATOS / "documental/poblaciones.json", r["poblaciones"])
    return {"sensibilidad_widom": sensibilidad,
            "intervalo_t": r["intervalo_t"],
            "vias_delta_conteo": r["vias_delta"]["conteo"],
            "poblaciones": r["poblaciones"]}


def _resumen_campana(r: Dict[str, Any]) -> Dict[str, Any]:
    """Resumen compacto de una campaña (no duplica los CSV/JSON ya materializados).

    Identifica explícitamente la población de cada media del contraste
    (validacion_2.md §1): ``contraste_D_gamma_media`` corresponde a los
    convergentes (127/128 en P1); ``contraste_D_gamma_media_principal`` a la
    población principal con soporte exacto (86/128), que es la que se narra.
    """
    out: Dict[str, Any] = {
        "n_p1": r["config"]["n_p1"], "n_e": r["config"]["n_e"],
        "exactos_cumple_global": r["exactos_cumple_global"],
        "identidad_verificada": r["identidad_verificada"],
    }
    for esc in ("P1", "E1", "E2"):
        res = r["resumenes"][esc]
        pob = res["poblaciones"]
        out[esc] = {
            "n_replicas": res["n_replicas"],
            "n_convergentes": res["n_convergentes"],
            "n_admisibles_historica": res["n_admisibles_historica"],
            "n_principal": res["n_principal"],
            "n_admisibles": res["n_admisibles"],
            "n_perdida_soporte": res["n_perdida_soporte"],
            "contraste_D_gamma_media": res["contraste_D_gamma"]["media"],
            "contraste_D_gamma_media_poblacion": "convergentes",
            "contraste_D_gamma_media_principal":
                pob["principal_soporte_exacto"]["contraste_D_gamma"]["media"],
            "contraste_D_gamma_err_mc_principal":
                pob["principal_soporte_exacto"]["contraste_D_gamma"]["error_mc"],
        }
    return out


def campana_block() -> Dict[str, Any]:
    """v0.20 — campaña completa de controles emparejados (§3.2–§3.5).

    Materializa `datos/pareados/` (128 réplicas P1 + 256 pares E1/E2): contrastes
    MAP/global sobre observaciones idénticas, escala empírica por isoterma, fallos
    y descriptivos Monte Carlo. Carga las isotermas con ``linea`` y verifica el
    SHA-256 del CSV primario.
    """
    return _resumen_campana(CA.campana(None))


def campana_acotada_block() -> Dict[str, Any]:
    """v0.20 — campaña acotada (pocas réplicas) para verificación focal.

    Materializa `datos/pareados_acotado/` sin ejecutar la campaña completa; es la
    vía de validación independiente de la maquinaria de pareado y clasificación.
    """
    return _resumen_campana(CA.campana_acotada(None))


def diagnostico_termico_block(isos_hc, rho) -> Dict[str, Any]:
    """v0.20 — diagnóstico térmico prioritario (Mejora 10, §10.1–§10.4).

    Lee ``datos/v6/perfil_tc_nodos.csv`` y ``datos/v14_comparacion_tc/ajustes.csv``
    (materializados por V6 y COMPARACION_TC) y materializa
    ``datos/v15_diagnostico_termico/``: recorridos de óptimos condicionados por
    T_c, D_gamma(t), RSS relativos, identidad frente al ajuste v0.14, mínimos
    discretos/continuos y cruces de signo.
    """
    res = DT.diagnostico_termico(isos_hc=isos_hc, rho=rho)
    DT.materializar(res)
    return res


def p1_reagregacion_block() -> Dict[str, Any]:
    """v0.20 — reagregación de P1 desde ``datos/pareados/contrastes.csv`` (§6).

    Distingue ``D_gamma_map`` de ``contraste_D_gamma`` y materializa
    ``datos/pareados/p1_reagregado.json`` y ``p1_reagregado.csv`` con las
    identidades de población y sus medias, desviaciones muestrales y máximos.
    """
    return P1R.reagregar_p1(escribir=True)


# Integración técnica v0.20 (T-20261218-v20p)
def aplicado_block(isos_hc, rho) -> Dict[str, Any]:
    """Ejecuta la matriz prospectiva usando las referencias materializadas de V5."""
    from reproduccion import _aplicado as AP

    return AP.ejecutar(isos_hc, rho)


def guardar_resumen_y_manifiesto(
    bloques: List[str],
    resumen: Dict[str, Any],
) -> None:
    """Escribe los metadatos comunes sin recalcular bloques científicos."""
    _write_json(DATOS / "resumen_ejecucion.json", {
        "tarea": "T-20261218-v20p",
        "bloques": bloques,
        "resumen": resumen,
    })

    manifiesto = {}
    for f in sorted(DATOS.rglob("*")):
        if f.is_file():
            if f.is_symlink() or not f.resolve().is_relative_to(DATOS.resolve()):
                raise ValueError(f"Salida redirigida: {f}")
            manifiesto[f.relative_to(N).as_posix()] = sha256(f)
    _write_json(VERIF / "manifiesto_sha256.json", manifiesto)


def construir_parser():
    """Parser de argumentos de ``ejecutar.py`` (expuesto para su comprobación)."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Materializa V1-V6, MAP, los cálculos nuevos v0.13 y los "
                    "v0.20 (comparación Tc, física, documental y campaña "
                    "emparejada), incluido APLICADO. Por defecto ejecuta TODOS los bloques, sin "
                    "resultados previos.")
    parser.add_argument("--bloques", default=BLOQUES_POR_DEFECTO,
                        help="bloques a ejecutar, separados por coma (por defecto "
                             "todos: %s)" % BLOQUES_POR_DEFECTO)
    parser.add_argument("--inputs-dir", default=None,
                        help="directorio de insumos (por defecto: <paquete>/inputs)")
    parser.add_argument("--output-dir", default=None,
                        help="directorio de salida (por defecto: raíz del paquete)")
    return parser


def _bloques_desde_argv(argv: List[str]) -> List[str]:
    parser = construir_parser()
    args = parser.parse_args(argv)
    bloques = [b.strip().upper() for b in args.bloques.split(",") if b.strip()]
    desconocidos = sorted(set(bloques) - BLOQUES_CONOCIDOS)
    if desconocidos:
        parser.error("bloques desconocidos: %s (conocidos: %s)"
                     % (", ".join(desconocidos), BLOQUES_POR_DEFECTO))
    return bloques


def main(argv: List[str] = None) -> int:
    bloques = _bloques_desde_argv(argv)

    DATOS.mkdir(parents=True, exist_ok=True)
    VERIF.mkdir(parents=True, exist_ok=True)
    for d in ("v1", "v2", "v3", "v4", "map", "v5", "v6", "influencia", "geometria", "monotonia",
              "v14_comparacion_tc", "fisica", "documental"):
        (DATOS / d).mkdir(parents=True, exist_ok=True)

    _necesitan_rho = {"MAP", "V5", "V6", "MONOTONIA", "COMPARACION_TC", "FISICA", "DIAGNOSTICO_TERMICO", "APLICADO"}
    _necesitan_isos_hc = {"MAP", "V3", "V5", "V6", "INFLUENCIA", "MONOTONIA", "COMPARACION_TC", "FISICA", "DIAGNOSTICO_TERMICO", "APLICADO"}
    _necesitan_isos_ab = {"MAP"}
    _bloques_set = set(bloques)
    rho_m = rho_eds = None
    if _bloques_set & _necesitan_rho:
        rho_j = json.loads((INPUTS_DIR / "rho_euin2p2.json").read_text(encoding="utf-8"))
        rho_m = float(rho_j["density"]["rho_m_g_cm3"])
        rho_eds = float(rho_j["density_EDS"]["rho_m_EDS_g_cm3"])
    isos_hc = isos_ab = None
    if _bloques_set & _necesitan_isos_hc:
        isos_hc, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
    if _bloques_set & _necesitan_isos_ab:
        isos_ab, _ = IV.load_isotherms(IV.ISO_CSV, cols=(4, 5, 6))

    resumen: Dict[str, Any] = {}
    if "V1" in bloques:
        print("V1 ...")
        resumen["V1"] = v1()
    if "V2" in bloques:
        print("V2 ...")
        resumen["V2"] = v2()
    if "V4" in bloques:
        print("V4 ...")
        resumen["V4"] = v4()
    if "MAP" in bloques:
        print("MAP ...")
        resumen["MAP"] = map_block(isos_hc)
        print("MAP-demag ...")
        resumen["MAP"]["desmagnetizacion"] = map_demag_block(isos_hc, isos_ab, rho_m, rho_eds)
    if "V3" in bloques:
        print("V3 ...")
        resumen["V3"] = v3_block(isos_hc)
    if "V5" in bloques:
        print("V5 ...")
        resumen["V5"] = v5(isos_hc, rho_m)
        # Tabla S22 (predicción bidireccional): materializarla ANTES del
        # manifiesto SHA-256 (oleada 9) para que su hash no dependa del estado
        # previo (al partir de una extracción limpia el archivo debe existir y
        # ser fresco). El script separado tabla_s15.py usa la misma escritura.
        escribir_tabla_s15_md()
    if "V6" in bloques:
        print("V6 ...")
        resumen["V6"] = v6(isos_hc, rho_m)
    if "INFLUENCIA" in bloques:
        print("INFLUENCIA ...")
        resumen["INFLUENCIA"] = influencia_block(isos_hc)
    if "GEOMETRIA" in bloques:
        print("GEOMETRIA ...")
        resumen["GEOMETRIA"] = geometria_block()
    if "MONOTONIA" in bloques:
        print("MONOTONIA ...")
        resumen["MONOTONIA"] = monotonia_block(isos_hc, rho_m)
    if "COMPARACION_TC" in bloques:
        print("COMPARACION_TC ...")
        resumen["COMPARACION_TC"] = comparacion_tc_block(isos_hc, rho_m)
    # CAMPANA precede a FISICA: el diagnóstico de curvatura de P1 (FISICA) lee el
    # CSV de la campaña (p1_replicas_map.csv), de modo que el flujo integral en
    # limpio materializa primero las réplicas y después las consume.
    if "CAMPANA" in bloques:
        print("CAMPANA ...")
        resumen["CAMPANA"] = campana_block()
    if "FISICA" in bloques:
        print("FISICA ...")
        resumen["FISICA"] = fisica_block(isos_hc, rho_m)
    if "DOCUMENTAL" in bloques:
        print("DOCUMENTAL ...")
        resumen["DOCUMENTAL"] = documental_block()
    if "CAMPANA_ACOTADA" in bloques:
        print("CAMPANA_ACOTADA ...")
        resumen["CAMPANA_ACOTADA"] = campana_acotada_block()
    if "DIAGNOSTICO_TERMICO" in bloques:
        print("DIAGNOSTICO_TERMICO ...")
        resumen["DIAGNOSTICO_TERMICO"] = diagnostico_termico_block(isos_hc, rho_m)
    if "P1_REAGREGACION" in bloques:
        print("P1_REAGREGACION ...")
        resumen["P1_REAGREGACION"] = p1_reagregacion_block()
    if "APLICADO" in bloques:
        print("APLICADO ...")
        resumen["APLICADO"] = aplicado_block(isos_hc, rho_m)

    # entorno (versiones efectivas, sin rutas ni datos de máquina)
    entorno = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    _write_json(VERIF / "entorno.json", entorno)

    # procedencia (hashes de insumos versionados con rutas relativas al paquete)
    insumos = {
        "widom_entradas_v0.2.csv": W.V1_CSV,
        "c2_primary_audit_recount_v0.2.csv": INPUTS_DIR / "c2_primary_audit_recount_v0.2.csv",
        "correspondencia_semantica_v0.11.csv": INPUTS_DIR / "correspondencia_semantica_v0.11.csv",
        "isotermas_fig1.csv": IV.ISO_CSV,
        "tabla1_4bloques_cotejo.csv": W.V2_COTEJO,
        "widom_barras_4bloques.csv": W.V2_BARRAS,
        "rho_euin2p2.json": IV.RHO_JSON,
        "cond03_1_sintetico.csv": INPUTS_DIR / "cond03_1_sintetico.csv",
    }

    def _rel_pkg(p: Path) -> str:
        try:
            return p.resolve().relative_to(PACKAGE_ROOT.resolve()).as_posix()
        except ValueError:
            return f"inputs/{p.name}"

    procedencia = {k: {"ruta": _rel_pkg(v),
                       "sha256": sha256(v) if v.exists() else "AUSENTE"} for k, v in insumos.items()}
    _write_json(VERIF / "procedencia.json", procedencia)

    guardar_resumen_y_manifiesto(bloques, resumen)

    print("\nPASS ejecutar — resumen:")
    if "V1" in resumen:
        print(f"  V1 historica/principal: {resumen['V1']['historica_principal']['n_unidades']}")
        print(f"  V1 primaria/principal: {resumen['V1']['primaria_principal']['n_unidades']}")
    if "V2" in resumen:
        print(f"  V2 conteo: {resumen['V2']['conteo']}")
    if "MAP" in resumen:
        print(f"  MAP delta_gamma 24K: {resumen['MAP']['delta_gamma_24K']:.9f}")
    if "V3" in resumen:
        print(f"  V3 A_pp: {resumen['V3']['A_pp_experimental_21nodos']:.9f}")
        print(f"  V3 A_pp_global: {resumen['V3']['A_pp_global']:.9f}")
        print(f"  V3 K_global: {resumen['V3']['K_global']}")
    if "V5" in resumen:
        f = resumen["V5"]["focal_A_to_B_fijo"]
        if f is not None:
            print(f"  V5 A->B fijo RMSE: {f['RMSE']:.6f} (n_resultados={resumen['V5']['n_resultados']})")
    if "INFLUENCIA" in resumen:
        r = resumen["INFLUENCIA"]
        print(f"  INFLUENCIA delta_beta: {r['delta_beta']:.9f}  delta_gamma: {r['delta_gamma']:.9f}")
        print(f"  INFLUENCIA amplitud_beta: {r['amplitud_beta']:.9f}  amplitud_gamma: {r['amplitud_gamma']:.9f}")
        print(f"  INFLUENCIA soporte_exacto_todos: {r['congelada_soporte_exacto_todos']}")
    if "GEOMETRIA" in resumen:
        r = resumen["GEOMETRIA"]
        print(f"  GEOMETRIA n_resuelve_ambas: {r['n_resuelve_ambas']}  dominancia: {r['dominancia_universal']}")
    if "MONOTONIA" in resumen:
        r = resumen["MONOTONIA"]
        print(f"  MONOTONIA secante_completa_Nc: {r['secante_completa_Nc']:.9f}  min_adyacente: {r['min_adyacente_Nc']:.9f}")
    if "COMPARACION_TC" in resumen:
        r = resumen["COMPARACION_TC"]
        for nk, d in r["derivados"].items():
            print(f"  COMPARACION_TC {nk}: D_gamma_fija={d['D_gamma_fija']:.6f} "
                  f"D_gamma_libre={d['D_gamma_libre']:.6f} E_gamma={d['E_gamma']:.6f} "
                  f"cambio_signo_gamma={d['cambio_signo_gamma']}")
    if "FISICA" in resumen:
        r = resumen["FISICA"]
        print(f"  FISICA masa_molar={r['masa_molar_g_mol']:.6f} "
              f"momento_ideal={r['momento_ideal_emu_g']:.6f} emu/g")
        print(f"  FISICA max_global {r['maximo_global']['M']} emu/g "
              f"({r['maximo_global']['orientacion']}, T={r['maximo_global']['T_K']} K)")
    if "DOCUMENTAL" in resumen:
        r = resumen["DOCUMENTAL"]
        it = r["intervalo_t"]
        print(f"  DOCUMENTAL intervalo_T lectura1: [{it['v1']['valor_exacto']}, {it['v2']['valor_exacto']})")
        print(f"  DOCUMENTAL vias_delta: {r['vias_delta_conteo']}")
    for key in ("CAMPANA", "CAMPANA_ACOTADA"):
        if key in resumen:
            r = resumen[key]
            print(f"  {key} exactos_cumple_global: {r['exactos_cumple_global']}")
            for esc in ("P1", "E1", "E2"):
                s = r[esc]
                print(f"  {key} {esc}: n={s['n_replicas']} "
                      f"convergentes={s['n_convergentes']} "
                      f"adm_historica={s['n_admisibles_historica']} "
                      f"principal={s['n_principal']} "
                      f"admisibles={s['n_admisibles']} perdida={s['n_perdida_soporte']} "
                      f"contraste_gamma_media(convergentes)={s['contraste_D_gamma_media']:.6g} "
                      f"principal={s['contraste_D_gamma_media_principal']:.6g}")
    if "DIAGNOSTICO_TERMICO" in resumen:
        r = resumen["DIAGNOSTICO_TERMICO"]
        for nk, d in r["por_N"].items():
            print(f"  DIAGNOSTICO_TERMICO {nk}: D_gamma_24K={d['D_gamma_24K']:.6f} "
                  f"D_gamma_libre={d['D_gamma_libre']:.6f} "
                  f"cambios_final={d['cambios_final']['cambios_signo']}")
    if "P1_REAGREGACION" in resumen:
        r = resumen["P1_REAGREGACION"]
        print(f"  P1_REAGREGACION identidades: {r['identidades']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
