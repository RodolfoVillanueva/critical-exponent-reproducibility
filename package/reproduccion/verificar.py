# -*- coding: utf-8 -*-
"""Punto de entrada de verificación: contrasta la recomputación contra las
cifras de referencia auditadas (especificación §7, §8, §9, §10).

Uso:

    python -B reproduccion/verificar.py

No fabrica resultados: cada cifra de referencia se compara contra un valor
recomputado; una discrepancia se reporta (no se ajusta la tolerancia para
obtener un PASS).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from reproduccion._comun import INPUTS_DIR, OUTPUT_DIR
_CAND = OUTPUT_DIR
from reproduccion import _widom as W
from reproduccion import _isotermas as IV
from reproduccion import _bloques as B
from reproduccion import _perfiles as P
from reproduccion import _influencia as INF
from reproduccion import _geometria as GEO
from reproduccion import _monotonia as MON
from reproduccion._map import fit_map_iterativo
from reproduccion import _comparacion_tc as CTC
from reproduccion import _fisica as FIS
from reproduccion import _documental as DOC
from reproduccion import _campana as CA
from reproduccion import _curvatura as CURV
from reproduccion import _diagnostico_termico as DT
from reproduccion import _p1_reagregacion as P1R

isos_hc, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))
isos_ab, _ = IV.load_isotherms(IV.ISO_CSV, cols=(4, 5, 6))
rho_j = json.loads((INPUTS_DIR / "rho_euin2p2.json").read_text(encoding="utf-8"))
RHO_M = float(rho_j["density"]["rho_m_g_cm3"])


def _cmp(name, got, ref, tol, rel=False):
    if got is None or ref is None:
        return {"control": name, "got": got, "ref": ref, "ok": False, "motivo": "ausente"}
    diff = abs(got - ref) / (abs(ref) if rel and ref != 0 else 1.0)
    ok = diff <= tol
    return {"control": name, "got": got, "ref": ref, "diferencia": got - ref, "ok": ok}


def verificar() -> list:
    checks = []

    # V1
    h = W.v1_clasificar("historica", "principal")
    p = W.v1_clasificar("primaria", "principal")
    checks.append(_cmp("V1_historica_rutas_C", h["n_rutas"]["C"], 17, 0))
    checks.append(_cmp("V1_historica_rutas_X", h["n_rutas"]["X"], 4, 0))
    checks.append(_cmp("V1_historica_rutas_R", h["n_rutas"]["R"], 4, 0))
    checks.append(_cmp("V1_historica_unidades", h["n_unidades"]["X"], 3, 0))
    checks.append(_cmp("V1_primaria_unidades_X", p["n_unidades"]["X"], 4, 0))
    checks.append(_cmp("V1_primaria_unidades_R", p["n_unidades"]["R"], 1, 0))
    a019 = W.a019_mec_exclusion()
    checks.append(_cmp("V1_A019_excluida", 1.0 if a019["excluida"] else 0.0, 1.0, 0))
    rn = W.resolucion_nominal()
    checks.append(_cmp("V1_resolucion_nominal", rn["n_resolucion_suficiente"], 11, 0))
    ee = W.escala_estadistica()
    checks.append(_cmp("V1_escala_estadistica", ee["n_documentadas"], 0, 0))

    # V1 — procedencia primaria, variantes y testigos racionales
    checks.append(_cmp("V1_correcciones_primarias_n", len(W.CORRECCIONES_PRIMARIAS), 7, 0))
    # A018 usa la ruta «reported-final (=MAP)» (no «MAP»): la corrección debe aplicarse
    primaria = W.v1_clasificar("primaria", "principal")
    a018 = next(f for f in primaria["rutas"] if f["unidad"] == "A018")
    checks.append(_cmp("V1_A018_beta_primaria", 1.0 if a018["beta"] == "0.170" else 0.0, 1.0, 0))
    checks.append(_cmp("V1_variantes_n", len(W.cargar_variantes_v1()), 2, 0))
    testigos = W.verificar_testigos_v1()
    checks.append(_cmp("V1_testigos_n", len(testigos), 2, 0))
    checks.append(_cmp("V1_testigos_barra_ok", sum(1 for t in testigos if t["barra_ok"] and t["rho_admisible"]), 2, 0))

    # V2
    sim = W.v2_simultaneo()
    checks.append(_cmp("V2_conteo_C", sim["conteo"]["C"], 3, 0))
    checks.append(_cmp("V2_conteo_R", sim["conteo"]["R"], 4, 0))
    checks.append(_cmp("V2_conteo_X", sim["conteo"]["X"], 5, 0))
    checks.append(_cmp("V2_no_resuelto", sim["conteo"]["No_resuelto"], 0, 0))
    # la clase X deriva de la cota exacta (barra_infactible), no de una lista de nombres
    xs = [r for r in sim["celdas"] if r["clase"] == "X"]
    checks.append(_cmp("V2_X_por_cota", sum(1 for r in xs if r["barra_infactible"]), 5, 0))
    rs = [r for r in sim["celdas"] if r["clase"] == "R"]
    checks.append(_cmp("V2_R_con_testigo", sum(1 for r in rs if r["testigo_verificado"]), 4, 0))
    # correcciones primarias de V2 (5.80(2) y 0.900(1))
    celdas_v2 = {W._nombre_celda(c.extra["compuesto"], c.extra["orientacion"], c.metodo): c
                 for c in W.cargar_celdas_v2()}
    checks.append(_cmp("V2_P2_ab_KF_delta_primaria",
                       1.0 if celdas_v2["P2_ab_KF"].delta == "5.80" else 0.0, 1.0, 0))
    checks.append(_cmp("V2_As2_ab_loglog_gamma_primaria",
                       1.0 if celdas_v2["As2_ab_loglog"].gamma == "0.900" else 0.0, 1.0, 0))
    certs = W.verificar_certificados()
    checks.append(_cmp("V2_certificados_ok", sum(1 for c in certs if c["ok"]), 7, 0))
    checks.append(_cmp("V2_certificados_bandas", sum(1 for c in certs
        if c["en_banda_b"] and c["en_banda_g"] and c["en_banda_u"] and c["en_banda_v"]
        and c["en_banda_d"] and c["en_banda_s"]), 7, 0))
    # entradas racionales materializadas (delta calculada y rho, no solo booleanos)
    dW_ref = {"P2_c_loglog": "368/83", "P2_ab_curvas": "1292/225",
              "As2_c_curvas": "1051/244", "As2_c_KF": "1072/253",
              "As2_c_loglog": "531/122", "As2_ab_KF": "1130/243",
              "As2_ab_loglog": "7643/1643"}
    checks.append(_cmp("V2_cert_dW_racional",
                       sum(1 for c in certs if str(c["dW"]) == dW_ref[c["celda"]]), 7, 0))
    checks.append(_cmp("V2_cert_entradas_racionales",
                       sum(1 for c in certs if c["b_w"] is not None and c["g_w"] is not None
                           and c["u_w"] is not None and c["v_w"] is not None
                           and c["sW"] is not None and c["rho"] is not None), 7, 0))
    excl = W.verificar_exclusiones()
    checks.append(_cmp("V2_exclusiones", sum(1 for e in excl if e["excluida"]), 5, 0))
    checks.append(_cmp("V2_exclusiones_cota_rectangular",
                       sum(1 for e in excl if e["cota_rectangular_coincide"]), 5, 0))

    # V4
    v4 = IV.ejecutar_v4()
    c = v4["orientacion_c"]
    ab = v4["orientacion_ab"]
    rec_c = c["recorridos"]
    rec_ab = ab["recorridos"]
    checks.append(_cmp("V4_c_filas", c["diagnostico"]["filas_numericas"], 13524, 0))
    checks.append(_cmp("V4_c_isotermas", c["diagnostico"]["bloques_isotermas"], 21, 0))
    checks.append(_cmp("V4_c_M_ref", c["M_ref"], 83.00860, 1e-5))
    checks.append(_cmp("V4_ab_M_ref", ab["M_ref"], 81.29972, 1e-5))
    checks.append(_cmp("V4_c_descendentes", rec_c["recorridos_descendentes"], 21, 0))
    checks.append(_cmp("V4_ab_descendentes", rec_ab["recorridos_descendentes"], 19, 0))
    checks.append(_cmp("V4_c_pasos_total", rec_c["pasos_total"], 13503, 0))
    checks.append(_cmp("V4_c_pasos_negativos", rec_c["pasos_negativos"], 13503, 0))
    checks.append(_cmp("V4_c_pasos_positivos", rec_c["pasos_positivos"], 0, 0))
    checks.append(_cmp("V4_c_pasos_nulos", rec_c["pasos_nulos"], 0, 0))
    checks.append(_cmp("V4_c_pasos_no_descendentes", rec_c["pasos_no_descendentes"], 0, 0))
    checks.append(_cmp("V4_c_pasos_no_finitos", rec_c["pasos_no_finitos"], 0, 0))
    checks.append(_cmp("V4_ab_filas", ab["diagnostico"]["filas_numericas"], 12526, 0))
    checks.append(_cmp("V4_ab_isotermas", ab["diagnostico"]["bloques_isotermas"], 19, 0))
    checks.append(_cmp("V4_ab_pasos_total", rec_ab["pasos_total"], 12507, 0))
    checks.append(_cmp("V4_ab_pasos_negativos", rec_ab["pasos_negativos"], 12507, 0))
    checks.append(_cmp("V4_ab_pasos_positivos", rec_ab["pasos_positivos"], 0, 0))
    checks.append(_cmp("V4_ab_pasos_nulos", rec_ab["pasos_nulos"], 0, 0))
    checks.append(_cmp("V4_ab_pasos_no_descendentes", rec_ab["pasos_no_descendentes"], 0, 0))
    checks.append(_cmp("V4_ab_pasos_no_finitos", rec_ab["pasos_no_finitos"], 0, 0))
    checks.append(_cmp(
        "V4_c_identidad_pasos",
        rec_c["pasos_negativos"] + rec_c["pasos_nulos"] + rec_c["pasos_positivos"] + rec_c["pasos_no_finitos"],
        rec_c["pasos_total"],
        0,
    ))
    checks.append(_cmp(
        "V4_c_identidad_filas_isotermas",
        c["diagnostico"]["filas_numericas"] - c["diagnostico"]["bloques_isotermas"],
        rec_c["pasos_total"],
        0,
    ))
    checks.append(_cmp(
        "V4_ab_identidad_pasos",
        rec_ab["pasos_negativos"] + rec_ab["pasos_nulos"] + rec_ab["pasos_positivos"] + rec_ab["pasos_no_finitos"],
        rec_ab["pasos_total"],
        0,
    ))
    checks.append(_cmp(
        "V4_ab_identidad_filas_isotermas",
        ab["diagnostico"]["filas_numericas"] - ab["diagnostico"]["bloques_isotermas"],
        rec_ab["pasos_total"],
        0,
    ))
    checks.append(_cmp("V4_secante_completa", c["secante_demag"]["secante_completa_Nc"], 0.7915884025, 1e-9))
    checks.append(_cmp("V4_secante_min_adyacente", c["secante_demag"]["min_adyacente_Nc"], 0.5806145767, 1e-9))

    # MAP
    f20 = fit_map_iterativo(isos_hc, T_min=B.T_MIN, T_max=B.T_MAX, H_min_Oe=20000,
                            H_max_Oe=B.H_MAX, tc_mode="fijo_impreso", tc_fixed=24.0)
    f30 = fit_map_iterativo(isos_hc, T_min=B.T_MIN, T_max=B.T_MAX, H_min_Oe=30000,
                            H_max_Oe=B.H_MAX, tc_mode="fijo_impreso", tc_fixed=24.0)
    checks.append(_cmp("MAP_gamma_20_40", f20["gamma"], 0.864444, 1e-6))
    checks.append(_cmp("MAP_gamma_30_40", f30["gamma"], 0.953072, 1e-6))
    checks.append(_cmp("MAP_delta_gamma", f30["gamma"] - f20["gamma"], 0.08862785, 1e-6))
    perfil = B.perfil_D_exp(isos_hc)
    checks.append(_cmp("MAP_A_pp", perfil["A_pp"], 0.4130008, 1e-6))
    checks.append(_cmp("MAP_n_pares", len(perfil["pairs"]), 21, 0))

    # V3
    v3 = B.v3_controles(isos_hc)
    checks.append(_cmp("V3_A_pp_global", v3["A_pp_global"], 0.0964184059, 1e-6))
    checks.append(_cmp("V3_K_global", len(v3["K_global"]), 3, 0))
    s0 = v3["control_S0"]["V-A/G-exp"]
    checks.append(_cmp("V3_S0_dbeta_20", abs(s0["20-40"]["dbeta"]) < 5e-4, True, 0))
    checks.append(_cmp("V3_S0_dgamma_20", abs(s0["20-40"]["dgamma"]) < 5e-4, True, 0))

    # V3 — contraste con cond03_1_sintetico.csv (referencia histórica)
    import csv as _csv
    ref_sint = {}
    for r in _csv.DictReader((INPUTS_DIR / "cond03_1_sintetico.csv").open(encoding="utf-8")):
        ref_sint[(r["escenario"], r["verdad"], r["grilla"], r["variante"])] = (
            int(r["n_pares"]), float(r["A_pp"]), r["sign_change"] == "True")
    for e in v3["escenarios"]:
        key = (e["escenario"], e["verdad"], e["grilla"], e["variante"])
        if key not in ref_sint:
            checks.append(_cmp(f"V3_sintetico_{key}", 1, 0, 0))
            continue
        n_ref, a_ref, s_ref = ref_sint[key]
        checks.append(_cmp(f"V3_sint_npares_{key}", e["n_pares"], n_ref, 0))
        checks.append(_cmp(f"V3_sint_App_{key}", e["A_pp"], a_ref, 1e-6))
        checks.append(_cmp(f"V3_sint_sign_{key}", 1.0 if e["sign_change"] == s_ref else 0.0, 1.0, 0))
    # S2a/V-A kappa=0.02: experimento sobre los 16 nodos comunes ≈ 0.28303929
    for a in v3["amplitudes"]:
        if (a["escenario"], a["verdad"], a["variante"]) == ("S2a", "V-A", "kappa_0.02"):
            checks.append(_cmp("V3_S2a_VA_pair_exp", a["A_pp_exp_pair"], 0.28303929, 1e-6))
            checks.append(_cmp("V3_S2a_VA_propio", a["A_pp_propio"], 0.52011623, 1e-6))

    # MAP — F1 (soporte congelado 7/6) separado del adaptativo
    f1 = B.map_soporte_fijo_sweep(isos_hc)
    f1_2375_20 = next(r for r in f1["rows"] if r["Tc"] == 23.75 and r["ventana"] == "20-40")
    f1_2375_30 = next(r for r in f1["rows"] if r["Tc"] == 23.75 and r["ventana"] == "30-40")
    f1_2425_20 = next(r for r in f1["rows"] if r["Tc"] == 24.25 and r["ventana"] == "20-40")
    f1_2425_30 = next(r for r in f1["rows"] if r["Tc"] == 24.25 and r["ventana"] == "30-40")
    checks.append(_cmp("MAP_F1_2375_gamma_20", f1_2375_20["gamma"], 0.87524891, 1e-6))
    checks.append(_cmp("MAP_F1_2375_gamma_30", f1_2375_30["gamma"], 0.94668656, 1e-6))
    checks.append(_cmp("MAP_F1_2425_gamma_30", f1_2425_30["gamma"], 0.95669893, 1e-6))

    # R3 — comprobación congelada independiente a 24 K (materializada y verificada)
    por_24 = {(r["protocolo"], r["ventana"]): r for r in f1["rows"] if r["Tc"] == 24.0}
    anclaje_20 = por_24[("F1_anclaje_natural", "20-40")]
    anclaje_30 = por_24[("F1_anclaje_natural", "30-40")]
    cong_20 = por_24[("F1_congelado_independiente", "20-40")]
    cong_30 = por_24[("F1_congelado_independiente", "30-40")]
    # anclaje histórico: reproducción bit a bit de focales_24K.csv (criterio <1e-12)
    checks.append(_cmp("MAP_anclaje_24K_gamma_20", anclaje_20["gamma"], 0.8644442330690809, 1e-12))
    checks.append(_cmp("MAP_anclaje_24K_gamma_30", anclaje_30["gamma"], 0.953072081811467, 1e-12))
    # congelado independiente: las dos evaluaciones exportadas y admisibles
    checks.append(_cmp("MAP_congelado_24K_gamma_20", cong_20["gamma"], 0.8644442631, 1e-6))
    checks.append(_cmp("MAP_congelado_24K_gamma_30", cong_30["gamma"], 0.9530720833, 1e-6))
    checks.append(_cmp("MAP_congelado_24K_admisible",
                       1.0 if (cong_20["admisible"] and cong_30["admisible"]) else 0.0, 1.0, 0))
    # identidad exacta de isotermas en ambas ramas (7 inferiores, 6 superiores)
    checks.append(_cmp("MAP_congelado_24K_miembros_76",
                       1.0 if (cong_20["n_below"] == 7 and cong_20["n_above"] == 6
                               and cong_30["n_below"] == 7 and cong_30["n_above"] == 6) else 0.0, 1.0, 0))
    checks.append(_cmp("MAP_congelado_24K_miembros_identicos",
                       1.0 if (cong_20["T_below_members"] == anclaje_20["T_below_members"]
                               and cong_20["T_above_members"] == anclaje_20["T_above_members"]
                               and cong_30["T_below_members"] == anclaje_30["T_below_members"]
                               and cong_30["T_above_members"] == anclaje_30["T_above_members"]) else 0.0, 1.0, 0))

    # tres comparaciones a 23.75 K
    comp = B.comparaciones_2375(isos_hc)
    checks.append(_cmp("MAP_2375_H_dgamma", comp["comparaciones"]["H_7_7_vs_7_7"]["Delta_gamma"], 0.21641205, 1e-5))
    checks.append(_cmp("MAP_2375_S_dgamma", comp["comparaciones"]["S_7_7_vs_7_6"]["Delta_gamma"], 0.05700369, 1e-5))
    checks.append(_cmp("MAP_2375_F1_dgamma", comp["comparaciones"]["F1_7_6_vs_7_6"]["Delta_gamma"], 0.07143765, 1e-5))

    # situación 24.25 K (adaptativo negativo, F1 ~+0.1041)
    checks.append(_cmp("MAP_2425_adapt_dgamma", comp["situacion_2425"]["adaptativo"]["Delta_gamma"], -0.04622062, 1e-5))
    checks.append(_cmp("MAP_2425_F1_dgamma", comp["situacion_2425"]["F1"]["Delta_gamma"], 0.10409853, 1e-5))

    # desmagnetización N=1/3 (H||c, amplia) y N=0.7 (H||c, estrecha)
    dem = B.map_desmagnetizacion(isos_hc, isos_ab, RHO_M)
    n13_w = [r for r in dem["rows"] if r["orientacion"] == "H||c" and r["ventana_T"] == "10-38" and abs(r["N"] - 1.0 / 3.0) < 1e-9]
    dg13 = next(r for r in n13_w if r["ventana_H"] == "30-40")["gamma"] - next(r for r in n13_w if r["ventana_H"] == "20-40")["gamma"]
    checks.append(_cmp("MAP_demag_N13_dgamma", dg13, 0.07222357, 1e-5))
    n07_n = [r for r in dem["rows"] if r["orientacion"] == "H||c" and r["ventana_T"] == "15.5-32.5" and abs(r["N"] - 0.7) < 1e-9]
    dg07 = next(r for r in n07_n if r["ventana_H"] == "30-40")["gamma"] - next(r for r in n07_n if r["ventana_H"] == "20-40")["gamma"]
    checks.append(_cmp("MAP_demag_N07_dgamma", dg07, 0.02276816, 1e-5))

    # MAP — D-v2.7 por raíz, membresía efectiva y agrupación por identidad de miembros
    sem2375 = B.map_semillas_raices(isos_hc, tc_grid=[23.75])["rows"]
    sem_30 = [r for r in sem2375 if r["ventana"] == "30-40"]
    # todas las raíces convergentes del soporte 7/6 y 7/7 son admisibles (D-v2.7)
    conv_30 = [r for r in sem_30 if r["converged"]]
    checks.append(_cmp("MAP_S_raices_convergentes_2375", len(conv_30), 7, 0))
    checks.append(_cmp("MAP_S_raices_admisibles_2375", sum(1 for r in conv_30 if r["admisible"]), 7, 0))
    grupos = B.agrupar_raices_por_soporte(sem_30)
    gmap = {g["soporte"]: g for g in grupos}
    checks.append(_cmp("MAP_S_grupos_n", len(grupos), 2, 0))
    checks.append(_cmp("MAP_S_76_gamma", gmap["7/6"]["gamma"], 0.94668655, 1e-6))
    checks.append(_cmp("MAP_S_77_gamma", gmap["7/7"]["gamma"], 1.10609509, 1e-6))
    checks.append(_cmp("MAP_S_76_primera", 1.0 if gmap["7/6"]["primera_semilla"] == "S1_heisenberg3d_motor" else 0.0, 1.0, 0))
    checks.append(_cmp("MAP_S_77_primera", 1.0 if gmap["7/7"]["primera_semilla"] == "S4_tricritico_mf" else 0.0, 1.0, 0))
    # identidad de miembros: ambas raíces comparten la rama inferior, difieren la superior
    checks.append(_cmp("MAP_S_miembros_below_iguales",
                       1.0 if gmap["7/6"]["T_below_members"] == gmap["7/7"]["T_below_members"] else 0.0, 1.0, 0))
    checks.append(_cmp("MAP_S_miembros_above_distintos",
                       1.0 if gmap["7/6"]["T_above_members"] != gmap["7/7"]["T_above_members"] else 0.0, 1.0, 0))

    # MAP — F2 (exclusión dinámica por zona muerta)
    f2 = B.map_f2_exclusion(isos_hc)["resultado"]
    checks.append(_cmp("MAP_F2_dt10_rango", f2["dt_min_1.0"]["rango_dg"], 0.21386055707352647, 1e-9))
    checks.append(_cmp("MAP_F2_dt15_rango", f2["dt_min_1.5"]["rango_dg"], 0.0952762858042231, 1e-9))
    checks.append(_cmp("MAP_F2_dt10_n", f2["dt_min_1.0"]["n_admisibles"], 18, 0))
    checks.append(_cmp("MAP_F2_dt15_n", f2["dt_min_1.5"]["n_admisibles"], 18, 0))

    # MAP — libre + Kouvel–Fisher derivado (spot checks)
    lk_rows = B.map_libre_kf(isos_hc, isos_ab, RHO_M)["rows"]
    lk_focal = next(r for r in lk_rows if r["orientacion"] == "H||c" and r["ventana_T"] == "10-38"
                    and abs(r["N"]) < 1e-12 and r["ventana_H"] == "20-40")
    checks.append(_cmp("MAP_libre_Tc", lk_focal["libre_Tc"], 22.45626611044625, 1e-9))
    checks.append(_cmp("MAP_kf_gamma", lk_focal["kf_gamma"], 0.935682251419468, 1e-6))
    checks.append(_cmp("MAP_kf_Tc", lk_focal["kf_Tc"], 22.058260931734353, 1e-9))
    checks.append(_cmp("MAP_libre_kf_n", len(lk_rows), 32, 0))

    # MAP — matriz de desmagnetización §7.6 (barrido + control + chequeos)
    br = B.map_demag_barrido(isos_hc, isos_ab, RHO_M)["rows"]
    checks.append(_cmp("MAP_demag_barrido_n", len(br), 728, 0))
    ctrl = B.map_demag_control_16_32(isos_hc, isos_ab, RHO_M)["rows"]
    checks.append(_cmp("MAP_demag_control_n", len(ctrl), 8, 0))
    rho_eds_v = float(json.loads(IV.RHO_JSON.read_text(encoding="utf-8"))["density_EDS"]["rho_m_EDS_g_cm3"])
    chk = B.map_demag_checks(isos_hc, RHO_M, rho_eds_v)["rows"]
    checks.append(_cmp("MAP_demag_checks_n", len(chk), 6, 0))

    # V4 — trazabilidad de la cota secante a las filas primarias
    sec = IV.secante_demag(isos_hc, RHO_M)
    checks.append(_cmp("V4_secante_lineas", len(sec["puntos_usados"]), 5, 0))
    checks.append(_cmp("V4_secante_linea_inicial", sec["puntos_usados"][0]["linea"], 4161, 0))
    checks.append(_cmp("V4_secante_M_4161", sec["puntos_usados"][0]["M_emu_g"], 6.35497, 1e-6))

    # V3 — distribución completa de tamaños de soporte (nodos admisibles)
    v3_dist = v3["distribucion_tamanos"]
    checks.append(_cmp("V3_tamanos_presentes",
                       1.0 if {8, 10, 12, 13, 15, 16, 18} <= set(v3_dist.keys()) else 0.0, 1.0, 0))
    checks.append(_cmp("V3_tamanos_n12", len(v3_dist.get(12, [])), 14, 0))

    # V5
    v5 = B.v5_prediccion(isos_hc, RHO_M)
    a2b_fijo = next(x for x in v5["resultados"] if x["direccion"] == "A_to_B" and x["Tc_fijo"] == 24.0)
    a2b_libre = next(x for x in v5["resultados"] if x["direccion"] == "A_to_B" and x["Tc_fijo"] is None)
    b2a_fijo = next(x for x in v5["resultados"] if x["direccion"] == "B_to_A" and x["Tc_fijo"] == 24.0)
    b2a_libre = next(x for x in v5["resultados"] if x["direccion"] == "B_to_A" and x["Tc_fijo"] is None)
    checks.append(_cmp("V5_RMSE_fijo", a2b_fijo["RMSE"], 0.343054, 1e-5))
    checks.append(_cmp("V5_sesgo_fijo", a2b_fijo["sesgo"], 0.040414, 1e-5))
    checks.append(_cmp("V5_Tc_libre", a2b_libre["Tc"], 29.540160, 1e-5))
    checks.append(_cmp("V5_RMSE_libre", a2b_libre["RMSE"], 0.902686, 1e-5))
    checks.append(_cmp("V5_S1_RMSE", v5["control_S1"]["RMSE"], 0.010833, 1e-5))
    checks.append(_cmp("V5_RMSE_inverso_fijo", b2a_fijo["RMSE"], 0.580744, 1e-5))
    checks.append(_cmp("V5_RMSE_inverso_libre", b2a_libre["RMSE"], 0.579417, 1e-5))
    checks.append(_cmp("V5_S1_chi2red", v5["control_S1"]["chi2_red_pred"], 0.988113, 1e-4, rel=True))
    # asimetría entre direcciones (A→B libre > B→A libre)
    checks.append(_cmp("V5_asimetria_rmse", 1.0 if a2b_libre["RMSE"] > b2a_libre["RMSE"] else 0.0, 1.0, 0))
    # RMSE relativo (100·RMSE/M_ref, §9.5) e identidad con M_ref
    checks.append(_cmp("V5_M_ref", v5["M_ref"], 83.00860, 1e-5))
    checks.append(_cmp("V5_RMSE_rel_fijo", a2b_fijo["RMSE_rel"], 0.413275, 1e-5))
    checks.append(_cmp("V5_RMSE_rel_libre", a2b_libre["RMSE_rel"], 1.087461, 1e-5))
    checks.append(_cmp("V5_RMSE_rel_identidad_fijo", a2b_fijo["RMSE_rel"],
                       100.0 * a2b_fijo["RMSE"] / v5["M_ref"], 1e-6))
    checks.append(_cmp("V5_S1_RMSE_rel", v5["control_S1"]["RMSE_rel"], 0.013050, 1e-6))

    # V6 — perfiles continuos, ponderación y perfiles térmicos
    v6 = P.v6_completo(isos_hc, RHO_M)
    perf_ref = {
        ("experimento", "20-40", "beta"): (0.34306941, 0.36839426, 0.02532485),
        ("experimento", "30-40", "beta"): (0.32991429, 0.35035570, 0.02044141),
        ("S1", "20-40", "beta"): (0.25686603, 0.25715058, 0.00028455),
        ("S1", "30-40", "beta"): (0.25683913, 0.25723547, 0.00039634),
        ("experimento", "20-40", "gamma"): (0.84537997, 1.16916782, 0.32378786),
        ("experimento", "30-40", "gamma"): (0.54923262, 0.70977956, 0.16054695),
        ("S1", "20-40", "gamma"): (0.86257736, 0.86530189, 0.00272453),
        ("S1", "30-40", "gamma"): (0.86169322, 0.86591671, 0.00422349),
    }
    for (datos, wn, param), (lo, hi, wref) in perf_ref.items():
        p = v6["perfiles_continuos"][wn][datos][param]
        checks.append(_cmp(f"V6_{datos}_{wn}_{param}_inferior", p["intervalo"][0], lo, 1e-6))
        checks.append(_cmp(f"V6_{datos}_{wn}_{param}_superior", p["intervalo"][1], hi, 1e-6))
        checks.append(_cmp(f"V6_{datos}_{wn}_{param}_W10", p["W_10"], wref, 1e-6))

    # disyunción de γ experimental
    lo20 = v6["perfiles_continuos"]["20-40"]["experimento"]["gamma"]["intervalo"][0]
    hi30 = v6["perfiles_continuos"]["30-40"]["experimento"]["gamma"]["intervalo"][1]
    checks.append(_cmp("V6_disyuncion_gamma", 1.0 if hi30 < lo20 else 0.0, 1.0, 0))

    # óptimos conjuntos (punto vs isoterma)
    pond_ref = {
        ("20-40", "punto"): (25.452567, 0.355423, 0.983606),
        ("30-40", "punto"): (29.540158, 0.339920, 0.620429),
        ("20-40", "iso"): (25.664277, 0.359186, 0.970093),
        ("30-40", "iso"): (29.668774, 0.344362, 0.626929),
    }
    for (wn, pond), (tc, bet, gam) in pond_ref.items():
        o = v6["ponderaciones"][wn][pond]
        checks.append(_cmp(f"V6_pond_{wn}_{pond}_Tc", o["Tc"], tc, 1e-5))
        checks.append(_cmp(f"V6_pond_{wn}_{pond}_beta", o["beta"], bet, 1e-6))
        checks.append(_cmp(f"V6_pond_{wn}_{pond}_gamma", o["gamma"], gam, 1e-6))

    # 20 configuraciones térmicas históricas
    checks.append(_cmp("V6_n_configs_termicas", len(v6["perfiles_termicos"]), 20, 0))

    # perfiles térmicos discretos (experimento Hc, N=1/3)
    tc_ref = {
        "Hc/10-38/N=0.333333/20-40": (25.50, 2.50),
        "Hc/10-38/N=0.333333/30-40": (29.50, 1.50),
        "Hc/15.5-32.5/N=0.333333/20-40": (25.00, 2.50),
        "Hc/15.5-32.5/N=0.333333/30-40": (29.00, 1.00),
    }
    for config, (tc, w) in tc_ref.items():
        p = v6["perfiles_termicos"][config]
        checks.append(_cmp(f"V6_tc_{config}_Tc_hat", p["Tc_hat"], tc, 1e-6))
        checks.append(_cmp(f"V6_tc_{config}_W10", p["W_10"], w, 1e-6))

    # mínimos de borde: la mayoría de las configuraciones H∥ab alcanzan el borde
    # superior (Tc=31.0 K); Hc/15.5-32.5/N=0/20-40 es interior (30.5 K)
    hab_borde = [k for k, p in v6["perfiles_termicos"].items()
                 if k.startswith("Hab/") and p["minimo_en_borde"]]
    checks.append(_cmp("V6_Hab_minimos_en_borde", len(hab_borde), 7, 0))
    checks.append(_cmp("V6_Hab_1525_N0_2040_interior",
                       1.0 if not v6["perfiles_termicos"]["Hab/15.5-32.5/N=0.000000/20-40"]["minimo_en_borde"] else 0.0,
                       1.0, 0))

    # S1 N=0 chi2_red (configuración sintética histórica)
    checks.append(_cmp("V6_S1N0_chi2red_20_40", v6["perfiles_termicos"]["Synt/S1/10-38/N=0.000000/20-40"]["chi2_red_min"], 1.035933, 1e-5))
    checks.append(_cmp("V6_S1N0_chi2red_30_40", v6["perfiles_termicos"]["Synt/S1/10-38/N=0.000000/30-40"]["chi2_red_min"], 1.115770, 1e-5))

    # residuos firmados y tabla de dominio materializados
    checks.append(_cmp("V6_n_residuos_signed", len(v6["residuos_signed"]), 43745, 0))
    checks.append(_cmp("V6_n_tabla_dominio", len(v6["tabla_dominio"]), 184, 0))

    # S0 N=0 (negativo): el rango χ²_red ≈ 1.04–1.12 NO se extiende a S0 (§14).
    noise_by_T = {iso["T_K"]: P._empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in isos_hc}
    s0_n0 = P.generar_s0(isos_hc, 0.0, None)
    ds_s0 = P.build_dataset(s0_n0, 0.0, None, 10.0, 38.0, 20000.0)
    sigma_s0 = [noise_by_T[i["T_K"]] for i in ds_s0["isos"]]
    p_s0 = P.perfil_tc_discreto(ds_s0, tc_grid=[24.0], sigma_by_iso=sigma_s0)
    checks.append(_cmp("V6_S0N0_chi2red_fuera_rango", 1.0 if p_s0["chi2_red_min"] < 1.0 else 0.0, 1.0, 0))

    # ================= v0.13 oleada 2 (evidencia nueva) =================
    isos_linea, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))

    # cocientes térmicos (control de dirección §5)
    coc = INF.cocientes_termicos(isos_hc)
    checks.append(_cmp("INF_delta_beta", coc["delta_beta"], 0.0029095599, 1e-8))
    checks.append(_cmp("INF_delta_gamma", coc["delta_gamma"], 0.0886278700, 1e-8))
    checks.append(_cmp("INF_amplitud_beta_distinta_pendiente",
                       1.0 if abs(coc["resumen"]["inferior"]["amplitud"] - 1.0) > 0.03 else 0.0, 1.0, 0))

    # omisión condicionada: fórmula de eliminación ≡ vía directa en las 13
    omi = INF.omision_condicionada(isos_hc)
    checks.append(_cmp("INF_omision_concuerda", sum(1 for f in omi["filas"] if f["concuerda"]), 13, 0))

    # reestimación congelada: identidad vinculante y soportes esperados
    cong = INF.reestimacion_congelada(isos_hc)
    nominales = [r for r in cong["filas"] if r["inicio"] == "nominal"]
    checks.append(_cmp("INF_congelada_nominal_n", len(nominales), 28, 0))
    checks.append(_cmp("INF_congelada_nominal_soporte_exacto",
                       sum(1 for r in nominales if r["soporte_exacto"]), 28, 0))
    checks.append(_cmp("INF_congelada_nominal_admisibles",
                       sum(1 for r in nominales if r["admisible"]), 28, 0))
    # identidad congelada vinculante (P0 §2.3): admisible ⇒ soporte exacto
    checks.append(_cmp("INF_congelada_identidad_vinculante",
                       1.0 if all((not r["admisible"]) or r["soporte_exacto"] for r in cong["filas"]) else 0.0, 1.0, 0))

    # continuidad: 34 K recupera la solución nominal con el procedimiento auxiliar
    cont_34 = [r for r in cong["filas"] if r["inicio"] == "continuidad"
               and r["tipo_omision"] == "superior"
               and abs(float(r["omision_T_K"]) - 34.00022) < 1e-3 and r["ventana"] == "30-40"]
    if cont_34:
        r34 = cont_34[0]
        checks.append(_cmp("INF_continuidad_34K_beta", float(r34["beta"]), 0.29423520, 1e-6))
        checks.append(_cmp("INF_continuidad_34K_gamma", float(r34["gamma"]), 0.95680775, 1e-6))
        checks.append(_cmp("INF_continuidad_34K_soporte_exacto",
                           1.0 if r34["soporte_exacto"] else 0.0, 1.0, 0))

    # multiplicidad de semillas: 252 intentos, 201 admisibles, 27/28 combos
    mult = INF.multiplicidad_omitida(isos_hc)
    checks.append(_cmp("INF_multiplicidad_intentos", mult["n_intentos"], 252, 0))
    checks.append(_cmp("INF_multiplicidad_admisibles", mult["n_admisibles"], 201, 0))
    checks.append(_cmp("INF_multiplicidad_combos_con_grupo", mult["n_combos_con_grupo"], 27, 0))

    # comparación pareada
    pare = INF.comparacion_pareada(isos_hc)
    checks.append(_cmp("INF_pareada_adaptativa_comparables", pare["n_adaptativa_comparables"], 11, 0))
    cong_nom = [r for r in pare["filas"] if r["modalidad"] == "congelada" and r["inicio"] == "nominal"
                and r["tipo_omision"] in ("inferior", "superior")]
    checks.append(_cmp("INF_pareada_congelada_nominal_n", len(cong_nom), 13, 0))
    checks.append(_cmp("INF_pareada_congelada_dg_signo_positivo",
                       sum(1 for r in cong_nom if r["comparable"] and float(r["delta_gamma"]) > 0.0), 13, 0))
    sin26 = [r for r in cong_nom if r["tipo_omision"] == "superior" and abs(float(r["omision_T_K"]) - 26.000815) < 1e-3]
    sin22 = [r for r in cong_nom if r["tipo_omision"] == "inferior" and abs(float(r["omision_T_K"]) - 22.00107) < 1e-3]
    if sin26:
        checks.append(_cmp("INF_pareada_sin26_db", float(sin26[0]["delta_beta"]), -0.008878, 1e-5))
        checks.append(_cmp("INF_pareada_sin26_dg", float(sin26[0]["delta_gamma"]), 0.040620, 1e-5))
    if sin22:
        checks.append(_cmp("INF_pareada_sin22_db", float(sin22[0]["delta_beta"]), 0.011171, 1e-5))
        checks.append(_cmp("INF_pareada_sin22_dg", float(sin22[0]["delta_gamma"]), 0.109023, 1e-5))

    # geometría: cuadrados racionales exactos y frontera de la 2ª lectura
    geo = GEO.resolucion_nominal_geometria()
    checks.append(_cmp("GEO_n_resuelve_ambas", geo["n_resuelve_ambas"], 11, 0))
    checks.append(_cmp("GEO_dominancia_universal", 1.0 if geo["dominancia_universal"] else 0.0, 1.0, 0))
    checks.append(_cmp("GEO_concordancia_universal", 1.0 if geo["concordancia_universal"] else 0.0, 1.0, 0))
    casos = {c["caso"]: c for c in GEO.casos_geometria()}
    checks.append(_cmp("GEO_vertice_l2_falla_l2",
                       1.0 if (not casos["vertice_igualdad_l2"]["resuelve_l2"]) else 0.0, 1.0, 0))
    checks.append(_cmp("GEO_igualdad_beta_l2_resuelve_l2",
                       1.0 if casos["igualdad_beta_l2"]["resuelve_l2"] else 0.0, 1.0, 0))

    # campo interno: tabla de dominio (validación 1 §3)
    mon = MON.monotonia_campo_interno(isos_linea, RHO_M)
    mr = mon["resumen"]
    checks.append(_cmp("MON_N0_inversiones", mr["0"]["inversiones_totales"], 0, 0))
    checks.append(_cmp("MON_N0_campos_no_positivos", mr["0"]["campos_no_positivos"], 0, 0))
    checks.append(_cmp("MON_N13_inversiones", mr["0.333333"]["inversiones_totales"], 2, 0))
    checks.append(_cmp("MON_N13_10_38", mr["0.333333"]["inversiones_10_38"], 2, 0))
    checks.append(_cmp("MON_N07_inversiones", mr["0.7"]["inversiones_totales"], 29, 0))
    checks.append(_cmp("MON_N07_10_38", mr["0.7"]["inversiones_10_38"], 23, 0))
    checks.append(_cmp("MON_N07_campos_no_positivos", mr["0.7"]["campos_no_positivos"], 1, 0))
    checks.append(_cmp("MON_N07_alto_campo_apl", mr["0.7"]["inversiones_alto_campo_apl"], 0, 0))
    checks.append(_cmp("MON_N07_alto_campo_int", mr["0.7"]["inversiones_alto_campo_int"], 0, 0))
    checks.append(_cmp("MON_N07_linea_no_positiva",
                       1.0 if mr["0.7"]["lineas_no_positivas"] == [5485] else 0.0, 1.0, 0))

    # secantes: desigualdad estricta del estrés N=0.7
    sec = MON.secante_extendida(RHO_M)
    checks.append(_cmp("MON_secante_completa_Nc", sec["secante_completa_Nc"], 0.7915884025, 1e-9))
    checks.append(_cmp("MON_secante_min_adyacente_Nc", sec["min_adyacente_Nc"], 0.5806145767, 1e-9))
    checks.append(_cmp("MON_estres_N07_viola_min_adyacente",
                       1.0 if sec["estres_N07_viola_min_adyacente"] else 0.0, 1.0, 0))

    # procedencia Toliński: cálculo reproducible de la densidad y atribución correcta
    proc = MON.procedencia_densidad()
    checks.append(_cmp("PROC_tolinski_calculo_densidad_ok",
                       1.0 if proc["calculo_densidad"]["coincide_con_registrada"] else 0.0, 1.0, 0))
    checks.append(_cmp("PROC_tolinski_rho", proc["densidad_estequiometrica_g_cm3"], 5.77862, 1e-5))
    checks.append(_cmp("PROC_tolinski_rho_calculada",
                       proc["calculo_densidad"]["densidad_calculada_g_cm3"], 5.77862, 5e-6))

    # ================= v0.16 oleada 1 (bloques deterministas) =================

    # §6.1 — intervalo de T (aritmética racional exacta)
    it = DOC.intervalo_t()
    checks.append(_cmp("DOC_v1_es_2601_2500", 1.0 if it["v1"]["coincide_esperado"] else 0.0, 1.0, 0))
    checks.append(_cmp("DOC_v2_es_68121_2500", 1.0 if it["v2"]["coincide_esperado"] else 0.0, 1.0, 0))
    checks.append(_cmp("DOC_interseccion_inferior_exacta",
                       1.0 if it["interseccion"]["inferior"] == "624477159390681/156250000000000" else 0.0, 1.0, 0))
    checks.append(_cmp("DOC_interseccion_superior_exacta",
                       1.0 if it["interseccion"]["superior"] == "68121/2500" else 0.0, 1.0, 0))
    checks.append(_cmp("DOC_T_5991_en_ambas", 1.0 if (it["T_en_lectura1"] and it["T_en_lectura2"]
                                                       and it["T_en_interseccion"]) else 0.0, 1.0, 0))
    checks.append(_cmp("DOC_conteo_en_v1", it["conteos_extremos"]["en_v1_lectura1"], 11, 0))
    checks.append(_cmp("DOC_conteo_en_v2", it["conteos_extremos"]["en_v2_lectura1"], 10, 0))
    # segunda lectura (corrección racional, validacion_1.md §5): extremos sobre
    # distancias escaladas por f² deben dar 11 y 10, no 5.
    checks.append(_cmp("DOC_conteo_en_v1_f2_lectura2",
                       it["conteos_extremos"]["en_v1_f2_lectura2"], 11, 0))
    checks.append(_cmp("DOC_conteo_en_v2_f2_lectura2",
                       it["conteos_extremos"]["en_v2_f2_lectura2"], 10, 0))
    checks.append(_cmp("DOC_conteo_bajo_v1_f2_lectura2",
                       it["conteos_extremos"]["bajo_v1_f2_lectura2"], 12, 0))
    checks.append(_cmp("DOC_conteo_sobre_v2_f2_lectura2",
                       it["conteos_extremos"]["sobre_v2_f2_lectura2"], 10, 0))

    # §6.2 — vías de δ y poblaciones
    vd = DOC.vias_delta()
    for fila in DOC.sensibilidad_widom():
        etiqueta = "DOC_" + fila["convencion"] + "_" + fila["conjunto"]
        completo = fila["conjunto"] == "censo"
        objetivo = (25, 6, 12, 4, 1) if completo else (24, 5, 12, 3, 2)
        for campo, valor in zip(("n_rutas", "rutas_X", "n_estudios", "estudios_X",
                                  "estudios_R"), objetivo):
            checks.append(_cmp(etiqueta+"_"+campo, fila[campo], valor, 0))
    checks.append(_cmp("DOC_vias_n_rutas", vd["n_rutas"], 25, 0))
    checks.append(_cmp("DOC_vias_independiente", vd["conteo"]["independiente"], 0, 0))
    checks.append(_cmp("DOC_vias_widom", vd["conteo"]["widom"], 24, 0))
    checks.append(_cmp("DOC_vias_conjunta_mec", vd["conteo"]["conjunta_mec"], 1, 0))
    checks.append(_cmp("DOC_vias_insuficiente", vd["conteo"]["insuficiente"], 0, 0))
    pob = DOC.poblaciones()
    checks.append(_cmp("DOC_pob_resolucion", pob["resolucion_nominal_filas"], 12, 0))
    checks.append(_cmp("DOC_pob_escala", pob["escala_estadistica_registros"], 13, 0))
    checks.append(_cmp("DOC_pob_widom_unidades", pob["widom_unidades"], 12, 0))
    checks.append(_cmp("DOC_pob_widom_rutas", pob["widom_rutas"], 25, 0))
    checks.append(_cmp("DOC_pob_simultanea_celdas", pob["compatibilidad_simultanea_celdas"], 12, 0))
    # auditoría de clases C/R/X por población (claves de inclusión, §6.2)
    checks.append(_cmp("DOC_pob_unidades_C", pob["widom_unidades_por_clase"]["C"], 7, 0))
    checks.append(_cmp("DOC_pob_unidades_R", pob["widom_unidades_por_clase"]["R"], 1, 0))
    checks.append(_cmp("DOC_pob_unidades_X", pob["widom_unidades_por_clase"]["X"], 4, 0))
    checks.append(_cmp("DOC_pob_rutas_C", pob["widom_rutas_por_clase"]["C"], 17, 0))
    checks.append(_cmp("DOC_pob_rutas_R", pob["widom_rutas_por_clase"]["R"], 2, 0))
    checks.append(_cmp("DOC_pob_rutas_X", pob["widom_rutas_por_clase"]["X"], 6, 0))
    checks.append(_cmp("DOC_pob_simultanea_C", pob["compatibilidad_simultanea_celdas_por_clase"]["C"], 3, 0))
    checks.append(_cmp("DOC_pob_simultanea_R", pob["compatibilidad_simultanea_celdas_por_clase"]["R"], 4, 0))
    checks.append(_cmp("DOC_pob_simultanea_X", pob["compatibilidad_simultanea_celdas_por_clase"]["X"], 5, 0))

    # §2/§5 — escalas físicas
    checks.append(_cmp("FIS_masa_molar", FIS.masa_molar(), 443.547523996, 1e-9))
    checks.append(_cmp("FIS_momento_ideal", FIS.momento_ideal()["momento_ideal_emu_g"], 88.14066972012706, 1e-9))
    mx = FIS.maximo_global()
    checks.append(_cmp("FIS_max_linea", mx["linea"], 5, 0))
    checks.append(_cmp("FIS_max_M", mx["M"], 83.0086, 1e-6))
    checks.append(_cmp("FIS_max_T", mx["T_K"], 2.00637, 1e-5))
    fis = FIS.fisica_completa(isos_hc, RHO_M)
    checks.append(_cmp("FIS_r2_bajo_0995_20", fis["extremos_ventana"]["20-40"]["n_r2_bajo_0995"], 6, 0))
    checks.append(_cmp("FIS_r2_bajo_0995_30", fis["extremos_ventana"]["30-40"]["n_r2_bajo_0995"], 2, 0))
    checks.append(_cmp("FIS_n_isotermas_20", fis["extremos_ventana"]["20-40"]["n_isotermas"], 14, 0))
    checks.append(_cmp("FIS_n_isotermas_30", fis["extremos_ventana"]["30-40"]["n_isotermas"], 14, 0))

    # escala Zeeman 7 μ_B B / k_B para B ∈ {2, 3, 4} T (dirección §5)
    z234 = FIS.escalas_zeeman()
    checks.append(_cmp("FIS_zeeman_siete_muB_kB", z234["siete_muB_kB_K_por_T"],
                       7.0 * FIS.MU_B_K_T, 1e-12))
    checks.append(_cmp("FIS_zeeman_2T", z234["por_B_T"]["2T"]["escala_K"],
                       2.0 * 7.0 * FIS.MU_B_K_T, 1e-12))
    checks.append(_cmp("FIS_zeeman_3T", z234["por_B_T"]["3T"]["escala_K"],
                       3.0 * 7.0 * FIS.MU_B_K_T, 1e-12))
    checks.append(_cmp("FIS_zeeman_4T", z234["por_B_T"]["4T"]["escala_K"],
                       4.0 * 7.0 * FIS.MU_B_K_T, 1e-12))

    # control puntual del signo de κ (validacion_1.md §4): V-A sin ruido a 24 K
    isos_linea, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    kappa = CA.control_kappa(isos_linea)
    kneg = kappa["por_signo"]["kappa_-0.02"]
    kpos = kappa["por_signo"]["kappa_0.02"]
    # κ=-0.02: conserva las dos ramas completas (7 inferiores, 6 superiores) y
    # el soporte congelado es exacto en ambas ventanas.
    checks.append(_cmp("KAPPA_neg_20_76",
                       1.0 if (kneg["ventanas"]["20-40"]["congelado"]["n_below"] == 7
                               and kneg["ventanas"]["20-40"]["congelado"]["n_above"] == 6) else 0.0,
                       1.0, 0))
    checks.append(_cmp("KAPPA_neg_30_76",
                       1.0 if (kneg["ventanas"]["30-40"]["congelado"]["n_below"] == 7
                               and kneg["ventanas"]["30-40"]["congelado"]["n_above"] == 6) else 0.0,
                       1.0, 0))
    checks.append(_cmp("KAPPA_neg_soporte_exacto_ambas",
                       1.0 if (kneg["ventanas"]["20-40"]["congelado"]["soporte_exacto"]
                               and kneg["ventanas"]["30-40"]["congelado"]["soporte_exacto"]) else 0.0,
                       1.0, 0))
    # κ=+0.02: deja únicamente tres miembros superiores y el MAP natural no converge.
    checks.append(_cmp("KAPPA_pos_20_3sup",
                       1.0 if kpos["ventanas"]["20-40"]["congelado"]["n_above"] == 3 else 0.0, 1.0, 0))
    checks.append(_cmp("KAPPA_pos_30_3sup",
                       1.0 if kpos["ventanas"]["30-40"]["congelado"]["n_above"] == 3 else 0.0, 1.0, 0))
    checks.append(_cmp("KAPPA_pos_soporte_no_exacto_ambas",
                       1.0 if (not kpos["ventanas"]["20-40"]["congelado"]["soporte_exacto"]
                               and not kpos["ventanas"]["30-40"]["congelado"]["soporte_exacto"]) else 0.0,
                       1.0, 0))
    checks.append(_cmp("KAPPA_pos_natural_no_converge",
                       1.0 if (not kpos["ventanas"]["20-40"]["natural"]["converged"]
                               and not kpos["ventanas"]["30-40"]["natural"]["converged"]) else 0.0,
                       1.0, 0))
    # los bloques conservados por el congelado negativo coinciden con la identidad
    # focal esperada (identificadores preservados, sin cambio de serie histórica).
    checks.append(_cmp("KAPPA_neg_bloques_identicos",
                       1.0 if (kneg["ventanas"]["20-40"]["congelado"]["bloques_below"] == kappa["lower_bloques"]
                               and kneg["ventanas"]["20-40"]["congelado"]["bloques_above"] == kappa["upper_bloques"]) else 0.0,
                       1.0, 0))

    # §3.1 — comparación global Tc fija/libre
    comp = CTC.comparacion_global(isos_hc, RHO_M)
    d0 = comp["derivados"]["N=0.000000"]
    d13 = comp["derivados"]["N=0.333333"]
    checks.append(_cmp("CTC_N0_D_gamma_fija", d0["D_gamma_fija"], 0.0367008945, 1e-6))
    checks.append(_cmp("CTC_N0_D_gamma_libre", d0["D_gamma_libre"], -0.4911653430, 1e-6))
    checks.append(_cmp("CTC_N0_E_gamma", d0["E_gamma"], -0.5278662376, 1e-6))
    checks.append(_cmp("CTC_N13_D_gamma_fija", d13["D_gamma_fija"], 0.0410285512, 1e-6))
    checks.append(_cmp("CTC_N13_D_gamma_libre", d13["D_gamma_libre"], -0.3631770296, 1e-6))
    checks.append(_cmp("CTC_N13_E_gamma", d13["E_gamma"], -0.4042055808, 1e-6))
    checks.append(_cmp("CTC_cambio_signo_gamma_N0",
                       1.0 if d0["cambio_signo_gamma"] == "si" else 0.0, 1.0, 0))
    checks.append(_cmp("CTC_cambio_signo_gamma_N13",
                       1.0 if d13["cambio_signo_gamma"] == "si" else 0.0, 1.0, 0))
    checks.append(_cmp("CTC_jacobianos_ok",
                       sum(1 for j in comp["jacobianos"] if j["ok"]), len(comp["jacobianos"]), 0))
    checks.append(_cmp("CTC_anidamiento_libre_no_peor",
                       sum(1 for a in comp["anidamiento"] if a["libre_no_peor"]),
                       len(comp["anidamiento"]), 0))
    checks.append(_cmp("CTC_n_intentos", comp["n_intentos"], 88, 0))
    # malla focal completa (19–31 K paso 0.25) en la corrida integral y
    # reoptimización del mejor nodo comparada con la solución libre continua.
    c_n0 = comp["por_combinacion"]["N=0.000000"]["20-40"]["contraste"]
    checks.append(_cmp("CTC_malla_completa_n_nodos", c_n0["n_nodos"], 49, 0))
    checks.append(_cmp("CTC_malla_completa_n_convergentes", c_n0["n_convergentes"], 49, 0))
    checks.append(_cmp("CTC_reopt_coincide_libre",
                       sum(1 for a in comp["anidamiento"] if a["reopt_vs_libre"]["coincide"]),
                       len(comp["anidamiento"]), 0))

    # ============ v0.16 — identificadores explícitos de filas Tc (y hash) ============
    # Secuencia de identificadores de observación del ajuste global, por punto,
    # con su hash, junto al hash de los vectores numéricos (validacion_2.md §2).
    n_ids = {nk: {wn: wd["n_pts"] for wn, wd in wmap.items()}
             for nk, wmap in comp["por_combinacion"].items()}
    checks.append(_cmp("CTC_id_n_pts_N0_20", n_ids["N=0.000000"]["20-40"], 3425, 0))
    checks.append(_cmp("CTC_id_n_pts_N0_30", n_ids["N=0.000000"]["30-40"], 1703, 0))
    checks.append(_cmp("CTC_id_n_pts_N13_20", n_ids["N=0.333333"]["20-40"], 3456, 0))
    checks.append(_cmp("CTC_id_n_pts_N13_30", n_ids["N=0.333333"]["30-40"], 1717, 0))
    checks.append(_cmp("CTC_id_n_filas_identificadores", len(comp["identificadores"]), 10301, 0))
    h_ids = [wd["hash_ids"] for wmap in comp["por_combinacion"].values() for wd in wmap.values()]
    checks.append(_cmp("CTC_id_hash_ids_64_hex",
                       sum(1 for h in h_ids if h and len(h) == 64
                           and all(c in "0123456789abcdef" for c in h)),
                       4, 0))
    # los identificadores de fila (número de línea primario 1-indexado) son
    # únicos dentro de cada combinación (N, ventana).
    ids_N0_20 = [r["linea"] for r in comp["identificadores"]
                 if r["N"] == 0.0 and r["ventana"] == "20-40"]
    checks.append(_cmp("CTC_id_lineas_unicas_N0_20", len(set(ids_N0_20)), 3425, 0))

    # ============ v0.16 — curvatura firmada §5 (experimento, P0, P1) ============
    checks.extend(_curvatura_checks())
    checks.extend(_curvatura_p1_replicas_checks())

    # ================= v0.16 oleada 2C (campaña emparejada) =================
    checks.extend(_campana_checks())
    checks.extend(_campana_reconstruccion_checks())

    # ================= v0.16 oleada 3 (diagnóstico térmico y P1) =================
    checks.extend(_diagnostico_termico_checks())
    checks.extend(_p1_reagregacion_checks())
    checks.extend(_rw_24k_v020_checks())
    checks.extend(_aplicado_v020_checks())

    return checks


def _leer_csv_opt(path: Path):
    """Lee un CSV en lista de dicts; ``None`` si el archivo no existe."""
    if not path.exists():
        return None
    import csv as _csv
    with path.open(encoding="utf-8", newline="") as f:
        return list(_csv.DictReader(f))


def _campana_checks() -> list:
    """Validación independiente de la campaña emparejada (validacion_1.md §1–§2).

    Recomputa, desde los CSV materializados en `datos/pareados/`, los conteos
    conjuntos (127/86/84/41), las 43 celdas de pérdida y los identificadores
    omitidos, las réplicas elegidas (5 y 41), los hashes de innovaciones, la
    escala por isoterma y las métricas de la población principal, **sin** confiar
    en el ``resumen.json`` de la propia campaña. Si los artefactos no existen
    (partida en limpio sin campaña ejecutada), cada control se reporta ``ausente``
    sin interrumpir el resto de la verificación.
    """
    checks = []
    base = CA.DATOS_PAREADOS
    contrastes = _leer_csv_opt(base / "contrastes.csv")
    p1_map = _leer_csv_opt(base / "p1_replicas_map.csv")
    escala = _leer_csv_opt(base / "escala_ruido.csv")

    p1_rows = [r for r in contrastes if r.get("escenario") == "P1"] if contrastes is not None else None

    # --- conteos conjuntos por réplica (validacion_1.md §1) ---
    if p1_rows is not None:
        checks.append(_cmp("CA_n_replicas", len(p1_rows), 128, 0))
        checks.append(_cmp("CA_n_convergentes", sum(1 for r in p1_rows if r["convergente"] == "True"), 127, 0))
        checks.append(_cmp("CA_n_principal", sum(1 for r in p1_rows if r["disponible"] == "True"), 86, 0))
        checks.append(_cmp("CA_n_admisibles", sum(1 for r in p1_rows if r["disponible_admisible"] == "True"), 84, 0))
        checks.append(_cmp("CA_n_perdida_soporte", sum(1 for r in p1_rows if r["perdida_soporte"] == "True"), 41, 0))
        checks.append(_cmp("CA_convergentes_menos_principal_es_perdida",
                           sum(1 for r in p1_rows if r["convergente"] == "True")
                           - sum(1 for r in p1_rows if r["disponible"] == "True"),
                           sum(1 for r in p1_rows if r["perdida_soporte"] == "True"), 0))
        # réplica 5 (pérdida de soporte) y réplica 41 (fallo numérico)
        r5 = [r for r in p1_rows if r["r"] == "5"]
        if r5:
            checks.append(_cmp("CA_replica5_perdida_soporte", 1.0 if r5[0]["perdida_soporte"] == "True" else 0.0, 1.0, 0))
            checks.append(_cmp("CA_replica5_convergente", 1.0 if r5[0]["convergente"] == "True" else 0.0, 1.0, 0))
        r41 = [r for r in p1_rows if r["r"] == "41"]
        if r41:
            checks.append(_cmp("CA_replica41_no_disponible", 1.0 if r41[0]["disponible"] == "False" else 0.0, 1.0, 0))
        # métrica de la población principal (media y error MC, recomputados)
        vals = [float(r["contraste_D_gamma"]) for r in p1_rows
                if r["disponible"] == "True" and r.get("contraste_D_gamma") not in (None, "")]
        media = (sum(vals) / len(vals)) if vals else None
        err_mc = None
        if vals and len(vals) > 1:
            x = [v - media for v in vals]
            err_mc = (sum(d * d for d in x) / (len(vals) - 1)) ** 0.5 / (len(vals) ** 0.5)
        checks.append(_cmp("CA_principal_contraste_D_gamma_media", media, -0.010636, 2e-4))
        checks.append(_cmp("CA_principal_contraste_D_gamma_err_mc", err_mc, 0.002410, 2e-4))
    else:
        for nombre in ("CA_n_replicas", "CA_n_convergentes", "CA_n_principal",
                       "CA_n_admisibles", "CA_n_perdida_soporte"):
            checks.append(_cmp(nombre, None, 0, 0))

    # --- 43 celdas de pérdida e identificadores omitidos ---
    if p1_map is not None:
        checks.append(_cmp("CA_n_celdas_map", len(p1_map), 256, 0))
        checks.append(_cmp("CA_43_celdas_soporte_falso",
                           sum(1 for r in p1_map if r["soporte_exacto"] == "False"), 43, 0))
        checks.append(_cmp("CA_1_celda_no_convergente",
                           sum(1 for r in p1_map if r["converged"] == "False"), 1, 0))
        from collections import Counter
        falt_above = Counter()
        falt_below = Counter()
        for r in p1_map:
            falt_above.update(eval(r["bloques_faltantes_above"]))
            falt_below.update(eval(r["bloques_faltantes_below"]))
        checks.append(_cmp("CA_bloque18_perdido_x40", falt_above.get(18, 0), 40, 0))
        checks.append(_cmp("CA_bloque17_perdido_x3", falt_above.get(17, 0), 3, 0))
        checks.append(_cmp("CA_sin_perdida_rama_inferior", 1.0 if dict(falt_below) == {} else 0.0, 1.0, 0))
        r41 = [r for r in p1_map if r["r"] == "41" and r["ventana"] == "20-40"]
        if r41:
            checks.append(_cmp("CA_replica41_20_40_no_converge", 1.0 if r41[0]["converged"] == "False" else 0.0, 1.0, 0))
            checks.append(_cmp("CA_replica41_motivo_residuo",
                               1.0 if "residuo_punto_fijo_excesivo" in eval(r41[0]["motivos"]) else 0.0, 1.0, 0))
            checks.append(_cmp("CA_replica41_residual_excede_tol",
                               1.0 if float(r41[0]["residual_fp"]) > CA.TOL_FP else 0.0, 1.0, 0))
        # semillas P1 distintas por réplica (cruce por réplicas y semillas)
        h = {r["r"]: r.get("hash_innovaciones", "") for r in p1_map if r["ventana"] == "20-40"}
        checks.append(_cmp("CA_p1_semillas_distintas", len(set(h.values())), 128, 0))
        checks.append(_cmp("CA_p1_hash_64_hex",
                          sum(1 for v in h.values() if len(v) == 64 and all(c in "0123456789abcdef" for c in v)), 128, 0))

    # --- hashes de innovaciones compartidas E1/E2 (cruce por réplicas) ---
    if contrastes is not None:
        by_key = {(r["escenario"], r["r"]): r.get("hash_innovaciones", "") for r in contrastes}
        pares_ok = sum(1 for r in range(256)
                       if by_key.get(("E1", str(r))) and by_key.get(("E1", str(r))) == by_key.get(("E2", str(r))))
        checks.append(_cmp("CA_e1e2_hash_compartidos", pares_ok, 256, 0))

    # --- escala empírica por isoterma (validacion_1.md §2) ---
    FOCAL = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)
    if escala is not None:
        bloques = [int(r["bloque"]) for r in escala]
        checks.append(_cmp("CA_escala_n_isotermas", len(bloques), 21, 0))
        checks.append(_cmp("CA_escala_bloques_1_21", 1.0 if bloques == list(range(1, 22)) else 0.0, 1.0, 0))
        focales = [r for r in escala if int(r["bloque"]) in FOCAL]
        sigmas = [float(r["sigma"]) for r in focales]
        checks.append(_cmp("CA_escala_sigma_min_ok", 1.0 if (sigmas and min(sigmas) >= 0.0085) else 0.0, 1.0, 0))
        checks.append(_cmp("CA_escala_sigma_max_ok", 1.0 if (sigmas and max(sigmas) <= 0.0137) else 0.0, 1.0, 0))
        checks.append(_cmp("CA_escala_respaldo_campos",
                           1.0 if all(r["respaldo"] == "campos_ge_10000" for r in focales) else 0.0, 1.0, 0))
        checks.append(_cmp("CA_escala_n_tripletas_min",
                           1.0 if all(int(r["n_tripletas"]) >= 5 for r in focales) else 0.0, 1.0, 0))
    else:
        checks.append(_cmp("CA_escala_n_isotermas", None, 21, 0))

    return checks


def _campana_reconstruccion_checks() -> list:
    """Reconstrucción de P1 desde los CSV individuales de ambos métodos
    (validacion_2.md §1).

    Recomputa, desde `p1_replicas_map.csv` y `p1_replicas_global.csv` —**sin
    usar `contrastes.csv` ni `resumen.json`**—: claves únicas ``(r, ventana)``,
    correspondencia de semillas (``hash_innovaciones`` idéntico entre métodos),
    las poblaciones separadas (incluida la admisibilidad histórica D-v2.7 sola,
    121/128) y las métricas (media, error MC s/√n y RMSE sobre los índices
    comunes). Si los artefactos no existen, cada control se reporta ``ausente``.
    """
    checks = []
    base = CA.DATOS_PAREADOS
    mp = _leer_csv_opt(base / "p1_replicas_map.csv")
    gl = _leer_csv_opt(base / "p1_replicas_global.csv")
    nombres = ("CA_reconst_claves_unicas", "CA_reconst_semillas_corresponden",
               "CA_reconst_n_replicas", "CA_reconst_n_convergentes",
               "CA_reconst_n_principal", "CA_reconst_n_admisible_historica",
               "CA_reconst_n_admisible_soporte", "CA_reconst_n_perdida_soporte",
               "CA_reconst_principal_cdg_media", "CA_reconst_principal_cdg_err_mc",
               "CA_reconst_adm_hist_cdg_media", "CA_reconst_adm_hist_cdg_err_mc",
               "CA_reconst_rmse_map_20_gamma", "CA_reconst_rmse_map_30_gamma",
               "CA_reconst_rmse_global_20_gamma", "CA_reconst_rmse_global_30_gamma")
    if mp is None or gl is None:
        for nombre in nombres:
            checks.append(_cmp(nombre, None, 0, 0))
        return checks

    r = CA.reconstruir_p1_desde_filas(mp, gl)
    checks.append(_cmp("CA_reconst_claves_unicas",
                       1.0 if r["claves_unicas"] else 0.0, 1.0, 0))
    checks.append(_cmp("CA_reconst_semillas_corresponden",
                       1.0 if r["semillas_corresponden"] else 0.0, 1.0, 0))
    checks.append(_cmp("CA_reconst_n_replicas", r["n_replicas"], 128, 0))
    checks.append(_cmp("CA_reconst_n_convergentes", r["n_convergentes"], 127, 0))
    checks.append(_cmp("CA_reconst_n_principal", r["n_principal"], 86, 0))
    checks.append(_cmp("CA_reconst_n_admisible_historica", r["n_admisible_historica"], 121, 0))
    checks.append(_cmp("CA_reconst_n_admisible_soporte", r["n_admisible_soporte"], 84, 0))
    checks.append(_cmp("CA_reconst_n_perdida_soporte", r["n_perdida_soporte"], 41, 0))
    m_princ = r["medias"]["principal_soporte_exacto"]["contraste_D_gamma"]
    checks.append(_cmp("CA_reconst_principal_cdg_media", m_princ["media"], -0.010636, 2e-4))
    checks.append(_cmp("CA_reconst_principal_cdg_err_mc", m_princ["error_mc"], 0.002410, 2e-4))
    m_hist = r["medias"]["admisible_historica"]["contraste_D_gamma"]
    checks.append(_cmp("CA_reconst_adm_hist_cdg_media", m_hist["media"], -0.005124, 2e-4))
    checks.append(_cmp("CA_reconst_adm_hist_cdg_err_mc", m_hist["error_mc"], 0.000979, 2e-4))
    rc = r["rmse_comunes"]
    checks.append(_cmp("CA_reconst_rmse_map_20_gamma", rc["map"]["20-40"]["gamma"], 0.006701, 1e-4))
    checks.append(_cmp("CA_reconst_rmse_map_30_gamma", rc["map"]["30-40"]["gamma"], 0.028100, 1e-4))
    checks.append(_cmp("CA_reconst_rmse_global_20_gamma",
                       rc["global"]["20-40"]["gamma"], 0.0000250, 1e-7))
    checks.append(_cmp("CA_reconst_rmse_global_30_gamma",
                       rc["global"]["30-40"]["gamma"], 0.0000368, 1e-7))
    return checks


def _curvatura_checks() -> list:
    """Diagnóstico de curvatura firmada §5 (experimento, P0, P1).

    Recomputa desde las fuentes (sin confiar en los artefactos materializados):
    la curvatura sistemática del experimento (signo consistente y monotónico en
    T), la curvatura nula del generador exacto P0_generador, la falta de ajuste
    no material del P0_emparejado (magnitud normalizada diminuta), la ausencia de
    patrón sistemático en P1, y la igualdad de filas (hash de identificadores)
    entre las fuentes. Si el CSV de P1 no existe (campaña no ejecutada), los
    controles de P1 se reportan ``ausente``.
    """
    checks = []
    isos_linea, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    curv = CURV.diagnostico_curvatura(isos_linea)

    # experimento: curvatura sistemática, signo negativo dominante
    e20 = curv["experimento"]["20-40"]["resumen"]
    e30 = curv["experimento"]["30-40"]["resumen"]
    checks.append(_cmp("CURV_exp_20_n_neg", e20["n_neg"], 12, 0))
    checks.append(_cmp("CURV_exp_30_n_neg", e30["n_neg"], 13, 0))
    checks.append(_cmp("CURV_exp_20_n_iso", e20["n_iso"], 14, 0))
    # la curvatura es máxima a baja temperatura (bloque 5, T≈10 K) y negativa
    f5 = curv["experimento"]["20-40"]["filas"][0]
    checks.append(_cmp("CURV_exp_bloque5_signo", f5["signo_c2"], -1, 0))

    # P0_generador (coordenadas generadoras): recta esencialmente exacta (falta de
    # ajuste nula, reducción relativa no interpretable). P0_emparejado (coordenadas
    # del MAP con soporte congelado recuperado): el error de recuperación produce
    # una magnitud normalizada diminuta (contraejemplo de validacion_3.md §3.2).
    g0_20 = curv["P0_generador"]["20-40"]["resumen"]
    g0_30 = curv["P0_generador"]["30-40"]["resumen"]
    checks.append(_cmp("CURV_P0gen_20_median_rss_linea", g0_20["median_rss_linea"], 0.0, 1e-6))
    checks.append(_cmp("CURV_P0gen_30_median_rss_linea", g0_30["median_rss_linea"], 0.0, 1e-6))
    checks.append(_cmp("CURV_P0gen_20_rel_interpretable", g0_20["n_rel_interpretable"], 0, 0))
    checks.append(_cmp("CURV_P0gen_30_rel_interpretable", g0_30["n_rel_interpretable"], 0, 0))
    e0_20 = curv["P0_emparejado"]["20-40"]["resumen"]
    e0_30 = curv["P0_emparejado"]["30-40"]["resumen"]
    # P0_emparejado: la magnitud normalizada de la desviación de la recta es
    # diminuta (< 1e-4) aunque la reducción relativa sería grande (no se interpreta).
    checks.append(_cmp("CURV_P0emp_20_median_sqrt_rss_sst", e0_20["median_sqrt_rss_line_sst"], 0.0, 1e-4))
    checks.append(_cmp("CURV_P0emp_30_median_sqrt_rss_sst", e0_30["median_sqrt_rss_line_sst"], 0.0, 1e-4))
    checks.append(_cmp("CURV_P0emp_20_rel_interpretable", e0_20["n_rel_interpretable"], 0, 0))
    checks.append(_cmp("CURV_P0emp_30_rel_interpretable", e0_30["n_rel_interpretable"], 0, 0))

    # P1 (AN + ruido): sin patrón sistemático (signo balanceado en 30-40 kOe)
    p1 = curv["P1"]
    if p1.get("30-40", {}).get("disponible", False):
        checks.append(_cmp("CURV_P1_30_n_neg", p1["30-40"]["resumen"]["n_neg"], 7, 0))
        checks.append(_cmp("CURV_P1_30_n_pos", p1["30-40"]["resumen"]["n_pos"], 7, 0))
        checks.append(_cmp("CURV_P1_poblacion_soporte_exacto",
                           1.0 if curv["P1_poblacion"]["soporte_exacto"] else 0.0, 1.0, 0))
    else:
        checks.append(_cmp("CURV_P1_30_n_neg", None, 7, 0))

    # igualdad de filas entre las tres fuentes (hash de identificadores)
    ok_20 = (curv["igualdad_filas"]["20-40"]["P0_filas_identicas"]
             and curv["igualdad_filas"]["20-40"]["P1_filas_identicas"])
    ok_30 = (curv["igualdad_filas"]["30-40"]["P0_filas_identicas"]
             and curv["igualdad_filas"]["30-40"]["P1_filas_identicas"])
    checks.append(_cmp("CURV_filas_identicas_20", 1.0 if ok_20 else 0.0, 1.0, 0))
    checks.append(_cmp("CURV_filas_identicas_30", 1.0 if ok_30 else 0.0, 1.0, 0))
    return checks


def _curvatura_p1_replicas_checks() -> list:
    """Curvatura firmada de P1 sobre las 86 réplicas comparables (validacion_2.md §2).

    Recomputa desde las fuentes (regenerando las innovaciones y verificando su hash
    contra el CSV de campaña, sin re-ejecutar el MAP): la población principal
    (86/128), el hash verificado en todas las réplicas y el signo equilibrado de la
    curvatura de P1 frente a la curvatura sistemática del experimento. Si el CSV de
    campaña no existe (flujo en limpio sin CAMPANA), se reporta ``ausente``.
    """
    checks = []
    isos_linea, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    r = CURV.curvatura_p1_replicas(isos_linea)
    if not r["disponible"]:
        checks.append(_cmp("CURVP1_disponible", None, 1.0, 0))
        return checks
    checks.append(_cmp("CURVP1_disponible", 1.0, 1.0, 0))
    checks.append(_cmp("CURVP1_n_intentadas", r["n_intentadas"], 128, 0))
    checks.append(_cmp("CURVP1_n_comparables", r["n_comparables"], 86, 0))
    checks.append(_cmp("CURVP1_hash_verificado_todas",
                       1.0 if r["hash_innovaciones_verificado_todas"] else 0.0, 1.0, 0))
    checks.append(_cmp("CURVP1_n_filas", len(r["filas"]), 2408, 0))
    for wn in ("20-40", "30-40"):
        d = r["resumen"]["por_ventana"][wn]
        checks.append(_cmp(f"CURVP1_{wn}_n_iso", d["n_iso"], 14, 0))
        checks.append(_cmp(f"CURVP1_{wn}_n_comparables", d["n_comparables"], 86, 0))
        checks.append(_cmp(f"CURVP1_{wn}_n_agregado", d["agregado"]["n"], 1204, 0))
    checks.append(_cmp("CURVP1_20_fraccion_neg",
                       r["resumen"]["por_ventana"]["20-40"]["agregado"]["fraccion_neg"],
                       0.6196013289036545, 1e-6))
    checks.append(_cmp("CURVP1_30_fraccion_neg",
                       r["resumen"]["por_ventana"]["30-40"]["agregado"]["fraccion_neg"],
                       0.532392026578073, 1e-6))
    checks.append(_cmp("CURVP1_20_median_red_rel",
                       r["resumen"]["por_ventana"]["20-40"]["agregado"]["median_reduccion_rel"],
                       0.007086895069400063, 1e-6))
    checks.append(_cmp("CURVP1_30_median_red_rel",
                       r["resumen"]["por_ventana"]["30-40"]["agregado"]["median_reduccion_rel"],
                       0.005219096302681192, 1e-6))
    return checks


def _diagnostico_termico_checks() -> list:
    """Diagnóstico térmico prioritario (Mejora 10, §10.1–§10.2).

    Recomputa desde ``_diagnostico_termico`` (que lee los CSVs heredados) y
    contrasta contra las cifras de referencia de ``direccion.md`` §10.
    """
    checks = []
    res = DT.diagnostico_termico(isos_hc=isos_hc, rho=RHO_M)

    # identidad de observaciones frente a v0.14 (4 combinaciones)
    if res["identidad"] is not None:
        checks.append(_cmp("DT_identidad_hash_datos_ok",
                           sum(1 for r in res["identidad"] if r["hash_datos_ok"]), 4, 0))
        checks.append(_cmp("DT_identidad_hash_ids_ok",
                           sum(1 for r in res["identidad"] if r["hash_ids_ok"]), 4, 0))
        checks.append(_cmp("DT_identidad_n_iso",
                           sum(1 for r in res["identidad"] if r["n_iso"] == 14), 4, 0))
        checks.append(_cmp("DT_identidad_n_pts_N0_20",
                           next(r for r in res["identidad"]
                                if r["N"] == 0.0 and r["ventana"] == "20-40")["n_pts"], 3425, 0))
        checks.append(_cmp("DT_identidad_n_pts_N13_30",
                           next(r for r in res["identidad"]
                                if abs(r["N"] - 1.0 / 3.0) < 1e-9 and r["ventana"] == "30-40")["n_pts"], 1717, 0))

    # nodos, finitud, convergencia, continuo ≤ discreto, coincidencia a 24 K
    ref_min = {
        (0.0, "20-40"): (23.25, 23.2033), (0.0, "30-40"): (28.75, 28.6951),
        (1.0 / 3.0, "20-40"): (25.50, 25.4526), (1.0 / 3.0, "30-40"): (29.50, 29.5402),
    }
    for (N, wname), (disc, cont) in ref_min.items():
        pv = res["por_ventana"][DT._config_key(N, wname)]
        d = pv["diagnostico_nodos"]
        checks.append(_cmp(f"DT_nodos_{N:.6f}_{wname}", d["n_nodos"], 49, 0))
        checks.append(_cmp(f"DT_sin_duplicados_{N:.6f}_{wname}", 1.0 if d["sin_duplicados"] else 0.0, 1.0, 0))
        checks.append(_cmp(f"DT_sin_ausencias_{N:.6f}_{wname}", 1.0 if d["sin_ausencias"] else 0.0, 1.0, 0))
        checks.append(_cmp(f"DT_convergentes_{N:.6f}_{wname}", d["n_convergentes"], 49, 0))
        checks.append(_cmp(f"DT_min_discreto_{N:.6f}_{wname}", pv["Tc_min_discreto"], disc, 1e-6))
        checks.append(_cmp(f"DT_optimo_continuo_{N:.6f}_{wname}", pv["Tc_optimo_continuo"], cont, 1e-4))
        checks.append(_cmp(f"DT_continuo_no_supera_{N:.6f}_{wname}",
                           1.0 if pv["continuo_no_supera_discreto"] else 0.0, 1.0, 0))
    for c in res["coincidencia_24K"]:
        checks.append(_cmp(f"DT_24K_gamma_{c['N']:.6f}_{c['ventana']}",
                           1.0 if c.get("gamma_ok") else 0.0, 1.0, 0))
        checks.append(_cmp(f"DT_24K_beta_{c['N']:.6f}_{c['ventana']}",
                           1.0 if c.get("beta_ok") else 0.0, 1.0, 0))
        checks.append(_cmp(f"DT_24K_rss_{c['N']:.6f}_{c['ventana']}",
                           1.0 if c.get("rss_ok") else 0.0, 1.0, 0))

    # cruces de signo de D_gamma (selección final), sin raíces interpoladas
    ref_cruces = {
        "N=0.000000": (26.50, 26.75, 0.002925, -0.000978),
        "N=0.333333": (27.25, 27.50, 0.002820, -0.000861),
    }
    for nk, (a, b, vi, vd) in ref_cruces.items():
        d = res["por_N"][nk]
        camb = d["cambios_final"]["cambios_signo"]
        checks.append(_cmp(f"DT_cruces_n_{nk}", len(camb), 1, 0))
        if camb:
            checks.append(_cmp(f"DT_cruce_izq_{nk}", camb[0]["Tc_izq"], a, 1e-9))
            checks.append(_cmp(f"DT_cruce_der_{nk}", camb[0]["Tc_der"], b, 1e-9))
            checks.append(_cmp(f"DT_cruce_Dg_izq_{nk}", camb[0]["D_gamma_izq"], vi, 1e-5))
            checks.append(_cmp(f"DT_cruce_Dg_der_{nk}", camb[0]["D_gamma_der"], vd, 1e-5))
        checks.append(_cmp(f"DT_ceros_exactos_{nk}", len(d["cambios_final"]["ceros_exactos"]), 0, 0))
        # mismo cambio de signo en los tres recorridos
        checks.append(_cmp(f"DT_cruces_asc_consistentes_{nk}",
                           1.0 if len(d["cambios_asc"]["cambios_signo"]) == 1 else 0.0, 1.0, 0))
        checks.append(_cmp(f"DT_cruces_desc_consistentes_{nk}",
                           1.0 if len(d["cambios_desc"]["cambios_signo"]) == 1 else 0.0, 1.0, 0))

    # diferencias ascendente–descendente acotadas (§10.1)
    for clave, rr in res["recorridos_resumen"].items():
        checks.append(_cmp(f"DT_ascdesc_gamma_{clave}", rr["max_abs_diff_gamma"], 0.0, 8e-7))
        checks.append(_cmp(f"DT_ascdesc_beta_{clave}", rr["max_abs_diff_beta"], 0.0, 1.4e-7))
        checks.append(_cmp(f"DT_ascdesc_rss_{clave}", rr["max_abs_diff_rss"], 0.0, 6e-10))
    return checks


def _p1_reagregacion_checks() -> list:
    """Reagregación de P1 (Mejora 6, §6): identidades de población y D_gamma_map."""
    checks = []
    res = P1R.reagregar_p1(escribir=False)
    idn = res["identidades"]
    checks.append(_cmp("P1R_n_tentativas", idn["n_tentativas"], 128, 0))
    checks.append(_cmp("P1R_n_convergentes", idn["n_convergentes"], 127, 0))
    checks.append(_cmp("P1R_n_fallidas", idn["n_fallidas"], 1, 0))
    checks.append(_cmp("P1R_n_soporte_exacto", idn["n_soporte_exacto"], 87, 0))
    checks.append(_cmp("P1R_n_convergentes_soporte", idn["n_convergentes_soporte_exacto"], 86, 0))
    checks.append(_cmp("P1R_n_perdida_soporte", idn["n_convergentes_perdida_soporte"], 41, 0))
    checks.append(_cmp("P1R_n_admisibles_ambas", idn["n_admisibles_ambas_ventanas"], 121, 0))
    checks.append(_cmp("P1R_n_admisibles_soporte", idn["n_admisibles_soporte_exacto"], 84, 0))
    checks.append(_cmp("P1R_particion_127_86_41",
                       1.0 if idn["convergentes_es_principal_mas_perdida"] else 0.0, 1.0, 0))

    conv = res["poblaciones"]["convergentes"]["D_gamma_map"]
    checks.append(_cmp("P1R_conv_D_gamma_map_media", conv["media"], -0.00660, 1e-5))
    checks.append(_cmp("P1R_conv_D_gamma_map_desv", conv["desv"], 0.02568, 1e-5))
    checks.append(_cmp("P1R_conv_D_gamma_map_max", conv["max"], 0.07520, 1e-5))
    princ = res["poblaciones"]["convergentes_soporte_exacto"]["D_gamma_map"]
    checks.append(_cmp("P1R_princ_D_gamma_map_media", princ["media"], -0.01064, 1e-5))
    checks.append(_cmp("P1R_princ_D_gamma_map_desv", princ["desv"], 0.02235, 1e-5))
    checks.append(_cmp("P1R_princ_D_gamma_map_max", princ["max"], 0.00769, 1e-5))
    checks.append(_cmp("P1R_princ_D_gamma_map_min", princ["min"], -0.1786, 1e-4))
    perd = res["poblaciones"]["convergentes_perdida_soporte"]["D_gamma_map"]
    checks.append(_cmp("P1R_perd_D_gamma_map_media", perd["media"], 0.00187, 1e-5))
    checks.append(_cmp("P1R_perd_D_gamma_map_desv", perd["desv"], 0.03012, 1e-5))
    adm = res["poblaciones"]["admisibles_soporte_exacto"]["D_gamma_map"]
    checks.append(_cmp("P1R_adm_D_gamma_map_media", adm["media"], -0.00790, 1e-5))
    checks.append(_cmp("P1R_adm_D_gamma_map_desv", adm["desv"], 0.01085, 1e-5))
    checks.append(_cmp("P1R_adm_D_gamma_map_max", adm["max"], 0.00769, 1e-5))
    return checks


# BEGIN V019 VERIFICACION CIENTIFICA
def _aplicado_v020_checks() -> list:
    """Recomputa particiones, cierres, métricas y contrastes desde las filas."""
    import csv
    import gzip
    import hashlib
    import itertools
    import math
    from collections import defaultdict

    import numpy as np
    from reproduccion import _aplicado as A

    checks = []
    base = _CAND / "datos/aplicado"
    campos = ("evaluacion", "datos", "N", "ventana_T", "direccion", "Tc_fijo")
    parametros = ("beta", "gamma", "a", "b", "Tc")
    ventanas = {"10-38": (10.0, 38.0), "15.5-32.5": (15.5, 32.5)}
    direcciones = {"A_to_B": ("A", "B"), "B_to_A": ("B", "A")}
    esperadas = set(itertools.product(
        ("historica", "reevaluacion", "prospectiva"),
        ("experimento", "S0", "S1"),
        (0.0, 1.0 / 3.0),
        ventanas,
        direcciones,
        (24.0, None),
    ))

    def exigir(condicion, mensaje):
        if not bool(condicion):
            raise ValueError(mensaje)

    def cerca(x, y, contexto, atol=1e-12, rtol=1e-11):
        x, y = float(x), float(y)
        exigir(
            math.isfinite(x) and math.isfinite(y)
            and math.isclose(x, y, abs_tol=atol, rel_tol=rtol),
            f"{contexto}: {x!r} != {y!r}",
        )

    def iguales(x, y, contexto, atol=1e-12, rtol=1e-11):
        x, y = np.asarray(x, float), np.asarray(y, float)
        exigir(
            x.shape == y.shape and np.all(np.isfinite(x))
            and np.all(np.isfinite(y))
            and np.allclose(x, y, atol=atol, rtol=rtol),
            contexto,
        )

    def clave(r, termica=True):
        k = (r["evaluacion"], r["datos"], float(r["N"]),
             r["ventana_T"], r["direccion"])
        return k + ((None if r["Tc_fijo"] == "" else float(r["Tc_fijo"])),) \
            if termica else k

    def leer_csv(nombre):
        with (base / nombre).open(encoding="utf-8-sig", newline="") as f:
            lector = csv.DictReader(f)
            exigir(lector.fieldnames and len(set(lector.fieldnames)) == len(lector.fieldnames),
                   f"Encabezado inválido en {nombre}")
            return list(lector)

    def indexar(filas, funcion, conjunto, nombre):
        d = {}
        for fila in filas:
            k = funcion(fila)
            exigir(k not in d, f"{nombre} duplicado: {k}")
            d[k] = fila
        exigir(set(d) == conjunto, f"Cobertura incorrecta de {nombre}")
        return d

    def hash_archivo(path):
        exigir(path.is_file() and not path.is_symlink(), f"Archivo inválido: {path}")
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def hash_ids(ids):
        return hashlib.sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest()

    def registrar(nombre, valor, referencia, tol=0):
        checks.append(_cmp("APLICADO_" + nombre, valor, referencia, tol))

    try:
        resumen = json.loads((base / "resumen.json").read_text(encoding="utf-8"))
        exigir(resumen["version"] == "0.19", "Versión incorrecta")
        cerca(resumen["rho_g_cm3"], RHO_M, "Densidad primaria", 0, 0)
        exigir(resumen["convencion_residuo"] == "M_observada-M_predicha",
               "Convención de residuo")
        exigir(resumen["convencion_delta"] == "libre-fijo", "Convención de delta")
        exigir(resumen["sha256_primario"] == hash_archivo(IV.ISO_CSV) == IV.ISO_SHA,
               "Hash primario incompatible")
        nombres = {
            "matriz.csv", "ajustes_por_inicio.csv", "particiones.csv",
            "contrastes_termicos.csv", "contraste_direcciones.csv", "omisiones_isotermas.csv",
        "reajuste_omisiones.csv", "reajuste_arranques.csv", "reajuste_resumen.csv", "generacion_controles.csv",
            "equivalencia_N0.csv", "fallos_numericos.csv",
            "predicciones_por_fila.csv.gz",
        }
        exigir(set(resumen["sha256_salidas"]) == nombres, "Inventario aplicado")
        general = json.loads(
            (_CAND / "verificacion/manifiesto_sha256.json").read_text(encoding="utf-8")
        )
        for nombre in sorted(nombres | {"resumen.json"}):
            path = base / nombre
            h = hash_archivo(path)
            exigir(general[path.relative_to(_CAND).as_posix()] == h,
                   f"Manifiesto general incompatible: {nombre}")
            if nombre in nombres:
                exigir(resumen["sha256_salidas"][nombre] == h,
                       f"Hash de salida incompatible: {nombre}")
        v5_nombres = {
            "prediccion_bidireccional.csv", "residuos_predictivos.csv",
            "ajustes_por_inicio.csv", "generacion_controles.csv",
            "particiones.csv", "ruido_por_isoterma.csv",
        }
        exigir(set(resumen["sha256_V5"]) == v5_nombres, "Inventario V5")
        for nombre in sorted(v5_nombres):
            exigir(hash_archivo(base.parent / "v5" / nombre) == resumen["sha256_V5"][nombre],
                   f"Hash V5 incompatible: {nombre}")
        registrar("hashes_salidas", len(nombres), 13)
        registrar("hashes_V5", len(v5_nombres), 6)

        matriz = indexar(leer_csv("matriz.csv"), clave, esperadas, "matriz")
        partes = indexar(leer_csv("particiones.csv"), clave, esperadas, "particiones")
        pares = indexar(
            leer_csv("contrastes_termicos.csv"),
            lambda r: clave(r, False),
            {k[:-1] for k in esperadas},
            "contrastes",
        )
        eq_esperadas = {
            k for k in esperadas if k[2] == 0.0 and (
                k[0] == "reevaluacion"
                or (k[0] == "prospectiva" and k[1] == "experimento")
            )
        }
        equivalencias = indexar(
            leer_csv("equivalencia_N0.csv"), clave, eq_esperadas, "equivalencias"
        )
        fallos = leer_csv("fallos_numericos.csv")
        exigir(not fallos and resumen["n_fallos_numericos"] == 0, "Fallos numéricos")
        registrar("configuraciones", len(matriz), 144)
        registrar("configuraciones_resumen", resumen["n_configuraciones"], len(matriz))
        registrar("configuraciones_completas", resumen["n_configuraciones_completas"],
                  len(matriz))
        registrar("contrastes", len(pares), 72)
        registrar("contrastes_resumen", resumen["n_contrastes"], len(pares))
        registrar("equivalencias_N0", len(equivalencias), 32)
        registrar("equivalencias_resumen", resumen["n_equivalencias_N0"],
                  len(equivalencias))

        originales, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
        prim = A._aplanar(originales)
        registrar("isotermas_primarias", resumen["n_isotermas_primarias"], len(originales))
        indice = {int(v): i for i, v in enumerate(prim["id"])}
        exigir(len(indice) == prim["id"].size, "Identificadores primarios repetidos")

        controles = {}
        for fila in leer_csv("generacion_controles.csv"):
            llave = (float(fila["N"]), fila["ventana_T"], fila["direccion"],
                     int(fila["bloque"]))
            exigir(llave not in controles, f"Control repetido: {llave}")
            controles[llave] = fila
        controles_usados = set()

        arranques = defaultdict(list)
        for fila in leer_csv("ajustes_por_inicio.csv"):
            arranques[clave(fila)].append(fila)
        exigir(set(arranques) == esperadas, "Cobertura de arranques")
        no_convergentes = 0
        for k, fila in matriz.items():
            ev, datos, N, ventana, direccion, tc = k
            origen = (
                "V5" if ev == "historica" else
                "V5_sin_reajuste" if ev == "reevaluacion" else
                "V5_N0_entrenamiento_identico"
                if N == 0.0 and datos == "experimento" else "implicito_train"
            )
            exigir(fila["origen_ajuste"] == origen, f"Origen de ajuste: {k}")
            exigir(fila["estado"] == "ok", f"Configuración incompleta: {k}")
            exigir(all(int(fila[c]) == 0 for c in (
                "n_solapamiento", "n_fallos_train", "n_fallos_test"
            )), f"Fallos o solapamiento: {k}")
            exigir(int(fila["n_evaluado"]) == int(fila["n_test"]) > 0,
                   f"Denominador de prueba: {k}")
            exigir(int(fila["n_train"]) > 0, f"Entrenamiento vacío: {k}")
            if tc is not None:
                cerca(fila["Tc"], tc, f"Tc fija: {k}", 0, 0)
            for p in parametros:
                exigir(math.isfinite(float(fila[p])) and float(fila[p]) > 0,
                       f"Parámetro no físico {p}: {k}")
            inicio = arranques[k]
            esperado = len(B.INITS_V5) * (1 if tc is not None else 1 + len(B.TC_GRID_LIBRE))
            exigir(len(inicio) == int(fila["n_inicios"]) == esperado,
                   f"Número de arranques: {k}")
            exigir({int(x["inicio"]) for x in inicio} == set(range(1, esperado + 1)),
                   f"Identidad de arranques: {k}")
            validos = []
            elegidos = []
            for x in inicio:
                exigir(x["origen"] == origen, f"Origen de arranque: {k}")
                exigir(x["converged"] in ("True", "False")
                       and x["seleccionado"] in ("True", "False"),
                       f"Estado booleano de arranque: {k}")
                convergente = x["converged"] == "True"
                exigir(convergente == (x["estado"] == "ok"),
                       f"Estado de convergencia: {k}")
                if convergente:
                    exigir(math.isfinite(float(x["rss_train"]))
                           and float(x["rss_train"]) >= 0, f"RSS de inicio: {k}")
                    validos.append(x)
                elif ev == "prospectiva":
                    no_convergentes += 1
                if x["seleccionado"] == "True":
                    exigir(convergente, f"Selección no convergente: {k}")
                    elegidos.append(x)
                if origen == "implicito_train":
                    errores = json.loads(x["fallos_raiz"])
                    exigir(int(x["ensayos_invalidos"]) >= 0
                           and all(isinstance(v, int) and v > 0 for v in errores.values()),
                           f"Registro de ensayos inválidos: {k}")
                    exigir(bool(errores) == (int(x["ensayos_invalidos"]) > 0),
                           f"Recuento de fallos de raíz: {k}")
            exigir(len(validos) == int(fila["n_convergentes"]) > 0,
                   f"Convergencia de arranques: {k}")
            exigir(len(elegidos) == 1, f"Selección de arranque: {k}")
            mejor = elegidos[0]
            exigir(int(mejor["inicio"]) == int(fila["inicio_elegido"]),
                   f"Inicio elegido: {k}")
            minimo = min(float(x["rss_train"]) for x in validos)
            cerca(mejor["rss_train"], minimo, f"Mínimo de arranques: {k}", 1e-24)
            cerca(fila["rss_ajuste"], minimo, f"RSS de ajuste: {k}", 1e-24)
            for x in validos:
                cerca(x["delta_rss_train"], float(x["rss_train"]) - minimo,
                      f"Óptimo competidor: {k}", 1e-20)
            for p in parametros:
                cerca(mejor[p], fila[p], f"Parámetro seleccionado {p}: {k}", 0, 0)
            if ev == "reevaluacion":
                historica = matriz[("historica", *k[1:])]
                for c in (*parametros, "rss_ajuste", "inicio_elegido"):
                    cerca(fila[c], historica[c], f"Reevaluación sin reajuste {c}: {k}", 0, 0)
            if ev == "prospectiva" and datos in ("S0", "S1"):
                for p in parametros:
                    verdad = float(fila[p + "_true"])
                    cerca(fila["error_" + p], float(fila[p]) - verdad,
                          f"Error de recuperación {p}: {k}", 1e-20)
                    if datos == "S0":
                        cerca(fila[p], verdad, f"Recuperación S0 {p}: {k}", 1e-12, 1e-9)
                if datos == "S0":
                    exigir(float(fila["RMSE"]) < 1e-9, f"Error predictivo S0: {k}")
                else:
                    exigir(0 < float(fila["RMSE"]), f"S1 sin ruido: {k}")
                    exigir(abs(float(fila["error_beta"])) < 1e-3
                           and abs(float(fila["error_gamma"])) < 1e-3
                           and abs(float(fila["error_Tc"])) < 1e-2,
                           f"Recuperación S1: {k}")
                    for p in ("a", "b"):
                        exigir(abs(float(fila["error_" + p]) / float(fila[p + "_true"])) < 0.01,
                               f"Recuperación S1 {p}: {k}")
        registrar("arranques_prospectivos_no_convergentes",
                  no_convergentes, resumen["n_arranques_no_convergentes_prospectivos"])

        # Referencia independiente de V5, indexada por identificador primario.
        v5 = defaultdict(dict)
        with (base.parent / "v5/residuos_predictivos.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for x in csv.DictReader(f):
                kk = A._clave_v5(x)
                obs = int(x["obs_id"])
                exigir(obs not in v5[kk], f"V5 duplicado: {kk}, {obs}")
                v5[kk][obs] = (
                    float(x["M_exp"]), float(x["M_pred"]),
                    float(x["residuo"]), float(x["H_int_Oe"]),
                )
        exigir(set(v5) == {k[1:] for k in esperadas}, "Cobertura de residuos V5")

        vistos = set()
        dominios = {}
        residuos = {}
        n_filas = 0
        max_cierre = 0.0
        max_equiv = 0.0
        max_solapamiento = 0

        def grupo(r):
            return clave(r), r["dominio"]

        with gzip.open(base / "predicciones_por_fila.csv.gz", "rt",
                       encoding="utf-8", newline="") as f:
            lector = csv.DictReader(f)
            exigir(lector.fieldnames == list(A.COLUMNAS_FILAS),
                   "Esquema de predicciones por fila")
            for (k, dominio), it in itertools.groupby(lector, key=grupo):
                exigir(k in esperadas and dominio in ("train", "test"),
                       f"Grupo de predicciones desconocido: {k}, {dominio}")
                exigir((k, dominio) not in vistos, f"Grupo duplicado: {k}, {dominio}")
                vistos.add((k, dominio))
                filas = list(it)
                n = len(filas)
                n_filas += n
                ev, datos, N, ventana, direccion, tc = k
                fila, parte = matriz[k], partes[k]
                banda = direcciones[direccion][int(dominio == "test")]
                exigir(n == int(fila["n_" + dominio]) == int(parte["n_" + dominio]),
                       f"Tamaño de {dominio}: {k}")
                exigir(parte["banda_" + dominio] == banda
                       and all(x["banda"] == banda for x in filas),
                       f"Banda de {dominio}: {k}")
                exigir(parte["campo_particion"] == (
                    "Ha" if ev == "prospectiva" else "H_int_V5"
                ), f"Campo de partición: {k}")
                exigir(all(x["estado_numerico"] == "ok" for x in filas),
                       f"Estado numérico: {k}, {dominio}")

                def col(nombre, tipo=float):
                    return np.asarray([x[nombre] for x in filas], dtype=tipo)

                ids = col("obs_id", np.int64)
                bloques = col("bloque", np.int64)
                exigir(np.unique(ids).size == n, f"Identificador repetido: {k}")
                exigir(hash_ids(ids) == parte["sha256_ids_" + dominio],
                       f"Hash de identificadores: {k}, {dominio}")
                posiciones = np.asarray([indice[int(i)] for i in ids], dtype=int)
                T, Ha = col("T_K"), col("H_aplicado_Oe")
                exigir(np.array_equal(T, prim["T"][posiciones])
                       and np.array_equal(Ha, prim["Ha"][posiciones])
                       and np.array_equal(bloques, prim["bloque"][posiciones]),
                       f"Trazabilidad primaria: {k}")
                kfis = 4.0 * np.pi * RHO_M * N
                hpart = col("H_particion_Oe")
                hi = prim["Ha"] - kfis * prim["M"]
                hbase = prim["Ha"] if ev == "prospectiva" else hi
                tmin, tmax = ventanas[ventana]
                mascara = (prim["T"] >= tmin) & (prim["T"] <= tmax)
                if banda == "A":
                    mascara &= (hbase >= 30000.0) & (hbase <= 40000.0)
                else:
                    mascara &= (hbase >= 20000.0) & (hbase < 30000.0)
                exigir(np.array_equal(np.sort(ids), np.sort(prim["id"][mascara])),
                       f"Partición primaria incompleta: {k}, {dominio}")
                iguales(hpart, hbase[posiciones], f"Campo de partición: {k}", 1e-10, 2e-15)
                if ev == "prospectiva":
                    exigir(all(x["H_interno_V5_Oe"] == "" for x in filas),
                           f"Campo V5 en prueba prospectiva: {k}")
                else:
                    iguales(col("H_interno_V5_Oe"), hi[posiciones],
                            f"Campo histórico: {k}", 1e-10, 2e-15)

                observada, predicha, r = col("M_observada"), col("M_predicha"), col("residuo")
                iguales(r, observada - predicha, f"Residuo por fila: {k}", 1e-14, 1e-13)
                if datos == "experimento":
                    iguales(observada, prim["M"][posiciones], f"Respuesta primaria: {k}", 0, 0)
                for p in parametros:
                    iguales(col(p), np.full(n, float(fila[p])),
                            f"Parámetro por fila {p}: {k}", 0, 0)
                hint_pred = Ha - kfis * predicha
                iguales(col("H_interno_predicho_Oe"), hint_pred,
                        f"Campo interno predicho: {k}", 1e-10, 2e-15)
                exigir(np.all(predicha > 0) and np.all(hint_pred > 0),
                       f"Dominio físico de la predicción: {k}")

                beta, gamma, a, b, Tc = (float(fila[p]) for p in parametros)
                campo_ecuacion = hpart if ev == "historica" else Ha
                kk = 0.0 if ev == "historica" else kfis
                u = campo_ecuacion / predicha - kk
                exigir(np.all(u > 0), f"Argumento físico: {k}")
                at = a * (T - Tc) / Tc
                bm = b * np.power(predicha, 1.0 / beta)
                uq = np.power(u, 1.0 / gamma)
                F = at + bm - uq
                escala = np.maximum(1.0, np.abs(at) + bm + uq)
                cierre = np.abs(F) / escala
                exigir(np.all(np.isfinite(cierre)) and np.max(cierre) <= A.TOL_CIERRE,
                       f"Cierre de ecuación: {k}")
                iguales(col("F") / escala, F / escala,
                        f"F registrada: {k}", 2e-13, 1e-10)
                iguales(col("cierre_relativo"), cierre,
                        f"Cierre registrado: {k}", 2e-13, 1e-10)
                exigir(np.all(col("cierre_relativo") >= 0)
                       and np.max(col("cierre_relativo")) <= A.TOL_CIERRE,
                       f"Cierre fuera de tolerancia: {k}")
                max_cierre = max(max_cierre, float(np.max(col("cierre_relativo"))))

                if ev in ("historica", "reevaluacion") or k in eq_esperadas:
                    sentido = direccion if dominio == "test" else (
                        "B_to_A" if direccion == "A_to_B" else "A_to_B"
                    )
                    ref = v5[(datos, N, ventana, sentido, tc)]
                    exigir(set(ref) == set(map(int, ids)), f"Soporte V5: {k}, {dominio}")
                    valores = np.asarray([ref[int(i)] for i in ids], float)
                    iguales(observada, valores[:, 0], f"Respuestas V5: {k}", 0, 0)
                    # En train, V5 aporta IDs y respuestas del sentido inverso.
                    # La predicción se valida arriba con la ecuación y parámetros propios.
                    if dominio == "test" and (ev == "historica" or N == 0.0):
                        iguales(predicha, valores[:, 1], f"Predicción V5: {k}", 5e-12, 5e-13)
                        iguales(r, valores[:, 2], f"Residuos V5: {k}", 5e-12, 5e-13)
                    if k in eq_esperadas and dominio == "test":
                        dif = float(np.max(np.abs(predicha - valores[:, 1])))
                        cerca(equivalencias[k]["max_abs_M"], dif,
                              f"Equivalencia N=0: {k}", 1e-14)
                        exigir(int(equivalencias[k]["n"]) == n,
                               f"Denominador de equivalencia: {k}")
                        max_equiv = max(max_equiv, dif)

                if ev == "prospectiva" and datos in ("S0", "S1"):
                    exacta, ruido, sigma = col("M_sin_ruido"), col("ruido"), col("sigma_train")
                    iguales(observada, exacta + ruido, f"Generación de {datos}: {k}", 1e-13)
                    for bloque in np.unique(bloques):
                        llave = (N, ventana, direccion, int(bloque))
                        controles_usados.add(llave)
                        ctrl = controles[llave]
                        sel = bloques == bloque
                        exigir(int(ctrl["seed"]) == A.SEMILLA_S1,
                               f"Semilla de control: {llave}")
                        for p in parametros:
                            cerca(fila[p + "_true"], ctrl[p + "_true"],
                                  f"Generador {p}: {llave}", 0, 0)
                        cerca(ctrl["T_K"], T[sel][0], f"Temperatura de control: {llave}", 0, 0)
                        if datos == "S0":
                            exigir(np.all(ruido[sel] == 0) and np.all(sigma[sel] == 0),
                                   f"S0 contaminado: {llave}")
                        else:
                            s = float(ctrl["sigma"])
                            exigir(math.isfinite(s) and s > 0 and np.all(sigma[sel] == s),
                                   f"Escala S1: {llave}")
                            rng = np.random.default_rng(
                                np.random.SeedSequence([A.SEMILLA_S1, int(bloque)])
                            )
                            z = rng.standard_normal(int(ids[sel].max()) + 1)
                            iguales(ruido[sel], s * z[ids[sel]],
                                    f"Innovación S1: {llave}", 1e-15, 1e-13)
                    verdad = [float(fila[p + "_true"]) for p in parametros]
                    be, ga, aa, bb, tt = verdad
                    exigir(be == A.BETA_TRUE and ga == A.GAMMA_TRUE and tt == A.TC_TRUE,
                           f"Verdad de control: {k}")
                    ux = Ha / exacta - kfis
                    exigir(np.all(exacta > 0) and np.all(ux > 0), f"Dominio de S0: {k}")
                    ax = aa * (T - tt) / tt
                    bx = bb * np.power(exacta, 1.0 / be)
                    hx = np.power(ux, 1.0 / ga)
                    cx = np.abs(ax + bx - hx) / np.maximum(1.0, np.abs(ax) + bx + hx)
                    exigir(np.all(np.isfinite(cx)) and np.max(cx) <= A.TOL_CIERRE,
                           f"Cierre del generador: {k}")

                if ev == "prospectiva" and datos == "experimento" and dominio == "train":
                    from reproduccion import _comun as C
                    hmax = float(np.max(Ha))
                    mmax = float(np.max(np.abs(observada)))
                    aa, bb = C.an_calibration(A.BETA_TRUE, A.GAMMA_TRUE, hmax, mmax)
                    for bloque in np.unique(bloques):
                        llave = (N, ventana, direccion, int(bloque))
                        ctrl = controles[llave]
                        sel = bloques == bloque
                        sigma, respaldo = C._empirical_second_diff_noise_detailed(
                            Ha[sel], observada[sel]
                        )
                        cerca(ctrl["sigma"], sigma, f"Escala de entrenamiento: {llave}")
                        cerca(ctrl["Hmax_train"], hmax, f"Hmax: {llave}", 0, 0)
                        cerca(ctrl["Mmax_train"], mmax, f"Mmax: {llave}", 0, 0)
                        cerca(ctrl["a_true"], aa, f"Calibración a: {llave}")
                        cerca(ctrl["b_true"], bb, f"Calibración b: {llave}")
                        exigir(ctrl["respaldo"] == str(respaldo)
                               and int(ctrl["n_train_bloque"]) == int(np.sum(sel)),
                               f"Respaldo y tamaño de control: {llave}")

                rss = float(np.sum(r * r))
                if dominio == "train":
                    cerca(fila["rss_train_predictor"], rss, f"RSS predictor train: {k}", 1e-22)
                    if ev != "reevaluacion":
                        cerca(fila["rss_ajuste"], rss, f"RSS entrenamiento: {k}", 1e-20, 1e-9)
                else:
                    cerca(fila["rss"], rss, f"RSS prueba: {k}", 1e-22)
                    cerca(fila["RMSE"], np.sqrt(rss / n), f"RMSE prueba: {k}", 1e-15)
                    cerca(fila["sesgo"], np.mean(r), f"Sesgo prueba: {k}", 1e-15)
                    residuos[k] = (ids.copy(), bloques.copy(), r.copy())
                dominios[(k, dominio)] = np.sort(ids)

        exigir(vistos == {(k, d) for k in esperadas for d in ("train", "test")},
               "Cobertura de grupos del gzip")
        exigir(controles_usados == set(controles), "Cobertura de escalas de control")
        for k in esperadas:
            train = dominios[(k, "train")]
            test = dominios[(k, "test")]
            sol = int(np.intersect1d(train, test).size)
            max_solapamiento = max(max_solapamiento, sol)
            exigir(sol == int(partes[k]["n_solapamiento"]) == 0, f"Solapamiento: {k}")
            if k[0] == "reevaluacion":
                for dominio in ("train", "test"):
                    exigir(np.array_equal(
                        dominios[(k, dominio)],
                        dominios[(("historica", *k[1:]), dominio)],
                    ), f"Soporte de reevaluación: {k}, {dominio}")

        registrar("filas_gzip", n_filas, resumen["n_filas_exportadas"])
        registrar("grupos_gzip", len(vistos), 2 * len(esperadas))
        registrar("solapamiento", max_solapamiento, 0)
        registrar("solapamiento_resumen", resumen["max_solapamiento"], max_solapamiento)
        registrar("cierre_maximo", max_cierre, resumen["max_cierre_relativo_valido"], 1e-20)
        registrar("equivalencia_maxima_N0", max_equiv, resumen["max_abs_equivalencia_N0"], 1e-14)
        registrar("fallos_numericos", len(fallos), 0)

        # Reagregación independiente por multiplicidades de bloques.
        # Los sorteos se comparten entre los dos tratamientos.
        rem = resumen["remuestreo"]
        exigir(rem["unidad"] == "bloque_primario_de_isoterma"
               and rem["ajustes_fijos"] is True
               and rem["pareado_por_isoterma"] is True
               and rem["intervalo"] == "percentiles_lineales",
               "Diseño del remuestreo")
        exigir(rem["replicas"] == A.N_BOOT == 10000
               and rem["semilla"] == A.SEMILLA_BOOT == 20261217
               and rem["alfa"] == A.ALFA == 0.05, "Configuración del remuestreo")
        multiplicidades = {}
        for k, fila in pares.items():
            ids_f, bloques_f, rf = residuos[(*k, 24.0)]
            ids_l, bloques_l, rl = residuos[(*k, None)]
            exigir(np.array_equal(ids_f, ids_l) and np.array_equal(bloques_f, bloques_l),
                   f"Emparejamiento térmico: {k}")
            grupos = np.unique(bloques_f)
            g = len(grupos)
            exigir(fila["estado"] == "ok" and g >= 2
                   and int(fila["n_pares"]) == len(rf)
                   and int(fila["n_isotermas"]) == g
                   and int(fila["n_boot"]) == A.N_BOOT
                   and int(fila["semilla"]) == A.SEMILLA_BOOT,
                   f"Metadatos del contraste: {k}")
            cerca(fila["alfa"], A.ALFA, f"Alfa: {k}", 0, 0)
            if g not in multiplicidades:
                rng = np.random.default_rng(A.SEMILLA_BOOT)
                sorteos = rng.integers(0, g, size=(A.N_BOOT, g))
                multiplicidades[g] = np.column_stack(
                    [(sorteos == j).sum(axis=1) for j in range(g)]
                ).astype(float)
            w = multiplicidades[g]
            seleccion = [bloques_f == b for b in grupos]
            denominador = w @ np.asarray([np.sum(m) for m in seleccion], float)

            def momentos(x):
                suma = np.asarray([np.sum(x[m]) for m in seleccion], float)
                cuadrados = np.asarray([np.sum(x[m] ** 2) for m in seleccion], float)
                return np.sqrt((w @ cuadrados) / denominador), (w @ suma) / denominador

            mf, sf = momentos(rf)
            ml, sl = momentos(rl)
            cerca(fila["delta_RMSE"], np.sqrt(np.mean(rl ** 2)) - np.sqrt(np.mean(rf ** 2)),
                  f"Delta RMSE: {k}", 1e-14)
            cerca(fila["delta_sesgo"], np.mean(rl) - np.mean(rf),
                  f"Delta sesgo: {k}", 1e-14)
            for nombre, valores in (
                ("delta_RMSE", ml - mf), ("delta_sesgo", sl - sf),
                ("RMSE_fijo", mf), ("RMSE_libre", ml),
                ("sesgo_fijo", sf), ("sesgo_libre", sl),
            ):
                li, ls = np.quantile(valores, [A.ALFA / 2, 1 - A.ALFA / 2],
                                     method="linear")
                cerca(fila[nombre + "_inf"], li, f"{nombre} inferior: {k}", 2e-13)
                cerca(fila[nombre + "_sup"], ls, f"{nombre} superior: {k}", 2e-13)
        registrar("contrastes_recomputados", len(pares), len(esperadas) // 2)

        # El JSON debe reflejar también las filas numéricas y sus estados.
        for nombre, subconjunto, conjunto, termica in (
            ("experimento", matriz, {k for k in esperadas if k[1] == "experimento"}, True),
            ("recuperacion_S0_prospectiva", matriz,
             {k for k in esperadas if k[:2] == ("prospectiva", "S0")}, True),
            ("control_S1_prospectivo", matriz,
             {k for k in esperadas if k[:2] == ("prospectiva", "S1")}, True),
            ("contrastes_experimento", pares,
             {k for k in pares if k[1] == "experimento"}, False),
        ):
            def llave_json(x):
                kk = (x["evaluacion"], x["datos"], float(x["N"]),
                      x["ventana_T"], x["direccion"])
                return kk + (x["Tc_fijo"],) if termica else kk

            registros = indexar(resumen[nombre], llave_json, conjunto, nombre)
            for k, x in registros.items():
                original = subconjunto[k]
                exigir(set(x) == {c for c, v in original.items() if v != ""} |
                       ({"Tc_fijo"} if termica else set()),
                       f"Campos JSON: {nombre}, {k}")
                for campo, valor in x.items():
                    if valor is None:
                        exigir(original[campo] == "", f"Nulo JSON: {nombre}, {k}, {campo}")
                    elif isinstance(valor, (int, float)):
                        cerca(original[campo], valor, f"JSON {nombre}, {k}, {campo}", 0, 0)
                    else:
                        exigir(original[campo] == str(valor),
                               f"Texto JSON: {nombre}, {k}, {campo}")
            registrar("json_" + nombre, len(registros), len(conjunto))

        registrar("integridad_cientifica", 1, 1)
    except (OSError, EOFError, ValueError, TypeError, KeyError, IndexError,
            OverflowError, ArithmeticError, csv.Error) as exc:
        checks.append({
            "control": "APLICADO_integridad_cientifica",
            "got": f"{type(exc).__name__}: {exc}",
            "ref": "artefactos completos y científicamente consistentes",
            "ok": False,
            "motivo": str(exc),
        })
    return checks


def _rw_24k_v020_checks() -> list:
    """Contraste directo del mínimo discreto, RSS físico y coincidencia a 24 K."""
    import csv
    import math

    checks = []
    base = _CAND / "datos"
    diag = base / "v15_diagnostico_termico"

    def cargar(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def exigir(condicion, mensaje):
        if not condicion:
            raise ValueError(mensaje)

    def llave(x):
        return float(x["N"]), x["ventana"]

    try:
        nodos = cargar(base / "v6/perfil_tc_nodos.csv")
        rw = cargar(diag / "rw_24K.csv")
        coincidencia = cargar(diag / "coincidencia_24K.csv")
        res = json.loads((diag / "resumen.json").read_text(encoding="utf-8"))
        esperado = {(n, w) for n in (0.0, 1.0 / 3.0) for w in ("20-40", "30-40")}
        fuentes = {}
        for nombre, filas in (
            ("rw", rw), ("coincidencia", coincidencia),
            ("resumen", res["rw_24K"]), ("calculo", DT.calcular_rw_24k()),
        ):
            tabla = {llave(x): x for x in filas}
            exigir(len(filas) == len(tabla) == 4 and set(tabla) == esperado,
                   f"Cobertura de {nombre}")
            fuentes[nombre] = tabla
        for n, w in sorted(esperado):
            k = (n, w)
            config = f"Hc/10-38/N={n:.6f}/{w}"
            candidatos = [x for x in nodos if x["config"] == config]
            exigir(len(candidatos) == len({float(x["Tc"]) for x in candidatos}),
                   f"Nodos repetidos: {config}")
            validos = [x for x in candidatos if x["success"].lower() in ("true", "1")]
            exigir(validos and all(
                math.isfinite(float(x["rss"])) and float(x["rss"]) > 0
                and math.isfinite(float(x["Tc"])) for x in validos
            ), f"Nodos inválidos: {config}")
            a24 = [x for x in validos if float(x["Tc"]) == 24.0]
            exigir(len(a24) == 1, f"Nodo convergente de 24 K: {config}")
            nodo = a24[0]
            minimo = min(validos, key=lambda x: (float(x["rss"]), float(x["Tc"])))
            rss_min = float(minimo["rss"])
            rss_24 = float(nodo["rss"])
            cociente = rss_24 / rss_min
            exigir(math.isfinite(cociente) and cociente >= 1.0, f"Cociente: {config}")
            etiqueta = f"RW24_N{n:.6f}_{w}"
            for nombre in ("rw", "resumen", "calculo"):
                fila = fuentes[nombre][k]
                marca = fila["coincidencia_24K"]
                # El serializador de resumen convierte bool en int.
                exigir((nombre == "rw" and isinstance(marca, str) and marca.lower() == "true")
                       or (nombre != "rw" and marca is True)
                       or (nombre == "resumen" and type(marca) is int and marca == 1),
                       f"Coincidencia ausente: {config}")
                for campo, valor, tol in (
                    ("Tc_min_discreto", float(minimo["Tc"]), 0),
                    ("rss_min_discreto", rss_min, 1e-10),
                    ("rss_24K", rss_24, 1e-10),
                    ("R_w_24K", cociente, 1e-12),
                    ("n_nodos_convergentes", len(validos), 0),
                ):
                    checks.append(_cmp(f"{etiqueta}_{nombre}_{campo}",
                                       float(fila[campo]), valor, tol))
            c = fuentes["coincidencia"][k]
            exigir(all(c[x].lower() == "true" for x in ("beta_ok", "gamma_ok", "rss_ok")),
                   f"Coincidencia no superada: {config}")
            for p in ("beta", "gamma", "rss"):
                checks.append(_cmp(f"{etiqueta}_{p}_nodo", float(c[p + "_nodo"]),
                                   float(nodo[p]), 1e-12))
            checks.append(_cmp(f"{etiqueta}_rss_fijo", float(c["rss_fijo"]),
                               rss_24, 1e-9, rel=True))
            checks.append(_cmp(f"{etiqueta}_beta_fijo", float(c["beta_fijo"]),
                               float(nodo["beta"]), 1e-5))
            checks.append(_cmp(f"{etiqueta}_gamma_fijo", float(c["gamma_fijo"]),
                               float(nodo["gamma"]), 1e-5))
        checks.append(_cmp("RW24_configuraciones", len(esperado), 4, 0))
    except (OSError, ValueError, TypeError, KeyError, IndexError,
            ArithmeticError, csv.Error) as exc:
        checks.append({
            "control": "RW24_integridad",
            "got": f"{type(exc).__name__}: {exc}",
            "ref": "cuatro configuraciones reproducibles",
            "ok": False,
            "motivo": str(exc),
        })
    return checks
# END V019 VERIFICACION CIENTIFICA


def main() -> int:
    checks = verificar()
    fallos = [c for c in checks if not c["ok"]]
    for c in checks:
        estado = "OK " if c["ok"] else "FAIL"
        print(f"[{estado}] {c['control']}: got={c['got']} ref={c['ref']}")
    print(f"\n{len(checks)-len(fallos)}/{len(checks)} controles OK")
    if fallos:
        print("Controles con discrepancia:")
        for c in fallos:
            print(f"  {c['control']}: got={c['got']} ref={c['ref']} diff={c.get('diferencia')}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
